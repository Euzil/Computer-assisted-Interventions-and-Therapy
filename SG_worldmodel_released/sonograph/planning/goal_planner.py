"""Hybrid mode: goal graph matching followed by minimum predicted translation distance."""

from __future__ import annotations

import numpy as np

from sonograph.utils import read_json, resolve_path, to_device
from .candidates import candidate_actions, transform_to_action
from .goal_imagination import imagine_to_goal
from .shortest_path import select_shortest_path


def bound_plan_action(action):
    """Backtrack a physical translation/rotvec vector without treating it as a twist."""
    action = np.asarray(action, dtype=float)
    if action.shape != (6,) or not np.isfinite(action).all():
        raise ValueError("Plan action must be a finite physical six-vector")
    scale = 1.0
    while (
        np.linalg.norm(action[:3]) * scale > 4.0 + 1e-10
        or np.linalg.norm(action[3:]) * scale > np.radians(10) + 1e-10
    ):
        scale *= 0.5
    return action.copy() * scale


def continuation_action(poses, index, fallback):
    """Use the next predicted segment only if both poses are well formed."""
    pair = np.asarray(poses[index : index + 2], dtype=float)
    if pair.shape != (2, 4, 4) or not np.isfinite(pair).all():
        return bound_plan_action(fallback)
    rotation = pair[:, :3, :3]
    valid = np.max(np.abs(rotation.transpose(0, 2, 1) @ rotation - np.eye(3))) <= 1e-3
    valid &= np.all(np.abs(np.linalg.det(rotation) - 1) <= 1e-3)
    valid &= np.linalg.norm(pair[1, :3, 3] - pair[0, :3, 3]) <= 50
    if not valid:
        return bound_plan_action(fallback)
    action = transform_to_action(np.linalg.inv(pair[0]) @ pair[1])
    return bound_plan_action(action)


class GoalDirectedPlanner:
    """Hybrid-mode planner: first imagined goal match, shortest path.

    ``config["planner"]["no_match_fallback"]`` selects what happens when no
    branch reaches a goal in imagination: ``closest_graph`` selects the branch
    whose imagined SG comes closest to a goal; ``none`` (the default of this
    low-level class, kept for compatibility) returns no action, i.e. the
    paper-strict ``NO_GOAL_REACHED``. tools/run_closed_loop.py always passes
    the value resolved by ``sonograph.planning.modes.navigation_mode``.
    """

    def __init__(self, model, config, matcher, surface_precheck):
        self.model, self.config, self.matcher = model, config, matcher
        self.precheck = surface_precheck
        self.fallback = config["planner"].get("no_match_fallback", "none")
        if self.fallback not in {"closest_graph", "none"}:
            raise ValueError("no_match_fallback must be closest_graph or none")
        self.prototypes = read_json(resolve_path(config["action_prototypes"]))
        norm = read_json(resolve_path(config["normalization"]))
        self.action_std = np.asarray(
            norm["action_translation_local_mm"]["std_safe"]
            + norm["action_rotvec_local_rad"]["std_safe"]
        )

    def plan(self, batch, step=1, previous_plan_action=None):
        if previous_plan_action is not None:
            previous_plan_action = bound_plan_action(previous_plan_action)
        actions, metadata = candidate_actions(
            step, previous_plan_action, self.prototypes, self.action_std
        )
        if step > 1:
            metadata[0]["candidate_kind"] = "selected_plan_next_segment_center"
        batch = to_device(batch, next(self.model.parameters()).device)
        if batch["history_valid_mask"].shape != (1, 10):
            raise ValueError("Expected one History10 observation")
        imagined = imagine_to_goal(
            self.model,
            batch,
            actions,
            self.matcher,
            self.precheck,
            max_frames=self.config["planner"].get("imagination_length", 300),
        )
        current = batch["history"]["pose_body_T"][0, -1].detach().cpu().numpy()
        selected = select_shortest_path(
            imagined["traces"],
            current,
            self.matcher,
            execution_valid=imagined["execution_valid"],
            fallback=self.fallback,
        )
        index = selected["selected_index"]
        next_action = None
        if index is not None:
            poses = imagined["first_chunks"][index]
            next_action = continuation_action(poses, 0, actions[index])
        for i, row in enumerate(selected["summaries"]):
            row["imagination_status"] = imagined["statuses"][i]
            row["surface_precheck"] = imagined["surface_prechecks"][i]
        return {
            **selected,
            "traces": imagined["traces"],
            "actions": actions,
            "candidate_metadata": metadata,
            "first_chunks": imagined["first_chunks"],
            "selected_action": None if index is None else actions[index],
            "next_plan_action": next_action,
        }
