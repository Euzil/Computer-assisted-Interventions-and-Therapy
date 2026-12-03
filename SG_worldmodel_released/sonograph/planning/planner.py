"""Goal-conditioned trajectory planning with an explicit execution precheck."""

from __future__ import annotations

import numpy as np

from sonograph.utils import read_json, resolve_path, to_device
from .candidates import bounded_candidate, candidate_actions, transform_to_action
from ._selection import select_trajectory


def bound_default_plan_center(action):
    """Preserve the original runner's plan-center backtracking exactly."""
    action = np.asarray(action, dtype=np.float64)
    if action.shape != (6,) or not np.isfinite(action).all():
        raise ValueError("Plan center must be a finite physical six-vector")
    if (
        np.linalg.norm(action[:3]) <= 4.0 + 1e-10
        and np.degrees(np.linalg.norm(action[3:])) <= 10.0 + 1e-10
    ):
        return action.copy()
    return bounded_candidate(np.zeros(6, dtype=np.float64), action)[0]


class TrajectoryPlanner:
    """Generate eight futures and select one valid trajectory.

    ``surface_precheck(current_pose, actions)`` must return eight dictionaries
    containing ``valid`` and ``status``. An environment supplies this callback;
    model validity alone does not establish that a probe action is executable.
    """

    def __init__(self, model, config: dict, surface_precheck):
        if not callable(surface_precheck):
            raise TypeError("A callable surface_precheck is required")
        expected = {
            "history_length": 10,
            "chunk_length": 10,
            "imagination_length": 300,
            "candidate_count": 8,
            "consensus_length": 60,
            "selector": "trajectory_consensus",
            "max_translation_mm": 4.0,
            "max_rotation_deg": 10.0,
            "normalized_perturbation_radius": 0.5,
            "predicted_stop": "diagnostic_only",
        }
        for key, value in expected.items():
            if config["planner"].get(key) != value:
                raise ValueError(f"The frozen planning core requires {key}={value}")
        self.model = model
        self.config = config
        self.precheck = surface_precheck
        self.prototypes = read_json(resolve_path(config["action_prototypes"]))
        normalization = read_json(resolve_path(config["normalization"]))
        self.action_std = np.asarray(
            normalization["action_translation_local_mm"]["std_safe"]
            + normalization["action_rotvec_local_rad"]["std_safe"],
            dtype=np.float64,
        )

    def plan(
        self,
        batch: dict,
        step: int = 1,
        previous_plan_action=None,
        diagnostic_area_threshold: float = 0.0,
    ):
        if previous_plan_action is not None:
            previous_plan_action = bound_default_plan_center(previous_plan_action)
        actions, metadata = candidate_actions(
            step, previous_plan_action, self.prototypes, self.action_std
        )
        if step > 1:
            metadata[0]["candidate_kind"] = "selected_plan_next_segment_center"
            for row in metadata[1:]:
                row["candidate_kind"] = row["candidate_kind"].replace(
                    "regular_simplex_local_perturbation",
                    "plan_center_regular_simplex_local_perturbation",
                )
        device = next(self.model.parameters()).device
        batch = to_device(batch, device)
        if batch["history_valid_mask"].shape != (1, 10):
            raise ValueError("Planner expects one History10 observation")
        summaries, traces, first_round = select_trajectory(
            self.model,
            batch["history"],
            batch["history_valid_mask"],
            batch["goal_sg_set"],
            batch["goal_sg_valid_mask"],
            actions,
            diagnostic_area_threshold,
            surface_precheck=self.precheck,
            target_slot=self.config["planner"]["target_slot"],
        )
        selected = next((i for i, row in enumerate(summaries) if row["selected_by_medoid"]), None)
        next_center = None
        if selected is not None:
            poses = first_round[selected]
            next_center = bound_default_plan_center(
                transform_to_action(np.linalg.inv(poses[0]) @ poses[1])
            )
        return {
            "selected_index": selected,
            "selected_branch_id": None if selected is None else selected + 1,
            "selected_action": None if selected is None else actions[selected],
            "next_plan_action": next_center,
            "selection_reason": (
                "DEFAULT_TRAJECTORY_SELECTION" if selected is not None else "NO_VALID_TRAJECTORY"
            ),
            "first_chunks": first_round,
            "actions": actions,
            "candidate_metadata": metadata,
            "summaries": summaries,
            "traces": traces,
        }
