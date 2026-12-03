"""Recursive futures terminated by a goal graph match or an invalid pose."""

from __future__ import annotations

import numpy as np
import torch

from . import decoding
from .imagination import candidate_trace_store, concatenate_trace, hard_pose_validity


def imagine_to_goal(model, batch, actions, matcher, surface_precheck, max_frames=300):
    """Imagine independent branches; never query CT at imagined poses.

    A chunk is decoded in parallel, then processed in temporal order. A match
    before an invalid later state remains a valid goal-reaching prefix.
    """
    if max_frames < 10 or max_frames % 10:
        raise ValueError("max_frames must be a positive multiple of 10")
    count = len(actions)
    device = next(model.parameters()).device
    history = {k: v.repeat_interleave(count, 0).to(device) for k, v in batch["history"].items()}
    mask = batch["history_valid_mask"].repeat_interleave(count, 0).to(device)
    goals = {k: v.repeat_interleave(count, 0).to(device) for k, v in batch["goal_sg_set"].items()}
    goal_mask = batch["goal_sg_valid_mask"].repeat_interleave(count, 0).to(device)
    current = batch["history"]["pose_body_T"][0, -1].detach().cpu().numpy()
    prechecks = surface_precheck(current, actions)
    if len(prechecks) != count:
        raise ValueError("Surface callback returned the wrong candidate count")
    finite_action = np.isfinite(actions).all(1)
    bounded = (np.linalg.norm(actions[:, :3], axis=1) <= 4.0 + 1e-9) & (
        np.linalg.norm(actions[:, 3:], axis=1) <= np.radians(10) + 1e-9
    )
    eligible = finite_action & bounded & np.array([x["valid"] for x in prechecks], bool)
    active = eligible.copy()
    action_tensor = torch.as_tensor(actions, dtype=torch.float32, device=device)
    pairs = decoding.canonical_pairs(int(model.config["node_count"]), device)
    traces = [candidate_trace_store() for _ in actions]
    first_chunks = [np.empty((0, 4, 4), dtype=np.float32) for _ in actions]
    statuses = ["RUNNING" if valid else "EXECUTION_PRECHECK_FAILED" for valid in eligible]

    with torch.inference_mode():
        for offset in range(0, max_frames, 10):
            indices = np.flatnonzero(active)
            if not len(indices):
                break
            idx = torch.as_tensor(indices, device=device)
            subset = {
                "history": {k: v[idx] for k, v in history.items()},
                "history_valid_mask": mask[idx],
                "condition_action_vector": action_tensor[idx],
                "goal_sg_set": {k: v[idx] for k, v in goals.items()},
                "goal_sg_valid_mask": goal_mask[idx],
            }
            output = model(subset)
            graph, descriptor, poses = decoding.model_output_to_state(
                model, output, subset["history"]["pose_body_T"][:, -1], pairs
            )
            valid = hard_pose_validity(poses, subset["history"]["pose_body_T"][:, -1].float())
            hard = (
                valid["finite"]
                & valid["determinant"]
                & valid["orthogonal"]
                & valid["step"]
                & valid["coordinate_execution_prefix"]
            )
            # Transfer once per tensor/chunk rather than once per branch.
            packed = {
                "predicted_pose_body_T": poses.cpu().numpy(),
                "predicted_node_probability": descriptor["node_probability"].cpu().numpy(),
                "predicted_relation_probability": descriptor["relation_probability"].cpu().numpy(),
            }
            for source, target in (
                ("node_features", "node_features_raw"),
                ("node_valid_mask", "node_valid_mask"),
                ("pair_features", "pair_features_raw"),
                ("pair_valid_mask", "pair_valid_mask"),
                ("triplet_index", "triplet_index"),
                ("relation_type", "relation_type"),
                ("triplet_valid_mask", "triplet_valid_mask"),
            ):
                packed[f"predicted_{target}"] = graph[source].cpu().numpy()
            valid_np = hard.cpu().numpy()
            for value in packed.values():
                valid_np &= np.isfinite(value).reshape(len(indices), 10, -1).all(-1)
            for local, branch in enumerate(indices):
                if offset == 0:
                    first_chunks[branch] = packed["predicted_pose_body_T"][local].copy()
                bad = np.flatnonzero(~valid_np[local])
                valid_count = int(bad[0]) if len(bad) else 10
                block = {key: value[local, :valid_count] for key, value in packed.items()}
                hit = matcher.match_trace(block)["first_match_frame"] if valid_count else None
                used = int(hit) if hit is not None else valid_count
                for key, value in block.items():
                    traces[branch][key].append(value[:used].copy())
                traces[branch]["current_action_by_round"].append(
                    action_tensor[branch].cpu().numpy().copy()
                )
                traces[branch]["used_frame_count_by_round"].append(np.asarray(used, np.int16))
                if hit is not None:
                    statuses[branch] = "GOAL_REACHED"
                    active[branch] = False
                elif valid_count < 10:
                    statuses[branch] = "INVALID_PREDICTED_STATE"
                    active[branch] = False
            survivors = [j for j, branch in enumerate(indices) if active[branch]]
            if survivors and offset + 10 < max_frames:
                local = torch.as_tensor(survivors, device=device)
                global_idx = idx[local]
                for key in decoding.GRAPH_KEYS:
                    history[key][global_idx] = graph[key][local].to(history[key].dtype)
                history["pose_body_T"][global_idx] = poses[local].double()
                history["pose_translation_rotation6d"][global_idx] = decoding.pose_derived_torch(
                    poses[local]
                )
                mask[global_idx] = True
                action_tensor[global_idx] = decoding.recursive_action(poses[local])
    statuses = ["HORIZON_EXHAUSTED" if s == "RUNNING" else s for s in statuses]
    return {
        "traces": [concatenate_trace(t) for t in traces],
        "first_chunks": first_chunks,
        "execution_valid": eligible.tolist(),
        "surface_prechecks": prechecks,
        "statuses": statuses,
    }
