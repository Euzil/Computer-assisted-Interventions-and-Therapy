"""H300 recursive imagination with execution validity and drift diagnostics."""

from __future__ import annotations
from typing import Any, Callable
import numpy as np
import torch
from . import decoding

BRANCHES = 8
HORIZON = 300
ROUNDS = 30


def candidate_trace_store() -> dict[str, list[np.ndarray]]:
    return {
        key: []
        for key in (
            "predicted_pose_body_T",
            "predicted_node_probability",
            "predicted_node_features_raw",
            "predicted_node_valid_mask",
            "predicted_pair_features_raw",
            "predicted_pair_valid_mask",
            "predicted_relation_probability",
            "predicted_triplet_index",
            "predicted_relation_type",
            "predicted_triplet_valid_mask",
        )
    } | {"current_action_by_round": [], "used_frame_count_by_round": []}


def concatenate_trace(trace: dict[str, list[np.ndarray]]) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    for key, blocks in trace.items():
        if key in ("current_action_by_round", "used_frame_count_by_round"):
            result[key] = np.asarray(
                blocks, dtype=np.float32 if key.startswith("current") else np.int16
            )
        elif blocks:
            result[key] = np.concatenate(blocks, axis=0)
        else:
            result[key] = np.empty((0,), dtype=np.float32)
    return result


def hard_pose_validity(pose: torch.Tensor, current_pose: torch.Tensor) -> dict[str, torch.Tensor]:
    """Hard model validity; deliberately excludes the absolute 500 mm coordinate guard."""
    finite = torch.isfinite(pose).all(dim=(-1, -2))
    rotation = pose[..., :3, :3]
    determinant = torch.linalg.det(rotation)
    orthogonal = (
        (rotation.transpose(-1, -2) @ rotation - torch.eye(3, device=pose.device))
        .abs()
        .amax(dim=(-1, -2))
    )
    first_step = torch.linalg.vector_norm(
        pose[:, :1, :3, 3] - current_pose[:, None, :3, 3],
        dim=-1,
    )
    later_steps = torch.linalg.vector_norm(
        pose[:, 1:, :3, 3] - pose[:, :-1, :3, 3],
        dim=-1,
    )
    step = torch.cat((first_step, later_steps), dim=1)
    return {
        "finite": finite,
        "determinant": (determinant - 1).abs() <= 1e-3,
        "orthogonal": orthogonal <= 1e-3,
        "step": step <= 50.0,
        "coordinate_execution_prefix": pose[..., :3, 3].abs().amax(-1) <= 500.0,
    }


def fixed_horizon_evaluator(
    model,
    history_single: dict[str, torch.Tensor],
    history_mask_single: torch.Tensor,
    goals_single: dict[str, torch.Tensor],
    goal_mask_single: torch.Tensor,
    candidate_array: np.ndarray,
    tau_gb: float,
    *,
    surface_precheck: Callable,
    target_slot: int = 2,
) -> tuple[list[dict[str, Any]], list[dict[str, np.ndarray]], list[np.ndarray]]:
    device = next(model.parameters()).device
    history = {
        key: value.repeat_interleave(BRANCHES, 0).to(device)
        for key, value in history_single.items()
    }
    history_mask = history_mask_single.repeat_interleave(BRANCHES, 0).to(device)
    goals = {
        key: value.repeat_interleave(BRANCHES, 0).to(device) for key, value in goals_single.items()
    }
    goal_mask = goal_mask_single.repeat_interleave(BRANCHES, 0).to(device)
    actions = torch.as_tensor(candidate_array, dtype=torch.float32, device=device)
    pairs = decoding.canonical_pairs(int(model.config["node_count"]), device)
    action_array = np.asarray(candidate_array, dtype=np.float64)
    action_ok = (
        np.isfinite(action_array).all(axis=1)
        & (np.linalg.norm(action_array[:, :3], axis=1) <= 4.0 + 1.0e-10)
        & (np.degrees(np.linalg.norm(action_array[:, 3:], axis=1)) <= 10.0 + 1.0e-10)
    )
    initial_pose = history_single["pose_body_T"][0, -1].detach().cpu().numpy().astype(np.float64)
    prechecks = surface_precheck(initial_pose, action_array)
    if len(prechecks) != BRANCHES:
        raise ValueError("surface_precheck must return eight candidate records")
    surface_ok = np.asarray([row["valid"] for row in prechecks], dtype=bool)
    execution_valid = action_ok & surface_ok
    execution_failure_reasons: list[list[str]] = [
        ([] if action_ok[i] else ["ACTION_FINITE_OR_BOUND_FAILURE"])
        + ([] if surface_ok[i] else [f"SURFACE_PRECHECK:{prechecks[i]['status']}"])
        for i in range(BRANCHES)
    ]

    # All action-finite candidates are imagined. Execution eligibility is kept separate.
    active = torch.as_tensor(action_ok, dtype=torch.bool, device=device)
    status = ["RUNNING" if value else "INVALID_ACTION" for value in action_ok.tolist()]
    stop_frame: list[int | None] = [None] * BRANCHES
    stop_p: list[float | None] = [None] * BRANCHES
    stop_area: list[float | None] = [None] * BRANCHES
    predicted_next_p: list[float | None] = [None] * BRANCHES
    predicted_next_area: list[float | None] = [None] * BRANCHES
    path_length = np.zeros(BRANCHES, dtype=np.float64)
    last_pose = history["pose_body_T"][:, -1].detach().cpu().numpy().astype(np.float64)
    nan_inf = np.zeros(BRANCHES, dtype=np.int64)
    traces = [candidate_trace_store() for _ in range(BRANCHES)]
    first_round_pose = [np.empty((0, 4, 4), dtype=np.float64) for _ in range(BRANCHES)]
    long_drift = np.zeros(BRANCHES, dtype=bool)
    first_drift: list[int | None] = [None] * BRANCHES
    max_coordinate = np.zeros(BRANCHES, dtype=np.float64)
    model_failure_reason: list[str | None] = [None] * BRANCHES

    with torch.inference_mode():
        for round_index in range(1, ROUNDS + 1):
            active_indices = torch.nonzero(active, as_tuple=False).flatten()
            if not len(active_indices):
                break
            model_batch = {
                "history": {key: value[active_indices] for key, value in history.items()},
                "history_valid_mask": history_mask[active_indices],
                "condition_action_vector": actions[active_indices],
                "goal_sg_set": {key: value[active_indices] for key, value in goals.items()},
                "goal_sg_valid_mask": goal_mask[active_indices],
            }
            try:
                predicted = model(model_batch)
                graph, descriptor, poses = decoding.model_output_to_state(
                    model,
                    predicted,
                    model_batch["history"]["pose_body_T"][:, -1],
                    pairs,
                )
            except Exception as exc:
                for global_tensor in active_indices:
                    branch = int(global_tensor)
                    status[branch] = "MODEL_FORWARD_FAILURE"
                    model_failure_reason[branch] = f"{type(exc).__name__}: {exc}"
                    active[branch] = False
                break
            validity = hard_pose_validity(
                poses, model_batch["history"]["pose_body_T"][:, -1].float()
            )

            for local_index, global_tensor in enumerate(active_indices):
                branch = int(global_tensor)
                pose_np = poses[local_index].detach().cpu().numpy().astype(np.float64)
                p_np = (
                    descriptor["node_probability"][local_index, :, target_slot]
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )
                area_np = (
                    graph["node_features"][local_index, :, target_slot, 7]
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )
                finite = (
                    all(
                        torch.isfinite(value[local_index]).all().item()
                        for value in predicted.values()
                        if value.is_floating_point()
                    )
                    and np.isfinite(pose_np).all()
                    and np.isfinite(p_np).all()
                    and np.isfinite(area_np).all()
                )
                if not finite:
                    status[branch] = "NUMERICAL_FAILURE"
                    model_failure_reason[branch] = "NONFINITE_MODEL_OUTPUT"
                    nan_inf[branch] += 1
                    active[branch] = False
                    continue

                coordinates = np.abs(pose_np[:, :3, 3]).max(axis=1)
                max_coordinate[branch] = max(max_coordinate[branch], float(coordinates.max()))
                drift_hits = np.flatnonzero(coordinates > 500.0)
                if len(drift_hits):
                    long_drift[branch] = True
                    if first_drift[branch] is None:
                        first_drift[branch] = (
                            (round_index - 1) * decoding.HORIZON + int(drift_hits[0]) + 1
                        )

                hard = (
                    validity["finite"][local_index]
                    & validity["determinant"][local_index]
                    & validity["orthogonal"][local_index]
                    & validity["step"][local_index]
                )
                if round_index == 1:
                    first_round_pose[branch] = pose_np.copy()
                    predicted_next_p[branch] = float(p_np[0])
                    predicted_next_area[branch] = float(area_np[0])
                    first_hard = bool(hard[0]) and bool(
                        validity["coordinate_execution_prefix"][local_index, 0]
                    )
                    if not first_hard:
                        execution_valid[branch] = False
                        execution_failure_reasons[branch].append("PREDICTED_FRAME1_POSE_INVALID")

                if stop_frame[branch] is None:
                    hits = np.flatnonzero(
                        (p_np >= decoding.PRESENCE_THRESHOLD) & (area_np >= float(tau_gb))
                    )
                    if len(hits):
                        local_step = int(hits[0])
                        stop_frame[branch] = (round_index - 1) * decoding.HORIZON + local_step + 1
                        stop_p[branch] = float(p_np[local_step])
                        stop_area[branch] = float(area_np[local_step])

                trace = traces[branch]
                trace["current_action_by_round"].append(
                    actions[branch].detach().cpu().numpy().astype(np.float32)
                )
                trace["used_frame_count_by_round"].append(
                    np.asarray(decoding.HORIZON, dtype=np.int16)
                )
                trace["predicted_pose_body_T"].append(pose_np.astype(np.float32))
                trace["predicted_node_probability"].append(
                    descriptor["node_probability"][local_index]
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float16)
                )
                trace["predicted_node_features_raw"].append(
                    graph["node_features"][local_index].detach().cpu().numpy().astype(np.float16)
                )
                trace["predicted_node_valid_mask"].append(
                    graph["node_valid_mask"][local_index].detach().cpu().numpy().astype(np.uint8)
                )
                trace["predicted_pair_features_raw"].append(
                    graph["pair_features"][local_index].detach().cpu().numpy().astype(np.float16)
                )
                trace["predicted_pair_valid_mask"].append(
                    graph["pair_valid_mask"][local_index].detach().cpu().numpy().astype(np.uint8)
                )
                trace["predicted_relation_probability"].append(
                    descriptor["relation_probability"][local_index]
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float16)
                )
                trace["predicted_triplet_index"].append(
                    graph["triplet_index"][local_index].detach().cpu().numpy().astype(np.int16)
                )
                trace["predicted_relation_type"].append(
                    graph["relation_type"][local_index].detach().cpu().numpy().astype(np.int16)
                )
                trace["predicted_triplet_valid_mask"].append(
                    graph["triplet_valid_mask"][local_index].detach().cpu().numpy().astype(np.uint8)
                )

                points = np.concatenate((last_pose[branch, None, :3, 3], pose_np[:, :3, 3]), axis=0)
                path_length[branch] += float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
                last_pose[branch] = pose_np[-1]
                if not bool(hard.all()):
                    bad_finite = not bool(validity["finite"][local_index].all())
                    bad_det = not bool(validity["determinant"][local_index].all())
                    bad_ortho = not bool(validity["orthogonal"][local_index].all())
                    bad_step = not bool(validity["step"][local_index].all())
                    if bad_finite:
                        status[branch] = "NUMERICAL_FAILURE"
                        model_failure_reason[branch] = "NONFINITE_POSE"
                    elif bad_det or bad_ortho:
                        status[branch] = "INVALID_ROTATION"
                        model_failure_reason[branch] = "SE3_ROTATION_INVALID"
                    elif bad_step:
                        status[branch] = "STEP_TRANSLATION_EXPLOSION"
                        model_failure_reason[branch] = "PREDICTED_STEP_TRANSLATION_OVER_50MM"
                    active[branch] = False

            survivors_local = torch.tensor(
                [
                    local
                    for local, branch in enumerate(active_indices.tolist())
                    if bool(active[branch])
                ],
                dtype=torch.long,
                device=device,
            )
            if len(survivors_local) and round_index < ROUNDS:
                survivors_global = active_indices[survivors_local]
                for key in decoding.GRAPH_KEYS:
                    history[key][survivors_global] = graph[key][survivors_local].to(
                        history[key].dtype
                    )
                history["pose_body_T"][survivors_global] = poses[survivors_local].double()
                history["pose_translation_rotation6d"][survivors_global] = (
                    decoding.pose_derived_torch(poses[survivors_local])
                )
                history_mask[survivors_global] = True
                actions[survivors_global] = decoding.recursive_action(poses[survivors_local])

    packed = [concatenate_trace(trace) for trace in traces]
    summaries = []
    for branch in range(BRANCHES):
        complete = (
            status[branch] == "RUNNING" and len(packed[branch]["predicted_pose_body_T"]) == HORIZON
        )
        if complete:
            status[branch] = (
                "FIXED_HORIZON_COMPLETE_WITH_LONG_HORIZON_DRIFT"
                if long_drift[branch]
                else "FIXED_HORIZON_COMPLETE"
            )
        eligible = bool(execution_valid[branch] and complete)
        first_stop = stop_frame[branch]
        summaries.append(
            {
                "branch_id": branch + 1,
                "candidate_id": branch,
                "status": status[branch],
                "candidate_execution_valid": bool(execution_valid[branch]),
                "candidate_execution_failure_reasons": execution_failure_reasons[branch],
                "execution_surface_precheck": prechecks[branch],
                "full_horizon_score_available": bool(complete),
                "selection_eligible": eligible,
                "predicted_success": eligible,
                "long_horizon_drift": bool(long_drift[branch]),
                "first_body_coordinate_over_500_frame": first_drift[branch],
                "max_body_coordinate_mm": float(max_coordinate[branch]),
                "model_failure_reason": model_failure_reason[branch],
                "predicted_stop_detected": first_stop is not None,
                "predicted_stop_diagnostic_only": True,
                "first_predicted_stop_frame": first_stop,
                "predicted_stop_frame": first_stop if first_stop is not None else -1,
                "predicted_stop_p_GB": stop_p[branch],
                "predicted_stop_GB_area_raw": stop_area[branch],
                "predicted_next_p_GB": predicted_next_p[branch],
                "predicted_next_GB_area_raw": predicted_next_area[branch],
                "predicted_translation_path_length_mm": float(path_length[branch]),
                "L_300_mm": float(path_length[branch]) if complete else None,
                "path_length_semantics": "FULL_300_FRAME_P0_TO_P300",
                "imagined_frame_count": int(len(packed[branch]["predicted_pose_body_T"])),
                "imagination_rounds": int(len(packed[branch]["used_frame_count_by_round"])),
                "nan_inf_count": int(nan_inf[branch]),
            }
        )
    return summaries, packed, first_round_pose
