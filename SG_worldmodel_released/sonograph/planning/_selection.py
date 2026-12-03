"""Frozen trajectory scoring and selection implementation."""

from __future__ import annotations
import numpy as np
from . import imagination

BRANCHES = 8
CONSENSUS_HORIZON = 60
TIE_TOLERANCE_MM = 1.0e-9


def select_trajectory(*args, **kwargs):
    """Score the valid imagined trajectories and return the selected branch."""
    summaries, traces, first_round_pose = imagination.fixed_horizon_evaluator(*args, **kwargs)
    history_single = args[1]
    current_pose = history_single["pose_body_T"][0, -1].detach().cpu().numpy().astype(np.float64)

    prefix_positions: list[np.ndarray | None] = []
    prefix_valid: list[bool] = []
    prefix_failure_reasons: list[list[str]] = []
    for branch, (summary, trace) in enumerate(zip(summaries, traces)):
        pose = np.asarray(trace.get("predicted_pose_body_T", []), dtype=np.float64)
        reasons: list[str] = []
        if len(pose) < CONSENSUS_HORIZON:
            reasons.append("TIMESTEP_COUNT_LT_60")
            prefix_positions.append(None)
        else:
            prefix = pose[:CONSENSUS_HORIZON]
            position = prefix[:, :3, 3]
            prefix_positions.append(position)
            if not np.isfinite(prefix).all():
                reasons.append("NONFINITE_PREFIX")
            rotation = prefix[:, :3, :3]
            determinant = np.linalg.det(rotation)
            orthogonality = np.max(
                np.abs(np.swapaxes(rotation, -1, -2) @ rotation - np.eye(3)),
                axis=(1, 2),
            )
            if np.any(np.abs(determinant - 1.0) > 1.0e-3):
                reasons.append("PREFIX_ROTATION_DETERMINANT_INVALID")
            if np.any(orthogonality > 1.0e-3):
                reasons.append("PREFIX_ROTATION_ORTHOGONALITY_INVALID")
            points = np.concatenate((current_pose[None, :3, 3], position), axis=0)
            if np.any(np.linalg.norm(np.diff(points, axis=0), axis=1) > 50.0):
                reasons.append("PREFIX_STEP_TRANSLATION_OVER_50MM")
            if np.max(np.abs(position)) > 500.0:
                reasons.append("PREFIX_BODY_COORDINATE_OVER_500MM")
        if not bool(summary.get("candidate_execution_valid", False)):
            reasons.append("EXECUTION_PREFIX_INVALID")
        valid = not reasons
        prefix_valid.append(valid)
        prefix_failure_reasons.append(reasons)

    matrix: list[list[float | None]] = [[None] * BRANCHES for _ in range(BRANCHES)]
    for i in range(BRANCHES):
        matrix[i][i] = 0.0
        for j in range(i + 1, BRANCHES):
            first, second = prefix_positions[i], prefix_positions[j]
            if (
                first is not None
                and second is not None
                and np.isfinite(first).all()
                and np.isfinite(second).all()
            ):
                value = float(np.linalg.norm(first - second, axis=1).mean())
                matrix[i][j] = value
                matrix[j][i] = value

    valid_indices = [index for index, valid in enumerate(prefix_valid) if valid]
    scores: list[float | None] = [None] * BRANCHES
    for i in valid_indices:
        peers = [matrix[i][j] for j in valid_indices if j != i]
        if not peers:
            scores[i] = 0.0
        elif all(value is not None for value in peers):
            scores[i] = float(np.mean(peers))

    scored = [index for index in valid_indices if scores[index] is not None]
    medoid_index: int | None = None
    if scored:
        best = min(float(scores[index]) for index in scored)
        medoid_index = min(
            index for index in scored if float(scores[index]) <= best + TIE_TOLERANCE_MM
        )

    l300_indices = [
        index
        for index, summary in enumerate(summaries)
        if bool(summary.get("selection_eligible", False)) and summary.get("L_300_mm") is not None
    ]
    old_l300_index = min(
        l300_indices,
        key=lambda index: (float(summaries[index]["L_300_mm"]), int(summaries[index]["branch_id"])),
        default=None,
    )
    pair_values = [
        float(matrix[i][j])
        for i in valid_indices
        for j in valid_indices
        if i < j and matrix[i][j] is not None
    ]
    sorted_scores = sorted(float(scores[index]) for index in scored)
    selector_payload = {
        "consensus_horizon_frames": CONSENSUS_HORIZON,
        "distance_definition": "same-timestep mean Euclidean translation distance in body frame",
        "pairwise_trajectory_distance_matrix_mm": matrix,
        "medoid_scores_mm": scores,
        "valid_prefix_branch_ids": [index + 1 for index in valid_indices],
        "selected_medoid_branch_id": None if medoid_index is None else medoid_index + 1,
        "old_l300_selected_branch_id": None if old_l300_index is None else old_l300_index + 1,
        "same_as_old_l300": bool(medoid_index is not None and medoid_index == old_l300_index),
        "best_medoid_score_mm": sorted_scores[0] if sorted_scores else None,
        "second_best_medoid_score_mm": sorted_scores[1] if len(sorted_scores) > 1 else None,
        "medoid_margin_mm": sorted_scores[1] - sorted_scores[0] if len(sorted_scores) > 1 else None,
        "mean_pairwise_trajectory_distance_mm": float(np.mean(pair_values))
        if pair_values
        else None,
        "tie_tolerance_mm": TIE_TOLERANCE_MM,
    }

    for index, summary in enumerate(summaries):
        summary["l300_selection_eligible"] = bool(summary.get("selection_eligible", False))
        summary["consensus_prefix_valid"] = bool(prefix_valid[index])
        summary["consensus_prefix_failure_reasons"] = prefix_failure_reasons[index]
        summary["medoid_selection_eligible"] = bool(index in scored)
        summary["medoid_score_mm"] = scores[index]
        summary["selected_by_medoid"] = bool(index == medoid_index)
        summary["selected_by_old_l300"] = bool(index == old_l300_index)
        summary["selection_eligible"] = bool(index in scored)
        # Compatibility gate used by the unchanged Execute-1 runner.  A singleton
        # true value makes both its action selector and plan-following center use
        # the medoid branch without changing either implementation.
        summary["predicted_success"] = bool(index == medoid_index)
    if summaries:
        summaries[0]["_consensus_selector_step"] = selector_payload
    return summaries, traces, first_round_pose
