"""Select the shortest valid predicted probe path reaching a goal graph."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from .goal_matching import GoalMatcher, first_persistent_match


def select_shortest_path(
    traces: Sequence[Mapping],
    initial_pose: np.ndarray,
    matcher: GoalMatcher,
    *,
    execution_valid: Sequence[bool] | None = None,
    fallback: str = "none",
    prediction_persistence: int = 1,
    max_step_translation_mm: float = 50.0,
) -> dict:
    """Minimize translation travel through the first matching SG, including P0.

    A valid prefix can reach a goal before a later prediction fails. A match
    beyond an invalid pose is never eligible. External surface/action prechecks
    supply ``execution_valid``; pose checks here do not establish skin contact.
    By default a prediction set with no reaching candidate returns no action.
    ``closest_graph`` explicitly enables an approximate fallback and is reported
    separately from reaching a goal. Rotation is checked for validity but is not
    added to a path length measured in millimeters.
    """
    if fallback not in {"none", "stop", "closest_graph"}:
        raise ValueError("fallback must be none, stop or closest_graph")
    if prediction_persistence < 1:
        raise ValueError("prediction_persistence must be positive")
    if not np.isfinite(max_step_translation_mm) or max_step_translation_mm <= 0:
        raise ValueError("max_step_translation_mm must be positive and finite")
    initial = np.asarray(initial_pose, dtype=float)
    if initial.shape != (4, 4) or not np.isfinite(initial).all():
        raise ValueError("initial_pose must be a finite 4x4 matrix")
    valid = (
        np.ones(len(traces), dtype=bool)
        if execution_valid is None
        else np.asarray(execution_valid, bool)
    )
    if valid.shape != (len(traces),):
        raise ValueError("execution_valid must have one entry per trace")
    reaching = []
    approximations = []
    summaries = []
    for index, trace in enumerate(traces):
        poses = np.asarray(trace["predicted_pose_body_T"], dtype=float)
        row = {
            "candidate_id": index,
            "branch_id": index + 1,
            "candidate_execution_valid": bool(valid[index]),
            "valid_prefix_frames": 0,
            "first_match_frame": None,
            "first_match_goal_ids": [],
            "path_length_to_goal_mm": None,
            "best_graph_distance": None,
            "best_graph_frame": None,
            "predicted_goal_reached": False,
            "selected": False,
        }
        summaries.append(row)
        if not len(poses):
            continue
        if poses.ndim != 3 or poses.shape[1:] != (4, 4):
            raise ValueError("predicted_pose_body_T must have shape (frames, 4, 4)")
        finite = np.isfinite(poses).all(axis=(1, 2))
        safe = np.where(finite[:, None, None], poses, np.eye(4))
        rotation = safe[:, :3, :3]
        rigid = np.abs(np.linalg.det(rotation) - 1) <= 1e-3
        rigid &= (
            np.max(np.abs(rotation.transpose(0, 2, 1) @ rotation - np.eye(3)), axis=(1, 2)) <= 1e-3
        )
        rigid &= np.max(np.abs(safe[:, 3] - [0, 0, 0, 1]), axis=1) <= 1e-5
        points = np.concatenate((initial[None, :3, 3], safe[:, :3, 3]), axis=0)
        steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
        prefix = np.logical_and.accumulate(finite & rigid & (steps <= max_step_translation_mm))
        count = int(prefix.sum())
        row["valid_prefix_frames"] = count
        if not count:
            continue
        match = matcher.match_trace(trace, persistence=prediction_persistence)
        if len(match["matched"]) != len(poses):
            raise ValueError("Graph and pose traces must have the same frame count")
        path = np.cumsum(steps[:count])
        first, goal_indices = first_persistent_match(
            match["passing_goals"][:count], prediction_persistence
        )
        if first is not None:
            length = float(path[first - 1])
            row.update(
                first_match_frame=first,
                first_match_goal_ids=[matcher.goal_ids[g] for g in goal_indices],
                path_length_to_goal_mm=length,
                predicted_goal_reached=True,
            )
            if valid[index]:
                reaching.append((length, first, index))
        finite_distance = np.flatnonzero(np.isfinite(match["distance"][:count]))
        if len(finite_distance):
            best = int(finite_distance[np.argmin(match["distance"][finite_distance])])
            distance = float(match["distance"][best])
            row.update(best_graph_distance=distance, best_graph_frame=best + 1)
            if valid[index]:
                approximations.append((distance, float(path[best]), best + 1, index))
    selected = None
    reason = "NO_GOAL_REACHED" if valid.any() else "NO_EXECUTABLE_CANDIDATE"
    if reaching:
        selected = min(reaching)[-1]
        reason = "SHORTEST_GOAL_REACHING_PATH"
    elif fallback == "closest_graph" and approximations:
        selected = min(approximations)[-1]
        reason = "CLOSEST_GRAPH_FALLBACK"
    if selected is not None:
        summaries[selected]["selected"] = True
    return {
        "selected_index": selected,
        "selected_branch_id": None if selected is None else selected + 1,
        "selection_reason": reason,
        "predicted_goal_reached": bool(reaching),
        "summaries": summaries,
    }
