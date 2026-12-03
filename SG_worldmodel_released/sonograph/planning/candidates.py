"""Deterministic eight-branch SE(3) proposal generator."""

from __future__ import annotations
import math
from typing import Any
import numpy as np
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

TRANSLATION_BOUND_MM = 4.0
ROTATION_BOUND_DEG = 10.0
NORMALIZED_RADIUS = 0.5


def action_to_transform(action: np.ndarray) -> np.ndarray:
    action = np.asarray(action, dtype=np.float64)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = Rotation.from_rotvec(action[3:]).as_matrix()
    transform[:3, 3] = action[:3]
    return transform


def transform_to_action(transform: np.ndarray) -> np.ndarray:
    transform = np.asarray(transform, dtype=np.float64)
    return np.r_[transform[:3, 3], Rotation.from_matrix(transform[:3, :3]).as_rotvec()]


def se3_exp(twist: np.ndarray) -> np.ndarray:
    twist = np.asarray(twist, dtype=np.float64)
    omega = twist[3:]
    skew = np.asarray(
        [[0.0, -omega[2], omega[1]], [omega[2], 0.0, -omega[0]], [-omega[1], omega[0], 0.0]],
        dtype=np.float64,
    )
    algebra = np.zeros((4, 4), dtype=np.float64)
    algebra[:3, :3] = skew
    algebra[:3, 3] = twist[:3]
    return expm(algebra)


def cyclic_simplex() -> np.ndarray:
    """Seven centered unit vertices in R6 with pairwise dot product -1/6."""
    rows = []
    for index in range(7):
        theta = 2.0 * math.pi * index / 7.0
        rows.append(
            math.sqrt(1.0 / 3.0)
            * np.asarray(
                [
                    math.cos(theta),
                    math.sin(theta),
                    math.cos(2.0 * theta),
                    math.sin(2.0 * theta),
                    math.cos(3.0 * theta),
                    math.sin(3.0 * theta),
                ],
                dtype=np.float64,
            )
        )
    return np.asarray(rows)


def bounded_candidate(center: np.ndarray, delta: np.ndarray) -> tuple[np.ndarray, float]:
    """Backtrack only the perturbation twist; never clip an SE(3) matrix."""
    center_transform = action_to_transform(center)
    scale = 1.0
    for _ in range(40):
        candidate = transform_to_action(center_transform @ se3_exp(scale * delta))
        translation = float(np.linalg.norm(candidate[:3]))
        rotation = float(np.degrees(np.linalg.norm(candidate[3:])))
        if (
            translation <= TRANSLATION_BOUND_MM + 1.0e-10
            and rotation <= ROTATION_BOUND_DEG + 1.0e-10
        ):
            return candidate, scale
        scale *= 0.5
    raise RuntimeError("Unable to place local candidate inside frozen action bounds")


def candidate_actions(
    step_index: int,
    previous_action: np.ndarray | None,
    prototype_payload: dict[str, Any],
    action_std: np.ndarray,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    if step_index == 1:
        actions = np.asarray(
            [row["physical_action_6d"] for row in prototype_payload["prototypes"]],
            dtype=np.float64,
        )
        metadata = [
            {
                "branch_id": int(row["branch_id"]),
                "candidate_kind": "train_first_action_kmeans_real_prototype",
                "perturbation_scale": None,
                "fallback_count": 0,
            }
            for row in prototype_payload["prototypes"]
        ]
        return actions, metadata
    if previous_action is None:
        raise RuntimeError("Step 1+ requires the previously executed action")

    actions = [np.asarray(previous_action, dtype=np.float64)]
    metadata = [
        {
            "branch_id": 1,
            "candidate_kind": "unchanged_previous_executed_action_center",
            "perturbation_scale": 0.0,
            "fallback_count": 0,
        }
    ]
    deltas = cyclic_simplex() * (NORMALIZED_RADIUS * action_std[None])
    for offset, delta in enumerate(deltas, 1):
        action, scale = bounded_candidate(previous_action, delta)
        fallback = int(round(-math.log2(scale))) if scale < 1.0 else 0
        actions.append(action)
        metadata.append(
            {
                "branch_id": offset + 1,
                "candidate_kind": f"regular_simplex_local_perturbation_{offset}",
                "perturbation_scale": float(scale),
                "fallback_count": fallback,
            }
        )
    return np.asarray(actions), metadata
