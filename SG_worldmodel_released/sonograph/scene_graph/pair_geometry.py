"""Geometric pair features for anatomical components in an imaging plane."""

from __future__ import annotations


import math


from typing import Any


import numpy as np


from scipy import ndimage


from .slice_sampler import (  # noqa: E402
    LABEL_NAME_LUT,
)


def english_label(label: int) -> str:
    return str(LABEL_NAME_LUT.get(int(label), f"Label {int(label)}")).split("/", 1)[0].strip()


def mask_boundary(mask: np.ndarray) -> np.ndarray:
    values = np.asarray(mask, dtype=bool)
    if not np.any(values):
        return values
    eroded = ndimage.binary_erosion(values, iterations=1, border_value=0)
    return values & ~eroded


def pair_features(
    nodes: list[dict[str, Any]],
    masks: dict[str, np.ndarray],
    triplets: list[dict[str, Any]],
    width: int,
    height: int,
    adjacency_distance_px: float,
) -> list[dict[str, Any]]:
    predicates_by_pair: dict[tuple[str, str], set[str]] = {}
    adjacency_pairs: set[frozenset[str]] = set()
    for edge in triplets:
        subject = str(edge["subject"])
        obj = str(edge["object"])
        predicate = str(edge["predicate"])
        predicates_by_pair.setdefault((subject, obj), set()).add(predicate)
        if predicate == "is adjacent to":
            adjacency_pairs.add(frozenset((subject, obj)))

    # Distance transforms depend only on the subject boundary.  Precomputing
    # them once avoids an expensive full-image transform for every ordered pair.
    boundaries = {node_id: mask_boundary(mask) for node_id, mask in masks.items()}
    distance_fields = {
        node_id: ndimage.distance_transform_edt(~boundary)
        for node_id, boundary in boundaries.items()
        if np.any(boundary)
    }

    result: list[dict[str, Any]] = []
    for subject in nodes:
        for obj in nodes:
            if subject["node_id"] == obj["node_id"]:
                continue
            sx, sy = (float(v) for v in subject["centroid"])
            ox, oy = (float(v) for v in obj["centroid"])
            dx = (sx - ox) / max(float(width), 1.0)
            depth = (sy - oy) / max(float(height), 1.0)
            distance = math.hypot(dx, depth)
            subject_field = distance_fields.get(subject["node_id"])
            object_boundary = boundaries.get(obj["node_id"])
            raw_distance = (
                float(np.min(subject_field[object_boundary]))
                if subject_field is not None
                and object_boundary is not None
                and np.any(object_boundary)
                else math.inf
            )
            adjacency_score = (
                max(0.0, 1.0 - raw_distance / max(float(adjacency_distance_px), 1e-6))
                if math.isfinite(raw_distance)
                else 0.0
            )
            direct = predicates_by_pair.get((subject["node_id"], obj["node_id"]), set())
            result.append(
                {
                    "subject": subject["node_id"],
                    "subject_label": int(subject["label"]),
                    "subject_name": english_label(int(subject["label"])),
                    "object": obj["node_id"],
                    "object_label": int(obj["label"]),
                    "object_name": english_label(int(obj["label"])),
                    "predicate_multi_hot": {
                        "is left of": "is left of" in direct,
                        "is superficial to": "is superficial to" in direct,
                        # Adjacency is treated as symmetric in the auxiliary
                        # representation while legacy triplets remain untouched.
                        "is adjacent to": frozenset((subject["node_id"], obj["node_id"]))
                        in adjacency_pairs,
                    },
                    "relative_dx": float(dx),
                    "relative_depth": float(depth),
                    "normalized_distance": float(distance),
                    "boundary_distance_px": float(raw_distance)
                    if math.isfinite(raw_distance)
                    else None,
                    "adjacency_score": float(adjacency_score),
                    "valid": True,
                    "confidence": 1.0,
                    "coordinate_frame": "probe_marker_frame",
                    "orientation_known": True,
                }
            )
    return result
