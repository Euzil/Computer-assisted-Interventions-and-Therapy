"""Bone occlusion, component filtering and observable graph construction."""

from __future__ import annotations


import math


from typing import Any


import numpy as np


from scipy import ndimage


from .compact_graph import ALLOWED_LABELS, semantic_compact_graph


from .slice_sampler import (
    LABEL_NAME_LUT,
    label_to_rgba,
)


from .navigation_state import CTViewStateBuilder


from .pair_geometry import pair_features


LEGACY_MIN_COMPONENT_PX = 25


BONE_TINY_EXEMPT_MAX_CENTROID_DEPTH_NORM = 0.68


def bone_component_envelope_shadow(
    labels: np.ndarray,
    ray_index: np.ndarray,
    ray_depth: np.ndarray,
    valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """First-bone shadow using each connected bone's continuous angular envelope.

    Each disconnected bone component keeps its own envelope, so a genuine
    acoustic window between separate ribs remains open.  Missing ray bins
    *inside* one connected component are filled by interpolating that
    component's superficial bone depth.  Tiny-component filtering is not part
    of this function and is applied only after this complete occlusion mask.
    """
    ray_count = int(np.max(ray_index[valid])) + 1 if np.any(valid) else 0
    direct_first = np.full(ray_count, np.inf, dtype=np.float32)
    bone = valid & (labels == 14)
    if np.any(bone):
        np.minimum.at(direct_first, ray_index[bone], ray_depth[bone])

    envelope_first = np.full(ray_count, np.inf, dtype=np.float32)
    components, count = ndimage.label(bone, structure=np.ones((3, 3), dtype=np.uint8))
    for component_index in range(1, int(count) + 1):
        component = components == component_index
        if not np.any(component):
            continue
        component_rays = np.asarray(ray_index[component], dtype=np.int64)
        component_depths = np.asarray(ray_depth[component], dtype=np.float32)
        hit_rays = np.unique(component_rays)
        hit_front = np.asarray(
            [np.min(component_depths[component_rays == value]) for value in hit_rays],
            dtype=np.float32,
        )
        envelope_rays = np.arange(int(hit_rays[0]), int(hit_rays[-1]) + 1)
        envelope_depth = np.interp(envelope_rays, hit_rays, hit_front).astype(np.float32)
        envelope_first[envelope_rays] = np.minimum(envelope_first[envelope_rays], envelope_depth)

    behind = valid & (ray_depth > envelope_first[ray_index])
    shadow = behind & (labels != 0) & (labels != 14)
    return shadow, direct_first, envelope_first


def filter_components(
    observable: np.ndarray,
    valid_area_px: int,
    threshold: float,
) -> tuple[np.ndarray, list[dict[str, Any]], list[dict[str, Any]]]:
    result = np.asarray(observable, dtype=np.int16).copy()
    kept: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    relative_floor = int(math.ceil(float(threshold) * max(valid_area_px, 1)))
    minimum = max(LEGACY_MIN_COMPONENT_PX, relative_floor)
    # The review segmentation keeps every source label.  Tiny filtering is
    # global across all visible non-bone classes; only Bone (14) is exempt.
    for label in sorted(int(value) for value in np.unique(result) if int(value) != 0):
        components, count = ndimage.label(result == int(label))
        for component_index in range(1, int(count) + 1):
            mask = components == component_index
            area = int(np.count_nonzero(mask))
            centroid_depth_norm = float(np.mean(np.where(mask)[0]) / max(result.shape[0], 1))
            shallow_bone_exempt = bool(
                int(label) == 14 and centroid_depth_norm < BONE_TINY_EXEMPT_MAX_CENTROID_DEPTH_NORM
            )
            row = {
                "label": int(label),
                "label_name": LABEL_NAME_LUT.get(int(label), "Unknown"),
                "area_px": area,
                "area_ratio_valid_field": float(area / max(valid_area_px, 1)),
                "minimum_area_px": minimum,
                "centroid_depth_norm": centroid_depth_norm,
                "tiny_filter_exempt": shallow_bone_exempt,
            }
            # Shallow/top Bone components are acoustic occluders and remain
            # visible. Deep/bottom Bone components follow the same tiny rule
            # as anatomy. Occlusion has already consumed the complete Bone
            # mask before this post-processing step.
            if not shallow_bone_exempt and area < minimum:
                result[mask] = 0
                removed.append(row)
            else:
                kept.append(row)
    return result, kept, removed


def graph_from_segmentation(
    segmentation: np.ndarray,
    adjacency_distance_px: float = 20.0,
) -> dict[str, Any]:
    builder = CTViewStateBuilder(label_name_lut=dict(LABEL_NAME_LUT))
    builder.config["min_component_area_px"] = 1
    builder.config["min_us_visible_area_px"] = 1
    builder.config["min_us_visible_ratio"] = 0.0
    nodes, masks = builder.component_nodes(segmentation, np.zeros_like(segmentation, dtype=bool))
    nodes = [node for node in nodes if int(node["label"]) in ALLOWED_LABELS]
    masks = {node["node_id"]: masks[node["node_id"]] for node in nodes}
    triplets = builder.spatial_relations(nodes, masks, use_us_visible=False)
    height, width = segmentation.shape
    pairs = pair_features(nodes, masks, triplets, width, height, float(adjacency_distance_px))
    return semantic_compact_graph({"nodes": nodes, "triplets": triplets, "pair_features": pairs})


def rgb_label(labels: np.ndarray) -> np.ndarray:
    rgba = label_to_rgba(np.asarray(labels, dtype=np.int16))
    rgba[np.asarray(labels) == 0] = [0, 0, 0, 255]
    return rgba[..., :3]
