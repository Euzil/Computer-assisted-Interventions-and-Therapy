"""Frozen Phase-A clean observable Scene Graph generator.

The implementation deliberately reuses the audited Phase-A primitives:
connected-Bone angular-envelope occlusion, global 0.5% component filtering,
and the unchanged semantic observable-graph schema/label whitelist.
"""

from __future__ import annotations


from collections import Counter, OrderedDict


from pathlib import Path


from typing import Any


import numpy as np


from .observability import (
    BONE_TINY_EXEMPT_MAX_CENTROID_DEPTH_NORM,
    bone_component_envelope_shadow,
    filter_components,
    graph_from_segmentation,
)


from .slice_sampler import DEFAULTS, LiveSliceSampler, Pose, matrix_to_euler_zyx


ROOT = Path(__file__).resolve().parents[2] / "data" / "ct_demo" / "gallbladder"


V2 = ROOT / "support"


FROZEN_THRESHOLD = 0.005


def sampler_for_case(case: str) -> LiveSliceSampler:
    cfg = dict(DEFAULTS)
    cfg["case_index"] = str(case).zfill(5)
    cfg["data_root_template"] = str(ROOT / "sim_data" / "{case_index}")
    cfg["display_scanline_gate"] = dict(cfg["display_scanline_gate"])
    cfg["display_scanline_gate"]["exterior_background_cache_path"] = str(
        V2 / "exterior_mask_cache" / f"exterior_background_{str(case).zfill(5)}.npy"
    )
    return LiveSliceSampler(cfg)


def pose_from_world_T(values: list[list[float]]) -> Pose:
    transform = np.asarray(values, dtype=np.float64)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("pose_world_T must be a finite 4x4 matrix")
    return Pose(
        transform[:3, 3].astype(np.float32),
        matrix_to_euler_zyx(transform[:3, :3].astype(np.float32)),
    )


class CleanObservableSGGeneratorV1:
    def __init__(
        self,
        case: str,
        adjacency_distance_px: float = 20.0,
        cache_capacity: int = 64,
        sampler: LiveSliceSampler | None = None,
    ) -> None:
        self.case = str(case).zfill(5)
        self.sampler = sampler if sampler is not None else sampler_for_case(self.case)
        self.adjacency_distance_px = float(adjacency_distance_px)
        self.cache_capacity = max(int(cache_capacity), 0)
        self.cache: OrderedDict[tuple[float, ...], dict[str, Any]] = OrderedDict()
        self.local_x, self.local_z, self.grid_valid = self.sampler.build_probe_grid(
            self.sampler.output_size
        )
        self.ray_index, ray_valid = self.sampler.observable_proxy_ray_indices(
            self.sampler.output_size
        )
        if str(self.sampler.cfg.get("probe", {}).get("type", "")).lower() == "curvilinear":
            radius = float(self.sampler.cfg["probe"]["radius"])
            self.ray_depth = (
                np.sqrt(self.local_x * self.local_x + (self.local_z + radius) ** 2) - radius
            )
        else:
            self.ray_depth = self.local_z
        self.shadow_valid = np.asarray(self.grid_valid, dtype=bool) & np.asarray(
            ray_valid, dtype=bool
        )
        self.valid_imaging_field_area_px = int(np.count_nonzero(self.grid_valid))

    def render(
        self, pose_world_T: list[list[float]], include_arrays: bool = False
    ) -> dict[str, Any]:
        matrix = np.asarray(pose_world_T, dtype=np.float64)
        key = tuple(np.round(matrix.reshape(-1), 7).tolist())
        if not include_arrays and key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        pose = pose_from_world_T(pose_world_T)
        points, fan_valid = self.sampler.world_points_for_pose(pose)
        raw_labels = self.sampler.sample_volume(
            self.sampler.label_volume, points, order=0, cval=0
        ).astype(np.int16)
        raw_labels = np.where(fan_valid, raw_labels, 0).astype(np.int16)
        shadow, direct_first, envelope_first = bone_component_envelope_shadow(
            raw_labels, self.ray_index, self.ray_depth, self.shadow_valid
        )
        occlusion_corrected = np.where(shadow, 0, raw_labels).astype(np.int16)
        filtered, kept, removed = filter_components(
            occlusion_corrected,
            self.valid_imaging_field_area_px,
            FROZEN_THRESHOLD,
        )
        graph = graph_from_segmentation(filtered, self.adjacency_distance_px)
        removed_by_label = Counter(str(row["label"]) for row in removed)
        diagnostics = {
            "bone_hit_ray_count": int(np.count_nonzero(np.isfinite(direct_first))),
            "bone_envelope_ray_count": int(np.count_nonzero(np.isfinite(envelope_first))),
            "bone_envelope_filled_ray_count": int(
                np.count_nonzero(np.isfinite(envelope_first) & ~np.isfinite(direct_first))
            ),
            "deeper_anatomy_removed_pixel_count": int(np.count_nonzero(shadow)),
            "bone_occlusion_affected": bool(np.any(shadow)),
            "component_count_before_tiny_filter": int(len(kept) + len(removed)),
            "component_count_after_tiny_filter": int(len(kept)),
            "tiny_component_removed_count": int(len(removed)),
            "tiny_component_removed_pixel_count": int(sum(int(row["area_px"]) for row in removed)),
            "tiny_component_removed_by_label": dict(removed_by_label),
            "tiny_filter_affected": bool(removed),
            "tiny_component_threshold": FROZEN_THRESHOLD,
            "valid_imaging_field_area_px": self.valid_imaging_field_area_px,
            "shallow_bone_tiny_exemption_centroid_depth_norm_lt": (
                BONE_TINY_EXEMPT_MAX_CENTROID_DEPTH_NORM
            ),
        }
        result: dict[str, Any] = {
            "observable_graph": graph,
            "clean_sg_diagnostics": diagnostics,
        }
        if include_arrays:
            ct = self.sampler.sample_volume(
                self.sampler.ct_volume, points, order=1, cval=self.sampler.ct_window[0]
            )
            lo, hi = self.sampler.ct_window
            ct_u8 = (np.clip((ct - lo) / max(hi - lo, 1.0e-3), 0.0, 1.0) * 255.0).astype(np.uint8)
            result["arrays"] = {
                "ct_u8": np.where(fan_valid, ct_u8, 0).astype(np.uint8),
                "raw_labels": raw_labels,
                "bone_mask": (raw_labels == 14),
                "occlusion_corrected_labels": occlusion_corrected,
                "clean_observable_labels": filtered,
            }
        elif self.cache_capacity:
            self.cache[key] = result
            self.cache.move_to_end(key)
            while len(self.cache) > self.cache_capacity:
                self.cache.popitem(last=False)
        return result
