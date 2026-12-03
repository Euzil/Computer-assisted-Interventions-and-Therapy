"""Contact-aware observability helpers for CT navigation states.

This module deliberately lives outside ``ct_labelmap_slice_sampler.py``.  It
reuses the sampler's existing scanline-contact geometry, but keeps navigation
state semantics separate from viewer rendering.
"""

from __future__ import annotations


from typing import Any


import numpy as np


def longest_true_run(mask: np.ndarray) -> int:
    best = 0
    current = 0
    for value in np.asarray(mask, dtype=bool).reshape(-1):
        if bool(value):
            current += 1
            best = max(best, current)
        else:
            current = 0
    return int(best)


def longest_false_run(mask: np.ndarray) -> int:
    return longest_true_run(~np.asarray(mask, dtype=bool))


def probe_footprint_contact_for_pose(sampler: Any, pose: Any) -> dict[str, Any]:
    """Measure the curved probe footprint against the exterior-air volume.

    The footprint uses the same curvilinear aperture as the rendered CT view.
    Gap is the first non-exterior sample along each scanline, capped by the
    configured surface-search depth.  A capped value is therefore a lower
    bound (reported separately through ``gap_censored``), not deformation or
    force simulation.
    """
    local_x, local_z, ray_depths = sampler.scanline_surface_local_grid()
    local_x = np.asarray(local_x, dtype=np.float32)
    local_z = np.asarray(local_z, dtype=np.float32)
    ray_depths = np.asarray(ray_depths, dtype=np.float32)
    if local_x.size == 0:
        return {"points_local": [], "active": [], "gap_mm": [], "gap_censored": [], "stats": {}}

    x_axis, _, z_axis = sampler_pose_axes(pose)
    points = (
        pose.position
        + local_x[..., None] * float(sampler.local_axis_flip[0]) * x_axis
        + local_z[..., None] * float(sampler.local_axis_flip[1]) * z_axis
    )
    exterior = sampler.sample_volume(
        sampler.exterior_background, points.astype(np.float32), order=0, cval=1
    ).astype(bool)
    tissue = ~exterior
    has_tissue = np.any(tissue, axis=0)
    first_idx = np.argmax(tissue, axis=0)
    max_depth = float(np.max(ray_depths))
    gaps = np.full(has_tissue.shape, max_depth, dtype=np.float32)
    columns = np.arange(has_tissue.size)
    gaps[has_tissue] = ray_depths[first_idx[has_tissue], columns[has_tissue]]

    # Match the displayed/observability mask, including its small-gap cleanup.
    active = np.asarray(sampler.display_scanline_active_mask(pose), dtype=bool)
    footprint_x = local_x[0] * float(sampler.local_axis_flip[0])
    footprint_z = local_z[0] * float(sampler.local_axis_flip[1])
    n = int(active.size)
    third = max(n // 3, 1)

    def ratio(values: np.ndarray) -> float:
        return float(np.mean(values)) if values.size else 0.0

    longest_gap = longest_false_run(active)
    # A force controller can close a small probe-to-skin gap without changing
    # the geometric reference path.  ``has_tissue`` means that the scanline
    # reaches the body within the configured search depth (3 mm by default).
    compensated = np.asarray(has_tissue, dtype=bool)
    compensated_ratio = ratio(compensated)

    def required_depth_for_ratio(target_ratio: float) -> float | None:
        required_count = int(np.ceil(float(target_ratio) * max(n, 1)))
        finite_gaps = np.sort(gaps[has_tissue])
        if required_count <= 0:
            return 0.0
        if finite_gaps.size < required_count:
            return None
        return float(finite_gaps[required_count - 1])

    required_070 = required_depth_for_ratio(0.70)
    stats = {
        "contact_ratio": ratio(active),
        "left_contact_ratio": ratio(active[:third]),
        "center_contact_ratio": ratio(active[third : n - third]),
        "right_contact_ratio": ratio(active[n - third :]),
        "max_gap_mm": float(np.max(gaps)) if gaps.size else 0.0,
        "mean_gap_mm": float(np.mean(gaps)) if gaps.size else 0.0,
        "censored_gap_count": int(np.count_nonzero(~has_tissue)),
        "longest_gap_lines": int(longest_gap),
        "longest_gap_ratio": float(longest_gap / max(n, 1)),
        "search_depth_mm": max_depth,
        "force_compensated_contact_ratio": compensated_ratio,
        "required_compression_for_070_mm": required_070,
        "force_compensation_limit_mm": max_depth,
    }
    return {
        "points_local": np.stack([footprint_x, np.zeros_like(footprint_x), footprint_z], axis=1)
        .astype(float)
        .tolist(),
        "active": active.tolist(),
        "gap_mm": gaps.astype(float).tolist(),
        "gap_censored": (~has_tissue).tolist(),
        "stats": stats,
    }


def sampler_pose_axes(pose: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Local import avoids making this helper depend on viewer modules."""
    from ct_labelmap_slice_sampler import pose_axes

    return pose_axes(pose)


def contact_observability_for_pose(sampler: Any, pose: Any, output_size=None) -> dict[str, Any]:
    """Return scanline/pixel contact masks and compact quality statistics."""
    active_scanlines = np.asarray(sampler.display_scanline_active_mask(pose), dtype=bool)
    scanline_idx, fov_valid = sampler.display_scanline_indices(output_size or sampler.output_size)
    scanline_idx = np.asarray(scanline_idx, dtype=np.int64)
    fov_valid = np.asarray(fov_valid, dtype=bool)

    if active_scanlines.size == 0:
        contact_pixels = np.zeros_like(fov_valid, dtype=bool)
    else:
        safe_idx = np.clip(scanline_idx, 0, active_scanlines.size - 1)
        contact_pixels = fov_valid & active_scanlines[safe_idx]

    total_lines = int(active_scanlines.size)
    active_count = int(np.count_nonzero(active_scanlines))
    center_start = total_lines // 4
    center_stop = total_lines - center_start
    center = active_scanlines[center_start:center_stop]
    half = total_lines // 2
    left = active_scanlines[:half]
    right = active_scanlines[half:]
    valid_pixels = int(np.count_nonzero(fov_valid))
    contact_pixel_count = int(np.count_nonzero(contact_pixels))

    def fraction(values: np.ndarray) -> float:
        return float(np.mean(values)) if values.size else 0.0

    longest_run = longest_true_run(active_scanlines)
    longest_gap = longest_false_run(active_scanlines)
    return {
        "active_scanlines": active_scanlines,
        "contact_pixel_mask": contact_pixels,
        "fov_valid_mask": fov_valid,
        "stats": {
            "enabled": bool(sampler.cfg.get("display_scanline_gate", {}).get("enabled", True)),
            "active_count": active_count,
            "total_count": total_lines,
            "contact_ratio": float(active_count / max(total_lines, 1)),
            "center_contact_ratio": fraction(center),
            "left_contact_ratio": fraction(left),
            "right_contact_ratio": fraction(right),
            "largest_active_run": longest_run,
            "largest_active_run_ratio": float(longest_run / max(total_lines, 1)),
            "largest_gap_run": longest_gap,
            "largest_gap_run_ratio": float(longest_gap / max(total_lines, 1)),
            "valid_fov_area_px": valid_pixels,
            "contact_fov_area_px": contact_pixel_count,
            "contact_fov_ratio": float(contact_pixel_count / max(valid_pixels, 1)),
        },
    }


def apply_contact_mask(label_img: np.ndarray, contact_pixel_mask: np.ndarray) -> np.ndarray:
    labels = np.asarray(label_img)
    mask = np.asarray(contact_pixel_mask, dtype=bool)
    if labels.shape != mask.shape:
        raise ValueError(f"label/contact mask shape mismatch: {labels.shape} vs {mask.shape}")
    return np.where(mask, labels, 0).astype(labels.dtype, copy=False)


def contact_shadow_stats(
    contact_label_img: np.ndarray,
    shadow_mask: np.ndarray,
    contact_pixel_mask: np.ndarray,
) -> dict[str, Any]:
    contacted_tissue = np.asarray(contact_label_img) != 0
    shadow = np.asarray(shadow_mask, dtype=bool) & np.asarray(contact_pixel_mask, dtype=bool)
    shadow &= contacted_tissue
    tissue_area = int(np.count_nonzero(contacted_tissue))
    shadow_area = int(np.count_nonzero(shadow))
    return {
        "contact_valid_label_area_px": tissue_area,
        "contact_shadow_area_px": shadow_area,
        "contact_shadow_area_ratio": float(shadow_area / max(tissue_area, 1)),
    }
