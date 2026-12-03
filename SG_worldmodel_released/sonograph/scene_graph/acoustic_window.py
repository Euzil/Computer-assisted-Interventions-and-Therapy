"""Generic acoustic-window scoring from a CT-derived labelmap slice."""

from __future__ import annotations


import math


from dataclasses import dataclass


from typing import Any


import numpy as np


DEFAULT_US_CANDIDATE_LABELS = {1, 2, 3, 4, 6, 7, 14}


@dataclass(frozen=True)
class AcousticWindowConfig:
    reference_area_px: float = 8000.0
    ideal_center_x: float = 0.5
    ideal_center_y: float = 0.48
    min_depth_y: float = 0.08
    max_depth_y: float = 0.88
    edge_margin_fraction: float = 0.12
    occluder_labels: tuple[int, ...] = (9, 14)
    us_candidate_labels: tuple[int, ...] = tuple(sorted(DEFAULT_US_CANDIDATE_LABELS))


def acoustic_window_stats(
    label_img: np.ndarray,
    shadow_mask: np.ndarray,
    target_label: int,
    config: AcousticWindowConfig | None = None,
) -> dict[str, Any]:
    cfg = config or AcousticWindowConfig()
    target_label = int(target_label)
    us_candidates = {int(v) for v in cfg.us_candidate_labels}
    occluders = {int(v) for v in cfg.occluder_labels}

    valid_mask = label_img != 0
    valid_area = int(np.count_nonzero(valid_mask))
    shadow_area = int(np.count_nonzero(shadow_mask & valid_mask))
    visible_mask = valid_mask & ~shadow_mask

    target_mask = label_img == target_label
    target_area = int(np.count_nonzero(target_mask))
    if target_label in us_candidates:
        target_visible_mask = target_mask & ~shadow_mask
    else:
        target_visible_mask = np.zeros_like(target_mask, dtype=bool)
    visible_area = int(np.count_nonzero(target_visible_mask))
    visible_ratio = float(visible_area / max(target_area, 1))

    h, w = label_img.shape[:2]
    center_x = None
    center_y = None
    bbox = None
    edge_margin_norm = 0.0
    center_score = 0.0
    depth_score = 0.0
    edge_score = 0.0
    if visible_area > 0:
        ys, xs = np.where(target_visible_mask)
        center_x = float(xs.mean() / max(w - 1, 1))
        center_y = float(ys.mean() / max(h - 1, 1))
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        bbox = [x0, y0, int(x1 - x0 + 1), int(y1 - y0 + 1)]
        edge_px = min(x0, y0, w - 1 - x1, h - 1 - y1)
        edge_margin_norm = float(max(edge_px, 0) / max(min(w, h), 1))

        center_score = 1.0 - min(abs(center_x - cfg.ideal_center_x) / 0.5, 1.0)
        if cfg.min_depth_y <= center_y <= cfg.max_depth_y:
            denom = max(cfg.max_depth_y - cfg.min_depth_y, 1e-6) * 0.5
            depth_score = 1.0 - min(abs(center_y - cfg.ideal_center_y) / denom, 1.0)
        edge_score = min(edge_margin_norm / max(cfg.edge_margin_fraction, 1e-6), 1.0)

    visible_labels = sorted(
        int(v) for v in np.unique(np.where(visible_mask, label_img, 0)).tolist() if int(v) != 0
    )
    us_visible_labels = sorted(int(v) for v in visible_labels if int(v) in us_candidates)

    non_target_candidate_mask = visible_mask & np.isin(
        label_img, list(us_candidates - {target_label})
    )
    non_target_candidate_area = int(np.count_nonzero(non_target_candidate_mask))
    non_target_ratio = float(
        non_target_candidate_area / max(visible_area + non_target_candidate_area, 1)
    )

    non_us_visible_mask = visible_mask & ~np.isin(label_img, list(us_candidates | occluders))
    non_us_visible_area = int(np.count_nonzero(non_us_visible_mask))
    non_us_visible_ratio = float(non_us_visible_area / max(valid_area, 1))

    area_score = min(math.sqrt(visible_area / max(float(cfg.reference_area_px), 1.0)), 1.0)
    shadow_ratio = float(shadow_area / max(valid_area, 1))
    score = (
        2.0 * area_score
        + 1.6 * visible_ratio
        + 1.0 * center_score
        + 0.8 * depth_score
        + 0.8 * edge_score
        - 1.2 * shadow_ratio
        - 0.7 * non_target_ratio
        - 0.7 * non_us_visible_ratio
    )
    if visible_area <= 0:
        score = -math.inf

    return {
        "node_count": int(target_area > 0),
        "total_area_px": float(target_area),
        "visible_area_px": float(visible_area),
        "visible_ratio": float(visible_ratio),
        "bbox": bbox,
        "centroid_norm": None if center_x is None else [center_x, center_y],
        "center_score": float(center_score),
        "depth_score": float(depth_score),
        "edge_score": float(edge_score),
        "area_score": float(area_score),
        "shadow_ratio": float(shadow_ratio),
        "non_target_candidate_area_px": float(non_target_candidate_area),
        "non_target_ratio": float(non_target_ratio),
        "non_us_visible_area_px": float(non_us_visible_area),
        "non_us_visible_ratio": float(non_us_visible_ratio),
        "acoustic_window_score": float(score),
        "us_candidate_labels": sorted(us_candidates),
        "us_visible_estimated_labels": us_visible_labels,
        "ct_visible_labels": sorted(int(v) for v in np.unique(label_img).tolist() if int(v) != 0),
    }


def state_window_score(
    state: dict[str, Any], target_label: int, shadow_weight: float = 0.0
) -> float:
    stats = target_stats_from_state(state, target_label)
    score = stats.get("acoustic_window_score")
    if score is not None:
        try:
            score_float = float(score)
        except (TypeError, ValueError):
            score_float = -math.inf
        if not math.isfinite(score_float):
            return -math.inf
        return score_float

    visible_area = float(stats.get("visible_area_px", 0.0))
    if visible_area <= 0:
        return -math.inf
    visible_ratio = float(stats.get("visible_ratio", 0.0))
    shadow = float(state.get("shadow_area_ratio", 0.0))
    return math.log1p(visible_area) * visible_ratio - float(shadow_weight) * shadow


def target_stats_from_state(state: dict[str, Any], target_label: int) -> dict[str, Any]:
    precomputed = state.get("target_label_stats", {})
    if isinstance(precomputed, dict):
        stats = precomputed.get(str(int(target_label))) or precomputed.get(int(target_label))
        if isinstance(stats, dict):
            return stats
    return {}
