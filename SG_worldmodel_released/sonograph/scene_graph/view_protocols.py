"""Coarse abdominal US view protocols built on CT-derived labelmap states."""

from __future__ import annotations


import math


from dataclasses import dataclass, field


from typing import Any


import numpy as np


from .acoustic_window import AcousticWindowConfig, acoustic_window_stats


from .surface_zones import surface_zone_stats


@dataclass(frozen=True)
class ViewProtocol:
    name: str
    primary_label: int
    required_labels: tuple[int, ...] = field(default_factory=tuple)
    supporting_labels: tuple[int, ...] = field(default_factory=tuple)
    penalty_labels: tuple[int, ...] = field(default_factory=tuple)
    min_primary_visible_area_px: float = 8000.0
    min_primary_visible_ratio: float = 0.65
    min_supporting_visible_area_px: float = 0.0
    min_score: float = 4.0
    support_weight: float = 0.7
    penalty_weight: float = 0.8


DEFAULT_VIEW_PROTOCOLS: dict[str, ViewProtocol] = {
    "liver_window": ViewProtocol(
        name="liver_window",
        primary_label=4,
        required_labels=(4,),
        supporting_labels=(),
        penalty_labels=(12,),
    ),
    "liver_vessel_window": ViewProtocol(
        name="liver_vessel_window",
        primary_label=4,
        required_labels=(4,),
        supporting_labels=(6,),
        penalty_labels=(12,),
        min_supporting_visible_area_px=150.0,
    ),
    "liver_gallbladder_window": ViewProtocol(
        name="liver_gallbladder_window",
        primary_label=4,
        required_labels=(4,),
        supporting_labels=(3,),
        penalty_labels=(12,),
        min_supporting_visible_area_px=250.0,
    ),
    "gallbladder_window": ViewProtocol(
        name="gallbladder_window",
        primary_label=3,
        required_labels=(3,),
        supporting_labels=(4,),
        penalty_labels=(12,),
        min_primary_visible_area_px=800.0,
        min_primary_visible_ratio=0.50,
        min_supporting_visible_area_px=1000.0,
        min_score=3.0,
    ),
    "kidney_window": ViewProtocol(
        name="kidney_window",
        primary_label=2,
        required_labels=(2,),
        supporting_labels=(6,),
        penalty_labels=(12,),
        min_primary_visible_area_px=5000.0,
        min_supporting_visible_area_px=100.0,
    ),
    "spleen_window": ViewProtocol(
        name="spleen_window",
        primary_label=1,
        required_labels=(1,),
        supporting_labels=(2,),
        penalty_labels=(12,),
        min_primary_visible_area_px=4000.0,
    ),
    "pancreas_window": ViewProtocol(
        name="pancreas_window",
        primary_label=7,
        required_labels=(7,),
        supporting_labels=(),
        penalty_labels=(12, 14),
        min_primary_visible_area_px=1200.0,
        min_primary_visible_ratio=0.40,
        min_score=2.5,
    ),
}


def get_view_protocol(name: str | None, target_label: int) -> ViewProtocol:
    if name:
        if name not in DEFAULT_VIEW_PROTOCOLS:
            valid = ", ".join(sorted(DEFAULT_VIEW_PROTOCOLS))
            raise KeyError(f"unknown view protocol '{name}'. Valid protocols: {valid}")
        return DEFAULT_VIEW_PROTOCOLS[name]
    default_name = {
        1: "spleen_window",
        2: "kidney_window",
        4: "liver_window",
        7: "pancreas_window",
    }.get(int(target_label))
    if default_name:
        return DEFAULT_VIEW_PROTOCOLS[default_name]
    return ViewProtocol(
        name=f"label_{int(target_label)}_window",
        primary_label=int(target_label),
        required_labels=(int(target_label),),
    )


def label_visible_area(label_img: np.ndarray, shadow_mask: np.ndarray, label: int) -> int:
    return int(np.count_nonzero((label_img == int(label)) & ~shadow_mask))


def protocol_window_stats(
    label_img: np.ndarray,
    shadow_mask: np.ndarray,
    protocol: ViewProtocol,
    acoustic_config: AcousticWindowConfig | None = None,
    surface_coord: dict[str, Any] | None = None,
) -> dict[str, Any]:
    primary = acoustic_window_stats(label_img, shadow_mask, protocol.primary_label, acoustic_config)
    label_stats = {}
    for label in sorted(
        set(protocol.required_labels + protocol.supporting_labels + protocol.penalty_labels)
    ):
        total_area = int(np.count_nonzero(label_img == int(label)))
        visible_area = label_visible_area(label_img, shadow_mask, int(label))
        label_stats[str(int(label))] = {
            "total_area_px": float(total_area),
            "visible_area_px": float(visible_area),
            "visible_ratio": float(visible_area / max(total_area, 1)),
        }

    required_ok = all(
        label_stats.get(str(int(label)), {}).get("visible_area_px", 0.0) > 0.0
        for label in protocol.required_labels
    )
    supporting_areas = [
        label_stats.get(str(int(label)), {}).get("visible_area_px", 0.0)
        for label in protocol.supporting_labels
    ]
    supporting_area = float(sum(supporting_areas))
    supporting_ok = supporting_area >= float(protocol.min_supporting_visible_area_px)
    support_score = (
        min(supporting_area / max(float(protocol.min_supporting_visible_area_px), 1.0), 1.0)
        if protocol.supporting_labels
        else 0.0
    )

    visible_nonzero = int(np.count_nonzero((label_img != 0) & ~shadow_mask))
    penalty_area = float(
        sum(
            label_stats.get(str(int(label)), {}).get("visible_area_px", 0.0)
            for label in protocol.penalty_labels
        )
    )
    penalty_ratio = float(penalty_area / max(visible_nonzero, 1))

    primary_score = float(primary.get("acoustic_window_score", -math.inf))
    surface_stats = surface_zone_stats(protocol.name, surface_coord)
    surface_score = float(surface_stats.get("score", 0.0))
    if not math.isfinite(primary_score):
        protocol_score = -math.inf
    else:
        protocol_score = (
            primary_score
            + protocol.support_weight * support_score
            - protocol.penalty_weight * penalty_ratio
            + surface_score
        )

    primary_visible_area = float(primary.get("visible_area_px", 0.0))
    primary_visible_ratio = float(primary.get("visible_ratio", 0.0))
    success = (
        required_ok
        and supporting_ok
        and primary_visible_area >= float(protocol.min_primary_visible_area_px)
        and primary_visible_ratio >= float(protocol.min_primary_visible_ratio)
        and math.isfinite(protocol_score)
        and protocol_score >= float(protocol.min_score)
    )

    return {
        "name": protocol.name,
        "primary_label": int(protocol.primary_label),
        "required_labels": [int(v) for v in protocol.required_labels],
        "supporting_labels": [int(v) for v in protocol.supporting_labels],
        "penalty_labels": [int(v) for v in protocol.penalty_labels],
        "label_stats": label_stats,
        "primary_stats": primary,
        "supporting_visible_area_px": supporting_area,
        "support_score": float(support_score),
        "penalty_visible_area_px": penalty_area,
        "penalty_ratio": penalty_ratio,
        "surface_zone": surface_stats,
        "surface_zone_score": surface_score,
        "protocol_score": float(protocol_score),
        "success": bool(success),
        "thresholds": {
            "min_primary_visible_area_px": float(protocol.min_primary_visible_area_px),
            "min_primary_visible_ratio": float(protocol.min_primary_visible_ratio),
            "min_supporting_visible_area_px": float(protocol.min_supporting_visible_area_px),
            "min_score": float(protocol.min_score),
        },
    }


def state_protocol_stats(state: dict[str, Any], protocol_name: str | None) -> dict[str, Any]:
    stats = state.get("view_protocol_stats", {})
    if not isinstance(stats, dict):
        return {}
    if protocol_name:
        found = stats.get(protocol_name)
        return found if isinstance(found, dict) else {}
    if len(stats) == 1:
        only = next(iter(stats.values()))
        return only if isinstance(only, dict) else {}
    return {}


def state_protocol_score(state: dict[str, Any], protocol_name: str | None) -> float | None:
    stats = state_protocol_stats(state, protocol_name)
    if not stats:
        return None
    try:
        score = float(stats.get("protocol_score", -math.inf))
    except (TypeError, ValueError):
        return -math.inf
    return score if math.isfinite(score) else -math.inf
