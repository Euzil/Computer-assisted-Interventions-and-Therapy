"""Protocol-specific soft surface access zones for CT navigation states.

This module intentionally does not try to prove US visibility. It only adds a
minimal anatomical-access prior: a CT slice should not be selected as an expert
target if the probe contact point is far from the protocol's plausible surface
entry zone.
"""

from __future__ import annotations


from dataclasses import dataclass


from typing import Any


@dataclass(frozen=True)
class SurfaceZone:
    d_norm_range: tuple[float, float]
    theta_norm_ranges: tuple[tuple[float, float], ...]
    max_penalty: float = 2.0


DEFAULT_SURFACE_ZONES: dict[str, SurfaceZone] = {
    # Broad first-pass zones. They are soft penalties, not hard exclusions.
    "liver_window": SurfaceZone(
        d_norm_range=(0.20, 0.55), theta_norm_ranges=((0.20, 0.95),), max_penalty=1.5
    ),
    "liver_vessel_window": SurfaceZone(
        d_norm_range=(0.20, 0.55), theta_norm_ranges=((0.20, 0.95),), max_penalty=1.5
    ),
    "liver_gallbladder_window": SurfaceZone(
        d_norm_range=(0.20, 0.55), theta_norm_ranges=((0.20, 0.95),), max_penalty=1.5
    ),
    "gallbladder_window": SurfaceZone(
        d_norm_range=(0.20, 0.55), theta_norm_ranges=((0.25, 0.95),), max_penalty=2.0
    ),
    "spleen_window": SurfaceZone(
        d_norm_range=(0.35, 0.75), theta_norm_ranges=((-0.95, -0.20),), max_penalty=1.5
    ),
    "kidney_window": SurfaceZone(
        d_norm_range=(0.30, 0.85),
        theta_norm_ranges=((-0.95, -0.20), (0.20, 0.95)),
        max_penalty=1.2,
    ),
    "pancreas_window": SurfaceZone(
        d_norm_range=(0.20, 0.55), theta_norm_ranges=((-0.35, 0.35),), max_penalty=2.0
    ),
}


def surface_coord_from_sample(
    sample: dict[str, Any],
    d_min_mm: float,
    d_max_mm: float,
    theta_limit_deg: float,
) -> dict[str, float]:
    """Convert sampler surface parameters into case-normalized coordinates."""
    d_mm = float(sample.get("d_mm", sample.get("axial_d_mm", 0.0)))
    theta_deg = float(sample.get("theta_deg", 0.0))
    d_span = max(float(d_max_mm) - float(d_min_mm), 1e-6)
    theta_limit = max(abs(float(theta_limit_deg)), 1e-6)
    d_norm = (d_mm - float(d_min_mm)) / d_span
    theta_norm = theta_deg / theta_limit
    return {
        "d_mm": d_mm,
        "theta_deg": theta_deg,
        "d_norm": clamp(d_norm, 0.0, 1.0),
        "theta_norm": clamp(theta_norm, -1.0, 1.0),
        "d_min_mm": float(d_min_mm),
        "d_max_mm": float(d_max_mm),
        "theta_limit_deg": float(theta_limit_deg),
    }


def surface_zone_stats(protocol_name: str, surface_coord: dict[str, Any] | None) -> dict[str, Any]:
    zone = DEFAULT_SURFACE_ZONES.get(str(protocol_name))
    if zone is None or not surface_coord:
        return {
            "protocol": str(protocol_name),
            "enabled": False,
            "score": 0.0,
            "penalty": 0.0,
            "inside_zone": True,
        }

    d_norm = float(surface_coord.get("d_norm", 0.5))
    theta_norm = float(surface_coord.get("theta_norm", 0.0))
    d_distance = outside_interval_distance(d_norm, zone.d_norm_range)
    theta_distance = min(
        outside_interval_distance(theta_norm, rng) for rng in zone.theta_norm_ranges
    )
    # Normalize so a 0.25 normalized-coordinate miss receives full penalty.
    miss_distance = max(d_distance, theta_distance)
    penalty = min(float(zone.max_penalty), float(zone.max_penalty) * miss_distance / 0.25)
    inside = d_distance <= 1e-6 and theta_distance <= 1e-6
    return {
        "protocol": str(protocol_name),
        "enabled": True,
        "score": -float(penalty),
        "penalty": float(penalty),
        "inside_zone": bool(inside),
        "d_norm_range": [float(zone.d_norm_range[0]), float(zone.d_norm_range[1])],
        "theta_norm_ranges": [[float(a), float(b)] for a, b in zone.theta_norm_ranges],
        "d_distance": float(d_distance),
        "theta_distance": float(theta_distance),
        "d_norm": float(d_norm),
        "theta_norm": float(theta_norm),
    }


def outside_interval_distance(value: float, interval: tuple[float, float]) -> float:
    low, high = float(interval[0]), float(interval[1])
    if value < low:
        return low - value
    if value > high:
        return value - high
    return 0.0


def clamp(value: float, low: float, high: float) -> float:
    return max(float(low), min(float(high), float(value)))
