"""Export skin points and contact-filtered scan poses using the original sampler."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

from sonograph.scene_graph.slice_sampler import DEFAULTS, LiveSliceSampler, rotation_matrix
from sonograph.utils import write_json


def _merge(base, updates):
    for key, value in updates.items():
        if key not in base:
            raise ValueError(f"Unknown sampler setting: {key}")
        if isinstance(value, dict) and isinstance(base[key], dict):
            _merge(base[key], value)
        else:
            base[key] = value


def export_surface_samples(data_root, case, output, settings=None):
    """Save Skin=13 points and scan poses; these are not expert trajectories."""
    case = str(case).zfill(5)
    if len(case) != 5 or not case.isdigit():
        raise ValueError("Case ID must contain five digits")
    root, output = Path(data_root).resolve(), Path(output).resolve()
    if output == root or root in output.parents:
        raise ValueError("Use an output directory outside the input volume collection")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output is not empty: {output}")
    cfg = copy.deepcopy(DEFAULTS)
    _merge(cfg, settings or {})
    for key in ("axis_step_mm", "theta_step_deg", "radial_search_step_mm"):
        value = float(cfg["mode_2"][key])
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be positive and finite")
    if int(cfg["mode_2"]["max_skin_points_for_shell"]) < 128:
        raise ValueError("Shell fitting requires at least 128 skin samples")
    cfg.update(
        case_index=case,
        ct_path=str(root / case / "ct.nii.gz"),
        label_path=str(root / case / "labelmap.nii.gz"),
    )
    # Sampling writes only the requested export; no cache is added to raw data.
    cfg["display_scanline_gate"].pop("exterior_background_cache_path", None)
    sampler = LiveSliceSampler(cfg)
    poses = np.repeat(np.eye(4)[None], len(sampler.poses), axis=0)
    variants = np.repeat(np.eye(4)[None, None], len(sampler.poses), axis=0).repeat(
        len(sampler.variant_poses[0]), axis=1
    )
    for index, pose in enumerate(sampler.poses):
        poses[index, :3, :3] = rotation_matrix(*pose.rotation)
        poses[index, :3, 3] = pose.position
        for variant_index, variant in enumerate(sampler.variant_poses[index]):
            variants[index, variant_index, :3, :3] = rotation_matrix(*variant.rotation)
            variants[index, variant_index, :3, 3] = variant.position
    coordinates = np.asarray(
        [[sample["axial_d_mm"], sample["theta_rad"]] for sample in sampler.samples]
    )
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "surface_samples.npz",
        skin_points_world_mm=sampler.skin_points,
        pose_world_T=poses,
        variant_pose_world_T=variants,
        axial_mm_theta_rad=coordinates,
    )
    report = {
        "case_id": case,
        "sampler": "original_skin_shell_scan",
        "coordinate_system": "RAS world millimetres; pose columns are probe axes",
        "skin_point_count": len(sampler.skin_points),
        "planned_pose_count": len(sampler.plan),
        "valid_pose_count": len(poses),
        "variants_per_pose": variants.shape[1],
        "shell": {
            key: value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in sampler.shell.items()
        },
        "settings": cfg,
        "samples": "surface_samples.npz",
        "expert_trajectory": False,
        "contact_check": "centre contact for base poses; rotation variants are unfiltered",
    }
    write_json(output / "manifest.json", report)
    return report
