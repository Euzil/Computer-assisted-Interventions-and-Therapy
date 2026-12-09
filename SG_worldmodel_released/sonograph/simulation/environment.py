"""A reproducible CT surface simulator using the released patient volumes.

The original upstream surface-builder/contact-auditor sources are absent from
the supplied release. This implementation reconstructs a local quadratic skin
surface from the *full* label map and exterior-air mask. It retains the supplied
body frames, start poses, SE(3) action convention, normal alignment, and action
bounds. The version below distinguishes new runs from the historical simulator.
No saved trajectory or saved observation is used to generate a transition.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from sonograph.data.graph import graph_arrays
from sonograph.planning.candidates import action_to_transform, transform_to_action
from sonograph.scene_graph.extractor import SceneGraphExtractor
from sonograph.utils import read_json, resolve_path

ENVIRONMENT_VERSION = "ct_outer_skin_quadratic_v1"
TEST_CASES = ("00001", "00007", "00037", "00093")


@dataclass(frozen=True)
class SurfaceConfig:
    neighbors: int = 2048
    minimum_neighbors: int = 24
    reference_z_band_mm: float = 15.0
    nearest_support_mm: float = 6.0
    gaussian_sigma_mm: float = 10.0
    max_translation_mm: float = 4.0
    max_rotation_deg: float = 10.0
    max_probe_tilt_deg: float = 40.0
    max_footprint_penetration_mm: float = 7.5
    minimum_footprint_contact_ratio: float = 0.25
    footprint_contact_band_mm: float = 3.0
    max_body_penetration_mm: float = 7.5
    max_centerline_inside_samples: int = 2
    tolerance: float = 1e-4


def _case(case: str) -> str:
    case = str(case).zfill(5)
    if case not in TEST_CASES:
        raise ValueError(f"Only the released CT test cases are available: {TEST_CASES}")
    return case


def navigation_case_dir(config: dict, case: str) -> Path:
    """Standalone resources for a released CT case."""
    return resolve_path(config["navigation_assets"]) / _case(case)


def body_frame_transform(config: dict, case: str) -> np.ndarray:
    return load_body_frame_transform(navigation_case_dir(config, case) / "body_frame.json")


def load_body_frame_transform(path: Path) -> np.ndarray:
    frame = read_json(path)["body_frame"]
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack(
        [frame["x_axis_world"], frame["y_axis_world"], frame["z_axis_world"]]
    )
    transform[:3, 3] = frame["origin_world_mm"]
    return transform


def load_case_starts(config: dict, case: str) -> list[dict]:
    rows = read_json(navigation_case_dir(config, case) / "starts.json")["starts"]
    if len(rows) != 30 or len({r["start_id"] for r in rows}) != len(rows):
        raise ValueError(f"Expected 30 unique starts for {case}")
    return rows


def load_case_goals(config: dict, case: str) -> list[dict]:
    """Goal SGs and evaluation-only poses, in their original order."""
    return read_json(navigation_case_dir(config, case) / "goals.json")["goals"]


def _pose(value) -> np.ndarray:
    pose = np.asarray(value, dtype=np.float64)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("Pose must be a finite 4x4 transform")
    if not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-5):
        raise ValueError("Invalid homogeneous transform bottom row")
    rotation = pose[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or not np.isclose(
        np.linalg.det(rotation), 1.0, atol=1e-5
    ):
        raise ValueError("Pose rotation must belong to SO(3)")
    return pose


def _align_rotation(source, target) -> np.ndarray:
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    source = source / np.linalg.norm(source)
    target = target / np.linalg.norm(target)
    cross = np.cross(source, target)
    sine = np.linalg.norm(cross)
    cosine = float(np.clip(source @ target, -1.0, 1.0))
    if sine < 1e-12:
        if cosine > 0:
            return np.eye(3)
        axis = np.eye(3)[np.argmin(np.abs(source))]
        axis = np.cross(source, axis)
        return Rotation.from_rotvec(np.pi * axis / np.linalg.norm(axis)).as_matrix()
    return Rotation.from_rotvec(cross / sine * np.arctan2(sine, cosine)).as_matrix()


@lru_cache(maxsize=1)
def _probe_vertices() -> np.ndarray:
    """Sample the released OBJ in exactly the viewer's millimetre convention."""
    path = Path(__file__).resolve().parents[1] / "visualization/l15.obj"
    vertices = (
        np.asarray(
            [
                list(map(float, line.split()[1:4]))
                for line in path.read_text(encoding="utf-8-sig").splitlines()
                if line.startswith("v ")
            ]
        )
        * 1000.0
    )
    vertices = vertices[:, [0, 2, 1]] * [1.0, -1.0, 1.0]
    origin = (vertices.min(axis=0) + vertices.max(axis=0)) / 2.0
    origin[2] += 73.8
    vertices -= origin
    # Keep every mesh vertex near the contact face; farther away, one vertex
    # per 2.5-mm voxel is sufficient for the explicit sampled-body audit.
    _, indices = np.unique(np.floor(vertices / 2.5).astype(int), axis=0, return_index=True)
    near = np.flatnonzero(vertices[:, 2] > -12.0)
    return vertices[np.unique(np.r_[indices, near])]


class CTSurfaceEnvironment:
    """Stateful real-CT observations with pure, reusable action prechecks."""

    def __init__(
        self,
        config: dict,
        case: str,
        surface_config: SurfaceConfig | None = None,
        *,
        extractor: SceneGraphExtractor | None = None,
        body_frame: np.ndarray | None = None,
    ):
        offline = extractor is not None and body_frame is not None
        if (extractor is None) != (body_frame is None):
            raise ValueError("An offline extractor requires a body frame")
        self.case = str(case).zfill(5) if offline else _case(case)
        self.config = config
        self.surface_config = surface_config or SurfaceConfig()
        self.extractor = extractor if offline else SceneGraphExtractor(config, self.case)
        self.sampler = self.extractor.generator.sampler
        self.world_from_body = _pose(body_frame) if offline else body_frame_transform(config, self.case)
        self.body_from_world = np.linalg.inv(self.world_from_body)
        exterior = np.asarray(self.sampler.exterior_background, dtype=bool)
        adjacent_air = ndimage.binary_dilation(
            exterior, structure=ndimage.generate_binary_structure(3, 2)
        )
        surface = (self.sampler.label_volume == 13) & adjacent_air
        indices = np.argwhere(surface)
        if len(indices) < self.surface_config.minimum_neighbors:
            raise ValueError("The CT volume has insufficient exterior-connected Skin=13 samples")
        self.surface_world = self.sampler.ijk_to_world(indices).astype(np.float64)
        self.surface_body = (
            self.surface_world - self.world_from_body[:3, 3]
        ) @ self.world_from_body[:3, :3]
        self.xy_tree = cKDTree(self.surface_body[:, :2])
        self.surface_tree = cKDTree(self.surface_world)
        self.starts = [] if offline else load_case_starts(config, self.case)
        self.goals = [] if offline else load_case_goals(config, self.case)
        self.schema = read_json(resolve_path(config["graph_schema"]))
        self.node_vocab = {
            value: index for index, value in enumerate(self.schema["node_vocabulary"])
        }
        self.relation_vocab = {
            value: index for index, value in enumerate(self.schema["relation_vocabulary"])
        }
        self.pose_body_T = None
        self.start_id = None

    @property
    def metadata(self) -> dict:
        return {
            "environment_version": ENVIRONMENT_VERSION,
            "historical_surface_implementation_equivalent": False,
            "observation_source": "fresh CT label-map sampling at executed world pose",
            "surface_source": "full Skin=13 voxels adjacent to exterior-connected air",
            "signed_distance_source": "nearest outer-skin voxel; sign from exterior-air mask",
            "surface_sample_count": len(self.surface_world),
            "probe_body_sample_count": len(_probe_vertices()),
            "surface_config": asdict(self.surface_config),
        }

    def pack_graph(self, graph: dict) -> dict:
        return graph_arrays(
            graph,
            self.node_vocab,
            self.relation_vocab,
            self.schema["max_node_slots"],
            self.schema["max_triplets"],
            self.schema["max_pairs"],
        )

    def observe(self, pose_body_T=None, *, include_arrays=False) -> dict:
        pose = self.pose_body_T if pose_body_T is None else _pose(pose_body_T)
        if pose is None:
            raise RuntimeError("Call reset before observing the environment")
        world = self.world_from_body @ pose
        result = self.extractor(world, include_arrays=include_arrays)
        return {
            "graph": result["observable_graph"],
            "packed_graph": self.pack_graph(result["observable_graph"]),
            "pose_body_T": pose.copy(),
            "pose_world_T": world,
            "diagnostics": result["clean_sg_diagnostics"],
            **({"arrays": result["arrays"]} if include_arrays else {}),
        }

    def reset(self, start_id=None, pose_body_T=None, *, include_arrays=False) -> dict:
        if pose_body_T is None:
            start_id = start_id or self.starts[0]["start_id"]
            matches = [row for row in self.starts if row["start_id"] == start_id]
            if not matches:
                raise KeyError(f"Unknown start {start_id}")
            pose_body_T = matches[0]["pose_body_T"]
        self.pose_body_T = _pose(pose_body_T).copy()
        self.start_id = start_id
        return self.observe(include_arrays=include_arrays)

    def local_fit(self, query_xy, reference_z: float) -> dict:
        cfg = self.surface_config
        distance, indices = self.xy_tree.query(
            query_xy, k=min(cfg.neighbors, len(self.surface_body))
        )
        points = self.surface_body[np.atleast_1d(indices)]
        distance = np.atleast_1d(distance)
        keep = np.abs(points[:, 2] - reference_z) <= cfg.reference_z_band_mm
        points, distance = points[keep], distance[keep]
        if len(points) < cfg.minimum_neighbors:
            return {
                "valid": False,
                "reason": "insufficient same-sheet surface support",
                "neighbor_count": len(points),
            }
        xy = points[:, :2] - np.asarray(query_xy)
        x, y = xy.T
        design = np.column_stack((np.ones(len(x)), x, y, x * x, x * y, y * y))
        weights = np.exp(-0.5 * (distance / cfg.gaussian_sigma_mm) ** 2)
        coef, _, rank, _ = np.linalg.lstsq(
            design * np.sqrt(weights[:, None]), points[:, 2] * np.sqrt(weights), rcond=None
        )
        normal = np.array([-coef[1], -coef[2], 1.0])
        normal /= np.linalg.norm(normal)
        rmse = float(np.sqrt(np.average((design @ coef - points[:, 2]) ** 2, weights=weights)))
        valid = bool(
            rank == 6
            and np.isfinite(coef).all()
            and distance.min() <= cfg.nearest_support_mm
            and abs(coef[0] - reference_z) <= cfg.reference_z_band_mm
        )
        return {
            "valid": valid,
            "z": float(coef[0]),
            "outward_body": normal,
            "nearest_same_sheet_xy_mm": float(distance.min()),
            "neighbor_count": len(points),
            "weighted_rmse_mm": rmse,
            "fit_reference_difference_mm": float(abs(coef[0] - reference_z)),
        }

    def _exterior_at(self, points_world) -> np.ndarray:
        points = np.asarray(points_world, dtype=np.float64)
        voxels = points @ self.sampler.inv_affine[:3, :3].T + self.sampler.inv_affine[:3, 3]
        return ndimage.map_coordinates(
            self.sampler.exterior_background,
            voxels.T,
            order=0,
            mode="constant",
            cval=1,
            prefilter=False,
        )

    def _signed_distance(self, points_world, upper_bound=np.inf) -> np.ndarray:
        points = np.asarray(points_world, dtype=np.float64)
        outside = self._exterior_at(points)
        distance = self.surface_tree.query(points, distance_upper_bound=upper_bound)[0]
        return np.where(outside, -distance, distance)

    def contact_audit(self, pose_world_T, *, checks_only=False) -> dict:
        cfg = self.surface_config
        pose = np.asarray(pose_world_T, dtype=np.float64)
        angle = np.linspace(-35, 35, 180) * np.pi / 180.0
        footprint = np.column_stack(
            (46.0 * np.sin(angle), np.zeros(180), 46.0 * np.cos(angle) - 46.0)
        )
        footprint_limit = max(cfg.max_footprint_penetration_mm, cfg.footprint_contact_band_mm)
        footprint_bound = np.nextafter(footprint_limit, np.inf) if checks_only else np.inf
        footprint_signed = self._signed_distance(
            footprint @ pose[:3, :3].T + pose[:3, 3], footprint_bound
        )
        body_points = _probe_vertices() @ pose[:3, :3].T + pose[:3, 3]
        body_inside = ~self._exterior_at(body_points)
        # Only interior points can penetrate the body. Avoid expensive nearest
        # surface searches for thousands of exterior probe vertices.
        body_bound = np.nextafter(cfg.max_body_penetration_mm, np.inf) if checks_only else np.inf
        body_penetration = (
            float(self.surface_tree.query(
                body_points[body_inside], distance_upper_bound=body_bound
            )[0].max())
            if np.any(body_inside)
            else 0.0
        )
        centreline = pose[:3, 3] - np.arange(5.0, 150.0, 5.0)[:, None] * pose[:3, 2]
        inside_count = int(np.count_nonzero(~self._exterior_at(centreline)))
        contact_ratio = float(np.mean(np.abs(footprint_signed) <= cfg.footprint_contact_band_mm))
        checks = {
            "footprint_penetration": bool(
                footprint_signed.max() <= cfg.max_footprint_penetration_mm
            ),
            "footprint_contact": bool(contact_ratio >= cfg.minimum_footprint_contact_ratio),
            "probe_body_penetration": bool(body_penetration <= cfg.max_body_penetration_mm),
            "probe_centerline": bool(inside_count <= cfg.max_centerline_inside_samples),
        }
        if checks_only:
            return {"hard_pass": all(checks.values()), "checks": checks}
        return {
            "hard_pass": all(checks.values()),
            "checks": checks,
            "failed_checks": [key for key, value in checks.items() if not value],
            "footprint_maximum_penetration_mm": float(max(0, footprint_signed.max())),
            "footprint_maximum_air_gap_mm": float(max(0, -footprint_signed.min())),
            "footprint_within_3mm_surface_ratio": contact_ratio,
            "probe_body_maximum_penetration_mm": body_penetration,
            "probe_body_inside_sample_count": int(body_inside.sum()),
            "centreline_inside_sample_count": inside_count,
        }

    def execute(self, current_body, action) -> dict:
        """Compute an audited transition without changing environment state."""
        current = _pose(current_body)
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (6,) or not np.isfinite(action).all():
            raise ValueError("Action must contain six finite values (mm, local rotvec radians)")
        cfg = self.surface_config
        raw = current @ action_to_transform(action)
        fit = self.local_fit(raw[:2, 3], current[2, 3])
        audit = {
            "environment_version": ENVIRONMENT_VERSION,
            "proposal_action_local_se3": action.tolist(),
            "raw_target_pose_body_T": raw.tolist(),
            "surface_fit": {key: value for key, value in fit.items() if key != "outward_body"},
        }
        if not fit["valid"]:
            return {
                **audit,
                "status": "SURFACE_EXECUTION_FAILURE",
                "failure_reason": "outside reliable local surface domain",
            }
        following = raw.copy()
        following[2, 3] = fit["z"]
        inward = -fit["outward_body"]
        following[:3, :3] = _align_rotation(raw[:3, 2], inward) @ raw[:3, :3]
        following[:3, :3] = Rotation.from_matrix(following[:3, :3]).as_matrix()
        executed = transform_to_action(np.linalg.inv(current) @ following)
        translation = float(np.linalg.norm(executed[:3]))
        angle = float(np.degrees(np.linalg.norm(executed[3:])))
        tilt = float(np.degrees(np.arccos(np.clip(following[:3, 2] @ inward, -1, 1))))
        world = self.world_from_body @ following
        audit.update(
            {
                "executed_pose_body_T": following.tolist(),
                "executed_pose_world_T": world.tolist(),
                "executed_action_local_se3": executed.tolist(),
                "executed_action_translation_norm_mm": translation,
                "executed_action_rotation_norm_deg": angle,
                "surface_distance_exec_mm": 0.0,
                "executed_probe_tilt_deg": tilt,
                "proposal_to_exec_translation_correction_mm": float(
                    np.linalg.norm(following[:3, 3] - raw[:3, 3])
                ),
                "proposal_to_exec_rotation_correction_deg": float(
                    np.degrees(Rotation.from_matrix(raw[:3, :3].T @ following[:3, :3]).magnitude())
                ),
            }
        )
        if (
            translation > cfg.max_translation_mm + cfg.tolerance
            or angle > cfg.max_rotation_deg + cfg.tolerance
        ):
            return {
                **audit,
                "status": "SURFACE_EXECUTION_BOUND_FAILURE",
                "failure_reason": "executed action exceeds 4 mm / 10 degree bounds",
            }
        contact = self.contact_audit(world)
        audit["contact_audit"] = contact
        if not contact["hard_pass"] or tilt > cfg.max_probe_tilt_deg + cfg.tolerance:
            return {
                **audit,
                "status": "SURFACE_CONTACT_FAILURE",
                "failure_reason": "surface contact or probe body check failed",
            }
        return {**audit, "status": "PASS"}

    def surface_prechecks(self, current_pose, actions) -> list[dict]:
        rows = []
        for action in actions:
            result = self.execute(current_pose, action)
            rows.append(
                {
                    "status": result["status"],
                    "valid": result["status"] == "PASS",
                    "failure_reason": result.get("failure_reason"),
                    "surface_distance_exec_mm": result.get("surface_distance_exec_mm"),
                }
            )
        return rows

    def step(self, action, *, include_arrays=False) -> dict:
        if self.pose_body_T is None:
            raise RuntimeError("Call reset before step")
        audit = self.execute(self.pose_body_T, action)
        if audit["status"] == "PASS":
            self.pose_body_T = np.asarray(audit["executed_pose_body_T"], dtype=np.float64)
        observation = self.observe(include_arrays=include_arrays)
        observation["audit"] = audit
        observation["accepted"] = audit["status"] == "PASS"
        return observation
