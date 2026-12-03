"""CT and label-map sampling on probe imaging planes."""

from __future__ import annotations


import base64


import io


import os


from dataclasses import dataclass


import nibabel as nib


import numpy as np


from PIL import Image


from scipy import ndimage


APP_DIR = os.path.dirname(os.path.abspath(__file__))


REPO_ROOT = os.path.abspath(os.path.join(APP_DIR, "..", ".."))


DEFAULTS = {
    "case_index": "00044",
    "data_root_template": "data/ct_demo/gallbladder/sim_data/{case_index}",  #
    "ct_filename_template": "abdomenct1k_Case_{case_index}_0000.nii.gz",  #
    "label_filename": "fused_label.nii.gz",
    "skin_label": 13,
    "output_size": [522, 393],
    "ct_window_hu": [-200.0, 300.0],
    "t_far_mm": 180.0,
    "ct_orientation": "RAS",
    "local_axis_flip": [1.0, 1.0],
    "initial_position_mm": [-280.0, -76.0, -126.0],
    "initial_rotation_deg": [-90.0, 0.0, 0.0],
    "probe": {
        "type": "curvilinear",
        "num_elements_x": 180,
        "sector_angle": 70.0,
        "radius": 46.0,
    },
    "mode_2": {
        "axis_step_mm": 3.0,
        "theta_step_deg": 2.0,
        "axial_margin_mm": 10.0,
        "theta_limit_deg": 75.0,
        "theta_limit_margin_deg": 4.0,
        "max_skin_points_for_shell": 120000,
        "contact_depth_mm": 3.0,
        "min_center_contact_fraction": 0.25,
        "radial_search_range_mm": 8.0,
        "radial_search_step_mm": 0.5,
    },
    "display_scanline_gate": {
        "enabled": True,
        "probe_scanline_contact_mode": "top_surface_only",
        "probe_contact_depth_mm": 1.0,
        "probe_scanline_surface_search_depth_mm": 3.0,
        "probe_scanline_max_gap_lines": 2,
        "probe_scanline_min_active_run": 3,
        "exterior_background_seed_faces": ["x_min", "x_max", "y_min", "y_max"],
        "exterior_background_neighbor_connectivity": 2,
        "surface_band_depth_mm": 0.25,
    },
    "random_local_rotation_per_pose": {
        "enabled": True,
        "num_random_rotations": 3,
        "max_local_z_deg": 5.0,
        "max_local_x_deg": 5.0,
        "max_local_y_deg": 5.0,
        "random_seed": 2026,
    },
    "keyboard": {
        "move_step_mm": 2.0,
        "rotation_step_deg": 2.0,
    },
}


LABEL_NAME_LUT = {
    1: "Spleen",
    2: "Kidneys",
    3: "Gallbladder",
    4: "Liver",
    5: "Stomach",
    6: "Vessels",
    7: "Pancreas",
    8: "Lungs",
    9: "Air",
    10: "Myocardium",
    11: "Heart",
    12: "Intestines",
    13: "Skin",
    14: "Bones",
    15: "Water",
}


LABEL_PALETTE = {
    1: (255, 0, 0, 160),
    2: (0, 205, 110, 160),
    3: (40, 110, 255, 160),
    4: (242, 169, 59, 170),
    5: (210, 70, 210, 160),
    6: (0, 180, 200, 160),
    7: (255, 110, 40, 160),
    8: (105, 75, 215, 150),
    9: (120, 150, 180, 115),
    10: (210, 50, 90, 160),
    11: (235, 40, 55, 160),
    12: (150, 95, 45, 150),
    13: (55, 185, 105, 190),
    14: (236, 236, 220, 190),
    15: (60, 160, 245, 145),
}


@dataclass
class Pose:
    position: np.ndarray
    rotation: np.ndarray

    def as_array(self) -> np.ndarray:
        return np.concatenate([self.position, self.rotation]).astype(np.float32)

    def as_list(self) -> list[float]:
        return [float(v) for v in self.as_array().tolist()]


def abs_path(path: str) -> str:
    return path if os.path.isabs(path) else os.path.abspath(os.path.join(REPO_ROOT, path))


def normalize(vec):
    vec = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        return None
    return vec / norm


def rotation_matrix(rx, ry, rz):
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    return rot_z @ rot_y @ rot_x


def local_rotation_matrix_zxy(z_rad, x_rad, y_rad):
    cz, sz = np.cos(z_rad), np.sin(z_rad)
    cx, sx = np.cos(x_rad), np.sin(x_rad)
    cy, sy = np.cos(y_rad), np.sin(y_rad)
    rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    return rot_z @ rot_x @ rot_y


def matrix_to_euler_zyx(rot):
    sy = -float(rot[2, 0])
    sy = float(np.clip(sy, -1.0, 1.0))
    ry = np.arcsin(sy)
    cy = np.cos(ry)
    if abs(cy) > 1e-6:
        rx = np.arctan2(rot[2, 1], rot[2, 2])
        rz = np.arctan2(rot[1, 0], rot[0, 0])
    else:
        rx = 0.0
        rz = np.arctan2(-rot[0, 1], rot[1, 1])
    return np.array([rx, ry, rz], dtype=np.float32)


def pose_axes(pose: Pose):
    rot = rotation_matrix(*pose.rotation)
    return rot[:, 0].copy(), rot[:, 1].copy(), rot[:, 2].copy()


def project_to_plane(vec, normal, fallback):
    normal = normalize(normal)
    if normal is None:
        return normalize(fallback)
    vec = np.asarray(vec, dtype=np.float32)
    candidate = vec - np.dot(vec, normal) * normal
    projected = normalize(candidate)
    if projected is not None:
        return projected
    fallback = np.asarray(fallback, dtype=np.float32)
    candidate = fallback - np.dot(fallback, normal) * normal
    return normalize(candidate)


def frange_inclusive(start, stop, step):
    values = []
    value = float(start)
    step = max(float(step), 1e-6)
    while value <= float(stop) + step * 0.25:
        values.append(value)
        value += step
    return values


def label_color(label):
    label = int(label)
    if label in LABEL_PALETTE:
        return LABEL_PALETTE[label]
    return ((label * 53) % 255, (label * 97) % 255, (label * 193) % 255, 160)


def label_to_rgba(label_img):
    rgba = np.zeros((*label_img.shape, 4), dtype=np.uint8)
    for label in np.unique(label_img):
        label = int(label)
        if label == 0:
            continue
        rgba[label_img == label] = label_color(label)
    return rgba


def compute_exterior_background_mask(label_img, neighbor_connectivity, seed_faces=None):
    """Mark background voxels connected to selected volume faces as exterior air."""
    background = np.asarray(label_img == 0, dtype=bool)
    if not np.any(background):
        return np.zeros_like(background, dtype=np.uint8)

    seeds = np.zeros_like(background, dtype=bool)
    if seed_faces is None:
        seed_faces = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")

    for face in seed_faces:
        if face == "x_min":
            seeds[0, :, :] = background[0, :, :]
        elif face == "x_max":
            seeds[-1, :, :] = background[-1, :, :]
        elif face == "y_min":
            seeds[:, 0, :] = background[:, 0, :]
        elif face == "y_max":
            seeds[:, -1, :] = background[:, -1, :]
        elif face == "z_min":
            seeds[:, :, 0] = background[:, :, 0]
        elif face == "z_max":
            seeds[:, :, -1] = background[:, :, -1]
        else:
            raise ValueError(f"Unsupported exterior background seed face: {face}")

    structure = ndimage.generate_binary_structure(3, int(neighbor_connectivity))
    exterior = ndimage.binary_propagation(seeds, structure=structure, mask=background)
    return exterior.astype(np.uint8)


def regularize_scanline_mask(mask, max_gap_lines, min_active_run):
    """Fill tiny inactive gaps and remove tiny active runs for display stability."""
    mask = np.asarray(mask, dtype=bool).copy()
    n = int(mask.size)
    if n == 0:
        return mask

    max_gap_lines = max(int(max_gap_lines), 0)
    if max_gap_lines > 0:
        i = 0
        while i < n:
            if mask[i]:
                i += 1
                continue
            j = i
            while j < n and not mask[j]:
                j += 1
            if i > 0 and j < n and (j - i) <= max_gap_lines:
                mask[i:j] = True
            i = j

    min_active_run = max(int(min_active_run), 1)
    if min_active_run > 1:
        i = 0
        while i < n:
            if not mask[i]:
                i += 1
                continue
            j = i
            while j < n and mask[j]:
                j += 1
            if (j - i) < min_active_run:
                mask[i:j] = False
            i = j
    return mask


def png_data_url(img, mode=None):
    pil = Image.fromarray(img, mode=mode) if mode else Image.fromarray(img)
    buf = io.BytesIO()
    pil.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class LiveSliceSampler:
    def __init__(self, cfg):
        self.cfg = cfg
        self.case_index = str(cfg["case_index"])
        self.output_size = tuple(int(v) for v in cfg["output_size"])
        self.ct_window = tuple(float(v) for v in cfg["ct_window_hu"])
        self.t_far_mm = float(cfg["t_far_mm"])
        self.skin_label = int(cfg["skin_label"])
        self.local_axis_flip = tuple(float(v) for v in cfg["local_axis_flip"])
        self.initial_pose = Pose(
            np.asarray(cfg["initial_position_mm"], dtype=np.float32),
            np.deg2rad(np.asarray(cfg["initial_rotation_deg"], dtype=np.float32)).astype(
                np.float32
            ),
        )
        self.pose = self.initial_pose
        self.load_volumes()
        self.skin_points = self.build_label_points(
            self.skin_label, int(cfg["mode_2"]["max_skin_points_for_shell"])
        )
        self.shell = self.fit_shell(self.skin_points)
        self.plan = self.build_mode2_plan()
        self.poses, self.samples = self.build_valid_poses()
        self.variant_poses = self.build_variant_poses()
        self.manual_pose = self.poses[0]

    def data_root(self):
        return abs_path(str(self.cfg["data_root_template"]).format(case_index=self.case_index))

    def load_volumes(self):
        root = self.data_root()
        ct_path = os.path.join(
            root,
            "input_ct_vol",
            str(self.cfg["ct_filename_template"]).format(case_index=self.case_index),
        )
        label_path = os.path.join(root, "input_ct_vol", str(self.cfg["label_filename"]))
        # Explicit paths support the shared raw-volume collection and custom scans.
        ct_path = abs_path(str(self.cfg.get("ct_path", ct_path)))
        label_path = abs_path(str(self.cfg.get("label_path", label_path)))
        if not os.path.exists(ct_path):
            raise FileNotFoundError(f"CT volume not found: {ct_path}")
        if not os.path.exists(label_path):
            raise FileNotFoundError(f"Labelmap not found: {label_path}")
        ct_img = nib.load(ct_path)
        affine = ct_img.affine.astype(np.float32)
        if str(self.cfg.get("ct_orientation", "RAS")).upper() == "LPS":
            affine = np.diag([-1.0, -1.0, 1.0, 1.0]).astype(np.float32) @ affine
        self.ct_path = ct_path
        self.label_path = label_path
        label_img = nib.load(label_path)
        if "ct_path" in self.cfg or "label_path" in self.cfg:
            if len(ct_img.shape) != 3 or ct_img.shape != label_img.shape:
                raise ValueError("CT and label map must have the same 3D shape")
            if not np.allclose(ct_img.affine, label_img.affine, atol=1e-5, rtol=0):
                raise ValueError("CT and label map must share the same voxel-to-world affine")
        self.ct_volume = ct_img.get_fdata().astype(np.float32)
        self.label_volume = label_img.get_fdata().astype(np.int16)
        self.affine = affine
        self.inv_affine = np.linalg.inv(affine)
        gate = self.cfg.get("display_scanline_gate", {})
        cache_path = gate.get("exterior_background_cache_path")
        cache_path = (
            abs_path(str(cache_path).format(case_index=self.case_index)) if cache_path else None
        )
        cached = None
        if cache_path and os.path.isfile(cache_path):
            candidate = np.load(cache_path, mmap_mode="r")
            if candidate.shape == self.label_volume.shape and candidate.dtype == np.bool_:
                cached = candidate
        if cached is not None:
            self.exterior_background = cached
        else:
            self.exterior_background = compute_exterior_background_mask(
                self.label_volume,
                int(gate.get("exterior_background_neighbor_connectivity", 2)),
                gate.get("exterior_background_seed_faces", ["x_min", "x_max", "y_min", "y_max"]),
            )
            if cache_path:
                os.makedirs(os.path.dirname(cache_path), exist_ok=True)
                np.save(
                    cache_path,
                    np.asarray(self.exterior_background, dtype=np.bool_),
                    allow_pickle=False,
                )

    def ijk_to_world(self, ijk):
        ijk = np.asarray(ijk, dtype=np.float32)
        hom = np.concatenate([ijk, np.ones((ijk.shape[0], 1), dtype=np.float32)], axis=1)
        return (self.affine @ hom.T).T[:, :3].astype(np.float32)

    def build_label_points(self, label, max_points):
        idx = np.argwhere(self.label_volume == int(label))
        if idx.shape[0] == 0:
            return np.zeros((0, 3), dtype=np.float32)
        if idx.shape[0] > max_points:
            rng = np.random.default_rng(13 + int(label))
            idx = idx[rng.choice(idx.shape[0], size=max_points, replace=False)]
        return self.ijk_to_world(idx)

    def fit_shell(self, points):
        if points.shape[0] < 128:
            raise ValueError(f"Not enough skin points for shell fitting: {points.shape[0]}")
        pts = np.asarray(points, dtype=np.float32)
        center = np.mean(pts, axis=0).astype(np.float32)
        centered = pts - center[None, :]
        cov = centered.T @ centered
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvecs = eigvecs[:, order].astype(np.float32)
        eigvals = eigvals[order].astype(np.float32)
        if np.linalg.det(eigvecs) < 0:
            eigvecs[:, 2] *= -1

        world_z = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        axis_idx = int(np.argmax(np.abs(eigvecs.T @ world_z)))
        axis_world = world_z * (1.0 if float(np.dot(eigvecs[:, axis_idx], world_z)) >= 0 else -1.0)

        remaining = [idx for idx in range(3) if idx != axis_idx]
        remaining.sort(key=lambda idx: float(eigvals[idx]), reverse=True)
        u_seed = normalize(eigvecs[:, remaining[0]])
        anchor_delta = self.initial_pose.position - center
        anchor_radial = normalize(anchor_delta - np.dot(anchor_delta, axis_world) * axis_world)
        theta_zero = anchor_radial if anchor_radial is not None else u_seed
        theta_zero = normalize(theta_zero)
        if theta_zero is None:
            raise ValueError("Could not find a stable theta-zero basis for Mode_2 shell")
        basis_v = normalize(np.cross(axis_world, theta_zero))
        basis_u = normalize(np.cross(basis_v, axis_world))
        if basis_u is None or basis_v is None:
            raise ValueError("Could not build a stable shell basis")

        axial = centered @ axis_world
        local_u = centered @ basis_u
        local_v = centered @ basis_v
        local = np.stack([axial, local_u, local_v], axis=1)
        visible = local[local[:, 1] >= 0.0]
        if visible.shape[0] < 64:
            visible = local

        axis_half = float(np.percentile(np.abs(local[:, 0]), 97.5))
        radial_u = float(np.percentile(np.abs(local[:, 1]), 97.5))
        radial_v = float(np.percentile(np.abs(local[:, 2]), 97.5))
        theta_visible = np.arctan2(visible[:, 2], np.maximum(visible[:, 1], 1e-6))
        theta_data_limit = (
            float(np.percentile(np.abs(theta_visible), 98.0))
            if theta_visible.size
            else np.deg2rad(40)
        )
        m2 = self.cfg["mode_2"]
        theta_limit = min(
            np.deg2rad(float(m2["theta_limit_deg"])),
            theta_data_limit + np.deg2rad(float(m2["theta_limit_margin_deg"])),
        )
        return {
            "center": center,
            "axis_world": axis_world.astype(np.float32),
            "basis_u_world": basis_u.astype(np.float32),
            "basis_v_world": basis_v.astype(np.float32),
            "axis_half_length_mm": axis_half,
            "radial_u_mm": radial_u,
            "radial_v_mm": radial_v,
            "axial_min_mm": max(float(np.percentile(visible[:, 0], 0.5)), -axis_half),
            "axial_max_mm": min(float(np.percentile(visible[:, 0], 99.5)), axis_half),
            "theta_limit_rad": float(theta_limit),
            "point_count": int(points.shape[0]),
        }

    def surface_radius(self, axial_d_mm, theta_rad):
        shell = self.shell
        axis_half = max(float(shell["axis_half_length_mm"]), 1e-6)
        radial_u = max(float(shell["radial_u_mm"]), 1e-6)
        radial_v = max(float(shell["radial_v_mm"]), 1e-6)
        axial_term = 1.0 - (float(axial_d_mm) / axis_half) ** 2
        if axial_term <= 1e-6:
            return None
        cos_t = float(np.cos(theta_rad))
        sin_t = float(np.sin(theta_rad))
        denom = (cos_t * cos_t) / (radial_u * radial_u) + (sin_t * sin_t) / (radial_v * radial_v)
        return float(np.sqrt(axial_term / denom)) if denom > 1e-12 else None

    def sample_frame_geometry(self, sample):
        d = float(sample["axial_d_mm"])
        theta = float(sample["theta_rad"])
        radius = self.surface_radius(d, theta)
        if radius is None:
            return None, None, None, None
        shell = self.shell
        axis_point = shell["center"] + shell["axis_world"] * np.float32(d)
        radial_dir = shell["basis_u_world"] * np.float32(np.cos(theta)) + shell[
            "basis_v_world"
        ] * np.float32(np.sin(theta))
        radial_dir = normalize(radial_dir)
        if radial_dir is None:
            return None, None, None, None
        position = axis_point + radial_dir * np.float32(radius)
        return (
            position.astype(np.float32),
            radial_dir.astype(np.float32),
            axis_point.astype(np.float32),
            radius,
        )

    def pose_for_sample(self, sample):
        position, radial_dir, _, _ = self.sample_frame_geometry(sample)
        if position is None:
            return None
        offset = self.find_skin_radial_offset(position, radial_dir)
        if offset is not None:
            position = position + radial_dir * np.float32(offset)
        target_depth = normalize(-radial_dir)
        rot_anchor = rotation_matrix(*self.initial_pose.rotation)
        lateral = project_to_plane(rot_anchor[:, 0], target_depth, rot_anchor[:, 1])
        if target_depth is None or lateral is None:
            return Pose(position, self.initial_pose.rotation.copy())
        elev = normalize(np.cross(target_depth, lateral))
        lateral = normalize(np.cross(elev, target_depth)) if elev is not None else None
        if lateral is None or elev is None:
            return Pose(position, self.initial_pose.rotation.copy())
        rot = np.stack([lateral, elev, target_depth], axis=1).astype(np.float32)
        return Pose(position.astype(np.float32), matrix_to_euler_zyx(rot))

    def build_mode2_plan(self):
        m2 = self.cfg["mode_2"]
        start_d = float(self.shell["axial_min_mm"]) + float(m2["axial_margin_mm"])
        stop_d = float(self.shell["axial_max_mm"]) - float(m2["axial_margin_mm"])
        if stop_d <= start_d:
            raise ValueError("Mode_2 axial range is empty after applying axial_margin_mm")
        d_values = frange_inclusive(start_d, stop_d, float(m2["axis_step_mm"]))
        theta_limit = float(self.shell["theta_limit_rad"])
        theta_values = frange_inclusive(
            -theta_limit, theta_limit, np.deg2rad(float(m2["theta_step_deg"]))
        )
        plan = []
        for row_idx, d in enumerate(d_values):
            row = theta_values if row_idx % 2 == 0 else list(reversed(theta_values))
            for theta in row:
                plan.append({"axial_d_mm": float(d), "theta_rad": float(theta)})
        return plan

    def build_valid_poses(self):
        poses, samples = [], []
        for sample in self.plan:
            pose = self.pose_for_sample(sample)
            if pose is None:
                continue
            if self.center_contact_fraction(pose) < float(
                self.cfg["mode_2"]["min_center_contact_fraction"]
            ):
                continue
            poses.append(pose)
            samples.append(sample)
        if not poses:
            raise ValueError(
                "No valid CT/labelmap auto-scan poses remained after contact filtering"
            )
        self.pose = poses[0]
        return poses, samples

    def apply_local_rotation_variant(self, pose, variant_index, rng):
        cfg = self.cfg["random_local_rotation_per_pose"]
        if not bool(cfg.get("enabled", False)) or int(variant_index) <= 0:
            return Pose(pose.position.copy(), pose.rotation.copy())
        z = np.deg2rad(
            float(rng.uniform(-float(cfg["max_local_z_deg"]), float(cfg["max_local_z_deg"])))
        )
        x = np.deg2rad(
            float(rng.uniform(-float(cfg["max_local_x_deg"]), float(cfg["max_local_x_deg"])))
        )
        y = np.deg2rad(
            float(rng.uniform(-float(cfg["max_local_y_deg"]), float(cfg["max_local_y_deg"])))
        )
        rot = rotation_matrix(*pose.rotation) @ local_rotation_matrix_zxy(z, x, y)
        return Pose(pose.position.copy(), matrix_to_euler_zyx(rot.astype(np.float32)))

    def build_variant_poses(self):
        cfg = self.cfg["random_local_rotation_per_pose"]
        count = int(cfg.get("num_random_rotations", 0)) if bool(cfg.get("enabled", False)) else 0
        rng = np.random.default_rng(int(cfg.get("random_seed", 2026)))
        all_variants = []
        for pose in self.poses:
            variants = [Pose(pose.position.copy(), pose.rotation.copy())]
            for variant_idx in range(1, count + 1):
                variants.append(self.apply_local_rotation_variant(pose, variant_idx, rng))
            all_variants.append(variants)
        return all_variants

    def frame_payload(
        self,
        pose,
        base_idx=0,
        variant_idx=0,
        sample=None,
        manual=False,
        include_images=None,
    ):
        ct_img, label_img, label_rgba, masked_label_rgba, active_scanlines = self.extract_frame(
            pose
        )
        observable_rgba, observable_stats = self.observable_proxy(pose, label_img=label_img)
        x_axis, y_axis, z_axis = pose_axes(pose)
        mode_2_sample = self.sample_status(sample) if sample is not None else None
        base_pose = self.poses[base_idx] if 0 <= base_idx < len(self.poses) else pose
        requested_images = (
            set(include_images)
            if include_images is not None
            else {
                "ct",
                "labelmap",
                "labelmap_exterior_masked",
                "us_observable_proxy",
                "ct_preview",
            }
        )
        images = {}
        if "ct" in requested_images:
            images["ct"] = png_data_url(ct_img)
        if "labelmap" in requested_images:
            images["labelmap"] = png_data_url(label_rgba, mode="RGBA")
        if "labelmap_exterior_masked" in requested_images:
            images["labelmap_exterior_masked"] = png_data_url(masked_label_rgba, mode="RGBA")
        if "us_observable_proxy" in requested_images:
            images["us_observable_proxy"] = png_data_url(observable_rgba, mode="RGBA")
        if "ct_preview" in requested_images:
            images["ct_preview"] = png_data_url(ct_img)
        return {
            "case_index": self.case_index,
            "base_index": int(base_idx),
            "variant_index": int(variant_idx),
            "frequency_index": 0,
            "frequency_mhz": 0.0,
            "variant_name": "Base pose"
            if int(variant_idx) == 0
            else f"Local rotation {int(variant_idx)}",
            "manual": bool(manual),
            "mode_2_sample": mode_2_sample or {},
            "images": images,
            "poses": {
                "base_pose": base_pose.as_list(),
                "variant_pose": pose.as_list(),
                "frame_pose": pose.as_list(),
            },
            "axes": {
                "x_axis": x_axis.tolist(),
                "y_axis": y_axis.tolist(),
                "z_axis": z_axis.tolist(),
            },
            "visible_labels": visible_labels(label_img),
            "scanline_gate": {
                "enabled": bool(self.cfg.get("display_scanline_gate", {}).get("enabled", True)),
                "active_count": int(np.count_nonzero(active_scanlines)),
                "total_count": int(active_scanlines.size),
            },
            "observable_proxy": observable_stats,
        }

    def build_probe_grid(self, output_size=None):
        width_px, height_px = output_size or self.output_size
        grid_x, grid_y = np.meshgrid(
            np.arange(width_px, dtype=np.float32),
            np.arange(height_px, dtype=np.float32),
            indexing="xy",
        )
        probe = self.cfg["probe"]
        if probe["type"] == "curvilinear":
            sector = np.deg2rad(float(probe["sector_angle"]))
            radius = float(probe["radius"])
            far = self.t_far_mm + radius
            near = radius
            max_x = np.sin(sector * 0.5)
            min_z = np.cos(sector * 0.5) * (near / far)
            coord_x = (grid_x / float(width_px)) * 2.0 - 1.0
            coord_y = grid_y / float(height_px)
            coord_x *= max_x
            coord_y = coord_y * (1.0 - min_z) + min_z
            dist = np.sqrt(coord_x * coord_x + coord_y * coord_y)
            theta = np.arctan2(coord_x, coord_y)
            valid = (dist >= near / far) & (dist <= 1.0) & (np.abs(theta) <= sector * 0.5)
            depth = dist * far
            local_x = depth * np.sin(theta)
            local_z = depth * np.cos(theta) - radius
            return local_x.astype(np.float32), local_z.astype(np.float32), valid
        width_mm = 90.0
        local_x = (grid_x / max(width_px - 1, 1) - 0.5) * width_mm
        local_z = grid_y / max(height_px - 1, 1) * self.t_far_mm
        return (
            local_x.astype(np.float32),
            local_z.astype(np.float32),
            np.ones((height_px, width_px), dtype=bool),
        )

    def display_scanline_indices(self, output_size=None):
        local_x, local_z, valid = self.build_probe_grid(output_size)
        probe = self.cfg["probe"]
        num_lines = int(probe["num_elements_x"])
        if num_lines <= 0:
            return np.zeros_like(local_x, dtype=np.int32), valid

        if probe["type"] == "curvilinear":
            radius = float(probe["radius"])
            half_angle = np.deg2rad(float(probe["sector_angle"])) * 0.5
            theta = np.arctan2(local_x, local_z + radius)
            normalized = np.clip((theta + half_angle) / max(2.0 * half_angle, 1e-6), 0.0, 1.0)
            indices = np.floor(normalized * float(num_lines)).astype(np.int32)
        else:
            width_mm = 90.0
            normalized = np.clip((local_x / max(width_mm, 1e-6)) + 0.5, 0.0, 1.0)
            indices = np.floor(normalized * float(num_lines)).astype(np.int32)
        return np.clip(indices, 0, max(num_lines - 1, 0)), valid

    def observable_proxy_ray_indices(self, output_size=None):
        """Return full-display-resolution fan-ray bins for shadow rendering.

        The physical contact gate uses the probe's 180 elements.  Reusing
        those coarse bins for the explanatory proxy can close a genuine narrow
        acoustic window between two ribs.  Here the same fan geometry is kept,
        but angular rays are quantized at image width (522 by default).
        """
        width_px, _height_px = output_size or self.output_size
        local_x, local_z, valid = self.build_probe_grid(output_size)
        bins = max(int(width_px), 1)
        probe = self.cfg["probe"]
        if probe["type"] == "curvilinear":
            radius = float(probe["radius"])
            half_angle = np.deg2rad(float(probe["sector_angle"])) * 0.5
            theta = np.arctan2(local_x, local_z + radius)
            normalized = np.clip(
                (theta + half_angle) / max(2.0 * half_angle, 1e-6),
                0.0,
                1.0,
            )
            indices = np.floor(normalized * float(bins)).astype(np.int32)
        else:
            indices = np.broadcast_to(
                np.arange(width_px, dtype=np.int32)[None, :],
                local_x.shape,
            ).copy()
        return np.clip(indices, 0, bins - 1), valid

    def world_points_for_pose(self, pose, output_size=None):
        local_x, local_z, valid = self.build_probe_grid(output_size)
        x_axis, _, z_axis = pose_axes(pose)
        points = (
            pose.position
            + local_x[..., None] * float(self.local_axis_flip[0]) * x_axis
            + local_z[..., None] * float(self.local_axis_flip[1]) * z_axis
        )
        return points.astype(np.float32), valid

    def sample_volume(self, volume, world_points, order, cval=0.0):
        flat = world_points.reshape(-1, 3)
        hom = np.concatenate([flat, np.ones((flat.shape[0], 1), dtype=np.float32)], axis=1)
        vox = (self.inv_affine @ hom.T).T[:, :3].T
        sampled = ndimage.map_coordinates(volume, vox, order=order, mode="constant", cval=cval)
        return sampled.reshape(world_points.shape[:-1])

    def extract_frame(self, pose):
        points, valid = self.world_points_for_pose(pose)
        ct = self.sample_volume(self.ct_volume, points, order=1, cval=self.ct_window[0])
        labels = self.sample_volume(self.label_volume, points, order=0, cval=0).astype(np.int16)
        labels = np.where(valid, labels, 0).astype(np.int16)
        lo, hi = self.ct_window
        ct_u8 = (np.clip((ct - lo) / max(hi - lo, 1e-3), 0.0, 1.0) * 255.0).astype(np.uint8)
        ct_u8 = np.where(valid, ct_u8, 0).astype(np.uint8)
        label_rgba = label_to_rgba(labels)
        active_scanlines = self.display_scanline_active_mask(pose)
        masked_label_rgba = self.apply_scanline_black_mask(label_rgba, active_scanlines)
        return ct_u8, labels, label_rgba, masked_label_rgba, active_scanlines

    def observable_proxy(self, pose, label_img=None):
        """Raw-LabelMap proxy with first bone/internal-air acoustic shadow.

        Contact and Exterior-Air are reported as diagnostics, but they do not
        mask pixels in this display proxy.
        """
        from ct_nav_state import CTViewStateBuilder
        from ct_observability import contact_observability_for_pose

        if label_img is None:
            points, fan_valid = self.world_points_for_pose(pose)
            labels = self.sample_volume(self.label_volume, points, order=0, cval=0).astype(np.int16)
            labels = np.where(fan_valid, labels, 0).astype(np.int16)
        else:
            labels = np.asarray(label_img, dtype=np.int16)
            _local_x, _local_z, fan_valid = self.build_probe_grid(self.output_size)
        observability = contact_observability_for_pose(self, pose)
        local_x, local_z, grid_valid = self.build_probe_grid(self.output_size)
        scanline_indices, scanline_valid = self.observable_proxy_ray_indices(self.output_size)
        if str(self.cfg.get("probe", {}).get("type", "")).lower() == "curvilinear":
            radius = float(self.cfg["probe"]["radius"])
            ray_depth_mm = np.sqrt(local_x * local_x + (local_z + radius) ** 2) - radius
        else:
            ray_depth_mm = local_z
        shadow_builder = CTViewStateBuilder()
        # The current UI proxy is explicitly a bone-shadow view.  Air/contact
        # remain diagnostics rather than pixel-level occluders.
        shadow_builder.config["occluder_labels"] = [14]
        shadow = shadow_builder.acoustic_shadow_mask(
            labels,
            scanline_indices=scanline_indices,
            ray_depth_mm=ray_depth_mm,
            valid_mask=(
                np.asarray(grid_valid, dtype=bool) & np.asarray(scanline_valid, dtype=bool)
            ),
        )
        # Keep the semantic bone label visible while masking deeper anatomy.
        # Skin before the first bone hit remains visible as well.
        shadow[labels == 14] = False
        observable = np.where(shadow, 0, labels).astype(np.int16, copy=False)
        rgba = label_to_rgba(observable)
        invalid = (observable == 0) | (~np.asarray(fan_valid, dtype=bool))
        rgba[invalid] = [0, 0, 0, 255]
        tissue_pixels = int(np.count_nonzero(labels))
        return rgba, {
            "definition": (
                "Raw CT LabelMap proxy with Bones and superficial Skin "
                "visible while deeper anatomy is shadowed; "
                "Air/contact/Exterior-Air are diagnostics"
            ),
            "contact_ratio": float(observability["stats"].get("contact_ratio", 0.0)),
            "labelmap_tissue_area_px": tissue_pixels,
            "shadow_area_px": int(np.count_nonzero(shadow)),
            "shadow_ratio": float(np.count_nonzero(shadow) / max(tissue_pixels, 1)),
            "observable_label_area_px": int(np.count_nonzero(observable)),
        }

    def apply_scanline_black_mask(self, rgba, active_scanlines):
        out = np.asarray(rgba, dtype=np.uint8).copy()
        if not bool(self.cfg.get("display_scanline_gate", {}).get("enabled", True)):
            return out
        scanline_idx, valid = self.display_scanline_indices(self.output_size)
        if active_scanlines.size == 0 or scanline_idx.shape != out.shape[:2]:
            out[~valid] = [0, 0, 0, 255]
            return out
        active_pixels = active_scanlines[scanline_idx]
        masked_pixels = valid & (~active_pixels)
        out[masked_pixels] = [0, 0, 0, 255]
        out[~valid] = [0, 0, 0, 255]
        return out

    def contact_local_grid(self):
        probe = self.cfg["probe"]
        num_lines = int(probe["num_elements_x"])
        depth_mm = float(self.cfg["mode_2"]["contact_depth_mm"])
        depth_samples = max(4, int(np.ceil(depth_mm * 6.0)) + 1)
        depths = np.linspace(0.0, depth_mm, depth_samples, dtype=np.float32)[:, None]
        theta = np.linspace(
            -np.deg2rad(float(probe["sector_angle"])) * 0.5,
            np.deg2rad(float(probe["sector_angle"])) * 0.5,
            num_lines,
            dtype=np.float32,
        )[None, :]
        radius = float(probe["radius"])
        ray_radius = radius + depths
        local_x = ray_radius * np.sin(theta)
        local_z = ray_radius * np.cos(theta) - radius
        return local_x.astype(np.float32), local_z.astype(np.float32)

    def scanline_surface_local_grid(self):
        probe = self.cfg["probe"]
        gate = self.cfg.get("display_scanline_gate", {})
        num_lines = int(probe["num_elements_x"])
        depth_mm = max(
            float(gate.get("probe_contact_depth_mm", 1.0)),
            float(gate.get("probe_scanline_surface_search_depth_mm", 3.0)),
        )
        if num_lines <= 0 or depth_mm <= 0.0:
            empty = np.zeros((0, 0), dtype=np.float32)
            return empty, empty, empty
        depth_samples = max(4, int(np.ceil(depth_mm * 6.0)) + 1)
        depths = np.linspace(0.0, depth_mm, depth_samples, dtype=np.float32)[:, None]
        ray_depths = np.broadcast_to(depths, (depth_samples, num_lines)).copy()
        theta = np.linspace(
            -np.deg2rad(float(probe["sector_angle"])) * 0.5,
            np.deg2rad(float(probe["sector_angle"])) * 0.5,
            num_lines,
            dtype=np.float32,
        )[None, :]
        radius = float(probe["radius"])
        ray_radius = radius + depths
        local_x = ray_radius * np.sin(theta)
        local_z = ray_radius * np.cos(theta) - radius
        return local_x.astype(np.float32), local_z.astype(np.float32), ray_depths.astype(np.float32)

    def scanline_contact_mask(self, pose):
        local_x, local_z = self.contact_local_grid()
        x_axis, _, z_axis = pose_axes(pose)
        points = pose.position + local_x[..., None] * x_axis + local_z[..., None] * z_axis
        sampled = self.sample_volume(
            self.label_volume, points.astype(np.float32), order=0, cval=0
        ).astype(np.int16)
        fractions = np.mean(sampled == self.skin_label, axis=0)
        return fractions >= 0.10

    def display_scanline_active_mask(self, pose):
        gate = self.cfg.get("display_scanline_gate", {})
        num_lines = int(self.cfg["probe"]["num_elements_x"])
        if not bool(gate.get("enabled", True)):
            return np.ones((num_lines,), dtype=bool)
        if (
            str(gate.get("probe_scanline_contact_mode", "top_surface_only")).strip().lower()
            != "top_surface_only"
        ):
            return self.scanline_contact_mask(pose)

        local_x, local_z, ray_depths = self.scanline_surface_local_grid()
        if local_x.size == 0:
            return np.zeros((num_lines,), dtype=bool)
        x_axis, _, z_axis = pose_axes(pose)
        points = (
            pose.position
            + local_x[..., None] * float(self.local_axis_flip[0]) * x_axis
            + local_z[..., None] * float(self.local_axis_flip[1]) * z_axis
        )
        sampled_exterior = self.sample_volume(
            self.exterior_background, points.astype(np.float32), order=0, cval=1
        ).astype(bool)
        surface_depths = (
            ray_depths[:, 0]
            if ray_depths.ndim == 2 and ray_depths.shape[1] > 0
            else np.array([0.0], dtype=np.float32)
        )
        surface_band_rows = surface_depths <= float(gate.get("surface_band_depth_mm", 0.25))
        if not np.any(surface_band_rows):
            surface_band_rows = np.zeros_like(surface_depths, dtype=bool)
            surface_band_rows[0] = True
        surface_exterior = np.any(sampled_exterior[surface_band_rows, :], axis=0)
        raw_mask = ~surface_exterior
        return regularize_scanline_mask(
            raw_mask,
            int(gate.get("probe_scanline_max_gap_lines", 2)),
            int(gate.get("probe_scanline_min_active_run", 3)),
        )

    def center_contact_fraction(self, pose):
        mask = self.scanline_contact_mask(pose)
        if mask.size == 0:
            return 0.0
        center = mask[mask.size // 4 : 3 * mask.size // 4]
        return (
            float(np.mean(center.astype(np.float32)))
            if center.size
            else float(np.mean(mask.astype(np.float32)))
        )

    def find_skin_radial_offset(self, position, radial_dir):
        m2 = self.cfg["mode_2"]
        search = float(m2["radial_search_range_mm"])
        step = float(m2["radial_search_step_mm"])
        offsets = np.arange(-search, search + step * 0.5, step, dtype=np.float32)
        points = (
            np.asarray(position, dtype=np.float32)[None, :]
            + offsets[:, None] * np.asarray(radial_dir, dtype=np.float32)[None, :]
        )
        labels = (
            self.sample_volume(self.label_volume, points.reshape(-1, 1, 3), order=0, cval=0)
            .reshape(-1)
            .astype(np.int16)
        )
        hits = np.flatnonzero(labels == self.skin_label)
        if hits.size == 0:
            return None
        return float(offsets[hits[np.argmin(np.abs(offsets[hits]))]])

    def sample_status(self, sample):
        position, radial_dir, axis_point, radius = self.sample_frame_geometry(sample)
        if position is None:
            return None
        theta_zero_radius = self.surface_radius(float(sample["axial_d_mm"]), 0.0)
        theta_zero_dir = normalize(self.shell["basis_u_world"])
        theta_zero_position = (
            axis_point + theta_zero_dir * np.float32(theta_zero_radius)
            if theta_zero_radius
            else axis_point
        )
        return {
            "d_mm": float(sample["axial_d_mm"]),
            "theta_rad": float(sample["theta_rad"]),
            "theta_deg": float(np.rad2deg(sample["theta_rad"])),
            "r_mm": float(radius),
            "axis_point_world": axis_point.tolist(),
            "position_world": position.tolist(),
            "radial_dir_world": radial_dir.tolist(),
            "probe_forward_world": (-radial_dir).tolist(),
            "theta_zero_dir_world": theta_zero_dir.tolist(),
            "theta_zero_position_world": theta_zero_position.tolist(),
        }

    def label_point_cloud(self, max_points=45000):
        labels = [self.skin_label, 4, 14, 2, 7, 3, 1, 6]
        # labels = [self.skin_label, 2, 4, 7, 12]
        if not labels:
            return {"points": [], "labels": []}
        per_label = max(600, max_points // len(labels))
        points, values = [], []
        for label in labels:
            pts = self.build_label_points(label, per_label)
            if pts.size == 0:
                continue
            points.extend(pts.tolist())
            values.extend([int(label)] * pts.shape[0])
        return {"points": points, "labels": values}

    def ct_corners(self):
        sx, sy, sz = self.ct_volume.shape
        corners = np.array(
            [
                [0, 0, 0],
                [sx - 1, 0, 0],
                [0, sy - 1, 0],
                [0, 0, sz - 1],
                [sx - 1, sy - 1, 0],
                [sx - 1, 0, sz - 1],
                [0, sy - 1, sz - 1],
                [sx - 1, sy - 1, sz - 1],
            ],
            dtype=np.float32,
        )
        return self.ijk_to_world(corners).tolist()

    def meta(self):
        d_values = np.asarray([s["axial_d_mm"] for s in self.samples], dtype=np.float32)
        theta_values = np.asarray([s["theta_rad"] for s in self.samples], dtype=np.float32)
        r_values = np.asarray(
            [self.surface_radius(s["axial_d_mm"], s["theta_rad"]) or np.nan for s in self.samples],
            dtype=np.float32,
        )
        payload = {
            "case_index": self.case_index,
            "base_pose_count": len(self.poses),
            "total_variant_count": len(self.variant_poses[0]) if self.variant_poses else 1,
            "random_rotation_count": max(
                (len(self.variant_poses[0]) if self.variant_poses else 1) - 1, 0
            ),
            "frequency_count": 1,
            "frequencies_mhz": [0.0],
            "variant_labels": [
                {"index": idx, "name": "Base pose" if idx == 0 else f"Local rotation {idx}"}
                for idx in range(len(self.variant_poses[0]) if self.variant_poses else 1)
            ],
            "trajectory_points": [p.position.tolist() for p in self.poses],
            "output_size": list(self.output_size),
            "probe_type": "curvilinear_ct_labelmap",
            "probe_geometry": {
                "type": str(self.cfg["probe"]["type"]),
                "sector_angle_deg": float(self.cfg["probe"]["sector_angle"]),
                "radius_mm": float(self.cfg["probe"]["radius"]),
                "imaging_depth_mm": float(self.t_far_mm),
                "scanline_count": int(self.cfg["probe"]["num_elements_x"]),
            },
            "auto_scan_mode": "mode_2_ct_labelmap",
            "ct_shape": list(self.ct_volume.shape),
            "labelmap_shape": list(self.label_volume.shape),
            "ct_path": self.ct_path,
            "label_path": self.label_path,
            "mode_2_ranges": {
                "d_min_mm": float(np.nanmin(d_values)),
                "d_max_mm": float(np.nanmax(d_values)),
                "theta_min_deg": float(np.rad2deg(np.nanmin(theta_values))),
                "theta_max_deg": float(np.rad2deg(np.nanmax(theta_values))),
                "r_min_mm": float(np.nanmin(r_values)),
                "r_max_mm": float(np.nanmax(r_values)),
            },
            "label_palette": {str(k): list(v) for k, v in LABEL_PALETTE.items()},
            "label_name_lut": {str(k): v for k, v in LABEL_NAME_LUT.items()},
            "shell_geometry": {
                "center": self.shell["center"].tolist(),
                "axis_world": self.shell["axis_world"].tolist(),
                "basis_u_world": self.shell["basis_u_world"].tolist(),
                "basis_v_world": self.shell["basis_v_world"].tolist(),
                "axis_half_length_mm": float(self.shell["axis_half_length_mm"]),
                "theta_limit_deg": float(np.rad2deg(self.shell["theta_limit_rad"])),
                "point_count": int(self.shell["point_count"]),
            },
            "keyboard": dict(self.cfg["keyboard"]),
            "random_local_rotation_per_pose": dict(self.cfg["random_local_rotation_per_pose"]),
        }
        if self.cfg.get("body_frame"):
            payload["body_frame"] = dict(self.cfg["body_frame"])
            payload["body_frame_source"] = self.cfg.get("body_frame_source", "")
        if hasattr(self, "trajectory_segments"):
            payload["trajectory_segments"] = self.trajectory_segments
        if hasattr(self, "outer_skin_review_stats"):
            payload["outer_skin_review"] = self.outer_skin_review_stats
        if hasattr(self, "source_trajectory_points"):
            payload["source_trajectory_points"] = self.source_trajectory_points
            payload["source_trajectory_segments"] = getattr(
                self,
                "source_trajectory_segments",
                [self.source_trajectory_points],
            )
        return payload


def visible_labels(label_img):
    out = []
    for label in np.unique(label_img).tolist():
        label = int(label)
        if label == 0:
            continue
        out.append(
            {
                "label": label,
                "name": LABEL_NAME_LUT.get(label, "Unknown"),
                "color": list(label_color(label)),
            }
        )
    return out
