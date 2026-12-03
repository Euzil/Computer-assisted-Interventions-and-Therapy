#!/usr/bin/env python3
"""Build the indexed HDF5 P4-v2 joint future-SG/future-pose dataset."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np
from scipy.spatial.transform import Rotation


from sonograph.data.graph import (
    NODE_FIELDS,
    PAIR_FIELDS,
    graph_arrays,
    node_values,
    pair_values,
)
from sonograph.utils import read_json as read, sha256, write_json

H = 10
K = 10


@dataclass
class Stats:
    size: int
    count: int = 0

    def __post_init__(self):
        self.total = np.zeros(self.size, dtype=np.float64)
        self.square = np.zeros(self.size, dtype=np.float64)
        self.minimum = np.full(self.size, np.inf, dtype=np.float64)
        self.maximum = np.full(self.size, -np.inf, dtype=np.float64)

    def add(self, rows: Iterable) -> None:
        values = np.asarray(
            list(rows) if not isinstance(rows, np.ndarray) else rows, dtype=np.float64
        )
        if values.size == 0:
            return
        values = values.reshape(-1, self.size)
        if not np.isfinite(values).all():
            raise ValueError("normalization input contains NaN/Inf")
        self.count += int(values.shape[0])
        self.total += values.sum(axis=0)
        self.square += np.square(values).sum(axis=0)
        self.minimum = np.minimum(self.minimum, values.min(axis=0))
        self.maximum = np.maximum(self.maximum, values.max(axis=0))

    def payload(self, fields: tuple[str, ...]) -> dict[str, Any]:
        mean = self.total / max(self.count, 1)
        variance = np.maximum(self.square / max(self.count, 1) - np.square(mean), 0.0)
        std = np.sqrt(variance)
        std_safe = np.where(std < 1.0e-8, 1.0, std)
        return {
            "fields": list(fields),
            "count": self.count,
            "mean": mean.tolist(),
            "std": std.tolist(),
            "std_safe": std_safe.tolist(),
            "min": (self.minimum if self.count else np.zeros(self.size)).tolist(),
            "max": (self.maximum if self.count else np.zeros(self.size)).tolist(),
        }


def rotation_6d(matrix: np.ndarray) -> np.ndarray:
    return np.concatenate((matrix[:3, 0], matrix[:3, 1])).astype(np.float32)


def pose_derived(matrix: np.ndarray) -> np.ndarray:
    return np.concatenate((matrix[:3, 3], rotation_6d(matrix))).astype(np.float32)


def compressed(group: h5py.Group, name: str, shape: tuple[int, ...], dtype, fillvalue=0):
    if 0 in shape:
        return group.create_dataset(name, shape=shape, dtype=dtype, fillvalue=fillvalue)
    chunks = (min(shape[0], 256), *shape[1:]) if shape else None
    return group.create_dataset(
        name,
        shape=shape,
        dtype=dtype,
        chunks=chunks,
        compression="lzf",
        fillvalue=fillvalue,
    )


def validate_graph(graph):
    nodes = graph.get("nodes", [])
    ids = [str(node["node_id"]) for node in nodes]
    if len(ids) != len(set(ids)):
        raise ValueError("Graph node IDs must be unique")
    for node in nodes:
        values = np.asarray(node_values(node))
        if values.shape != (8,) or not np.isfinite(values).all():
            raise ValueError("Graph node features must be eight finite values")
    for row in graph.get("triplets", []) + graph.get("pair_features", []):
        if str(row["subject"]) not in ids or str(row["object"]) not in ids:
            raise ValueError("Graph relation references an absent node")
    for pair in graph.get("pair_features", []):
        if not np.isfinite(pair_values(pair)).all():
            raise ValueError("Graph pair features must be finite")


def _transform(value):
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("Pose/action must be a finite 4x4 transform")
    rotation = matrix[:3, :3]
    if (
        not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-5, rtol=0)
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4, rtol=0)
        or not np.isclose(np.linalg.det(rotation), 1, atol=1e-4, rtol=0)
    ):
        raise ValueError("Pose/action must be an SE(3) transform")
    return matrix


def validate_trajectory(trajectory, path, case, goal_ids):
    frames = trajectory["frames"]
    if len(frames) < 2:
        raise ValueError(f"Trajectory needs at least two frames: {path}")
    if trajectory["trajectory_id"] != path.stem:
        raise ValueError(f"trajectory_id must match the JSON filename: {path}")
    if trajectory["terminal_goal_id"] not in goal_ids:
        raise ValueError(f"Unknown terminal_goal_id in {path}")
    if len(path.stem.encode()) > 128 or len(f"{case}__{path.stem}__t{len(frames)}".encode()) > 160:
        raise ValueError(f"Trajectory/sample ID exceeds its cache field: {path}")
    poses = [_transform(frame["pose_body_T"]) for frame in frames]
    for index, frame in enumerate(frames):
        has_next = index < len(frames) - 1
        if frame["frame_idx"] != index or bool(frame["has_next_action"]) != has_next:
            raise ValueError(f"Inconsistent frame index or has_next_action in {path}")
        if not has_next:
            continue
        action = _transform(frame["delta_next_T"])
        vector = np.r_[frame["delta_translation_local_mm"], frame["delta_rotvec_local_rad"]]
        if vector.shape != (6,) or not np.isfinite(vector).all():
            raise ValueError(f"Action vector must contain six finite values: {path}")
        reconstructed = poses[index] @ action
        translation_error = np.linalg.norm(reconstructed[:3, 3] - poses[index + 1][:3, 3])
        rotation_error = np.degrees(
            Rotation.from_matrix(reconstructed[:3, :3].T @ poses[index + 1][:3, :3]).magnitude()
        )
        if translation_error >= 1e-5 or rotation_error >= 1e-4:
            raise ValueError(f"Action does not reconstruct the next pose: {path}, frame {index}")
        if not np.allclose(vector[:3], action[:3, 3], atol=1e-5, rtol=0) or not np.allclose(
            Rotation.from_rotvec(vector[3:]).as_matrix(), action[:3, :3], atol=1e-5, rtol=0
        ):
            raise ValueError(f"Action vector and delta_next_T disagree: {path}, frame {index}")


def scan(source: Path, manifest: dict[str, Any]):
    node_ids, relations = set(), set()
    n_observed = emax = pmax = mmax = 0
    split_counts = {
        split: {"case_count": 0, "trajectory_count": 0, "waypoint_count": 0, "sample_count": 0}
        for split in ("train", "test")
    }
    stats = {
        "node": Stats(8),
        "pair": Stats(4),
        "pose": Stats(3),
        "action_t": Stats(3),
        "action_r": Stats(3),
    }
    nan_inf = 0
    case_paths: dict[str, list[Path]] = {}
    for case_row in manifest["cases"]:
        case = case_row["case_id"]
        split = "test" if case in manifest["test_cases"] else "train"
        paths = sorted((source / "trajectories" / case).glob("*.json"))
        if not paths:
            raise ValueError(f"No trajectory JSON files for case {case}")
        case_paths[case] = paths
        split_counts[split]["case_count"] += 1
        split_counts[split]["trajectory_count"] += len(paths)
        goals = read(source / "goal_sg_sets" / f"{case}.json")["goals"]
        goal_ids = [row["goal_id"] for row in goals]
        if not goal_ids or len(goal_ids) != len(set(goal_ids)):
            raise ValueError(f"Case {case} needs nonempty, unique goal IDs")
        for goal_id in goal_ids:
            if len(goal_id.encode()) > 128:
                raise ValueError("Goal ID exceeds the 128-byte cache field")
        mmax = max(mmax, len(goals))
        all_graphs: list[tuple[dict[str, Any], bool]] = []
        for path in paths:
            trajectory = read(path)
            validate_trajectory(trajectory, path, case, goal_ids)
            frames = trajectory["frames"]
            split_counts[split]["waypoint_count"] += len(frames)
            split_counts[split]["sample_count"] += max(len(frames) - 1, 0)
            for frame in frames:
                graph = frame["observable_graph"]
                all_graphs.append((graph, True))
                pose = np.asarray(frame["pose_body_T"], dtype=np.float64)
                nan_inf += int(pose.size - np.count_nonzero(np.isfinite(pose)))
                if split == "train":
                    stats["pose"].add(pose[:3, 3].reshape(1, 3))
                if frame["has_next_action"]:
                    action_t = np.asarray(frame["delta_translation_local_mm"], dtype=np.float64)
                    action_r = np.asarray(frame["delta_rotvec_local_rad"], dtype=np.float64)
                    nan_inf += int(action_t.size - np.count_nonzero(np.isfinite(action_t)))
                    nan_inf += int(action_r.size - np.count_nonzero(np.isfinite(action_r)))
                    if split == "train":
                        stats["action_t"].add(action_t.reshape(1, 3))
                        stats["action_r"].add(action_r.reshape(1, 3))
        all_graphs.extend((goal["observable_graph"], False) for goal in goals)
        for graph, is_trajectory_frame in all_graphs:
            validate_graph(graph)
            nodes = graph.get("nodes", [])
            triplets = graph.get("triplets", [])
            pairs = graph.get("pair_features", [])
            n_observed = max(n_observed, len(nodes))
            emax = max(emax, len(triplets))
            pmax = max(pmax, len(pairs))
            node_ids.update(str(row["node_id"]) for row in nodes)
            relations.update(str(row["predicate"]) for row in triplets)
            for row in nodes:
                values = np.asarray(node_values(row), dtype=np.float64)
                nan_inf += int(values.size - np.count_nonzero(np.isfinite(values)))
                if split == "train" and is_trajectory_frame:
                    stats["node"].add(values.reshape(1, 8))
            for row in pairs:
                values = np.asarray(pair_values(row), dtype=np.float64)
                nan_inf += int(values.size - np.count_nonzero(np.isfinite(values)))
                if split == "train" and is_trajectory_frame:
                    stats["pair"].add(values.reshape(1, 4))
    node_list = sorted(node_ids)
    relation_list = sorted(relations)
    return {
        "node_vocab": node_list,
        "relation_vocab": relation_list,
        "nmax": len(node_list),
        "n_observed_max": n_observed,
        "emax": emax,
        "pmax": pmax,
        "mmax": mmax,
        "split_counts": split_counts,
        "stats": stats,
        "nan_inf": nan_inf,
        "case_paths": case_paths,
    }


def build_split(
    split: str,
    cases: list[str],
    source: Path,
    output: Path,
    schema: dict[str, Any],
    case_paths: dict[str, list[Path]],
    index_stream,
) -> dict[str, Any]:
    node_vocab = {value: index for index, value in enumerate(schema["node_vocabulary"])}
    relation_vocab = {value: index for index, value in enumerate(schema["relation_vocabulary"])}
    nmax, emax, pmax, mmax = (
        schema[k] for k in ("max_node_slots", "max_triplets", "max_pairs", "max_goal_count")
    )
    trajectories = [(case, path) for case in cases for path in case_paths[case]]
    frame_total = sum(len(read(path)["frames"]) for _, path in trajectories)
    sample_total = frame_total - len(trajectories)
    cache_path = output / "cache" / f"{split}.h5"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(".h5.tmp")
    if temporary.exists():
        temporary.unlink()
    audits = {
        "history_mask_mismatch": 0,
        "future_mask_mismatch": 0,
        "cross_trajectory_window": 0,
        "sg_pose_frame_mismatch": 0,
        "future_sg_pose_mismatch": 0,
        "action_alignment_translation_max_mm": 0.0,
        "action_alignment_rotation_max_deg": 0.0,
        "nan_inf_count": 0,
        "goal_mask_mismatch": 0,
        "empty_goal_sets": 0,
    }
    with h5py.File(temporary, "w") as h5:
        h5.attrs.update(
            {
                "schema": "p4v2_indexed_temporal_cache_v1",
                "split": split,
                "history_length": H,
                "future_horizon": K,
            }
        )
        frames_group = h5.create_group("frames")
        frame_datasets = {
            "pose_body_T": compressed(frames_group, "pose_body_T", (frame_total, 4, 4), "f8"),
            "pose_translation_rotation6d": compressed(
                frames_group, "pose_translation_rotation6d", (frame_total, 9), "f4"
            ),
            "node_features": compressed(
                frames_group, "node_features", (frame_total, nmax, 8), "f4"
            ),
            "node_ids": compressed(frames_group, "node_ids", (frame_total, nmax), "i2", -1),
            "node_labels": compressed(frames_group, "node_labels", (frame_total, nmax), "i2", -1),
            "node_valid_mask": compressed(
                frames_group, "node_valid_mask", (frame_total, nmax), "u1"
            ),
            "triplet_index": compressed(
                frames_group, "triplet_index", (frame_total, emax, 2), "i2", -1
            ),
            "relation_type": compressed(
                frames_group, "relation_type", (frame_total, emax), "i2", -1
            ),
            "triplet_valid_mask": compressed(
                frames_group, "triplet_valid_mask", (frame_total, emax), "u1"
            ),
            "pair_index": compressed(frames_group, "pair_index", (frame_total, pmax, 2), "i2", -1),
            "pair_features": compressed(
                frames_group, "pair_features", (frame_total, pmax, 4), "f4"
            ),
            "pair_valid_mask": compressed(
                frames_group, "pair_valid_mask", (frame_total, pmax), "u1"
            ),
            "trajectory_index": compressed(
                frames_group, "trajectory_index", (frame_total,), "i4", -1
            ),
            "frame_idx": compressed(frames_group, "frame_idx", (frame_total,), "i4", -1),
        }
        sample_group = h5.create_group("samples")
        sample_datasets = {
            "case_index": compressed(sample_group, "case_index", (sample_total,), "i2", -1),
            "trajectory_index": compressed(
                sample_group, "trajectory_index", (sample_total,), "i4", -1
            ),
            "frame_idx": compressed(sample_group, "frame_idx", (sample_total,), "i4", -1),
            "history_frame_index": compressed(
                sample_group, "history_frame_index", (sample_total, H), "i8", -1
            ),
            "history_valid_mask": compressed(
                sample_group, "history_valid_mask", (sample_total, H), "u1"
            ),
            "future_frame_index": compressed(
                sample_group, "future_frame_index", (sample_total, K), "i8", -1
            ),
            "future_valid_mask": compressed(
                sample_group, "future_valid_mask", (sample_total, K), "u1"
            ),
            "condition_action_delta_T": compressed(
                sample_group, "condition_action_delta_T", (sample_total, 4, 4), "f8"
            ),
            "condition_action_vector": compressed(
                sample_group, "condition_action_vector", (sample_total, 6), "f4"
            ),
            "future_relative_pose_T": compressed(
                sample_group, "future_relative_pose_T", (sample_total, K, 4, 4), "f8"
            ),
            "terminal_goal_index": compressed(
                sample_group, "terminal_goal_index", (sample_total,), "i2", -1
            ),
        }
        sample_group.create_dataset("sample_id", shape=(sample_total,), dtype="S160")
        trajectory_ids = [path.stem for _, path in trajectories]
        h5.create_dataset("trajectory_ids", data=np.asarray(trajectory_ids, dtype="S128"))
        h5.create_dataset("case_ids", data=np.asarray(cases, dtype="S5"))
        goals_group = h5.create_group("goals")
        goal_shapes = {
            "node_features": (len(cases), mmax, nmax, 8),
            "node_ids": (len(cases), mmax, nmax),
            "node_labels": (len(cases), mmax, nmax),
            "node_valid_mask": (len(cases), mmax, nmax),
            "triplet_index": (len(cases), mmax, emax, 2),
            "relation_type": (len(cases), mmax, emax),
            "triplet_valid_mask": (len(cases), mmax, emax),
            "pair_index": (len(cases), mmax, pmax, 2),
            "pair_features": (len(cases), mmax, pmax, 4),
            "pair_valid_mask": (len(cases), mmax, pmax),
            "goal_sg_valid_mask": (len(cases), mmax),
        }
        goal_dtypes = {
            "node_features": "f4",
            "node_ids": "i2",
            "node_labels": "i2",
            "node_valid_mask": "u1",
            "triplet_index": "i2",
            "relation_type": "i2",
            "triplet_valid_mask": "u1",
            "pair_index": "i2",
            "pair_features": "f4",
            "pair_valid_mask": "u1",
            "goal_sg_valid_mask": "u1",
        }
        goal_fill = {
            "node_ids": -1,
            "node_labels": -1,
            "triplet_index": -1,
            "relation_type": -1,
            "pair_index": -1,
        }
        goal_datasets = {
            name: compressed(goals_group, name, shape, goal_dtypes[name], goal_fill.get(name, 0))
            for name, shape in goal_shapes.items()
        }
        goals_group.create_dataset("goal_ids", shape=(len(cases), mmax), dtype="S128")
        goal_id_maps = {}
        for case_index, case in enumerate(cases):
            goals = read(source / "goal_sg_sets" / f"{case}.json")["goals"]
            if not goals:
                audits["empty_goal_sets"] += 1
            goal_id_maps[case] = {row["goal_id"]: i for i, row in enumerate(goals)}
            for goal_index, goal in enumerate(goals):
                arrays = graph_arrays(
                    goal["observable_graph"], node_vocab, relation_vocab, nmax, emax, pmax
                )
                for name, values in arrays.items():
                    goal_datasets[name][case_index, goal_index] = values
                goal_datasets["goal_sg_valid_mask"][case_index, goal_index] = 1
                goals_group["goal_ids"][case_index, goal_index] = goal["goal_id"].encode()
            expected = np.r_[
                np.ones(len(goals), dtype=np.uint8), np.zeros(mmax - len(goals), dtype=np.uint8)
            ]
            audits["goal_mask_mismatch"] += int(
                not np.array_equal(goal_datasets["goal_sg_valid_mask"][case_index], expected)
            )
        frame_cursor = sample_cursor = 0
        for trajectory_index, (case, path) in enumerate(trajectories):
            trajectory = read(path)
            frames = trajectory["frames"]
            start = frame_cursor
            for local_index, frame in enumerate(frames):
                global_index = frame_cursor + local_index
                if int(frame["frame_idx"]) != local_index:
                    audits["sg_pose_frame_mismatch"] += 1
                pose = np.asarray(frame["pose_body_T"], dtype=np.float64)
                arrays = graph_arrays(
                    frame["observable_graph"], node_vocab, relation_vocab, nmax, emax, pmax
                )
                frame_datasets["pose_body_T"][global_index] = pose
                frame_datasets["pose_translation_rotation6d"][global_index] = pose_derived(pose)
                for name, values in arrays.items():
                    frame_datasets[name][global_index] = values
                frame_datasets["trajectory_index"][global_index] = trajectory_index
                frame_datasets["frame_idx"][global_index] = local_index
            for t in range(len(frames) - 1):
                sample_id = f"{case}__{trajectory['trajectory_id']}__t{t}"
                h_indices = list(range(max(0, t - H + 1), t + 1))
                f_indices = list(range(t + 1, min(len(frames), t + K + 1)))
                history = np.full(H, -1, dtype=np.int64)
                history[-len(h_indices) :] = np.asarray(h_indices) + start
                future = np.full(K, -1, dtype=np.int64)
                future[: len(f_indices)] = np.asarray(f_indices) + start
                hmask = history >= 0
                fmask = future >= 0
                audits["history_mask_mismatch"] += int(
                    not np.array_equal(
                        hmask,
                        np.r_[
                            np.zeros(H - len(h_indices), dtype=bool),
                            np.ones(len(h_indices), dtype=bool),
                        ],
                    )
                )
                audits["future_mask_mismatch"] += int(
                    not np.array_equal(
                        fmask,
                        np.r_[
                            np.ones(len(f_indices), dtype=bool),
                            np.zeros(K - len(f_indices), dtype=bool),
                        ],
                    )
                )
                valid_indices = np.r_[history[hmask], future[fmask]]
                audits["cross_trajectory_window"] += int(
                    np.any(frame_datasets["trajectory_index"][valid_indices] != trajectory_index)
                )
                frame = frames[t]
                action = np.asarray(frame["delta_next_T"], dtype=np.float64)
                current_pose = np.asarray(frame["pose_body_T"], dtype=np.float64)
                next_pose = np.asarray(frames[t + 1]["pose_body_T"], dtype=np.float64)
                reconstructed = current_pose @ action
                terr = float(np.linalg.norm(reconstructed[:3, 3] - next_pose[:3, 3]))
                relative_rotation = reconstructed[:3, :3].T @ next_pose[:3, :3]
                rerr = float(np.degrees(Rotation.from_matrix(relative_rotation).magnitude()))
                audits["action_alignment_translation_max_mm"] = max(
                    audits["action_alignment_translation_max_mm"], terr
                )
                audits["action_alignment_rotation_max_deg"] = max(
                    audits["action_alignment_rotation_max_deg"], rerr
                )
                relative = np.zeros((K, 4, 4), dtype=np.float64)
                inv_current = np.linalg.inv(current_pose)
                for k_index, frame_local in enumerate(f_indices):
                    relative[k_index] = inv_current @ np.asarray(
                        frames[frame_local]["pose_body_T"], dtype=np.float64
                    )
                    audits["future_sg_pose_mismatch"] += int(
                        frames[frame_local]["frame_idx"] != frame_local
                    )
                sample_datasets["case_index"][sample_cursor] = cases.index(case)
                sample_datasets["trajectory_index"][sample_cursor] = trajectory_index
                sample_datasets["frame_idx"][sample_cursor] = t
                sample_datasets["history_frame_index"][sample_cursor] = history
                sample_datasets["history_valid_mask"][sample_cursor] = hmask
                sample_datasets["future_frame_index"][sample_cursor] = future
                sample_datasets["future_valid_mask"][sample_cursor] = fmask
                sample_datasets["condition_action_delta_T"][sample_cursor] = action
                sample_datasets["condition_action_vector"][sample_cursor] = np.r_[
                    frame["delta_translation_local_mm"], frame["delta_rotvec_local_rad"]
                ]
                sample_datasets["future_relative_pose_T"][sample_cursor] = relative
                sample_datasets["terminal_goal_index"][sample_cursor] = goal_id_maps[case][
                    trajectory["terminal_goal_id"]
                ]
                sample_group["sample_id"][sample_cursor] = sample_id.encode()
                index_stream.write(
                    json.dumps(
                        {
                            "sample_id": sample_id,
                            "split": split,
                            "case_id": case,
                            "trajectory_id": trajectory["trajectory_id"],
                            "frame_idx": t,
                            "history_valid_length": len(h_indices),
                            "future_valid_length": len(f_indices),
                            "cache": f"cache/{split}.h5",
                            "row": sample_cursor,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                sample_cursor += 1
            frame_cursor += len(frames)
        if frame_cursor != frame_total or sample_cursor != sample_total:
            raise RuntimeError(f"{split}: cursor mismatch")
    os.replace(temporary, cache_path)
    return {
        "split": split,
        "case_count": len(cases),
        "trajectory_count": len(trajectories),
        "waypoint_count": frame_total,
        "sample_count": sample_total,
        "cache": f"cache/{split}.h5",
        "cache_sha256": sha256(cache_path),
        "audits": audits,
    }


def _manifest(source, manifest_path):
    if manifest_path is None:
        candidates = [source / "manifest.json", source / "P3V2_DATASET_MANIFEST.json"]
        manifest_path = next((path for path in candidates if path.is_file()), candidates[0])
    manifest_path = Path(manifest_path).resolve()
    manifest = read(manifest_path)
    if manifest.get("status", "PASS") != "PASS" or not manifest.get("all_checks_pass", True):
        raise ValueError("Source manifest reports failed checks")
    if manifest.get("validation_cases"):
        raise ValueError("This builder supports train/test splits only")
    train_cases, test_cases = manifest["train_cases"], manifest["test_cases"]
    cases = train_cases + test_cases
    if not train_cases or not test_cases:
        raise ValueError("Both train_cases and test_cases must be nonempty")
    if any(not isinstance(case, str) or len(case) != 5 or not case.isdigit() for case in cases):
        raise ValueError("Case IDs must be five-digit strings")
    if len(set(cases)) != len(cases):
        raise ValueError("Duplicate case IDs or train/test patient overlap")
    rows = manifest.setdefault("cases", [{"case_id": case} for case in cases])
    if len(rows) != len(cases) or {row["case_id"] for row in rows} != set(cases):
        raise ValueError("Manifest cases must match the train/test partition")
    return manifest_path, manifest


def _check_schema(schema, scanned):
    for name, observed in (
        ("node_vocabulary", "node_vocab"),
        ("relation_vocabulary", "relation_vocab"),
    ):
        vocabulary = schema[name]
        if len(vocabulary) != len(set(vocabulary)) or not set(scanned[observed]) <= set(vocabulary):
            raise ValueError(f"Schema {name} has duplicate or missing entries")
    for name, observed in (
        ("max_node_slots", "nmax"),
        ("max_triplets", "emax"),
        ("max_pairs", "pmax"),
        ("max_goal_count", "mmax"),
    ):
        if schema[name] < scanned[observed]:
            raise ValueError(
                f"Schema capacity {name} is smaller than the input; graphs are not truncated"
            )
    if schema["max_node_slots"] < len(schema["node_vocabulary"]):
        raise ValueError("Schema has fewer node slots than node IDs")
    if (
        tuple(schema["node_continuous_fields"]) != NODE_FIELDS
        or tuple(schema["pair_continuous_fields"]) != PAIR_FIELDS
    ):
        raise ValueError("Schema feature order differs from the model inputs")


def _future_statistics(cache_path):
    stats = Stats(3)
    with h5py.File(cache_path, "r") as cache:
        samples = cache["samples"]
        for start in range(0, len(samples["future_valid_mask"]), 4096):
            valid = samples["future_valid_mask"][start : start + 4096].astype(bool)
            transforms = samples["future_relative_pose_T"][start : start + 4096]
            stats.add(transforms[..., :3, 3][valid])
    return stats.payload(("dx", "dy", "dz"))


def build_dataset(source, output, *, manifest_path=None, schema_path=None):
    """Pack existing SG/action trajectories into the released H10/F10 format."""
    source, output = Path(source).resolve(), Path(output).resolve()
    if output == source or source in output.parents or output in source.parents:
        raise ValueError("Input trajectories and output dataset must use separate directories")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output is not empty: {output}")
    manifest_path, manifest = _manifest(source, manifest_path)
    source_hash_before = sha256(manifest_path)
    scanned = scan(source, manifest)
    if scanned["nan_inf"]:
        raise ValueError("Source contains nonfinite values")
    train_cases, test_cases = manifest["train_cases"], manifest["test_cases"]
    schema = {
        "schema": "p4v2_observable_graph_schema_v1",
        "version": "P4-v2.0",
        "sg_source": "clean observable_graph",
        "node_vocabulary": scanned["node_vocab"],
        "node_vocabulary_size": len(scanned["node_vocab"]),
        "node_categorical_fields": ["node_id", "label"],
        "node_continuous_fields": list(NODE_FIELDS),
        "node_continuous_dim": len(NODE_FIELDS),
        "relation_vocabulary": scanned["relation_vocab"],
        "relation_vocabulary_size": len(scanned["relation_vocab"]),
        "triplet_fields": ["subject_node_slot", "relation_type", "object_node_slot"],
        "pair_continuous_fields": list(PAIR_FIELDS),
        "pair_continuous_dim": len(PAIR_FIELDS),
        "max_node_slots": scanned["nmax"],
        "max_observed_nodes_per_graph": scanned["n_observed_max"],
        "max_triplets": scanned["emax"],
        "max_pairs": scanned["pmax"],
        "max_goal_count": scanned["mmax"],
        "pose_authoritative": "body-frame 4x4 SE(3)",
        "pose_derived": "translation_xyz_mm + rotation6d_first_two_columns",
        "action_authoritative": "4x4 local delta_next_T",
        "action_network_fields": ["dx_mm", "dy_mm", "dz_mm", "rx_rad", "ry_rad", "rz_rad"],
        "padding": {
            "continuous": 0.0,
            "pose_T": 0.0,
            "frame_index": -1,
            "node_id": -1,
            "node_label": -1,
            "triplet_index": -1,
            "relation_type": -1,
            "pair_index": -1,
        },
        "masks": [
            "history_valid_mask",
            "future_valid_mask",
            "node_valid_mask",
            "triplet_valid_mask",
            "pair_valid_mask",
            "goal_sg_valid_mask",
        ],
        "goal_pose_present_in_cache": False,
    }
    if schema_path is not None:
        schema = read(schema_path)
    _check_schema(schema, scanned)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "graph_schema.json", schema)
    stats = scanned["stats"]
    normalization = {
        "schema": "p4v2_train_only_normalization_v1",
        "computed_from_cases": train_cases,
        "excluded_test_cases": test_cases,
        "validation_cases": [],
        "train_only": True,
        "sg_statistics_source": "valid nodes/pairs from training trajectory frames; shared by history, future, and goal SG",
        "node_continuous": stats["node"].payload(NODE_FIELDS),
        "pair_continuous": stats["pair"].payload(PAIR_FIELDS),
        "pose_translation_body_mm": stats["pose"].payload(("x", "y", "z")),
        "action_translation_local_mm": stats["action_t"].payload(("dx", "dy", "dz")),
        "action_rotvec_local_rad": stats["action_r"].payload(("rx", "ry", "rz")),
    }
    index_path = output / "sample_index.jsonl"
    temporary_index = index_path.with_suffix(".jsonl.tmp")
    reports = []
    with temporary_index.open("w", encoding="utf-8") as stream:
        for split, cases in (("train", train_cases), ("test", test_cases)):
            reports.append(
                build_split(split, cases, source, output, schema, scanned["case_paths"], stream)
            )
    os.replace(temporary_index, index_path)
    normalization["future_relative_translation_mm"] = _future_statistics(output / "cache/train.h5")
    write_json(output / "normalization.json", normalization)
    combined = {
        key: max(row["audits"][key] for row in reports)
        if key.endswith(("max_mm", "max_deg"))
        else sum(row["audits"][key] for row in reports)
        for key in reports[0]["audits"]
    }
    total_samples = sum(row["sample_count"] for row in reports)
    expected_samples = sum(row["sample_count"] for row in scanned["split_counts"].values())
    source_unchanged = sha256(manifest_path) == source_hash_before
    passed = bool(
        total_samples == expected_samples
        and source_unchanged
        and all(
            value == 0 for key, value in combined.items() if not key.endswith(("max_mm", "max_deg"))
        )
        and combined["action_alignment_translation_max_mm"] < 1e-5
        and combined["action_alignment_rotation_max_deg"] < 1e-4
    )
    result = {
        "schema": "p4v2_dataset_manifest_v1",
        "builder": "sonograph.data.build_dataset",
        "status": "PASS" if passed else "FAIL",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_manifest": str(manifest_path),
        "source_sha256": source_hash_before,
        "source_unchanged": source_unchanged,
        "history_length": H,
        "future_horizon": K,
        "total_cases": len(train_cases) + len(test_cases),
        "train_cases": train_cases,
        "test_cases": test_cases,
        "validation_cases": [],
        "total_trajectories": sum(row["trajectory_count"] for row in reports),
        "total_waypoints": sum(row["waypoint_count"] for row in reports),
        "expected_samples": expected_samples,
        "total_samples": total_samples,
        "splits": {row["split"]: row for row in reports},
        "schema_manifest": "graph_schema.json",
        "normalization_manifest": "normalization.json",
        "sample_index": "sample_index.jsonl",
        "integrity_audit": combined,
        "normalization_train_only": True,
        "goal_pose_used_as_condition": False,
        "all_checks_pass": passed,
    }
    write_json(output / "manifest.json", result)
    if not passed:
        raise ValueError(f"Dataset integrity checks failed; inspect {output / 'manifest.json'}")
    return result
