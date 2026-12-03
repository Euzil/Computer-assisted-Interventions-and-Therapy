"""Inspect a new closed-loop run, its saved predictions and actual CT views."""

from __future__ import annotations

import base64
from functools import lru_cache
import io
import re
import threading
from pathlib import Path

import h5py
import numpy as np
from flask import Flask, abort, jsonify, send_file
from PIL import Image

from sonograph.engine.closed_loop import json_value
from sonograph.planning.goal_matching import GoalMatcher, NODE_NAMES, PAIRS, RELATION_NAMES
from sonograph.scene_graph.extractor import SceneGraphExtractor
from sonograph.scene_graph.observability import rgb_label
from sonograph.scene_graph.slice_sampler import DEFAULTS as SAMPLER_DEFAULTS
from sonograph.utils import load_config, read_json, resolve_path, sha256

LABELS = (1, 2, 3, 4, 6, 7, 14)
LABEL_NAMES = ("Spleen", "Kidneys", "Gallbladder", "Liver", "Vessels", "Pancreas", "Spine")
# The supplied OBJ surfaces already use the CT's world frame (millimetres).
SURFACE_FILES = {
    1: "Spleen.obj",
    2: "Kidneys.obj",
    3: "Gallbladder.obj",
    4: "Liver.obj",
    6: "Vessels.obj",
    7: "Pancreas.obj",
    13: "Skin.obj",
    14: "Bones.obj",
}
TRACE_GRAPH_KEYS = {
    "node_features": "predicted_node_features_raw",
    "node_valid_mask": "predicted_node_valid_mask",
    "pair_features": "predicted_pair_features_raw",
    "pair_valid_mask": "predicted_pair_valid_mask",
    "triplet_index": "predicted_triplet_index",
    "relation_type": "predicted_relation_type",
    "triplet_valid_mask": "predicted_triplet_valid_mask",
}


def array_graph(arrays: dict, index: int) -> dict:
    """Decode a single tensor-schema SG for display without inventing edges."""
    features = np.asarray(arrays["node_features"])[index]
    visible = np.asarray(arrays["node_valid_mask"])[index].astype(bool)
    nodes = [
        {
            "node_id": NODE_NAMES[slot],
            "label": LABELS[slot],
            "label_name": LABEL_NAMES[slot],
            "component_count": float(features[slot, 0]),
            "bbox_norm": features[slot, 1:5].tolist(),
            "centroid_norm": features[slot, 5:7].tolist(),
            "area_ratio": float(features[slot, 7]),
        }
        for slot in np.flatnonzero(visible)
    ]
    triplets = []
    for endpoints, relation, valid in zip(
        arrays["triplet_index"][index],
        arrays["relation_type"][index],
        arrays["triplet_valid_mask"][index],
    ):
        a, b = map(int, endpoints)
        if valid and 0 <= a < 7 and 0 <= b < 7 and 0 <= int(relation) < 3:
            triplets.append(
                {
                    "subject": NODE_NAMES[a],
                    "predicate": RELATION_NAMES[int(relation)],
                    "object": NODE_NAMES[b],
                }
            )
    indices = arrays["pair_index"][index] if "pair_index" in arrays else PAIRS
    pairs = []
    for endpoints, values, valid in zip(
        indices, arrays["pair_features"][index], arrays["pair_valid_mask"][index]
    ):
        a, b = map(int, endpoints)
        if valid and 0 <= a < 7 and 0 <= b < 7:
            pairs.append(
                {
                    "subject": NODE_NAMES[a],
                    "object": NODE_NAMES[b],
                    **dict(
                        zip(
                            (
                                "relative_dx",
                                "relative_depth",
                                "normalized_distance",
                                "adjacency_score",
                            ),
                            map(float, values),
                        )
                    ),
                }
            )
    return {"nodes": nodes, "triplets": triplets, "pair_features": pairs}


def navigation_info(protocol: dict) -> dict:
    """Mode and options of a saved run, including manifests written before modes existed."""
    saves = bool(protocol.get("save_traces", True))
    if protocol.get("selector") == "trajectory_consensus":
        return {
            "mode": "legacy",
            "arrival": "stop",
            "no_match_fallback": None,
            "save_traces": saves,
        }
    return {
        "mode": protocol.get("mode", "hybrid"),
        # Older goal-shortest manifests predate the options: paper-strict behaviour.
        "arrival": protocol.get("arrival", "full_sg"),
        "no_match_fallback": protocol.get("no_match_fallback", "none"),
        "save_traces": saves,
    }


def compact_full_sg(result: dict | None, threshold: float | None) -> dict | None:
    if not result or result.get("best_distance") is None:
        return None
    distance = float(result["best_distance"])
    closest = next(
        (
            row
            for row in result.get("goal_diagnostics", [])
            if row.get("goal_id") == result.get("closest_goal_id")
        ),
        None,
    )
    return {
        "matched": bool(result.get("matched")),
        "best_distance": distance,
        "ratio": distance / threshold if threshold and np.isfinite(distance) else None,
        "target_visible": result.get("target_visible"),
        "closest_goal_id": result.get("closest_goal_id"),
        "components": closest.get("components") if closest else None,
    }


def compact_stop(result: dict | None, persistence: int) -> dict | None:
    if not result or "persistence_count" not in result and "consecutive_streak" not in result:
        return None
    return {
        "matched": bool(result.get("matched")),
        "single_frame_condition": result.get("single_frame_condition"),
        "persistence_count": int(
            result.get("persistence_count", result.get("consecutive_streak", 0))
        ),
        "persistence": int(result.get("persistence", persistence)),
        "passing_goal_ids": result.get("passing_goal_ids", []),
        "target_visible": result.get("target_visible"),
    }


def _png(array):
    output = io.BytesIO()
    Image.fromarray(np.asarray(array, dtype=np.uint8)).save(output, format="PNG")
    return "data:image/png;base64," + base64.b64encode(output.getvalue()).decode("ascii")


def create_app(results: str | Path, *, frame_renderer=None) -> Flask:
    """Create an isolated app for one explicitly selected experiment directory.

    ``frame_renderer(case, world_pose)`` can supply an image dictionary for a
    custom CT backend. The default renders only saved, actually observed poses.
    """
    root = resolve_path(results).resolve()
    manifest_path = root / "run_manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"No run_manifest.json in {root}")
    manifest = read_json(manifest_path)
    protocol = manifest.get("protocol", {})
    organ = protocol.get("organ")
    selector = protocol.get("selector")
    if selector not in {"trajectory_consensus", "first_sg_match_shortest_translation_path"}:
        raise ValueError("This viewer requires a supported closed-loop experiment")
    project_default = selector == "trajectory_consensus"
    if organ not in {"gallbladder", "pancreas"}:
        raise ValueError("Run manifest has an unsupported organ")
    config = manifest.get("base_config") or load_config(f"configs/{organ}.yaml")
    calibration = manifest.get("calibration") or {}
    normalization = (
        read_json(resolve_path(config["normalization"])) if not project_default else None
    )
    navigation = navigation_info(protocol)
    persistence = int(config.get("stop", {}).get("persistence", 3))
    # Full-SG reference for legacy runs: the frozen training calibration, used only
    # for display when it belongs to the run's normalization.
    reference, reference_source = (calibration, "run manifest") if calibration else (None, None)
    if project_default:
        try:
            default = read_json(resolve_path(f"configs/goal_matching/{organ}.json"))
            if default["source"]["normalization_sha256"] == sha256(
                resolve_path(config["normalization"])
            ):
                reference, reference_source = default, "configs/goal_matching (display only)"
                normalization = read_json(resolve_path(config["normalization"]))
        except (KeyError, OSError, ValueError, TypeError):
            reference = None
    threshold = (reference or {}).get("threshold")
    app = Flask(__name__, static_folder=None)
    app.json.sort_keys = False
    render_lock = threading.Lock()

    def episode_file(case, start):
        if not re.fullmatch(r"\d{5}", case) or not re.fullmatch(r"[A-Za-z0-9_-]+", start):
            abort(404, description="Unknown episode")
        path = (root / "episodes" / case / start / "episode.json").resolve()
        if not path.is_relative_to(root) or not path.is_file():
            abort(404, description="Episode is not available in this run")
        return path

    @lru_cache(maxsize=8)
    def episode_data(path: str, modified: int):
        return read_json(path)

    def episode(case, start):
        path = episode_file(case, start)
        return episode_data(str(path), path.stat().st_mtime_ns)

    def criteria(case, state):
        """Both arrival criteria for one observed state, in one shape for every mode."""
        match = state.get("goal_match") or {}
        if "full_sg" in match or "stop_rule" in match:  # hybrid ArrivalCriterion log
            full, stop = match.get("full_sg"), match.get("stop_rule")
        elif project_default:  # legacy: STOP logged, full-SG recomputed for display
            matcher = goals(case)[0]
            stop, full = match, matcher.match_graph(state["graph"]) if matcher else None
        else:  # goal-shortest runs logged before arrival options existed
            full, stop = match, None
        return {
            "arrival": navigation["arrival"],
            "matched": bool(match.get("matched")),
            "full_sg": compact_full_sg(full, threshold),
            "stop_rule": compact_stop(stop, persistence),
        }

    @lru_cache(maxsize=8)
    def episode_view(path: str, modified: int):
        data = read_json(path)
        states = [
            {
                **state,
                "criteria": criteria(data["case"], state),
                "goal_offset": goal_offset(data["case"], state.get("pose_world_T")),
            }
            for state in data["states"]
        ]

        def first(key, rows):
            return next(
                (s["state_index"] for s in rows if (s["criteria"][key] or {}).get("matched")),
                None,
            )

        data["states"] = states
        data.setdefault("arrival", navigation["arrival"])
        data.setdefault("first_full_sg_match_step", first("full_sg", states))
        data.setdefault("first_stop_rule_step", first("stop_rule", states[1:]))
        data["timeline"] = {
            "state_index": [s["state_index"] for s in states],
            "full_sg_ratio": [(s["criteria"]["full_sg"] or {}).get("ratio") for s in states],
            "full_sg_pass": [(s["criteria"]["full_sg"] or {}).get("matched") for s in states],
            "stop_count": [
                (s["criteria"]["stop_rule"] or {}).get("persistence_count") for s in states
            ],
            "stop_frame_pass": [
                (s["criteria"]["stop_rule"] or {}).get("single_frame_condition") for s in states
            ],
            # Evaluation only: distance to the nearest goal view (planning ignores goal poses).
            "goal_distance_mm": [(s["goal_offset"] or {}).get("translation_mm") for s in states],
        }
        return data

    def view(case, start):
        path = episode_file(case, start)
        return episode_view(str(path), path.stat().st_mtime_ns)

    def public_candidate(record, selected=False):
        """Expose saved planner diagnostics under stable display names."""
        result = {
            key: value
            for key, value in record.items()
            if "medoid" not in key and "old_l300" not in key and not key.startswith("_")
        }
        result["selected"] = bool(
            record.get("selected", record.get("selected_by_medoid", selected))
        )
        result["imagination_status"] = record.get("imagination_status", record.get("status"))
        if project_default:
            result["selection_score_mm"] = record.get(
                "selection_score_mm", record.get("medoid_score_mm")
            )
            result["diagnostic_stop_frame"] = record.get("first_predicted_stop_frame")
            result["diagnostic_stop_only"] = True
        return result

    @lru_cache(maxsize=4)
    def goals(case):
        captured = root / "inputs" / f"{case}.json"
        stop_ids = set()
        stop_rows = []
        if captured.exists():
            saved = read_json(captured)
            arrays = {key: np.asarray(value) for key, value in saved["goal_arrays"].items()}
            ids = saved["goal_ids"]
            valid = np.asarray(saved["goal_valid_mask"], bool)
            stop_ids.update(saved.get("stop_goal_ids") or [])
            stop_rows = saved.get("stop_goals") or []
            stop_ids.update(row["goal_id"] for row in stop_rows)
        else:
            with h5py.File(resolve_path(config["dataset"]) / "cache/test.h5", "r") as stream:
                cases = [value.decode() for value in stream["case_ids"][:]]
                if case not in cases:
                    abort(404, description="Case has no goal graphs")
                index = cases.index(case)
                group = stream["goals"]
                arrays = {key: group[key][index] for key in TRACE_GRAPH_KEYS}
                arrays["pair_index"] = group["pair_index"][index]
                ids = [value.decode() for value in group["goal_ids"][index]]
                valid = group["goal_sg_valid_mask"][index].astype(bool)
        target = 2 if organ == "gallbladder" else 5
        matching = valid & arrays["node_valid_mask"][:, target].astype(bool)
        matcher = None
        if threshold is not None and normalization is not None:
            matcher = GoalMatcher(
                organ,
                arrays,
                normalization,
                threshold,
                weights=reference.get("weights"),
                goal_ids=ids,
                goal_valid_mask=matching,
                require_target=reference.get("require_target", True),
            )
        display = [
            {
                "goal_id": ids[i],
                "graph": array_graph(arrays, i),
                "matching_goal": ids[i] in stop_ids if project_default else bool(matching[i]),
                "goal_role": (
                    "Conditioning and observed STOP goal"
                    if ids[i] in stop_ids
                    else "Model conditioning goal"
                )
                if project_default
                else "Goal SG · matching target"
                if matching[i]
                else "Conditioning graph · target absent",
            }
            for i in np.flatnonzero(valid)
        ]
        known = {row["goal_id"] for row in display}
        for row in stop_rows:
            if row["goal_id"] in known:
                continue
            graph = row.get("graph", row.get("observable_graph", row.get("clean_goal_sg")))
            if graph is not None:
                display.append(
                    {
                        "goal_id": row["goal_id"],
                        "graph": graph,
                        "matching_goal": True,
                        "goal_role": "Observed STOP goal",
                    }
                )
        return matcher, display

    def plan(case, start, step):
        row = next(
            (p for p in episode(case, start)["planning"] if p["planning_step"] == step), None
        )
        if row is None:
            abort(404, description="Unknown planning step")
        return row

    def candidate_file(case, start, step, branch):
        record = plan(case, start, step)
        if branch < 1 or branch > len(record["candidates"]):
            abort(404, description="Unknown candidate")
        path = (
            episode_file(case, start).parent
            / "planning"
            / f"step_{step:03d}"
            / f"candidate_{branch:02d}.npz"
        )
        if not path.is_file():
            abort(404, description="Trace was not saved for this candidate")
        return path, public_candidate(
            record["candidates"][branch - 1], selected=record["selected_index"] == branch - 1
        )

    @lru_cache(maxsize=16)
    def trace_data(path: str, modified: int):
        with np.load(path, allow_pickle=False) as archive:
            return {key: archive[key] for key in archive.files}

    @lru_cache(maxsize=64)
    def trajectory_poses(path: str, modified: int):
        # Playback only needs poses; avoid decoding/re-scoring every predicted SG.
        with np.load(path, allow_pickle=False) as archive:
            return archive["predicted_pose_body_T"]

    def candidate(case, start, step, branch):
        path, record = candidate_file(case, start, step, branch)
        return trace_data(str(path), path.stat().st_mtime_ns), record

    def case_assets(case):
        base = config.get("navigation_assets")
        return resolve_path(base) / case if base else None

    def surface_path(case, label):
        base = config.get("ct_demo")
        if not base or label not in SURFACE_FILES:
            return None
        return resolve_path(base) / "sim_data" / case / "output_mesh" / SURFACE_FILES[label]

    @lru_cache(maxsize=8)
    def world_from_body(case):
        """The case's body-to-world registration, or None when the run lacks it."""
        captured = root / "inputs" / f"{case}.json"
        if captured.exists() and "world_from_body" in (saved := read_json(captured)):
            return np.asarray(saved["world_from_body"], dtype=float)
        path = case_assets(case) / "body_frame.json" if case_assets(case) else None
        if path is None or not path.is_file():
            return None
        frame = read_json(path)["body_frame"]
        transform = np.eye(4)
        transform[:3, :3] = np.column_stack(
            [frame["x_axis_world"], frame["y_axis_world"], frame["z_axis_world"]]
        )
        transform[:3, 3] = frame["origin_world_mm"]
        return transform

    def world_poses(case, poses):
        transform = world_from_body(case)
        if transform is None:
            return []
        return [(transform @ np.asarray(pose, dtype=float)).tolist() for pose in poses]

    @lru_cache(maxsize=4)
    def scene(case):
        """World-frame anatomy and goal-view positions, for display only."""
        assets = case_assets(case)
        path = assets / "points.npz" if assets else None
        if path is None or not path.is_file():
            abort(404, description="No CT point cloud for this case")
        with np.load(path) as payload:
            points = np.round(np.asarray(payload["points"][::2], dtype=float), 1)
            labels = np.asarray(payload["labels"][::2], dtype=int)
        return {
            "case": case,
            # CT label ids: 3 is the gallbladder, 7 the pancreas.
            "target_label": 3 if organ == "gallbladder" else 7,
            "points": points.ravel().tolist(),
            "labels": labels.tolist(),
            "surfaces": [
                {"label": label, "url": f"/api/surface/{case}/{label}"}
                for label in SURFACE_FILES
                if (mesh := surface_path(case, label)) is not None and mesh.is_file()
            ],
            "goal_views": [
                {
                    "goal_id": goal_id,
                    "position_world": pose[:3, 3].tolist(),
                    "pose_world_T": pose.tolist(),
                }
                for goal_id, pose in goal_views(case)
            ],
            # Imaging fan of the rendered CT slices, in the probe frame (x lateral,
            # z depth): a pixel maps linearly to (x, z), see SliceSampler.build_probe_grid.
            "imaging": {
                "sector_deg": float(SAMPLER_DEFAULTS["probe"]["sector_angle"]),
                "radius_mm": float(SAMPLER_DEFAULTS["probe"]["radius"]),
                "depth_mm": float(SAMPLER_DEFAULTS["t_far_mm"]),
                "image_size": list(SAMPLER_DEFAULTS["output_size"]),
            },
        }

    @lru_cache(maxsize=8)
    def goal_views(case):
        """World poses of the case's goal views, for display and evaluation only.

        The planner never reads these poses. Only the goals in the run's goal set
        are kept when the run captured its inputs.
        """
        assets = case_assets(case)
        if assets is None:
            return ()
        path = assets / "goals.json"
        rows = read_json(path)["goals"] if path.is_file() else []
        captured = root / "inputs" / f"{case}.json"
        used = None
        if captured.exists():
            used = {goal_id for goal_id in read_json(captured).get("goal_ids", []) if goal_id}
        return tuple(
            (row["goal_id"], np.asarray(row["pose_world_T"], dtype=float))
            for row in rows
            if used is None or row["goal_id"] in used
        )

    def goal_offset(case, pose_world):
        """Translation (mm) and rotation (deg) to the nearest goal view by position."""
        views = goal_views(case)
        if not views or pose_world is None:
            return None
        pose = np.asarray(pose_world, dtype=float)
        goal_id, goal = min(views, key=lambda row: np.linalg.norm(row[1][:3, 3] - pose[:3, 3]))
        cosine = (np.trace(pose[:3, :3].T @ goal[:3, :3]) - 1.0) / 2.0
        return {
            "goal_id": goal_id,
            "translation_mm": float(np.linalg.norm(goal[:3, 3] - pose[:3, 3])),
            "rotation_deg": float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))),
        }

    @lru_cache(maxsize=1)
    def extractor(case):
        return SceneGraphExtractor(config, case)

    @lru_cache(maxsize=64)
    def images(case, pose):
        matrix = np.asarray(pose).reshape(4, 4)
        with render_lock:
            if frame_renderer is not None:
                return frame_renderer(case, matrix)
            result = extractor(case)(matrix, include_arrays=True)
        return {
            "ct": _png(result["arrays"]["ct_u8"]),
            "labels": _png(rgb_label(result["arrays"]["clean_observable_labels"])),
        }

    @app.errorhandler(404)
    @app.errorhandler(400)
    def invalid_request(error):
        return jsonify({"error": error.description}), error.code

    @app.get("/")
    def home():
        return send_file(Path(__file__).parent / "static" / "closed_loop.html")

    static = Path(__file__).parent / "static"

    @app.get("/viewer/<name>")
    def viewer_asset(name):
        if name not in {"viewer.css", "viewer.js"}:
            abort(404, description="Unknown viewer asset")
        return send_file(static / name)

    @app.get("/api/live")
    def playback_mode():
        return jsonify(None)

    @app.get("/vendor/three/<name>")
    def three_module(name):
        if name not in {"three.module.min.js", "OrbitControls.js", "OBJLoader.js"}:
            abort(404, description="Unknown asset")
        return send_file(static / "vendor" / "three" / name, mimetype="text/javascript")

    @app.get("/api/scene/<case>")
    def scene_data(case):
        if case not in protocol["cases"]:
            abort(404, description="Case is not part of this run")
        return jsonify(scene(case))

    @app.get("/api/surface/<case>/<int:label>")
    def surface_mesh(case, label):
        if case not in protocol["cases"]:
            abort(404, description="Case is not part of this run")
        path = surface_path(case, label)
        if path is None or not path.is_file():
            abort(404, description="No surface mesh for this label")
        return send_file(path, mimetype="text/plain")

    @app.get("/api/probe-model")
    def probe_model():
        return send_file(Path(__file__).parent / "l15.obj", mimetype="text/plain")

    @app.get("/api/run")
    def run_metadata():
        index = []
        for path in sorted((root / "episodes").glob("*/*/episode.json")):
            if not path.resolve().is_relative_to(root):
                continue
            row = episode(path.parent.parent.name, path.parent.name)
            index.append(
                {
                    key: row[key]
                    for key in (
                        "case",
                        "start_id",
                        "terminal_status",
                        "executed_steps",
                        "planning_steps",
                        "success",
                    )
                }
                | {
                    # Hybrid runs log both criteria; a legacy run ends at its STOP step.
                    "first_stop_rule_step": row.get(
                        "first_stop_rule_step",
                        row["executed_steps"] if project_default and row["success"] else None,
                    ),
                    "first_full_sg_match_step": row.get("first_full_sg_match_step"),
                }
            )
        summary_path = root / "summary.json"
        summary = read_json(summary_path) if summary_path.exists() else None
        return jsonify(
            json_value(
                {
                    "results_directory": str(root),
                    "organ": organ,
                    "viewer_mode": "project_default" if project_default else "goal_shortest",
                    "navigation_mode": navigation["mode"],
                    "navigation": navigation,
                    "full_sg_reference": {
                        "threshold": threshold,
                        "source": reference_source,
                        "weights": (reference or {}).get("weights"),
                    },
                    "created_at_utc": manifest.get("created_at_utc"),
                    "protocol": {
                        key: value for key, value in protocol.items() if key != "source_sha256"
                    },
                    "calibration": {
                        key: calibration.get(key)
                        for key in ("threshold", "weights", "train_only", "implementation_status")
                    },
                    "stop_rule": config.get("stop", {}),
                    "summary": summary,
                    "episodes": index,
                }
            )
        )

    @app.get("/api/goals/<case>")
    def goal_graphs(case):
        if case not in protocol["cases"]:
            abort(404, description="Case is not part of this run")
        return jsonify(json_value({"goals": goals(case)[1]}))

    @app.get("/api/episode/<case>/<start>")
    def episode_details(case, start):
        data = view(case, start)
        public = {
            **data,
            "planning": [
                {
                    **row,
                    "candidates": [
                        public_candidate(candidate, selected=row["selected_index"] == index)
                        for index, candidate in enumerate(row["candidates"])
                    ],
                }
                for row in data["planning"]
            ],
        }
        return jsonify(json_value(public))

    @app.get("/api/trajectories/<case>/<start>/<int:step>")
    def trajectories(case, start, step):
        record = plan(case, start, step)
        directory = episode_file(case, start).parent / "planning" / f"step_{step:03d}"
        rows = []
        for index, summary in enumerate(record["candidates"]):
            path = directory / f"candidate_{index + 1:02d}.npz"
            row = {
                "branch_id": index + 1,
                "summary": public_candidate(summary, selected=record["selected_index"] == index),
                "frame_count": 0,
                "pose_world_T": [],
            }
            if path.is_file():
                poses = trajectory_poses(str(path), path.stat().st_mtime_ns)
                row.update(frame_count=len(poses), pose_world_T=world_poses(case, poses))
            else:
                row["error"] = "Trace was not saved for this candidate"
            rows.append(row)
        return jsonify(json_value({"candidates": rows}))

    @app.get("/api/candidate/<case>/<start>/<int:step>/<int:branch>")
    def candidate_details(case, start, step, branch):
        trace, record = candidate(case, start, step, branch)
        poses = trace["predicted_pose_body_T"]
        match = goals(case)[0].match_trace(trace) if len(poses) and not project_default else None
        target = 2 if organ == "gallbladder" else 5
        probability = trace.get("predicted_node_probability")
        features = trace.get("predicted_node_features_raw")
        return jsonify(
            json_value(
                {
                    "branch_id": branch,
                    "summary": record,
                    "frame_count": len(poses),
                    "pose_body_T": poses,
                    "pose_world_T": world_poses(case, poses),
                    "distance": match["distance"] if match is not None else [],
                    "matched": match["matched"] if match is not None else [],
                    "first_match_frame": match["first_match_frame"] if match is not None else None,
                    "target_probability": probability[:, target]
                    if probability is not None and len(poses)
                    else [],
                    "target_area_ratio": features[:, target, 7]
                    if features is not None and len(poses)
                    else [],
                    "diagnostic_stop_frame": record.get("diagnostic_stop_frame"),
                }
            )
        )

    @app.get("/api/predicted/<case>/<start>/<int:step>/<int:branch>/<int:frame>")
    def predicted_frame(case, start, step, branch, frame):
        trace, record = candidate(case, start, step, branch)
        count = len(trace["predicted_pose_body_T"])
        if frame < 1 or frame > count:
            abort(404, description="Predicted frame is outside the saved trace")
        arrays = {key: trace[source] for key, source in TRACE_GRAPH_KEYS.items()}
        graph = array_graph(arrays, frame - 1)
        if project_default:
            target = 2 if organ == "gallbladder" else 5
            probability = trace.get("predicted_node_probability")
            return jsonify(
                json_value(
                    {
                        "frame": frame,
                        "graph": graph,
                        "pose_body_T": trace["predicted_pose_body_T"][frame - 1],
                        "goal_match": None,
                        "target_diagnostics": {
                            "presence_probability": float(probability[frame - 1, target])
                            if probability is not None
                            else None,
                            "area_ratio": float(arrays["node_features"][frame - 1, target, 7]),
                            "visible": bool(arrays["node_valid_mask"][frame - 1, target]),
                            "diagnostic_only": True,
                        },
                        "summary": record,
                    }
                )
            )
        matcher = goals(case)[0]
        scores = matcher.match_arrays({key: value[frame - 1] for key, value in arrays.items()})
        matching = {
            "matched": bool(scores["matched"]),
            "best_distance": float(scores["distance"]),
            "closest_goal_id": matcher.goal_ids[int(scores["closest_goal_index"])],
            "passing_goal_ids": [
                name for name, passed in zip(matcher.goal_ids, scores["passing_goals"]) if passed
            ],
            "target_visible": bool(scores["target_visible"]),
            "goal_diagnostics": [
                {
                    "goal_id": name,
                    "distance": float(scores["goal_distances"][index]),
                    "passed": bool(scores["passing_goals"][index]),
                    "components": {
                        key: float(value[index]) for key, value in scores["components"].items()
                    },
                }
                for index, name in enumerate(matcher.goal_ids)
            ],
        }
        return jsonify(
            json_value(
                {
                    "frame": frame,
                    "graph": graph,
                    "pose_body_T": trace["predicted_pose_body_T"][frame - 1],
                    "goal_match": matching,
                    "relation_semantics": "unordered_pair_multihot_training_representation",
                    "summary": record,
                }
            )
        )

    @app.get("/api/observed/<case>/<start>/<int:state>")
    def observed_frame(case, start, state):
        row = next((s for s in view(case, start)["states"] if s["state_index"] == state), None)
        if row is None:
            abort(404, description="Unknown executed state")
        rendered = images(case, tuple(np.asarray(row["pose_world_T"]).ravel()))
        return jsonify(json_value({**row, "images": rendered}))

    return app
