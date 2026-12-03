"""The new-run viewer reads its own saved artifacts and handles absent traces."""

from copy import deepcopy
import json

import numpy as np
import pytest

from sonograph.planning.goal_matching import PAIRS
from sonograph.utils import read_json, resolve_path
from sonograph.visualization.closed_loop import array_graph, create_app


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def run_directory(tmp_path):
    root = tmp_path / "new_experiment"
    norm = read_json(resolve_path("configs/gallbladder/normalization.json"))
    write(root / "normalization.json", norm)
    write(
        root / "run_manifest.json",
        {
            "protocol": {
                "organ": "gallbladder",
                "cases": ["00001"],
                "selector": "first_sg_match_shortest_translation_path",
                "execute_horizon": 1,
            },
            "calibration": {"threshold": 0.01, "train_only": True},
            "base_config": {"normalization": str(root / "normalization.json")},
        },
    )
    nodes = np.zeros((1, 7, 8))
    nodes[0, :3] = [1, 0.1, 0.2, 0.3, 0.4, 0.25, 0.4, 0.05]
    mask = np.asarray([[True, True, True, False, False, False, False]])
    arrays = {
        "node_features": nodes,
        "node_valid_mask": mask,
        "pair_features": np.zeros((1, 21, 4)),
        "pair_index": PAIRS[None],
        "pair_valid_mask": mask[:, PAIRS[:, 0]] & mask[:, PAIRS[:, 1]],
        "triplet_index": np.asarray([[[0, 2]]]),
        "relation_type": np.asarray([[0]]),
        "triplet_valid_mask": np.asarray([[True]]),
    }
    write(
        root / "inputs/00001.json",
        {
            "goal_ids": ["captured_goal"],
            "goal_valid_mask": [True],
            "goal_arrays": {key: value.tolist() for key, value in arrays.items()},
        },
    )
    candidate = {
        "candidate_id": 0,
        "branch_id": 1,
        "candidate_execution_valid": False,
        "first_match_frame": None,
        "path_length_to_goal_mm": None,
        "best_graph_distance": None,
        "imagination_status": "EXECUTION_PRECHECK_FAILED",
        "selected": False,
    }
    candidate_two = deepcopy(candidate)
    candidate_two.update(candidate_id=1, branch_id=2, candidate_execution_valid=True)
    episode = {
        "schema": "sonograph_closed_loop_v1",
        "case": "00001",
        "start_id": "test_start",
        "terminal_status": "NO_GOAL_REACHED",
        "success": False,
        "executed_steps": 0,
        "planning_steps": 1,
        "actual_path_length_mm": 0.0,
        "wall_seconds": 1.0,
        "states": [
            {
                "state_index": 0,
                "pose_body_T": np.eye(4).tolist(),
                "pose_world_T": np.eye(4).tolist(),
                "graph": array_graph(arrays, 0),
                "goal_match": {"matched": False, "best_distance": 1.0},
            }
        ],
        "planning": [
            {
                "planning_step": 1,
                "state_index": 0,
                "selected_index": None,
                "selection_reason": "NO_GOAL_REACHED",
                "candidates": [candidate, candidate_two],
            }
        ],
    }
    write(root / "episodes/00001/test_start/episode.json", episode)
    initial = deepcopy(episode)
    initial.update(
        start_id="initial_success",
        terminal_status="SUCCESS",
        success=True,
        planning_steps=0,
        planning=[],
    )
    initial["states"][0]["goal_match"]["matched"] = True
    write(root / "episodes/00001/initial_success/episode.json", initial)
    directory = root / "episodes/00001/test_start/planning/step_001"
    directory.mkdir(parents=True)
    names = {
        "node_features": "predicted_node_features_raw",
        "node_valid_mask": "predicted_node_valid_mask",
        "pair_features": "predicted_pair_features_raw",
        "pair_valid_mask": "predicted_pair_valid_mask",
        "triplet_index": "predicted_triplet_index",
        "relation_type": "predicted_relation_type",
        "triplet_valid_mask": "predicted_triplet_valid_mask",
    }
    trace = {target: arrays[source] for source, target in names.items()}
    trace["predicted_pose_body_T"] = np.eye(4)[None]
    np.savez_compressed(
        directory / "candidate_01.npz", **{key: value[:0] for key, value in trace.items()}
    )
    np.savez_compressed(directory / "candidate_02.npz", **trace)
    return root


def test_run_scope_captured_goals_and_initial_success(run_directory):
    app = create_app(run_directory)
    client = app.test_client()
    assert client.get("/").status_code == 200
    result = client.get("/api/run").get_json()
    assert result["results_directory"] == str(run_directory)
    assert len(result["episodes"]) == 2
    goals = client.get("/api/goals/00001").get_json()["goals"]
    assert [row["goal_id"] for row in goals] == ["captured_goal"]
    assert goals[0]["matching_goal"]
    initial = client.get("/api/episode/00001/initial_success").get_json()
    assert initial["planning"] == []
    assert initial["success"]
    assert client.get("/api/episode/00001/not_in_this_run").status_code == 404
    assert client.get("/api/goals/00037").status_code == 404


def test_empty_candidate_missing_trace_and_predicted_graph(run_directory):
    client = create_app(run_directory).test_client()
    empty = client.get("/api/candidate/00001/test_start/1/1").get_json()
    assert empty["frame_count"] == 0
    assert empty["distance"] == []
    candidate = client.get("/api/candidate/00001/test_start/1/2").get_json()
    assert candidate["frame_count"] == 1
    assert candidate["distance"] == [0.0]
    assert candidate["matched"] == [True]
    predicted = client.get("/api/predicted/00001/test_start/1/2/1").get_json()
    assert predicted["goal_match"]["best_distance"] == 0.0
    assert predicted["goal_match"]["closest_goal_id"] == "captured_goal"
    assert "images" not in predicted
    for url in (
        "/api/candidate/00001/test_start/1/9",
        "/api/candidate/00001/test_start/2/1",
        "/api/predicted/00001/test_start/1/2/0",
        "/api/predicted/00001/test_start/1/2/2",
    ):
        assert client.get(url).status_code == 404
    (run_directory / "episodes/00001/test_start/planning/step_001/candidate_02.npz").unlink()
    missing = client.get("/api/candidate/00001/test_start/1/2")
    assert missing.status_code == 404
    assert "not saved" in missing.get_json()["error"]


def test_trajectories_use_world_frame_without_scoring_graphs(run_directory, monkeypatch):
    transform = np.eye(4)
    transform[:3, 3] = [100, 200, 300]
    inputs = run_directory / "inputs/00001.json"
    write(inputs, {**read_json(inputs), "world_from_body": transform.tolist()})

    def reject_scoring(*args, **kwargs):
        raise AssertionError("Trajectory playback must not score scene graphs")

    monkeypatch.setattr("sonograph.visualization.closed_loop.GoalMatcher.match_trace", reject_scoring)
    client = create_app(run_directory).test_client()
    result = client.get("/api/trajectories/00001/test_start/1")
    assert result.status_code == 200
    empty, valid = result.get_json()["candidates"]
    assert empty["frame_count"] == 0
    assert "error" not in empty
    assert valid["frame_count"] == 1
    np.testing.assert_allclose(valid["pose_world_T"], transform[None])
    assert "distance" not in valid
    assert client.get("/api/trajectories/00001/test_start/999").status_code == 404

    path = run_directory / "episodes/00001/test_start/planning/step_001/candidate_02.npz"
    # Replaced live traces must invalidate the pose cache.
    poses = np.eye(4)[None]
    poses[0, 0, 3] = 25
    np.savez_compressed(path, predicted_pose_body_T=poses)
    changed = client.get("/api/trajectories/00001/test_start/1").get_json()["candidates"][1]
    assert changed["pose_world_T"][0][0][3] == 125
    path.unlink()
    missing = client.get("/api/trajectories/00001/test_start/1").get_json()["candidates"][1]
    assert missing["frame_count"] == 0
    assert missing["pose_world_T"] == []
    assert "not saved" in missing["error"]


def test_actual_renderer_uses_saved_pose_and_keeps_saved_graph(run_directory):
    calls = []

    def render(case, pose):
        calls.append((case, pose.copy()))
        return {"ct": "ct_image", "labels": "label_image"}

    client = create_app(run_directory, frame_renderer=render).test_client()
    for _ in range(2):
        result = client.get("/api/observed/00001/test_start/0").get_json()
        assert result["images"]["ct"] == "ct_image"
        assert result["goal_match"]["best_distance"] == 1.0
    assert len(calls) == 1
    assert calls[0][0] == "00001"
    np.testing.assert_array_equal(calls[0][1], np.eye(4))
    assert client.get("/api/observed/00001/test_start/1").status_code == 404


def test_historical_or_missing_manifest_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="run_manifest"):
        create_app(tmp_path)
    write(tmp_path / "run_manifest.json", {"protocol": {"organ": "pancreas", "selector": "other"}})
    with pytest.raises(ValueError, match="supported closed-loop"):
        create_app(tmp_path)


def test_project_default_does_not_require_distance_calibration(run_directory):
    path = run_directory / "run_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["protocol"]["selector"] = "trajectory_consensus"
    manifest.pop("calibration")
    manifest["base_config"] = {"stop": {"persistence": 3}}
    write(path, manifest)
    episode_path = run_directory / "episodes/00001/test_start/episode.json"
    episode = json.loads(episode_path.read_text())
    episode["states"][0]["goal_match"] = {
        "matched": False,
        "single_frame_condition": True,
        "passing_goal_ids": ["captured_goal"],
        "persistence_count": 2,
    }
    episode["planning"][0]["selected_index"] = 1
    episode["planning"][0]["candidates"][1] = {
        "branch_id": 2,
        "candidate_execution_valid": True,
        "selected_by_medoid": True,
        "medoid_score_mm": 12.5,
        "first_predicted_stop_frame": 1,
        "predicted_translation_path_length_mm": 210.0,
        "status": "FIXED_HORIZON_COMPLETE",
        "_consensus_selector_step": {"selected_medoid_branch_id": 2},
    }
    write(episode_path, episode)
    trace_path = run_directory / "episodes/00001/test_start/planning/step_001/candidate_02.npz"
    with np.load(trace_path) as source:
        trace = {key: source[key] for key in source.files}
    trace["predicted_node_probability"] = np.full((1, 7), 0.8)
    np.savez_compressed(trace_path, **trace)
    app = create_app(run_directory, frame_renderer=lambda case, pose: {})
    client = app.test_client()
    metadata = client.get("/api/run").get_json()
    assert metadata["viewer_mode"] == "project_default"
    assert metadata["calibration"]["threshold"] is None
    assert metadata["stop_rule"]["persistence"] == 3
    observed = client.get("/api/observed/00001/test_start/0").get_json()
    assert observed["goal_match"]["persistence_count"] == 2
    assert "best_distance" not in observed["goal_match"]
    candidate = client.get("/api/candidate/00001/test_start/1/2").get_json()
    assert candidate["summary"]["selected"]
    assert candidate["summary"]["selection_score_mm"] == 12.5
    assert candidate["summary"]["imagination_status"] == "FIXED_HORIZON_COMPLETE"
    assert candidate["distance"] == []
    assert candidate["matched"] == []
    assert candidate["target_probability"] == [0.8]
    assert candidate["diagnostic_stop_frame"] == 1
    assert "medoid" not in json.dumps(candidate)
    public_episode = client.get("/api/episode/00001/test_start").get_json()
    assert "medoid" not in json.dumps(public_episode)
    prediction = client.get("/api/predicted/00001/test_start/1/2/1").get_json()
    assert prediction["goal_match"] is None
    assert prediction["target_diagnostics"]["diagnostic_only"]
    assert prediction["target_diagnostics"]["presence_probability"] == 0.8


def test_project_default_distinguishes_stop_and_conditioning_goals(run_directory):
    manifest_path = run_directory / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["protocol"]["selector"] = "trajectory_consensus"
    manifest.pop("calibration")
    write(manifest_path, manifest)
    input_path = run_directory / "inputs/00001.json"
    saved = json.loads(input_path.read_text())
    arrays = {key: np.asarray(value) for key, value in saved["goal_arrays"].items()}
    saved["stop_goals"] = [{"goal_id": "primary_goal", "graph": array_graph(arrays, 0)}]
    write(input_path, saved)
    client = create_app(run_directory).test_client()
    goals = client.get("/api/goals/00001").get_json()["goals"]
    assert goals[0]["goal_role"] == "Model conditioning goal"
    assert goals[1]["goal_id"] == "primary_goal"
    assert goals[1]["goal_role"] == "Observed STOP goal"
    assert goals[1]["matching_goal"]


def test_optional_goal_matching_accepts_null_stop_goals(run_directory):
    path = run_directory / "inputs/00001.json"
    saved = json.loads(path.read_text())
    saved["stop_goals"] = None
    saved["stop_goal_ids"] = None
    write(path, saved)
    client = create_app(run_directory).test_client()
    goals = client.get("/api/goals/00001")
    assert goals.status_code == 200
    assert goals.get_json()["goals"][0]["goal_id"] == "captured_goal"
    assert client.get("/api/predicted/00001/test_start/1/2/1").status_code == 200
