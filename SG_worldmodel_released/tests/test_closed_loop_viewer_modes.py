"""Viewer support for both navigation modes: criteria, timeline and run index."""

import json

from test_closed_loop_viewer import run_directory, write  # noqa: F401  (fixture)
from sonograph.visualization.closed_loop import create_app, navigation_info


def edit(path, change):
    data = json.loads(path.read_text())
    change(data)
    write(path, data)


def test_navigation_info_reads_old_and_new_manifests():
    assert navigation_info({"selector": "trajectory_consensus"})["mode"] == "legacy"
    old = navigation_info({"selector": "first_sg_match_shortest_translation_path"})
    assert (old["arrival"], old["no_match_fallback"]) == ("full_sg", "none")
    new = navigation_info(
        {
            "selector": "first_sg_match_shortest_translation_path",
            "mode": "hybrid",
            "arrival": "stop",
            "no_match_fallback": "closest_graph",
            "save_traces": False,
        }
    )
    assert new == {
        "mode": "hybrid",
        "arrival": "stop",
        "no_match_fallback": "closest_graph",
        "save_traces": False,
    }


def test_hybrid_run_exposes_both_criteria(run_directory):  # noqa: F811
    def hybrid(manifest):
        manifest["protocol"].update(
            mode="hybrid", arrival="stop", no_match_fallback="closest_graph"
        )

    edit(run_directory / "run_manifest.json", hybrid)
    full = {
        "matched": False,
        "best_distance": 0.03,
        "closest_goal_id": "captured_goal",
        "target_visible": True,
        "goal_diagnostics": [
            {"goal_id": "captured_goal", "distance": 0.03, "components": {"presence": 0.1}}
        ],
    }
    stop = {"matched": True, "single_frame_condition": True, "persistence_count": 3}

    def arrival(episode):
        state = dict(episode["states"][0])
        episode["states"].append({**state, "state_index": 1})
        episode["states"][0]["goal_match"] = {
            "matched": False,
            "full_sg": full,
            "stop_rule": {**stop, "matched": False, "persistence_count": 0},
        }
        episode["states"][1]["goal_match"] = {"matched": True, "full_sg": full, "stop_rule": stop}
        episode.update(
            arrival="stop", first_stop_rule_step=1, first_full_sg_match_step=None, success=True
        )

    edit(run_directory / "episodes/00001/test_start/episode.json", arrival)
    client = create_app(run_directory, frame_renderer=lambda case, pose: {}).test_client()
    run = client.get("/api/run").get_json()
    assert run["navigation"]["arrival"] == "stop"
    assert run["full_sg_reference"]["threshold"] == 0.01
    row = next(r for r in run["episodes"] if r["start_id"] == "test_start")
    assert row["first_stop_rule_step"] == 1
    episode = client.get("/api/episode/00001/test_start").get_json()
    criteria = episode["states"][1]["criteria"]
    assert criteria["matched"] and criteria["arrival"] == "stop"
    assert criteria["stop_rule"]["persistence_count"] == 3
    assert abs(criteria["full_sg"]["ratio"] - 3.0) < 1e-9
    assert criteria["full_sg"]["components"] == {"presence": 0.1}
    assert episode["timeline"]["stop_count"] == [0, 3]
    assert episode["timeline"]["full_sg_ratio"][1] == criteria["full_sg"]["ratio"]
    observed = client.get("/api/observed/00001/test_start/1").get_json()
    assert observed["criteria"]["stop_rule"]["matched"]
    assert b"arrivalPlot" in client.get("/").data


def test_older_goal_shortest_run_has_full_sg_only(run_directory):  # noqa: F811
    client = create_app(run_directory, frame_renderer=lambda case, pose: {}).test_client()
    assert client.get("/api/run").get_json()["navigation"]["arrival"] == "full_sg"
    episode = client.get("/api/episode/00001/test_start").get_json()
    criteria = episode["states"][0]["criteria"]
    assert criteria["stop_rule"] is None
    assert criteria["full_sg"]["best_distance"] == 1.0
    assert abs(criteria["full_sg"]["ratio"] - 100.0) < 1e-9
    assert episode["first_full_sg_match_step"] is None


def test_legacy_without_calibration_still_reports_stop(run_directory):  # noqa: F811
    def legacy(manifest):
        manifest["protocol"]["selector"] = "trajectory_consensus"
        manifest.pop("calibration")
        manifest["base_config"] = {"stop": {"persistence": 3}}

    edit(run_directory / "run_manifest.json", legacy)
    edit(
        run_directory / "episodes/00001/test_start/episode.json",
        lambda e: e["states"][0].update(
            goal_match={"matched": False, "single_frame_condition": True, "persistence_count": 0}
        ),
    )
    client = create_app(run_directory, frame_renderer=lambda case, pose: {}).test_client()
    run = client.get("/api/run").get_json()
    assert run["navigation"]["mode"] == "legacy"
    assert run["full_sg_reference"]["threshold"] is None
    criteria = client.get("/api/episode/00001/test_start").get_json()["states"][0]["criteria"]
    assert criteria["full_sg"] is None
    assert criteria["stop_rule"]["single_frame_condition"]


def test_3d_assets_and_world_poses(run_directory):  # noqa: F811
    client = create_app(run_directory, frame_renderer=lambda case, pose: {}).test_client()
    page = client.get("/").data
    assert b"/viewer/viewer.js" in page
    assert b"/vendor/three/three.module.min.js" in client.get("/viewer/viewer.js").data
    assert client.get("/vendor/three/OrbitControls.js").status_code == 200
    assert client.get("/vendor/three/../../closed_loop.html").status_code == 404
    # The fixture run has no CT assets: the scene is reported missing, not faked.
    assert client.get("/api/scene/00001").status_code == 404
    assert client.get("/api/scene/99999").status_code == 404
    candidate = client.get("/api/candidate/00001/test_start/1/1").get_json()
    assert "pose_world_T" in candidate
    # Without CT assets there is no goal-view distance; it is reported missing.
    episode = client.get("/api/episode/00001/test_start").get_json()
    assert all(value is None for value in episode["timeline"]["goal_distance_mm"])
    assert episode["states"][0]["goal_offset"] is None


def test_goal_view_distance_uses_case_assets(run_directory):  # noqa: F811
    """Distance to the nearest goal view is computed from the case's goal poses."""
    import numpy as np

    from sonograph.utils import read_json, resolve_path

    assets = resolve_path("data/navigation/gallbladder")
    if not (assets / "00001/goals.json").is_file():
        import pytest

        pytest.skip("Install the navigation asset package for this integration test")
    goal = read_json(assets / "00001/goals.json")["goals"][0]
    pose = np.asarray(goal["pose_world_T"], dtype=float)
    pose[:3, 3] += [3.0, 0.0, 4.0]  # 5 mm away, same orientation

    def manifest(data):
        data["base_config"]["navigation_assets"] = str(assets)

    def inputs(data):
        data["goal_ids"] = [goal["goal_id"]]

    def episode(data):
        data["states"][0]["pose_world_T"] = pose.tolist()

    edit(run_directory / "run_manifest.json", manifest)
    edit(run_directory / "inputs/00001.json", inputs)
    edit(run_directory / "episodes/00001/test_start/episode.json", episode)
    client = create_app(run_directory, frame_renderer=lambda case, pose: {}).test_client()
    offset = client.get("/api/episode/00001/test_start").get_json()["states"][0]["goal_offset"]
    assert offset["goal_id"] == goal["goal_id"]
    assert abs(offset["translation_mm"] - 5.0) < 1e-6 and offset["rotation_deg"] < 1e-3
    scene = client.get("/api/scene/00001").get_json()
    assert [row["goal_id"] for row in scene["goal_views"]] == [goal["goal_id"]]
    assert scene["goal_views"][0]["pose_world_T"] == goal["pose_world_T"]
    assert scene["imaging"] == {
        "sector_deg": 70.0,
        "radius_mm": 46.0,
        "depth_mm": 180.0,
        "image_size": [522, 393],
    }
    assert len(scene["points"]) == 3 * len(scene["labels"]) > 0
