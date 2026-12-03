"""Standalone assets and release-only viewer resources."""

from pathlib import Path
import json

import numpy as np
import pytest

from sonograph.engine.session import NavigationSession
from sonograph.utils import load_config, resolve_path
from sonograph.visualization.closed_loop import create_app
from test_closed_loop_viewer import run_directory  # noqa: F401


def test_viewer_static_assets_are_separate_and_scoped(run_directory):  # noqa: F811
    client = create_app(run_directory).test_client()
    assert client.get("/api/live").get_json() is None
    for name in ("viewer.js", "viewer.css"):
        assert client.get(f"/viewer/{name}").status_code == 200
    assert client.get("/viewer/unknown.js").status_code == 404
    assert client.get("/viewer/../run_manifest.json").status_code == 404


def test_surface_resources_are_case_scoped_and_keep_world_coordinates(run_directory):  # noqa: F811
    """Mesh coordinates must reach the renderer intact, alongside the CT cloud."""
    mesh_root = run_directory / "ct/sim_data/00001/output_mesh"
    mesh_root.mkdir(parents=True)
    obj = "v -133 -165 -147\nv -130 -166 -146\nv -132 -164 -148\nf 1 2 3\n"
    (mesh_root / "Gallbladder.obj").write_text(obj)
    nav = run_directory / "navigation/00001"
    nav.mkdir(parents=True)
    np.savez(nav / "points.npz", points=[[-133, -165, -147]], labels=[3])
    manifest_path = run_directory / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["base_config"].update(
        ct_demo=str(run_directory / "ct"), navigation_assets=str(nav.parent)
    )
    manifest_path.write_text(json.dumps(manifest))
    client = create_app(run_directory).test_client()
    scene = client.get("/api/scene/00001").get_json()
    assert scene["surfaces"] == [{"label": 3, "url": "/api/surface/00001/3"}]
    assert scene["points"] == [-133, -165, -147]
    assert client.get(scene["surfaces"][0]["url"]).data.decode() == obj
    assert client.get("/api/surface/99999/3").status_code == 404
    assert client.get("/api/surface/00001/999").status_code == 404
    assert client.get("/api/surface/00001/4").status_code == 404
    assert client.get("/api/surface/00001/../../run_manifest.json").status_code == 404
    assert client.get("/vendor/three/OBJLoader.js").status_code == 200
    assert client.get("/api/probe-model").status_code == 200


@pytest.mark.parametrize("organ", ["gallbladder", "pancreas"])
def test_navigation_assets_are_local_and_preserve_goal_membership(organ):
    config = load_config(f"configs/{organ}.yaml")
    if not resolve_path(config["dataset"]).exists():
        pytest.skip("Requires the release asset package")
    assert "results" not in config
    session = NavigationSession(config)
    for case in ("00001", "00007", "00037", "00093"):
        components = session.case(case, environment=False)
        assert len(components.starts) == 30
        assert len(components.stop.goals) == 3
        assert components.goal_matcher.goal_count == (5 if organ == "gallbladder" else 3)
        assert Path(config["navigation_assets"]).parts[0] == "data"
