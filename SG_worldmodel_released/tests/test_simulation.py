"""Physical transition checks, including genuine CT feedback after execution."""

import numpy as np
import pytest
from scipy.spatial import cKDTree

from sonograph.simulation import CTSurfaceEnvironment, load_case_goals, load_case_starts
from sonograph.simulation.environment import SurfaceConfig, _align_rotation
from sonograph.utils import load_config, read_json, resolve_path


def planar_environment():
    environment = CTSurfaceEnvironment.__new__(CTSurfaceEnvironment)
    environment.surface_config = SurfaceConfig(neighbors=256)
    x, y = np.meshgrid(np.linspace(-20, 20, 81), np.linspace(-20, 20, 81))
    environment.surface_body = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    environment.xy_tree = cKDTree(environment.surface_body[:, :2])
    environment.world_from_body = np.eye(4)
    environment.contact_audit = lambda _: {"hard_pass": True}
    return environment


def test_surface_projection_bounds_and_invalid_inputs():
    environment = planar_environment()
    current = np.diag([1.0, -1.0, -1.0, 1.0])
    following = environment.execute(current, [2, 0, 0.5, 0.01, 0, 0])
    assert following["status"] == "PASS"
    np.testing.assert_allclose(np.asarray(following["executed_pose_body_T"])[:3, 3], [2, 0, 0])
    assert following["executed_probe_tilt_deg"] < 1e-5
    assert (
        environment.execute(current, [5, 0, 0, 0, 0, 0])["status"]
        == "SURFACE_EXECUTION_BOUND_FAILURE"
    )
    assert (
        environment.execute(current, [100, 0, 0, 0, 0, 0])["status"] == "SURFACE_EXECUTION_FAILURE"
    )
    assert environment.local_fit([0, 0], 100)["valid"] is False
    with pytest.raises(ValueError):
        environment.execute(current, [np.nan] * 6)
    with pytest.raises(ValueError):
        environment.execute(np.zeros((4, 4)), np.zeros(6))
    np.testing.assert_allclose(
        _align_rotation([0, 0, 1], [0, 0, -1]) @ [0, 0, 1], [0, 0, -1], atol=1e-12
    )


@pytest.mark.parametrize("case", ["00001", "00007", "00037", "00093"])
def test_released_start_and_goal_sets(organ, case):
    config = load_config(f"configs/{organ}.yaml")
    starts = load_case_starts(config, case)
    goals = load_case_goals(config, case)
    assert len(starts) == 30
    assert len({row["start_id"] for row in starts}) == 30
    assert len(goals) == (5 if organ == "gallbladder" else 3)
    assert all(row["clean_goal_sg"]["nodes"] for row in goals)


def test_ct_transition_generates_fresh_graph_and_rejection_preserves_state():
    config = load_config("configs/gallbladder.yaml")
    if not resolve_path(config["ct_demo"]).exists():
        pytest.skip("CT simulation check requires the released data package")
    environment = CTSurfaceEnvironment(config, "00037")
    initial = environment.reset()
    actions = np.asarray(
        [
            row["physical_action_6d"]
            for row in read_json(resolve_path(config["action_prototypes"]))["prototypes"]
        ]
    )
    checks = environment.surface_prechecks(initial["pose_body_T"], actions)
    assert any(row["valid"] for row in checks)
    np.testing.assert_array_equal(environment.pose_body_T, initial["pose_body_T"])
    action = next(action for action, row in zip(actions, checks) if row["valid"])
    following = environment.step(action)
    assert following["accepted"]
    assert not np.array_equal(following["pose_body_T"], initial["pose_body_T"])
    assert (
        following["graph"] == environment.extractor(following["pose_world_T"])["observable_graph"]
    )
    assert following["graph"] != initial["graph"]
    np.testing.assert_allclose(
        environment.world_from_body @ following["pose_body_T"], following["pose_world_T"]
    )
    rejected = environment.step([1000, 0, 0, 0, 0, 0])
    assert not rejected["accepted"]
    np.testing.assert_array_equal(environment.pose_body_T, following["pose_body_T"])
    assert rejected["graph"] == following["graph"]
