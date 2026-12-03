"""Closed-loop causality and accounting with controlled physical observations."""

from copy import deepcopy
import json

import numpy as np
import pytest

from sonograph.engine.closed_loop import json_value, run_episode, summarize
from sonograph.planning.candidates import action_to_transform
from sonograph.planning.goal_planner import bound_plan_action, continuation_action


def packed_graph(marker):
    """Use an observed-state marker distinct from every imagined state."""
    return {
        "node_features": np.full((7, 8), marker, dtype=np.float32),
        "node_ids": np.arange(7, dtype=np.int16),
        "node_labels": np.arange(7, dtype=np.int16),
        "node_valid_mask": np.ones(7, dtype=bool),
        "triplet_index": np.zeros((53, 2), dtype=np.int16),
        "relation_type": np.zeros(53, dtype=np.int16),
        "triplet_valid_mask": np.zeros(53, dtype=bool),
        "pair_index": np.zeros((21, 2), dtype=np.int16),
        "pair_features": np.zeros((21, 4), dtype=np.float32),
        "pair_valid_mask": np.zeros(21, dtype=bool),
    }


class PhysicalEnvironment:
    case = "00037"

    def __init__(self, success_at=None, reject_at=None):
        self.success_at = success_at
        self.reject_at = reject_at
        self.accepted_steps = 0
        self.actions = []
        self.position = 0.0

    def observation(self, force_goal=False):
        pose = np.eye(4)
        pose[0, 3] = self.position
        world = pose.copy()
        world[1, 3] = 100
        return {
            "graph": {"is_goal": force_goal or self.accepted_steps == self.success_at},
            "packed_graph": packed_graph(10 + self.accepted_steps),
            "pose_body_T": pose,
            "pose_world_T": world,
        }

    def reset(self, _start_id):
        return self.observation()

    def step(self, action):
        self.actions.append(np.asarray(action).copy())
        if len(self.actions) == self.reject_at:
            # Even a spurious success graph returned with a rejected action
            # must not enter the observation history or success counter.
            return self.observation(force_goal=True) | {
                "audit": {"status": "SURFACE_CONTACT_FAILURE"}
            }
        self.accepted_steps += 1
        self.position += float(action[0])
        return self.observation() | {"audit": {"status": "PASS"}}


class ObservedMatcher:
    def match_graph(self, graph):
        return {
            "matched": graph["is_goal"],
            "best_distance": 0.0 if graph["is_goal"] else 1.0,
        }


class ScriptedPlanner:
    config = {"organ": "gallbladder"}

    def __init__(self, first_match=3, plans_before_failure=None, no_goal_reason="NO_GOAL_REACHED"):
        self.first_match = first_match
        self.plans_before_failure = plans_before_failure
        self.no_goal_reason = no_goal_reason
        self.batches = []

    def plan(self, batch, step, next_center):
        self.batches.append(deepcopy(batch))
        none = self.plans_before_failure is not None and step > self.plans_before_failure
        poses = np.repeat(np.eye(4)[None], 10, axis=0)
        # Deliberately different from physical feedback, which moves 1 mm.
        poses[:, 0, 3] = np.arange(100, 110)
        action = np.array([1.0, 0, 0, 0, 0, 0])
        return {
            "selected_index": None if none else 0,
            "selection_reason": self.no_goal_reason if none else "SHORTEST_GOAL_REACHING_PATH",
            "traces": [{"predicted_pose_body_T": poses}],
            "actions": action[None],
            "summaries": [{"first_match_frame": None if none else self.first_match}],
            "candidate_metadata": [{}],
            "first_chunks": [poses],
            "selected_action": None if none else action,
        }


def run(tmp_path, environment, planner, **kwargs):
    return run_episode(
        environment,
        planner,
        ObservedMatcher(),
        "00037_goal_radial_start_001",
        {},
        np.ones(1, dtype=bool),
        tmp_path,
        save_traces=False,
        **kwargs,
    )


def test_imagined_match_is_not_success_and_history_uses_actual_feedback(tmp_path):
    environment = PhysicalEnvironment()
    planner = ScriptedPlanner(first_match=1, plans_before_failure=1)
    report = run(tmp_path, environment, planner)
    assert not report["success"]
    assert report["terminal_status"] == "NO_GOAL_REACHED"
    assert report["executed_steps"] == 1
    assert len(report["states"]) == 2
    assert len(planner.batches) == 2
    second_history = planner.batches[1]["history"]
    assert second_history["pose_body_T"][0, -1, 0, 3] == 1
    assert second_history["node_features"][0, -1, 0, 0] == 11
    assert planner.batches[1]["history_valid_mask"].sum() == 2
    assert report["actual_path_length_mm"] == 1


def test_observed_success_stops_execution_inside_long_horizon(tmp_path):
    environment = PhysicalEnvironment(success_at=2)
    report = run(tmp_path, environment, ScriptedPlanner(first_match=8), execute_horizon=10)
    assert report["success"]
    assert report["executed_steps"] == 2
    assert report["planning_steps"] == 1
    assert len(environment.actions) == 2
    assert len(report["states"]) == 3
    assert report["states"][-1]["goal_match"]["matched"]


def test_rejected_motion_cannot_append_or_count_success(tmp_path):
    environment = PhysicalEnvironment(reject_at=2)
    report = run(tmp_path, environment, ScriptedPlanner(first_match=8), execute_horizon=5)
    assert report["terminal_status"] == "SURFACE_CONTACT_FAILURE"
    assert not report["success"]
    assert report["executed_steps"] == 1
    assert len(report["states"]) == 2
    assert not report["states"][-1]["goal_match"]["matched"]
    assert len(report["planning"][0]["execution"]) == 2
    assert report["actual_path_length_mm"] == 1


def test_execution_never_passes_first_imagined_match(tmp_path):
    environment = PhysicalEnvironment()
    planner = ScriptedPlanner(first_match=2, plans_before_failure=1)
    report = run(tmp_path, environment, planner, execute_horizon=10)
    assert report["executed_steps"] == 2
    assert len(environment.actions) == 2
    assert report["planning_steps"] == 2
    assert report["terminal_status"] == "NO_GOAL_REACHED"


def test_execution_budget_truncates_long_horizon(tmp_path):
    environment = PhysicalEnvironment()
    report = run(
        tmp_path, environment, ScriptedPlanner(first_match=8), execute_horizon=10, max_steps=3
    )
    assert report["executed_steps"] == 3
    assert report["terminal_status"] == "MAX_EXECUTED_STEPS"
    assert len(environment.actions) == 3


def test_long_horizon_preserves_bounded_predicted_physical_action(tmp_path):
    expected = np.asarray([1.0, 0, 0, 0, 0, 0.1])

    class RotatingPlanner(ScriptedPlanner):
        def plan(self, batch, step, next_center):
            result = super().plan(batch, step, next_center)
            poses = result["first_chunks"][0]
            poses[1] = poses[0] @ action_to_transform(expected)
            return result

    environment = PhysicalEnvironment()
    run(tmp_path, environment, RotatingPlanner(), execute_horizon=5, max_steps=2)
    np.testing.assert_allclose(environment.actions[1], expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "action,scale",
    [
        ([1.0, 0.2, -0.1, 0.02, 0.03, 0.1], 1.0),
        ([8.0, 0, 0, 0, 0, np.radians(20)], 0.5),
        ([9.0, 0, 0, 0, 0, np.radians(40)], 0.25),
    ],
)
def test_plan_action_bounds_scale_physical_vector_and_are_idempotent(action, scale):
    original = np.asarray(action)
    unchanged = original.copy()
    bounded = bound_plan_action(original)
    np.testing.assert_array_equal(original, unchanged)
    np.testing.assert_array_equal(bounded, original * scale)
    np.testing.assert_array_equal(bound_plan_action(bounded), bounded)
    assert np.linalg.norm(bounded[:3]) <= 4.0 + 1e-10
    assert np.linalg.norm(bounded[3:]) <= np.radians(10) + 1e-10


def test_continuation_preserves_translation_rotvec_action_encoding():
    action = np.asarray([1.0, 0.2, 0, 0.02, 0.03, 0.1])
    first = action_to_transform(np.asarray([10.0, 20.0, 30.0, 0.1, 0.2, 0.3]))
    second = first @ action_to_transform(action)
    recovered = continuation_action(np.stack((first, second)), 0, np.zeros(6))
    np.testing.assert_allclose(recovered, action, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(bound_plan_action(recovered), recovered)


def test_goal_at_initial_observation_is_zero_action_success(tmp_path):
    environment = PhysicalEnvironment(success_at=0)
    planner = ScriptedPlanner()
    report = run(tmp_path, environment, planner)
    assert report["success"]
    assert report["executed_steps"] == report["planning_steps"] == 0
    assert not environment.actions and not planner.batches
    assert len(report["states"]) == 1
    assert report["actual_path_length_mm"] == 0


@pytest.mark.parametrize("reason", ["NO_GOAL_REACHED", "NO_EXECUTABLE_CANDIDATE"])
def test_every_no_action_trial_is_persisted_and_counted(tmp_path, reason):
    report = run(
        tmp_path,
        PhysicalEnvironment(),
        ScriptedPlanner(plans_before_failure=0, no_goal_reason=reason),
    )
    saved = json.loads((tmp_path / "episode.json").read_text())
    selection = json.loads((tmp_path / "planning/step_001/selection.json").read_text())
    assert saved["terminal_status"] == selection["event"] == reason
    assert saved["executed_steps"] == 0 and not saved["success"]
    summary = summarize([report], expected_count=1)
    assert summary["complete"]
    assert summary["successes"] == 0 and summary["success_rate"] == 0
    assert summary["status_counts"] == {reason: 1}
    assert summary["by_case"]["00037"]["episodes"] == 1


def test_default_policy_does_not_truncate_at_predicted_stop(tmp_path):
    class DefaultPlanner(ScriptedPlanner):
        config = {"organ": "gallbladder", "planner": {"selector": "trajectory_consensus"}}

    environment = PhysicalEnvironment()
    report = run(
        tmp_path, environment, DefaultPlanner(first_match=1), execute_horizon=5, max_steps=3
    )
    assert report["executed_steps"] == 3
    assert report["planning_steps"] == 1
    assert not report["success"]


def test_default_policy_reset_and_initial_observation_do_not_advance_stop(tmp_path):
    class PersistentStop:
        def __init__(self):
            self.streak = 100

        def reset(self):
            self.streak = 0

        def initial_match(self, graph):
            return {"matched": False, "persistence_count": self.streak}

        def match_graph(self, graph):
            self.streak += 1
            return {"matched": self.streak >= 3, "persistence_count": self.streak}

    class DefaultPlanner(ScriptedPlanner):
        config = {"organ": "gallbladder", "planner": {"selector": "trajectory_consensus"}}

    matcher = PersistentStop()
    report = run_episode(
        PhysicalEnvironment(),
        DefaultPlanner(),
        matcher,
        "start",
        {},
        np.ones(1, dtype=bool),
        tmp_path,
        save_traces=False,
    )
    assert report["success"]
    assert report["executed_steps"] == 3
    assert report["states"][0]["goal_match"]["persistence_count"] == 0
    assert report["states"][-1]["goal_match"]["persistence_count"] == 3


def test_progress_reports_each_plan_and_step_without_changing_the_episode(tmp_path):
    reports = []
    baseline = run(tmp_path / "plain", PhysicalEnvironment(success_at=3), ScriptedPlanner())
    report = run(
        tmp_path / "live",
        PhysicalEnvironment(success_at=3),
        ScriptedPlanner(),
        on_progress=reports.append,
    )
    # Initial state, then one plan and one executed step per Execute-1 iteration.
    assert [(r["executed_steps"], len(r["planning"])) for r in reports] == [
        (0, 0),
        (0, 1),
        (1, 1),
        (1, 2),
        (2, 2),
        (2, 3),
        (3, 3),
    ]
    assert all(r["terminal_status"] == "RUNNING" and not r["success"] for r in reports)
    assert [len(r["states"]) for r in reports] == [1, 1, 2, 2, 3, 3, 4]
    json.dumps(reports)  # saved as the live episode.json after every update
    for key in ("terminal_status", "executed_steps", "planning_steps", "actual_path_length_mm"):
        assert report[key] == baseline[key]
    assert json_value(report["states"]) == json_value(baseline["states"])
    assert json.loads((tmp_path / "live/episode.json").read_text())["terminal_status"] == "SUCCESS"


def test_stop_request_ends_before_the_next_plan(tmp_path):
    environment = PhysicalEnvironment()
    planner = ScriptedPlanner(first_match=8)
    report = run(tmp_path, environment, planner, should_stop=lambda: len(planner.batches) == 2)
    assert report["terminal_status"] == "STOPPED"
    assert not report["success"]
    assert report["planning_steps"] == 2
    assert report["executed_steps"] == 2
    assert len(environment.actions) == 2
