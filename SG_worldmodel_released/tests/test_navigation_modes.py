"""Legacy and hybrid navigation modes, arrival criteria and frozen STOP rules."""

import copy

import numpy as np
import pytest

from sonograph.engine.closed_loop import run_episode
from sonograph.planning.goal_planner import GoalDirectedPlanner
from sonograph.planning.modes import navigation_mode
from sonograph.stop import pancreas
from sonograph.stop.arrival import ArrivalCriterion
from sonograph.stop.frozen import verify_frozen
from sonograph.utils import load_config
from test_closed_loop import PhysicalEnvironment, ScriptedPlanner

CONFIGS = {
    "baselines/gallbladder_legacy": ("legacy", None, "stop"),
    "baselines/pancreas_legacy": ("legacy", None, "stop"),
    "gallbladder": ("hybrid", "closest_graph", "stop"),
    "pancreas": ("hybrid", "closest_graph", "stop"),
    "baselines/gallbladder_strict": ("hybrid", "none", "full_sg"),
    "baselines/pancreas_strict": ("hybrid", "none", "full_sg"),
}


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_configs_declare_their_mode(name):
    config = load_config(f"configs/{name}.yaml")
    mode = navigation_mode(config)
    assert (mode["mode"], mode["no_match_fallback"], mode["arrival"]) == CONFIGS[name]
    verify_frozen(config["organ"], config["stop"])


def test_mode_options_are_validated():
    legacy = load_config("configs/baselines/gallbladder_legacy.yaml")
    hybrid = load_config("configs/gallbladder.yaml")
    for config, key, value in (
        (legacy, "arrival", "full_sg"),
        (legacy, "selector", "goal_shortest_path"),
        (hybrid, "no_match_fallback", "nearest"),
        (hybrid, "arrival", "anything"),
        (hybrid, "mode", "other"),
    ):
        broken = copy.deepcopy(config)
        broken["planner"][key] = value
        with pytest.raises(ValueError):
            navigation_mode(broken)
    # Configs without planner.mode are read by selector.
    unlabeled = copy.deepcopy(hybrid)
    del unlabeled["planner"]["mode"]
    assert navigation_mode(unlabeled)["mode"] == "hybrid"


def test_frozen_stop_rules_reject_changes(monkeypatch):
    config = load_config("configs/pancreas.yaml")
    verify_frozen("pancreas", config["stop"])
    monkeypatch.setattr(pancreas, "THRESHOLDS", pancreas.THRESHOLDS * 1.5)
    with pytest.raises(RuntimeError, match="thresholds"):
        verify_frozen("pancreas", config["stop"])
    gallbladder = load_config("configs/gallbladder.yaml")
    gallbladder["stop"]["case_overrides"] = {}
    with pytest.raises(RuntimeError, match="case_overrides"):
        verify_frozen("gallbladder", gallbladder["stop"])


def test_planner_fallback_comes_from_config():
    config = load_config("configs/gallbladder.yaml")
    assert GoalDirectedPlanner(None, config, None, lambda *a: []).fallback == "closest_graph"
    strict = load_config("configs/baselines/gallbladder_strict.yaml")
    assert GoalDirectedPlanner(None, strict, None, lambda *a: []).fallback == "none"
    config["planner"]["no_match_fallback"] = "nearest"
    with pytest.raises(ValueError):
        GoalDirectedPlanner(None, config, None, lambda *a: [])


class FullSG:
    """Full-SG stand-in: an observed graph matches when it is marked as goal."""

    def match_graph(self, graph):
        hit = bool(graph.get("full", False))
        return {"matched": hit, "best_distance": 0.0 if hit else 1.0, "target_visible": True}


class Stop:
    """STOP stand-in with real persistence semantics (3 frames, initial not counted)."""

    def reset(self):
        self.count = 0

    def initial_match(self, graph):
        return {"matched": False, "persistence_count": 0}

    def update(self, graph):
        self.count = self.count + 1 if graph.get("stop", False) else 0
        return {"matched": self.count >= 3, "persistence_count": self.count}


@pytest.mark.parametrize("arrival", ["stop", "full_sg"])
def test_arrival_criterion_records_both_and_ends_on_one(arrival):
    criterion = ArrivalCriterion(FullSG(), Stop(), arrival)
    assert not criterion.initial_match({})["matched"]
    frames = [{"stop": True}, {"stop": True, "full": True}, {"stop": True}, {}]
    results = [criterion.match_graph(frame) for frame in frames]
    expected = [False, False, True, False] if arrival == "stop" else [False, True, False, False]
    assert [r["matched"] for r in results] == expected
    assert criterion.summary() == {
        "arrival": arrival,
        "first_full_sg_match_step": 2,
        "first_stop_rule_step": 3,
    }
    criterion.reset()
    assert criterion.summary()["first_stop_rule_step"] is None
    with pytest.raises(ValueError):
        ArrivalCriterion(FullSG(), Stop(), "other")


class GoalEnvironment(PhysicalEnvironment):
    """STOP-like signal from the third accepted step on."""

    def observation(self, force_goal=False):
        row = super().observation(force_goal)
        row["graph"] = {"stop": self.accepted_steps >= 1, "full": False}
        return row


class FallbackPlanner(ScriptedPlanner):
    """Always selects a closest-graph branch, which has no imagined match frame."""

    config = {"organ": "gallbladder", "planner": {"selector": "goal_shortest_path"}}

    def plan(self, batch, step, next_center):
        plan = super().plan(batch, step, next_center)
        plan["selection_reason"] = "CLOSEST_GRAPH_FALLBACK"
        plan["summaries"] = [{"first_match_frame": None}]
        return plan


def test_hybrid_episode_with_fallback_branches_and_stop_arrival(tmp_path):
    criterion = ArrivalCriterion(FullSG(), Stop(), "stop")
    report = run_episode(
        GoalEnvironment(),
        FallbackPlanner(),
        criterion,
        "00037_goal_radial_start_001",
        {},
        np.ones(1, dtype=bool),
        tmp_path,
        max_steps=10,
        save_traces=False,
    )
    assert report["success"] and report["terminal_status"] == "SUCCESS"
    assert report["executed_steps"] == 3
    assert report["arrival"] == "stop"
    assert report["first_stop_rule_step"] == 3
    assert report["first_full_sg_match_step"] is None
    assert report["states"][-1]["goal_match"]["persistence_count"] == 3
