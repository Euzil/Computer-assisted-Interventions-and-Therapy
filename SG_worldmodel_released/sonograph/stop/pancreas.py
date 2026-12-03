"""Canonical Pancreas development Real-STOP rule.

The rule is intentionally labelled DIAGNOSTIC_DEV.  This module is the single
implementation used by saved-data replay and is also importable by the P6
runner; review decisions are not part of the STOP predicate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


FEATURES = ("area", "centroid_x", "centroid_y", "bbox_width", "bbox_height")
THRESHOLDS = np.asarray([3.0, 7.068626494249052, 7.0, 2.5, 5.0], dtype=np.float64)
SCALES = np.asarray(
    [
        0.0050939331013034606,
        0.02829403989059509,
        0.018758252949030385,
        0.04310344827586207,
        0.033078880407124645,
    ],
    dtype=np.float64,
)
TARGET_NODE = "organ_7"
TARGET_LABEL = 7
RETAINED_RELATIONS = frozenset(("is adjacent to", "is left of"))
PERSISTENCE = 3
RULE_ID = "PANCREAS_CASE00037_DEV19_FEATURE_RELATION_PERSISTENCE3"
STOP_STATUS = "DIAGNOSTIC_DEV"


@dataclass(frozen=True)
class Goal:
    goal_id: str
    graph: dict
    features: np.ndarray


def target_features(graph: dict) -> np.ndarray | None:
    node = next(
        (
            row
            for row in graph.get("nodes", [])
            if str(row.get("node_id")) == TARGET_NODE and int(row.get("label", -1)) == TARGET_LABEL
        ),
        None,
    )
    if node is None:
        return None
    return np.asarray(
        [
            node["area_ratio"],
            node["centroid_norm"][0],
            node["centroid_norm"][1],
            node["bbox_norm"][2],
            node["bbox_norm"][3],
        ],
        dtype=np.float64,
    )


def prepare_goals(rows: Iterable[dict]) -> list[Goal]:
    goals = []
    for row in rows:
        graph = row["observable_graph"]
        features = target_features(graph)
        if features is None or not np.isfinite(features).all():
            raise ValueError(f"Goal {row['goal_id']} does not contain a finite Pancreas node")
        goals.append(Goal(str(row["goal_id"]), graph, features))
    if len(goals) != 3:
        raise ValueError(f"Pancreas Real STOP requires exactly three valid Goals, got {len(goals)}")
    return goals


def _node_ids(graph: dict) -> set[str]:
    return {str(row["node_id"]) for row in graph.get("nodes", [])}


def _target_relations(graph: dict) -> set[tuple[str, str, str]]:
    return {
        (str(row["subject"]), str(row["predicate"]), str(row["object"]))
        for row in graph.get("triplets", [])
        if (row["subject"] == TARGET_NODE or row["object"] == TARGET_NODE)
        and row["predicate"] in RETAINED_RELATIONS
    }


def _other_endpoint(row: tuple[str, str, str]) -> str:
    return row[2] if row[0] == TARGET_NODE else row[0]


def relations_compatible(current: dict, goal: dict) -> tuple[bool, dict]:
    common = (_node_ids(current) & _node_ids(goal)) - {TARGET_NODE}
    current_projected = {
        row for row in _target_relations(current) if _other_endpoint(row) in common
    }
    goal_projected = {row for row in _target_relations(goal) if _other_endpoint(row) in common}
    compatible = bool(current_projected and goal_projected and current_projected == goal_projected)
    return compatible, {
        "jointly_visible_non_target_nodes": sorted(common),
        "current_projected": [list(row) for row in sorted(current_projected)],
        "goal_projected": [list(row) for row in sorted(goal_projected)],
    }


def frame_condition(graph: dict, goals: list[Goal]) -> dict:
    current = target_features(graph)
    if current is None:
        return {
            "pancreas_visible": False,
            "single_frame_condition": False,
            "passing_goal_ids": [],
            "goal_diagnostics": [],
        }
    passing = []
    diagnostics = []
    for goal in goals:
        deviations = np.abs(goal.features - current) / SCALES
        feature_pass = bool(np.all(deviations < THRESHOLDS))
        relation_pass, relation_detail = relations_compatible(graph, goal.graph)
        passed = feature_pass and relation_pass
        if passed:
            passing.append(goal.goal_id)
        diagnostics.append(
            {
                "goal_id": goal.goal_id,
                "normalized_deviations": dict(zip(FEATURES, deviations.tolist())),
                "feature_pass": feature_pass,
                "relation_pass": relation_pass,
                "relation_detail": relation_detail,
                "passed": passed,
            }
        )
    return {
        "pancreas_visible": True,
        "single_frame_condition": bool(passing),
        "passing_goal_ids": passing,
        "goal_diagnostics": diagnostics,
    }


def condition(graph: dict, goals: list[Goal]) -> tuple[bool, list[dict]]:
    """Compatibility wrapper used by the online P6 renderer."""
    row = frame_condition(graph, goals)
    passing = [item for item in row["goal_diagnostics"] if item["passed"]]
    return row["single_frame_condition"], passing


def replay(graphs: Iterable[dict], goals: list[Goal], persistence: int = PERSISTENCE) -> dict:
    if persistence < 1:
        raise ValueError("persistence must be positive")
    streak = 0
    first_stop = None
    first_passing = []
    timeline = []
    for step, graph in enumerate(graphs, 1):
        row = frame_condition(graph, goals)
        streak = streak + 1 if row["single_frame_condition"] else 0
        stop = streak >= persistence and first_stop is None
        if stop:
            first_stop = step
            first_passing = list(row["passing_goal_ids"])
        timeline.append(
            {
                "step": step,
                "target_visible": row["pancreas_visible"],
                "single_frame_condition": row["single_frame_condition"],
                "consecutive_streak": streak,
                "persistent_stop": stop,
                "passing_goal_ids": row["passing_goal_ids"],
            }
        )
    return {
        "rule_id": RULE_ID,
        "stop_status": STOP_STATUS,
        "persistence": persistence,
        "first_stop_step": first_stop,
        "first_stop_passing_goals": first_passing,
        "timeline": timeline,
    }
