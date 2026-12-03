"""Canonical Gallbladder Real-STOP rule used by rollout and saved-data replay."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


FEATURES = ("area", "centroid_x", "centroid_y", "bbox_width", "bbox_height")
THRESHOLDS = np.asarray(
    [6.6440593142, 2.0600019172, 3.1793470277, 5.3, 4.9166666667],
    dtype=np.float64,
)
SCALES = np.asarray(
    [
        0.002629834361869107,
        0.034732931282666024,
        0.024972929551058787,
        0.01915708812260536,
        0.030534351145038163,
    ],
    dtype=np.float64,
)
TARGET_NODE = "organ_3"
TARGET_LABEL = 3
RETAINED_RELATIONS = frozenset(("is adjacent to", "is left of"))
PERSISTENCE = 3
RULE_ID = "GALLBLADDER_PRIMARY3_P99_ADJACENT_LEFT_OF_PERSISTENCE3"


@dataclass(frozen=True)
class Goal:
    goal_id: str
    graph: dict
    features: np.ndarray


def target_features(graph: dict) -> np.ndarray | None:
    node = next(
        (row for row in graph.get("nodes", []) if int(row.get("label", -1)) == TARGET_LABEL),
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
    result = []
    for row in rows:
        graph = row["clean_goal_sg"] if "clean_goal_sg" in row else row["observable_graph"]
        features = target_features(graph)
        if features is None:
            raise ValueError(f"Goal {row['goal_id']} does not contain Gallbladder")
        result.append(Goal(str(row["goal_id"]), graph, features))
    if len(result) != 3:
        raise ValueError(f"Gallbladder Real STOP requires exactly three Goals, got {len(result)}")
    return result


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


def relations_compatible(
    current: dict,
    goal: dict,
    ignored_relation_nodes: Iterable[str] = (),
) -> tuple[bool, dict]:
    ignored = set(ignored_relation_nodes)
    common = (_node_ids(current) & _node_ids(goal)) - {TARGET_NODE} - ignored
    current_projected = {
        row for row in _target_relations(current) if _other_endpoint(row) in common
    }
    goal_projected = {row for row in _target_relations(goal) if _other_endpoint(row) in common}
    compatible = bool(current_projected and goal_projected and current_projected == goal_projected)
    return compatible, {
        "jointly_visible_nodes": sorted(common),
        "current_relations": [list(row) for row in sorted(current_projected)],
        "goal_relations": [list(row) for row in sorted(goal_projected)],
    }


def frame_condition(
    graph: dict,
    goals: list[Goal],
    ignored_relation_nodes: Iterable[str] = (),
) -> dict:
    current = target_features(graph)
    if current is None:
        return {
            "gb_visible": False,
            "single_frame_condition": False,
            "passing_goal_ids": [],
            "goal_diagnostics": [],
        }
    passing = []
    diagnostics = []
    for goal in goals:
        deviations = np.abs(current - goal.features) / SCALES
        feature_pass = bool(np.all(deviations < THRESHOLDS))
        relation_pass, relation_detail = relations_compatible(
            graph, goal.graph, ignored_relation_nodes
        )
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
        "gb_visible": True,
        "single_frame_condition": bool(passing),
        "passing_goal_ids": passing,
        "goal_diagnostics": diagnostics,
    }


def replay(
    graphs: Iterable[dict],
    goals: list[Goal],
    ignored_relation_nodes: Iterable[str] = (),
    persistence: int = PERSISTENCE,
) -> dict:
    if persistence < 1:
        raise ValueError("persistence must be positive")
    streak = 0
    first_stop = None
    first_passing = []
    timeline = []
    for step, graph in enumerate(graphs, 1):
        row = frame_condition(graph, goals, ignored_relation_nodes)
        streak = streak + 1 if row["single_frame_condition"] else 0
        stop = streak >= persistence and first_stop is None
        if stop:
            first_stop = step
            first_passing = list(row["passing_goal_ids"])
        timeline.append(
            {
                "step": step,
                "gb_visible": row["gb_visible"],
                "single_frame_condition": row["single_frame_condition"],
                "consecutive_streak": streak,
                "persistent_stop": stop,
                "passing_goal_ids": row["passing_goal_ids"],
            }
        )
    return {
        "rule_id": RULE_ID,
        "persistence": persistence,
        "first_stop_step": first_stop,
        "first_stop_passing_goals": first_passing,
        "timeline": timeline,
    }
