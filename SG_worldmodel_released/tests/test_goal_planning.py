"""Behavioral tests for full-SG matching and goal-reaching path selection."""

from copy import deepcopy

import numpy as np
import pytest

from sonograph.planning.goal_matching import GoalMatcher, PAIRS, first_persistent_match
from sonograph.planning.shortest_path import select_shortest_path


def graph_arrays():
    nodes = np.zeros((7, 8), dtype=np.float32)
    nodes[:3] = [1, 0.1, 0.2, 0.3, 0.4, 0.25, 0.4, 0.05]
    mask = np.asarray([True, True, True, False, False, False, False])
    pairs = np.zeros((21, 4), dtype=np.float32)
    valid = mask[PAIRS[:, 0]] & mask[PAIRS[:, 1]]
    pairs[valid] = [0.1, -0.2, 0.3, 0.5]
    return {
        "node_features": nodes,
        "node_valid_mask": mask,
        "pair_features": pairs,
        "pair_index": PAIRS.copy(),
        "pair_valid_mask": valid,
        "triplet_index": np.asarray([[0, 2], [1, 2], [-1, -1]]),
        "relation_type": np.asarray([0, 1, -1]),
        "triplet_valid_mask": np.asarray([True, True, False]),
    }


def matcher(goals=None, threshold=0.01, **kwargs):
    goals = [graph_arrays()] if goals is None else goals
    arrays = {key: np.stack([goal[key] for goal in goals]) for key in goals[0]}
    normalization = {
        "node_continuous": {"std_safe": [1] * 8},
        "pair_continuous": {"std_safe": [1] * 4},
    }
    return GoalMatcher("gallbladder", arrays, normalization, threshold, **kwargs)


def trace(frames, points):
    rename = {
        "node_features": "predicted_node_features_raw",
        "node_valid_mask": "predicted_node_valid_mask",
        "pair_features": "predicted_pair_features_raw",
        "pair_valid_mask": "predicted_pair_valid_mask",
        "triplet_index": "predicted_triplet_index",
        "relation_type": "predicted_relation_type",
        "triplet_valid_mask": "predicted_triplet_valid_mask",
    }
    result = {
        target: np.stack([frame[source] for frame in frames]) for source, target in rename.items()
    }
    poses = np.repeat(np.eye(4)[None], len(frames), axis=0)
    poses[:, :3, 3] = points
    result["predicted_pose_body_T"] = poses
    return result


def different_graph():
    graph = graph_arrays()
    graph["node_features"][:3] += 4
    return graph


def test_exact_graph_matches_and_each_component_changes_distance():
    matching = matcher(threshold=0)
    graph = graph_arrays()
    exact = matching.match_arrays(graph)
    assert exact["matched"]
    assert exact["distance"] == 0
    edits = (
        ("node", lambda g: g["node_features"].__setitem__((0, 4), 1.4)),
        ("pair", lambda g: g["pair_features"].__setitem__((0, 2), 1.3)),
        ("relation", lambda g: g["triplet_valid_mask"].__setitem__(0, False)),
        ("presence", lambda g: g["node_valid_mask"].__setitem__(0, False)),
    )
    for component, edit in edits:
        changed = deepcopy(graph)
        edit(changed)
        result = matching.match_arrays(changed)
        assert not result["matched"]
        assert result["components"][component][0] > 0


def test_padding_is_ignored_and_nonfinite_valid_features_are_rejected():
    graph = graph_arrays()
    graph["node_features"][3:] = np.nan
    graph["pair_features"][~graph["pair_valid_mask"]] = np.nan
    assert matcher().match_arrays(graph)["matched"]
    graph["node_features"][0, 2] = np.nan
    result = matcher().match_arrays(graph)
    assert not result["matched"]
    assert np.isinf(result["distance"])


def test_target_presence_is_required_even_with_large_threshold():
    graph = graph_arrays()
    graph["node_valid_mask"][2] = False
    result = matcher(threshold=1e6).match_arrays(graph)
    assert not result["matched"]
    assert not result["target_visible"]


def test_matching_uses_training_relation_representation_and_is_pair_order_invariant():
    graph = graph_arrays()
    graph["triplet_index"][:2] = graph["triplet_index"][:2, ::-1]
    assert matcher(threshold=0).match_arrays(graph)["matched"]
    order = np.arange(20, -1, -1)
    for key in ("pair_index", "pair_features", "pair_valid_mask"):
        graph[key] = graph[key][order]
    assert matcher(threshold=0).match_arrays(graph)["matched"]


def test_batched_matching_padding_goals_and_normalization():
    goal = graph_arrays()
    other = different_graph()
    padded = deepcopy(goal)
    padded["node_valid_mask"][:] = False
    matching = matcher([goal, other, padded], goal_valid_mask=[True, True, False])
    stacked = {key: np.stack([other[key], goal[key]]) for key in goal}
    result = matching.match_arrays(stacked)
    assert result["passing_goals"].tolist() == [[False, True], [True, False]]
    assert result["goal_distances"].shape == (2, 2)
    changed = deepcopy(goal)
    changed["node_features"][:3] += 1
    assert matching.match_arrays(changed)["components"]["node"][0] == pytest.approx(1.0)


def test_same_goal_persistence_cannot_accumulate_across_different_goals():
    first, goal_indices = first_persistent_match(
        [[True, False], [False, True], [True, False], [True, False], [True, False]], 3
    )
    assert first == 5
    assert goal_indices == [0]


def test_path_includes_initial_to_first_pose_and_stops_at_first_goal():
    goal, miss = graph_arrays(), different_graph()
    initial = np.eye(4)
    initial[0, 3] = 10
    traces = [
        trace([goal, miss], [[1, 0, 0], [2, 0, 0]]),
        trace([miss, goal, miss], [[11, 0, 0], [12, 0, 0], [45, 0, 0]]),
    ]
    result = select_shortest_path(traces, initial, matcher())
    assert result["selected_index"] == 1
    assert result["summaries"][1]["path_length_to_goal_mm"] == 2
    assert result["summaries"][1]["first_match_frame"] == 2
    assert result["selection_reason"] == "SHORTEST_GOAL_REACHING_PATH"


def test_no_matching_candidate_returns_no_action_unless_fallback_explicit():
    miss = different_graph()
    candidate = trace([miss], [[1, 0, 0]])
    strict = select_shortest_path([candidate], np.eye(4), matcher())
    assert strict["selected_index"] is None
    assert strict["selection_reason"] == "NO_GOAL_REACHED"
    exploratory = select_shortest_path([candidate], np.eye(4), matcher(), fallback="closest_graph")
    assert exploratory["selected_index"] == 0
    assert exploratory["selection_reason"] == "CLOSEST_GRAPH_FALLBACK"
    assert not exploratory["predicted_goal_reached"]


def test_pose_invalidity_blocks_later_matches_but_not_earlier_matches():
    goal, miss = graph_arrays(), different_graph()
    early = trace([goal, miss], [[1, 0, 0], [100, 0, 0]])
    late = trace([miss, goal], [[100, 0, 0], [101, 0, 0]])
    result = select_shortest_path([early, late], np.eye(4), matcher())
    assert result["selected_index"] == 0
    assert result["summaries"][0]["valid_prefix_frames"] == 1
    assert result["summaries"][1]["valid_prefix_frames"] == 0
    invalid_surface = select_shortest_path([early], np.eye(4), matcher(), execution_valid=[False])
    assert invalid_surface["selected_index"] is None
    assert invalid_surface["selection_reason"] == "NO_EXECUTABLE_CANDIDATE"


def test_empty_trace_and_empty_candidate_set():
    empty = trace([graph_arrays()], [[1, 0, 0]])
    empty = {key: value[:0] for key, value in empty.items()}
    result = matcher().match_trace(empty)
    assert result["first_match_frame"] is None
    assert result["best_frame"] is None
    assert select_shortest_path([empty], np.eye(4), matcher())["selected_index"] is None
    assert select_shortest_path([], np.eye(4), matcher())["selected_index"] is None
