"""Observed STOP migration checks, including persistence and goal membership."""

from copy import deepcopy

import pytest

from sonograph.stop.controller import DefaultStopController


def graph(organ, area=0.1, predicate="is left of"):
    label = 3 if organ == "gallbladder" else 7
    target = f"organ_{label}"
    return {
        "nodes": [
            {
                "node_id": target,
                "label": label,
                "area_ratio": area,
                "centroid_norm": [0.4, 0.5],
                "bbox_norm": [0.1, 0.2, 0.3, 0.4],
            },
            {"node_id": "organ_1", "label": 1},
        ],
        "triplets": [{"subject": target, "predicate": predicate, "object": "organ_1"}],
    }


def rows(organ):
    result = [
        {"goal_id": f"primary__{i}", "clean_goal_sg": graph(organ, area)}
        for i, area in enumerate((0.1, 0.4, 0.7))
    ]
    if organ == "gallbladder":
        result += [
            {"goal_id": f"secondary__{i}", "clean_goal_sg": graph(organ, 0.95)} for i in range(2)
        ]
    return result


def controller(organ, *, case="00001", goal_rows=None):
    return DefaultStopController(
        {"organ": organ}, rows(organ) if goal_rows is None else goal_rows, case=case
    )


@pytest.mark.parametrize("organ", ["gallbladder", "pancreas"])
def test_initial_is_diagnostic_and_three_executed_frames_can_match_different_goals(organ):
    stop = controller(organ)
    initial = stop.initial_match(graph(organ))
    assert initial["single_frame_condition"]
    assert not initial["matched"]
    assert initial["persistence_count"] == 0
    assert not initial["diagnostics"]["counted_observation"]
    for index, area in enumerate((0.1, 0.4, 0.7), 1):
        match = stop.match_graph(graph(organ, area))
        assert match["passing_goal_ids"] == [f"primary__{index - 1}"]
        assert match["persistence_count"] == index
        assert match["matched"] == (index == 3)
    assert match["diagnostics"]["post_execution_observation_count"] == 3
    stop.reset()
    assert stop.update(graph(organ))["persistence_count"] == 1


@pytest.mark.parametrize("organ", ["gallbladder", "pancreas"])
@pytest.mark.parametrize("failure", ["absent", "nan", "empty_relations"])
def test_failed_observation_clears_persistence(organ, failure):
    stop = controller(organ)
    stop.update(graph(organ))
    stop.update(graph(organ))
    failed = graph(organ)
    if failure == "absent":
        failed["nodes"] = failed["nodes"][1:]
    elif failure == "nan":
        failed["nodes"][0]["area_ratio"] = float("nan")
    else:
        failed["triplets"] = []
    match = stop.update(failed)
    assert not match["single_frame_condition"]
    assert not match["matched"]
    assert match["persistence_count"] == 0
    assert stop.update(graph(organ))["persistence_count"] == 1


@pytest.mark.parametrize("organ", ["gallbladder", "pancreas"])
def test_features_and_relations_must_pass_the_same_goal_within_frame(organ):
    goals = rows(organ)
    for goal in goals[1:]:
        goal["clean_goal_sg"]["triplets"][0]["predicate"] = "is adjacent to"
    stop = controller(organ, goal_rows=goals)
    match = stop.update(graph(organ, 0.1, "is adjacent to"))
    diagnostics = match["diagnostics"]["goal_diagnostics"]
    assert diagnostics[0]["feature_pass"] and not diagnostics[0]["relation_pass"]
    assert not diagnostics[1]["feature_pass"] and diagnostics[1]["relation_pass"]
    assert not match["single_frame_condition"]


def test_gallbladder_primary_three_excludes_secondary_goals():
    stop = controller("gallbladder")
    assert stop.stop_goal_ids == ["primary__0", "primary__1", "primary__2"]
    assert not stop.update(graph("gallbladder", 0.95))["single_frame_condition"]
    ambiguous = rows("gallbladder")
    ambiguous[-1]["goal_id"] = "primary__3"
    with pytest.raises(ValueError, match="unique family"):
        controller("gallbladder", goal_rows=ambiguous)


def test_only_case00093_ignores_liver_relations_and_empty_projection_still_fails():
    goals = rows("gallbladder")
    for goal in goals:
        current = goal["clean_goal_sg"]
        current["nodes"].append({"node_id": "organ_4", "label": 4})
        current["triplets"].append(
            {"subject": "organ_3", "predicate": "is left of", "object": "organ_4"}
        )
    observed = deepcopy(goals[0]["clean_goal_sg"])
    observed["triplets"][-1]["predicate"] = "is adjacent to"
    assert not controller("gallbladder", goal_rows=goals).update(observed)["single_frame_condition"]
    special = controller("gallbladder", case="00093", goal_rows=goals)
    assert special.update(observed)["single_frame_condition"]
    assert special.ignored_relation_nodes == ("organ_4",)
    observed["triplets"] = observed["triplets"][1:]
    assert not special.update(observed)["single_frame_condition"]


@pytest.mark.parametrize("organ", ["gallbladder", "pancreas"])
def test_frozen_configuration_cannot_silently_override_constants(organ):
    with pytest.raises(ValueError, match="persistence=3"):
        DefaultStopController(
            {"organ": organ, "stop": {"persistence": 1}}, rows(organ), case="00001"
        )
    with pytest.raises(ValueError, match="normalized_thresholds"):
        DefaultStopController(
            {"organ": organ, "stop": {"normalized_thresholds": [1] * 5}}, rows(organ), case="00001"
        )
