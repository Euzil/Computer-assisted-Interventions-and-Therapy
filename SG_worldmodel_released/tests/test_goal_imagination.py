"""Temporal correctness of chunked, goal-terminated imagination."""

from copy import deepcopy

import numpy as np
import torch

from sonograph.planning import goal_imagination as rollout


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.config = {"node_count": 7}
        self.inputs = []

    def forward(self, batch):
        self.inputs.append(deepcopy(batch))
        return {"batch": batch}


class MatchAtX:
    def __init__(self, value):
        self.value = value

    def match_trace(self, trace):
        hits = np.flatnonzero(trace["predicted_pose_body_T"][:, 0, 3] >= self.value)
        return {"first_match_frame": int(hits[0]) + 1 if len(hits) else None}


def setup(monkeypatch, invalid_frame=None):
    model = FakeModel()
    history = {
        "node_features": torch.zeros(1, 10, 7, 8),
        "node_ids": torch.zeros(1, 10, 7, dtype=torch.long),
        "node_labels": torch.zeros(1, 10, 7, dtype=torch.long),
        "node_valid_mask": torch.ones(1, 10, 7, dtype=torch.bool),
        "pair_index": torch.zeros(1, 10, 21, 2, dtype=torch.long),
        "pair_features": torch.zeros(1, 10, 21, 4),
        "pair_valid_mask": torch.ones(1, 10, 21, dtype=torch.bool),
        "triplet_index": torch.zeros(1, 10, 53, 2, dtype=torch.long),
        "relation_type": torch.zeros(1, 10, 53, dtype=torch.long),
        "triplet_valid_mask": torch.ones(1, 10, 53, dtype=torch.bool),
        "pose_body_T": torch.eye(4).repeat(1, 10, 1, 1).double(),
        "pose_translation_rotation6d": torch.zeros(1, 10, 9),
    }
    batch = {
        "history": history,
        "history_valid_mask": torch.ones(1, 10, dtype=torch.bool),
        "goal_sg_set": {"dummy": torch.zeros(1, 3, 1)},
        "goal_sg_valid_mask": torch.ones(1, 3, dtype=torch.bool),
    }

    def decode(model, output, current, pairs):
        h = output["batch"]["history"]
        graph = {k: h[k].clone() for k in rollout.decoding.GRAPH_KEYS}
        poses = current[:, None].float().repeat(1, 10, 1, 1)
        poses[:, :, 0, 3] += torch.arange(1, 11)
        if invalid_frame is not None:
            poses[:, invalid_frame - 1, 0, 0] = 2
        descriptor = {
            "node_probability": torch.ones(len(current), 10, 7),
            "relation_probability": torch.ones(len(current), 10, 21, 3),
        }
        return graph, descriptor, poses

    monkeypatch.setattr(rollout.decoding, "model_output_to_state", decode)
    return model, batch


def test_goal_before_later_invalid_pose_is_kept(monkeypatch):
    model, batch = setup(monkeypatch, invalid_frame=5)
    result = rollout.imagine_to_goal(
        model, batch, np.zeros((8, 6)), MatchAtX(3), lambda p, a: [{"valid": True}] * len(a)
    )
    assert result["statuses"] == ["GOAL_REACHED"] * 8
    assert all(len(t["predicted_pose_body_T"]) == 3 for t in result["traces"])
    assert len(model.inputs) == 1


def test_invalid_pose_before_match_ends_branch(monkeypatch):
    model, batch = setup(monkeypatch, invalid_frame=2)
    result = rollout.imagine_to_goal(
        model, batch, np.zeros((8, 6)), MatchAtX(3), lambda p, a: [{"valid": True}] * len(a)
    )
    assert result["statuses"] == ["INVALID_PREDICTED_STATE"] * 8
    assert all(len(t["predicted_pose_body_T"]) == 1 for t in result["traces"])


def test_recursive_history_and_failed_surface_candidates(monkeypatch):
    model, batch = setup(monkeypatch)
    calls = []

    def precheck(pose, actions):
        calls.append(pose.copy())
        return [{"valid": i != 0} for i in range(len(actions))]

    result = rollout.imagine_to_goal(model, batch, np.zeros((8, 6)), MatchAtX(12), precheck)
    assert len(calls) == 1  # No CT or contact queries at imagined states.
    assert result["statuses"][0] == "EXECUTION_PRECHECK_FAILED"
    assert len(result["traces"][0]["predicted_pose_body_T"]) == 0
    assert all(s == "GOAL_REACHED" for s in result["statuses"][1:])
    assert all(len(t["predicted_pose_body_T"]) == 12 for t in result["traces"][1:])
    assert model.inputs[1]["history"]["pose_body_T"].shape[0] == 7
    torch.testing.assert_close(
        model.inputs[1]["history"]["pose_body_T"][:, -1, 0, 3],
        torch.full((7,), 10.0, dtype=torch.double),
    )
    torch.testing.assert_close(model.inputs[1]["condition_action_vector"][:, 0], torch.ones(7))
