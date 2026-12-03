import torch

from sonograph.models import UnifiedFutureSGPoseTransformer


def test_goal_order_and_masked_goals_do_not_change_prediction():
    torch.manual_seed(7)
    config = {
        "d_model": 16,
        "heads": 2,
        "ffn_dim": 32,
        "dropout": 0.0,
        "encoder_layers": 1,
        "decoder_layers": 1,
        "node_count": 2,
        "label_count": 3,
        "relation_count": 3,
        "pair_count": 1,
    }

    def stats(length):
        return {"mean": [0.0] * length, "std_safe": [1.0] * length}

    normalization = {
        "node_continuous": stats(8),
        "pair_continuous": stats(4),
        "pose_translation_body_mm": stats(3),
        "action_translation_local_mm": stats(3),
        "action_rotvec_local_rad": stats(3),
    }
    model = UnifiedFutureSGPoseTransformer(config, normalization, stats(3)).eval()

    def graph(length):
        return {
            "node_features": torch.randn(1, length, 2, 8),
            "node_ids": torch.tensor([0, 1]).expand(1, length, 2),
            "node_labels": torch.tensor([1, 2]).expand(1, length, 2),
            "node_valid_mask": torch.ones(1, length, 2, dtype=torch.bool),
            "pair_index": torch.tensor([0, 1]).expand(1, length, 1, 2),
            "pair_features": torch.randn(1, length, 1, 4),
            "pair_valid_mask": torch.ones(1, length, 1, dtype=torch.bool),
            "triplet_index": torch.full((1, length, 1, 2), -1),
            "relation_type": torch.full((1, length, 1), -1),
            "triplet_valid_mask": torch.zeros(1, length, 1, dtype=torch.bool),
        }

    history = graph(10)
    history["pose_translation_rotation6d"] = torch.zeros(1, 10, 9)
    goals = graph(3)
    batch = {
        "history": history,
        "history_valid_mask": torch.ones(1, 10, dtype=torch.bool),
        "condition_action_vector": torch.zeros(1, 6),
        "goal_sg_set": goals,
        "goal_sg_valid_mask": torch.tensor([[True, True, False]]),
    }
    with torch.inference_mode():
        expected = model(batch)
        reordered = {key: value[:, [1, 0, 2]].clone() for key, value in goals.items()}
        reordered["node_features"][:, 2] = 1000.0
        actual = model(dict(batch, goal_sg_set=reordered))
    for key in actual:
        torch.testing.assert_close(actual[key], expected[key], rtol=1e-5, atol=1e-6)
