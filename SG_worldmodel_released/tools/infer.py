"""Predict a future SG/pose chunk from packaged or user-supplied model inputs."""

import argparse

import _bootstrap  # noqa: F401
import numpy as np
import torch

from sonograph.models.checkpoint import load_model
from sonograph.planning.candidates import candidate_actions
from sonograph.planning.decoding import canonical_pairs, model_output_to_state
from sonograph.utils import load_config, read_json, resolve_path, select_device, to_device


def load_inputs(path):
    with np.load(path, allow_pickle=False) as data:
        batch = {
            "history": {
                k.split("__", 1)[1]: torch.from_numpy(data[k].copy())
                for k in data.files
                if k.startswith("history__")
            },
            "goal_sg_set": {
                k.split("__", 1)[1]: torch.from_numpy(data[k].copy())
                for k in data.files
                if k.startswith("goals__")
            },
            "history_valid_mask": torch.from_numpy(data["history_valid_mask"].copy()),
            "goal_sg_valid_mask": torch.from_numpy(data["goal_sg_valid_mask"].copy()),
        }
        if "condition_action_vector" in data:
            batch["condition_action_vector"] = torch.from_numpy(
                data["condition_action_vector"].copy()
            )
        return batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--input", help="NPZ in the packaged smoke_input.npz format")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default="outputs/prediction.npz")
    args = parser.parse_args()
    config = load_config(args.config)
    device = select_device(args.device)
    model, _ = load_model(config, device, args.checkpoint)
    batch = load_inputs(resolve_path(args.input or config["smoke_input"]))
    if "condition_action_vector" not in batch:
        prototypes = read_json(resolve_path(config["action_prototypes"]))
        actions, _ = candidate_actions(1, None, prototypes, np.ones(6))
        count = batch["history_valid_mask"].shape[0]
        batch["condition_action_vector"] = torch.from_numpy(
            np.repeat(actions[:1], count, axis=0).astype(np.float32)
        )
    batch = to_device(batch, device)
    with torch.inference_mode():
        output = model(batch)
        graph, descriptor, poses = model_output_to_state(
            model,
            output,
            batch["history"]["pose_body_T"][:, -1],
            canonical_pairs(model.config["node_count"], device),
        )
    payload = {f"graph__{k}": v.cpu().numpy() for k, v in graph.items()}
    payload.update({f"raw__{k}": v.cpu().numpy() for k, v in output.items()})
    payload["pose_body_T"] = poses.cpu().numpy()
    payload["node_probability"] = descriptor["node_probability"].cpu().numpy()
    if not all(np.isfinite(v).all() for v in payload.values()):
        raise RuntimeError("Nonfinite prediction")
    path = resolve_path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)
    print(f"Saved {poses.shape[1]} predicted SG/pose states: {path}")


if __name__ == "__main__":
    main()
