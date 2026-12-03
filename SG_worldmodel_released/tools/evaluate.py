"""Evaluate the supervised model objective on packaged train/test targets."""

import argparse

import _bootstrap  # noqa: F401
import torch

from sonograph.data.dataset import SceneGraphPoseDataset
from sonograph.engine.trainer import data_loader, loss_epoch
from sonograph.models.checkpoint import load_model
from sonograph.utils import load_config, resolve_path, select_device, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--output", default="outputs/evaluation.json")
    args = parser.parse_args()
    if args.batch_size <= 0 or (args.max_batches is not None and args.max_batches <= 0):
        parser.error("Batch size and maximum batch count must be positive")
    config = load_config(args.config)
    device = select_device(args.device)
    model, _ = load_model(config, device, args.checkpoint)
    data = SceneGraphPoseDataset(resolve_path(config["dataset"]) / f"cache/{args.split}.h5")
    settings = dict(config["training"], batch_size=args.batch_size)
    with torch.inference_mode():
        metrics = loss_epoch(
            model, data_loader(data, settings, shuffle=False), device, max_steps=args.max_batches
        )
    report = {
        "organ": config["organ"],
        "split": args.split,
        "evaluation": "supervised SG/pose losses against reference trajectory targets",
        "truncated": args.max_batches is not None,
        **metrics,
    }
    write_json(resolve_path(args.output), report)
    data.close()
    print(report)


if __name__ == "__main__":
    main()
