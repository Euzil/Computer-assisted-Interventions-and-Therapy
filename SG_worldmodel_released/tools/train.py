"""Train an organ-specific world model from the packaged SG/pose tensors."""

import argparse

import _bootstrap  # noqa: F401
from sonograph.engine.trainer import train
from sonograph.utils import load_config, select_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output")
    parser.add_argument(
        "--smoke-test", action="store_true", help="One forward/backward/update batch"
    )
    parser.add_argument("--resume", help="Resume a checkpoint produced by this training entry")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--no-amp", action="store_true", help="Use float32 training on CUDA")
    parser.add_argument(
        "--max-steps", type=int, help="Limit batches per epoch for integration checks"
    )
    args = parser.parse_args()
    for key in ("epochs", "batch_size", "max_steps"):
        value = getattr(args, key)
        if value is not None and value <= 0:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if args.num_workers is not None and args.num_workers < 0:
        parser.error("--num-workers must be nonnegative")
    if args.resume and args.smoke_test:
        parser.error("--resume and --smoke-test cannot be combined")
    config = load_config(args.config)
    if args.no_amp:
        config["training"]["amp"] = False
    for key in ("epochs", "batch_size", "num_workers"):
        if getattr(args, key) is not None:
            config["training"][key] = getattr(args, key)
    train(
        config,
        select_device(args.device),
        output=args.output,
        smoke_test=args.smoke_test,
        resume=args.resume,
        max_steps=args.max_steps,
    )


if __name__ == "__main__":
    main()
