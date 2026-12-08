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
    parser.add_argument("--label-maps", help="Root of the exported trajectory label maps, e.g. data/trajectory_labelmaps")
    parser.add_argument("--label-size", type=int, nargs=2, default=(96, 128), metavar=("HEIGHT", "WIDTH"))
    parser.add_argument(
        "--smoke-test", action="store_true", help="One forward/backward/update batch"
    )
    parser.add_argument("--overfit-steps", type=int, help="Fit one fixed label-map batch and export a visual check")
    parser.add_argument("--resume", help="Resume a checkpoint produced by this training entry")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--no-amp", action="store_true", help="Use float32 training on CUDA")
    parser.add_argument(
        "--max-steps", type=int, help="Limit batches per epoch for integration checks"
    )
    args = parser.parse_args()
    for key in ("epochs", "batch_size", "max_steps", "overfit_steps"):
        value = getattr(args, key)
        if value is not None and value <= 0:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if args.num_workers is not None and args.num_workers < 0:
        parser.error("--num-workers must be nonnegative")
    if args.resume and args.smoke_test:
        parser.error("--resume and --smoke-test cannot be combined")
    if args.overfit_steps and (not args.label_maps or args.resume or args.smoke_test):
        parser.error("--overfit-steps requires --label-maps and a fresh run")
    config = load_config(args.config)
    if args.label_maps:
        if not args.output:
            parser.error("--label-maps requires a separate --output directory")
        if any(value < 16 or value % 16 for value in args.label_size):
            parser.error("--label-size dimensions must be positive multiples of 16")
        config["label_maps"] = {"root": args.label_maps, "size": list(args.label_size)}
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
        overfit_steps=args.overfit_steps,
    )


if __name__ == "__main__":
    main()
