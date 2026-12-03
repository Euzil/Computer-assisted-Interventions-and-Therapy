"""Shared training loop for the two organ-specific world models."""

from __future__ import annotations

import csv
import math
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from sonograph.data.dataset import SceneGraphPoseDataset
from sonograph.models.world_model import UnifiedFutureSGPoseTransformer, compute_losses
from sonograph.utils import read_json, resolve_path, seed_everything, sha256, to_device, write_json

LOSS_KEYS = (
    "total",
    "node_presence",
    "node_cont",
    "pair_cont",
    "relation",
    "pose_translation",
    "pose_rotation",
)


def pair_slot_map(node_count: int, device):
    result = torch.full((node_count, node_count), -1, dtype=torch.long, device=device)
    slot = 0
    for first in range(node_count):
        for second in range(first + 1, node_count):
            result[first, second] = result[second, first] = slot
            slot += 1
    return result


def data_loader(dataset, settings, *, shuffle: bool, generator=None):
    return DataLoader(
        dataset,
        batch_size=settings["batch_size"],
        shuffle=shuffle,
        num_workers=settings["num_workers"],
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )


def loss_epoch(
    model,
    batches,
    device,
    *,
    optimizer=None,
    scaler=None,
    scheduler=None,
    amp=False,
    gradient_clip=1.0,
    max_steps=None,
):
    training = optimizer is not None
    model.train(training)
    mapping = pair_slot_map(model.config["node_count"], device)
    totals = dict.fromkeys(LOSS_KEYS, 0.0)
    count = steps = updates = skipped_updates = 0
    for batch in batches:
        batch = to_device(batch, device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"
            ):
                predictions = model(batch)
            # Keep the loss arithmetic, especially acos rotation geometry, in
            # float32. Half precision can round its clamped argument to +/-1.
            predictions = {key: value.float() for key, value in predictions.items()}
            losses = compute_losses(model, batch, predictions, mapping)
            if not all(torch.isfinite(losses[key]).all() for key in LOSS_KEYS):
                raise FloatingPointError(f"Nonfinite loss at batch {steps}")
            if training:
                scaler.scale(losses["total"]).backward()
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    gradient_clip,
                    error_if_nonfinite=not scaler.is_enabled(),
                )
                if not scaler.is_enabled() and not torch.isfinite(norm):
                    raise FloatingPointError("Nonfinite gradient norm")
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                updated = scaler.get_scale() >= previous_scale
                updates += int(updated)
                skipped_updates += int(not updated)
                if scheduler is not None and updated:
                    scheduler.step()
        size = int(batch["history_valid_mask"].shape[0])
        count += size
        steps += 1
        for key in LOSS_KEYS:
            totals[key] += float(losses[key].detach()) * size
        if max_steps is not None and steps >= max_steps:
            break
    if count == 0:
        raise ValueError("Empty dataset")
    return {key: value / count for key, value in totals.items()} | {
        "samples": count,
        "steps": steps,
        "updates": updates,
        "skipped_updates": skipped_updates,
    }


def train(config, device, *, output=None, smoke_test=False, resume=None, max_steps=None):
    settings = config["training"]
    seed_everything(settings["seed"])
    dataset_root = resolve_path(config["dataset"])
    normalization = read_json(resolve_path(config["normalization"]))
    model_config = read_json(resolve_path(config["model_config"]))
    model_config.update(
        {
            "epochs": settings["epochs"],
            "batch_size": settings["batch_size"],
            "learning_rate": settings["learning_rate"],
            "weight_decay": settings["weight_decay"],
            "seed": settings["seed"],
        }
    )
    stats = normalization["future_relative_translation_mm"]
    model = UnifiedFutureSGPoseTransformer(model_config, normalization, stats).to(device)
    output = resolve_path(output or config["output_dir"])
    for protected in ("data", "checkpoints", "configs", "examples", "benchmarks"):
        asset = resolve_path(protected).resolve()
        if output.resolve() == asset or asset in output.resolve().parents:
            raise ValueError(f"Training output must be outside {asset}")
    if not smoke_test and not resume and (output / "checkpoints").exists():
        raise FileExistsError("Checkpoint directory already exists; use --resume or a new --output")
    training_data = SceneGraphPoseDataset(dataset_root / "cache/train.h5")
    test_data = SceneGraphPoseDataset(dataset_root / "cache/test.h5")
    if set(training_data._case_ids) & set(test_data._case_ids):
        raise ValueError("Training and test patients overlap")
    generator = torch.Generator().manual_seed(settings["seed"])
    batches = data_loader(training_data, settings, shuffle=True, generator=generator)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )
    steps_per_epoch = min(len(batches), max_steps) if max_steps else len(batches)
    total_steps = settings["epochs"] * steps_per_epoch
    warmup = max(1, int(total_steps * settings["warmup_fraction"]))

    def schedule(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(total_steps - warmup, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    scaler = torch.amp.GradScaler("cuda", enabled=settings["amp"] and device.type == "cuda")
    epoch_start = 1
    if resume:
        state = torch.load(resolve_path(resume), map_location="cpu", weights_only=False)
        for key in ("organ", "training", "normalization_sha256", "train_data_sha256"):
            expected = {
                "organ": config["organ"],
                "training": settings,
                "normalization_sha256": sha256(resolve_path(config["normalization"])),
                "train_data_sha256": sha256(dataset_root / "cache/train.h5"),
            }[key]
            if state[key] != expected:
                raise ValueError(f"Resume mismatch: {key}")
        if state["max_steps_per_epoch"] != max_steps:
            raise ValueError("Resume requires the same --max-steps")
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        generator.set_state(state["loader_rng"])
        torch.set_rng_state(state["torch_rng"])
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        if device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        epoch_start = state["epoch"] + 1
    output.mkdir(parents=True, exist_ok=True)
    if smoke_test:
        for _ in range(12):
            metrics = loss_epoch(
                model,
                batches,
                device,
                optimizer=optimizer,
                scaler=scaler,
                amp=settings["amp"],
                gradient_clip=settings["gradient_clip"],
                max_steps=1,
            )
            if metrics["updates"]:
                break
        if not metrics["updates"]:
            raise FloatingPointError("Smoke test produced no finite optimization update")
        write_json(
            output / "smoke_test.json", {"status": "PASS", "organ": config["organ"], **metrics}
        )
        print(f"Smoke test PASS: loss={metrics['total']:.6f}", flush=True)
        training_data.close()
        test_data.close()
        return
    metadata = {
        "organ": config["organ"],
        "training": settings,
        "normalization_sha256": sha256(resolve_path(config["normalization"])),
        "train_data_sha256": sha256(dataset_root / "cache/train.h5"),
        "max_steps_per_epoch": max_steps,
        "test_used_for_checkpoint_selection": False,
    }
    write_json(output / "config.json", config)
    log = output / "train.csv"
    with log.open("a" if resume else "w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "epoch",
                *LOSS_KEYS,
                "samples",
                "steps",
                "updates",
                "skipped_updates",
                "lr",
                "seconds",
            ],
        )
        if stream.tell() == 0:
            writer.writeheader()
        for epoch in range(epoch_start, settings["epochs"] + 1):
            started = time.perf_counter()
            metrics = loss_epoch(
                model,
                batches,
                device,
                optimizer=optimizer,
                scaler=scaler,
                scheduler=scheduler,
                amp=settings["amp"],
                gradient_clip=settings["gradient_clip"],
                max_steps=max_steps,
            )
            writer.writerow(
                {
                    "epoch": epoch,
                    **metrics,
                    "lr": optimizer.param_groups[0]["lr"],
                    "seconds": time.perf_counter() - started,
                }
            )
            stream.flush()
            state = {
                **metadata,
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "model_config": model_config,
                "relative_translation_stats": stats,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "loader_rng": generator.get_state(),
                "torch_rng": torch.get_rng_state(),
                "python_rng": random.getstate(),
                "numpy_rng": np.random.get_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            }
            directory = output / "checkpoints"
            directory.mkdir(exist_ok=True)
            torch.save(state, directory / "last.pt")
            if epoch == settings["epochs"]:
                torch.save(state, directory / "final.pt")
            print(
                f"Epoch {epoch:02d}/{settings['epochs']}: loss={metrics['total']:.6f}", flush=True
            )
    final = output / "checkpoints/final.pt"
    if not final.exists():
        raise RuntimeError("No final checkpoint; resume epoch exceeds configured training schedule")
    with torch.inference_mode():
        metrics = loss_epoch(
            model,
            data_loader(test_data, settings, shuffle=False),
            device,
            amp=settings["amp"],
            max_steps=max_steps,
        )
    write_json(
        output / "test_losses.json",
        {
            "organ": config["organ"],
            "checkpoint": str(final),
            "test_used_for_checkpoint_selection": False,
            "truncated_run": max_steps is not None,
            **metrics,
        },
    )
    training_data.close()
    test_data.close()
