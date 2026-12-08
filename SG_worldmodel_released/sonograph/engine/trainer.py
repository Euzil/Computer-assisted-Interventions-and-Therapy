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
from sonograph.models.world_model import (
    UnifiedFutureSGPoseTransformer, compute_losses, rotation_6d_to_matrix,
)
from sonograph.utils import (
    read_json, resolve_label_map_root, resolve_path, seed_everything, sha256, to_device, write_json,
)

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
    progress=None,
):
    training = optimizer is not None
    model.train(training)
    label_model = hasattr(model, "compute_losses")
    keys = ("total", "pixel_ce", "pose_translation", "pose_rotation") if label_model else LOSS_KEYS
    mapping = None if label_model else pair_slot_map(model.config["node_count"], device)
    totals = dict.fromkeys(keys, 0.0)
    confusion = torch.zeros((16, 16), dtype=torch.long, device=device) if label_model and not training else None
    pose_errors = torch.zeros(3, dtype=torch.float64, device=device)
    count = steps = updates = skipped_updates = 0

    def slice_batch(batch, start, end):
        return {
            key: slice_batch(value, start, end) if isinstance(value, dict) else value[start:end]
            for key, value in batch.items()
        }

    for batch in batches:
        size = len(batch["history_valid_mask"])
        micro = 8 if label_model else size
        valid_total = int(batch["future_valid_mask"].sum()) if label_model else 1
        batch_losses = dict.fromkeys(keys, 0.0)
        if training:
            optimizer.zero_grad(set_to_none=True)
        for start in range(0, size, micro):
            part = to_device(slice_batch(batch, start, start + micro), device)
            weight = int(batch["future_valid_mask"][start:start + micro].sum()) / valid_total if label_model else 1
            with torch.set_grad_enabled(training):
                with torch.autocast(
                    device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"
                ):
                    predictions = model(part)
                predictions = {key: value.float() for key, value in predictions.items()}
                losses = (
                    model.compute_losses(part, predictions) if label_model
                    else compute_losses(model, part, predictions, mapping)
                )
                if not all(torch.isfinite(losses[key]).all() for key in keys):
                    raise FloatingPointError(f"Nonfinite loss at batch {steps}")
                if training:
                    scaler.scale(losses["total"] * weight).backward()
            if not training:
                valid = part["future_valid_mask"]
                target_pose = part["future_relative_pose_T"][valid].float()
                translation = (
                    predictions["relative_translation_normalized"][valid] * model.relative_translation_std
                    + model.relative_translation_mean
                )
                rotation = rotation_6d_to_matrix(predictions["relative_rotation6d"][valid])
                trace = (rotation * target_pose[:, :3, :3]).sum(dim=(-1, -2))
                angle = torch.rad2deg(torch.acos(((trace - 1) / 2).clamp(-1, 1)))
                pose_errors[0] += torch.linalg.vector_norm(translation - target_pose[:, :3, 3], dim=1).sum()
                pose_errors[1] += angle.sum()
                pose_errors[2] += valid.sum()
            if confusion is not None:
                target = part["future_labels"][part["future_valid_mask"]][:, model.fan].long()
                predicted = predictions["label_logits"][:, :, model.fan].argmax(dim=1)
                confusion += torch.bincount((target * 16 + predicted).flatten(), minlength=256).reshape(16, 16)
            for key in keys:
                batch_losses[key] += float(losses[key].detach()) * weight
        if training:
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), gradient_clip, error_if_nonfinite=not scaler.is_enabled(),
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
        for key in keys:
            totals[key] += batch_losses[key] * size
        if progress and (steps == 1 or steps % 25 == 0):
            print(f"{progress} batch {steps}/{len(batches)} loss={totals['total'] / count:.4f}", flush=True)
        if max_steps is not None and steps >= max_steps:
            break
    if count == 0:
        raise ValueError("Empty dataset")
    diagnostics = {}
    if not training:
        translation, rotation, poses = pose_errors.tolist()
        diagnostics.update(
            mean_pose_translation_error_mm=translation / poses,
            mean_pose_rotation_error_deg=rotation / poses,
        )
    if confusion is not None:
        matrix = confusion.cpu().numpy()
        intersection = matrix.diagonal()
        combined = matrix.sum(0) + matrix.sum(1)
        diagnostics["dice_by_label"] = {
            str(i): float(2 * intersection[i] / combined[i]) for i in range(16) if combined[i]
        }
        diagnostics["iou_by_label"] = {
            str(i): float(intersection[i] / (combined[i] - intersection[i]))
            for i in range(16) if combined[i]
        }
    return diagnostics | {key: value / count for key, value in totals.items()} | {
        "samples": count,
        "steps": steps,
        "updates": updates,
        "skipped_updates": skipped_updates,
    }


def train(config, device, *, output=None, smoke_test=False, resume=None, max_steps=None, overfit_steps=None):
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
    output = resolve_path(output or config["output_dir"])
    for protected in ("data", "checkpoints", "configs", "examples", "benchmarks"):
        asset = resolve_path(protected).resolve()
        if output.resolve() == asset or asset in output.resolve().parents:
            raise ValueError(f"Training output must be outside {asset}")
    if not smoke_test and not resume and (output / "checkpoints").exists():
        raise FileExistsError("Checkpoint directory already exists; use --resume or a new --output")
    if "label_maps" in config:
        from sonograph.data.label_maps import LabelMapPoseDataset
        from sonograph.models.label_maps import LabelMapPoseTransformer

        label_settings = config["label_maps"]
        size = tuple(label_settings["size"])
        root = resolve_label_map_root(label_settings["root"]) / config["organ"]
        training_data = LabelMapPoseDataset(dataset_root / "cache/train.h5", root / "train", size)
        test_data = LabelMapPoseDataset(dataset_root / "cache/test.h5", root / "test", size)
        if not np.array_equal(training_data.fan, test_data.fan):
            raise ValueError("Train and test fan masks differ")
        model = LabelMapPoseTransformer(model_config, normalization, stats, size, training_data.fan)
        loss_keys = ("total", "pixel_ce", "pose_translation", "pose_rotation")
    else:
        model = UnifiedFutureSGPoseTransformer(model_config, normalization, stats)
        training_data = SceneGraphPoseDataset(dataset_root / "cache/train.h5")
        test_data = SceneGraphPoseDataset(dataset_root / "cache/test.h5")
        loss_keys = LOSS_KEYS
    model = model.to(device)
    train_cases = training_data.case_ids if "label_maps" in config else set(training_data._case_ids)
    test_cases = test_data.case_ids if "label_maps" in config else set(test_data._case_ids)
    if train_cases & test_cases:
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
        for key in ("organ", "training", "normalization_sha256", "train_data_sha256", "label_maps"):
            expected = {
                "organ": config["organ"],
                "label_maps": config.get("label_maps"),
                "training": settings,
                "normalization_sha256": sha256(resolve_path(config["normalization"])),
                "train_data_sha256": sha256(dataset_root / "cache/train.h5"),
            }[key]
            actual = state.get(key)
            if key == "label_maps" and actual is not None and expected is not None:
                actual = {**actual, "root": resolve_label_map_root(actual["root"])}
                expected = {**expected, "root": resolve_label_map_root(expected["root"])}
            if actual != expected:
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
    if overfit_steps:
        from PIL import Image
        from sonograph.scene_graph.slice_sampler import LABEL_PALETTE

        indices = np.linspace(0, len(training_data) - 1, min(8, settings["batch_size"]), dtype=int)
        fixed = next(iter(DataLoader(torch.utils.data.Subset(training_data, indices), batch_size=len(indices))))
        initial = loss_epoch(model, [fixed], device)
        for group in optimizer.param_groups:
            group["lr"] = settings["learning_rate"]
        updates = 0
        for _ in range(overfit_steps):
            metrics = loss_epoch(
                model, [fixed], device, optimizer=optimizer, scaler=scaler,
                amp=settings["amp"], gradient_clip=settings["gradient_clip"],
            )
            updates += metrics["updates"]
        final = loss_epoch(model, [fixed], device)
        if not updates or final["pixel_ce"] >= 0.9 * initial["pixel_ce"]:
            raise RuntimeError("Fixed-batch pixel loss did not decrease")
        fixed = to_device(fixed, device)
        with torch.inference_mode():
            logits = model(fixed)["label_logits"]
            predictions = logits.argmax(dim=1).masked_fill(~model.fan, 0).cpu().numpy()
            targets = fixed["future_labels"][fixed["future_valid_mask"]].cpu().numpy()
        palette = np.zeros((16, 3), dtype=np.uint8)
        for label, color in LABEL_PALETTE.items():
            palette[label] = color[:3]
        count = min(8, len(targets))
        comparison = np.concatenate([
            np.concatenate(palette[images[:count]], axis=1) for images in (targets, predictions)
        ], axis=0)
        Image.fromarray(comparison).save(output / "comparison.png")
        write_json(output / "overfit.json", {"initial": initial, "final": final, "steps": overfit_steps, "updates": updates})
        print(f"Fixed-batch pixel CE: {initial['pixel_ce']:.4f} -> {final['pixel_ce']:.4f}", flush=True)
        return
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
        "label_maps": config.get("label_maps"),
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
                *loss_keys,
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
                progress=f"Epoch {epoch:02d}/{settings['epochs']}" if "label_maps" in config else None,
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
