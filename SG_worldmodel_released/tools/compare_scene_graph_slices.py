"""Compare true CT slices with slices at Scene Graph predicted probe poses."""

import argparse
import csv
from pathlib import Path

import _bootstrap  # noqa: F401
import h5py
import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates
import torch

from sonograph.data.dataset import SceneGraphPoseDataset
from sonograph.data.label_maps import LabelMapPoseDataset
from sonograph.models.checkpoint import load_model
from sonograph.models.label_maps import LabelMapPoseTransformer
from sonograph.models.world_model import rotation_6d_to_matrix
from sonograph.planning.decoding import canonical_pairs, model_output_to_state
from sonograph.scene_graph.slice_sampler import DEFAULTS, LABEL_PALETTE, probe_grid
from sonograph.simulation.environment import load_body_frame_transform
from sonograph.utils import (
    load_config, read_json, resolve_label_map_root, resolve_path, select_device, to_device, write_json,
)

DEFAULT_TRAJECTORY = "00001__00001_goal_radial_start_003__manual_004"
DEFAULT_HORIZONS = (1, 5, 10)


def case_sampler(data, case):
    label = nib.load(data / "ct_volumes" / case / "labelmap.nii.gz")
    volume = np.asarray(label.dataobj)
    voxel_from_body = np.linalg.inv(label.affine) @ load_body_frame_transform(
        data / "navigation/body_frames" / f"{case}.json"
    )
    x, z, fan = probe_grid(DEFAULTS["output_size"], DEFAULTS["probe"], DEFAULTS["t_far_mm"])
    # Sample the same voxel coordinates as full-grid sampling followed by resizing.
    ys, xs = [(np.arange(n) + 0.5) * length / n for length, n in zip(fan.shape, (96, 128))]
    pixels = (ys.astype(int)[:, None], xs.astype(int))
    x, z, fan = x[pixels], z[pixels], fan[pixels]
    flip_x, flip_z = DEFAULTS["local_axis_flip"]
    points = np.stack((x[fan] * flip_x, np.zeros(fan.sum()), z[fan] * flip_z))

    def sample(poses):
        images = np.zeros((len(poses), *fan.shape), dtype=volume.dtype)
        for image, pose in zip(images, poses):
            transform = voxel_from_body @ pose
            coords = transform[:3, :3] @ points + transform[:3, 3, None]
            image[fan] = map_coordinates(volume, coords, order=0, cval=0)
        return images

    return sample, fan


def draw_comparison(path, reference, predictions, case, trajectory, anchor, label_name):
    palette = np.zeros((16, 3), dtype=np.uint8)
    for label, color in LABEL_PALETTE.items():
        palette[label] = color[:3]
    rows = [("Ground truth", reference, None), *predictions]
    width = max(730, 24 + 400 * len(reference))
    canvas = Image.new("RGB", (width, 130 + 365 * len(rows)), "#edf2f7")
    draw = ImageDraw.Draw(canvas)
    heading = ImageFont.load_default(size=24)
    small = ImageFont.load_default(size=18)
    color = "#142539"
    draw.text((20, 12), f"{label_name} | Case {case} | Anchor frame {anchor}",
              fill=color, font=heading)
    draw.text((20, 45), trajectory, fill=color, font=small)
    for column, frame in enumerate(predictions[0][2]):
        x = 20 + 400 * column
        draw.text((x, 76), f"+{frame['horizon']} steps / frame {frame['frame']}",
                  fill=color, font=heading)
        for index, (title, labels, metrics) in enumerate(rows):
            y = 116 + 365 * index
            draw.text((x, y), title, fill=color, font=small)
            image = Image.fromarray(palette[labels[column]])
            canvas.paste(image.resize((384, 288), Image.Resampling.NEAREST), (x, y + 23))
            if metrics is not None:
                row = metrics[column]
                dice = f"{row['dice']:.3f}" if row["dice"] is not None else "N/A"
                iou = f"{row['iou']:.3f}" if row["iou"] is not None else "N/A"
                draw.text((x, y + 314), f"Dice {dice}  |  IoU {iou}", fill=color, font=small)
                draw.text((x, y + 332),
                          f"Pose error {row['translation_error_mm']:.2f} mm"
                          f"  |  {row['rotation_error_deg']:.2f}°",
                          fill=color, font=small)
    canvas.save(path)


def load_label_map_model(config, cache, checkpoint, device):
    state = torch.load(resolve_path(checkpoint), map_location="cpu", weights_only=False)
    if state["organ"] != config["organ"]:
        raise ValueError("Label-map and Scene Graph checkpoints must target the same organ")
    settings = state["label_maps"]
    size = tuple(settings["size"])
    exports = resolve_label_map_root(settings["root"]) / config["organ"] / "test"
    dataset = LabelMapPoseDataset(cache, exports, size)
    model = LabelMapPoseTransformer(
        state["model_config"], read_json(resolve_path(config["normalization"])),
        state["relative_translation_stats"], size, dataset.fan,
    )
    model.load_state_dict(state["model_state_dict"])
    return model.to(device).eval(), dataset


def predict_label_map_poses(model, batch, anchor):
    # The image decoder is only needed for direct pixel predictions.
    history = model.encode_images(batch["history_labels"], batch["history_valid_mask"])
    goal_mask = batch["goal_valid_mask"]
    goals = model.encode_images(batch["goal_labels"], goal_mask)
    output = model.predict_pose(model.temporal_features(batch, history, goals, goal_mask))
    translation = (
        output["relative_translation_normalized"] * model.relative_translation_std
        + model.relative_translation_mean
    )
    rotation = rotation_6d_to_matrix(output["relative_rotation6d"])
    relative = torch.eye(4, device=anchor.device).expand(*translation.shape[:2], 4, 4).clone()
    relative[..., :3, :3] = rotation
    relative[..., :3, 3] = translation
    return (anchor[:, None].float() @ relative).cpu().numpy()


def predict_scene_graph_poses(model, batch, anchor, pairs):
    _, _, poses = model_output_to_state(model, model(batch), anchor, pairs)
    return poses.cpu().numpy()


def score_slices(reference, prediction, poses, true_poses, frames, fan, label, horizons):
    metrics = []
    for horizon, frame, truth, pred, target_pose, pose in zip(
        horizons, frames, reference, prediction, true_poses, poses
    ):
        a, b = (truth == label) & fan, (pred == label) & fan
        intersection = int((a & b).sum())
        union = int((a | b).sum())
        trace = np.sum(target_pose[:3, :3] * pose[:3, :3])
        metrics.append({
            "horizon": int(horizon), "frame": int(frame),
            "dice": 2 * intersection / (int(a.sum()) + int(b.sum())) if union else None,
            "iou": intersection / union if union else None,
            "translation_error_mm": float(np.linalg.norm(target_pose[:3, 3] - pose[:3, 3])),
            "rotation_error_deg": float(np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))),
        })
    return metrics


def list_samples(cache, case_filter, trajectory_filter):
    with h5py.File(cache) as h5:
        cases = h5["case_ids"].asstr()[:]
        trajectories = h5["trajectory_ids"].asstr()[:]
        samples = h5["samples"]
        case_indices = samples["case_index"][:]
        trajectory_indices = samples["trajectory_index"][:]
        frames = samples["frame_idx"][:]
        valid = samples["future_valid_mask"][:].astype(bool)
    print("sample_index\tcase\ttrajectory\tanchor_frame\tvalid_horizons")
    for index, (case_index, trajectory_index, frame, mask) in enumerate(
        zip(case_indices, trajectory_indices, frames, valid)
    ):
        case, trajectory = cases[case_index], trajectories[trajectory_index]
        if (case_filter and case != case_filter) or (trajectory_filter and trajectory != trajectory_filter):
            continue
        horizons = ",".join(str(step) for step in np.flatnonzero(mask) + 1)
        print(f"{index}\t{case}\t{trajectory}\t{frame}\t{horizons}")


@torch.inference_mode()
def evaluate_test(args, config, cache, horizons):
    """Score paired pose slices at every valid requested horizon."""
    slots = horizons - 1
    device = select_device(args.device)
    scene_model, _ = load_model(config, device, args.checkpoint)
    label_model, label_data = load_label_map_model(
        config, cache, args.label_map_checkpoint, device
    )
    scene_data = SceneGraphPoseDataset(cache)
    target_label = {"pancreas": 7, "gallbladder": 3}[config["organ"]]
    collate = torch.utils.data.default_collate
    pairs = canonical_pairs(scene_model.config["node_count"], device)
    with h5py.File(cache) as h5:
        cases = h5["case_ids"].asstr()[:]
        case_index = h5["samples/case_index"][:]
        future_index = h5["samples/future_frame_index"][:]
        future_valid = h5["samples/future_valid_mask"][:].astype(bool)
        true_poses = h5["frames/pose_body_T"][:]
    report_rows = []
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    data = resolve_path("data")
    for number, case in enumerate(cases):
        indices = np.flatnonzero((case_index == number) & future_valid[:, slots].any(axis=1))
        if not len(indices):
            continue
        sample, fan = case_sampler(data, case)
        for start in range(0, len(indices), args.batch_size):
            ids = indices[start:start + args.batch_size]
            scene_batch = to_device(collate([scene_data[int(i)] for i in ids]), device)
            label_batch = to_device(collate([label_data[int(i)] for i in ids]), device)
            anchor = scene_batch["history"]["pose_body_T"][:, -1]
            scene_poses = predict_scene_graph_poses(scene_model, scene_batch, anchor, pairs)
            label_poses = predict_label_map_poses(label_model, label_batch, anchor)
            for slot in slots:
                valid = future_valid[ids, slot]
                if not valid.any():
                    continue
                truth = true_poses[future_index[ids[valid], slot]]
                a, b = scene_poses[valid, slot], label_poses[valid, slot]
                if not np.isfinite(a).all() or not np.isfinite(b).all():
                    raise ValueError(f"Nonfinite predicted poses in case {case}, step +{slot + 1}")
                reference, scene_slices, label_slices = np.split(sample(np.concatenate((truth, a, b))), 3)
                for index, reference_slice, scene_slice, label_slice in zip(
                    ids[valid], reference, scene_slices, label_slices
                ):
                    target = (reference_slice == target_label) & fan
                    target_pixels = int(target.sum())
                    row = dict(sample_index=int(index), case=str(case),
                               horizon=int(slot + 1), target_pixels=target_pixels)
                    for name, image in (("scene_graph", scene_slice), ("label_map", label_slice)):
                        pred = (image == target_label) & fan
                        intersection = int((pred & target).sum())
                        union = int((pred | target).sum())
                        row[f"{name}_dice"] = 2 * intersection / (union + intersection) if target_pixels else None
                        row[f"{name}_iou"] = intersection / union if target_pixels else None
                    report_rows.append(row)
        print(f"Case {case}: {len(indices)} anchors processed", flush=True)
    scene_data.close()
    if not report_rows:
        raise ValueError("No valid future steps in the test split")
    with (output / "per_sample.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report_rows[0]))
        writer.writeheader()
        writer.writerows(report_rows)
    by_horizon = []
    for horizon in horizons:
        valid = [row for row in report_rows if row["horizon"] == horizon]
        paired = [row for row in valid if row["target_pixels"]]
        summary = {
            "horizon": int(horizon),
            "valid_pairs": len(valid),
            "scored_pairs": len(paired),
            "target_absent_pairs": len(valid) - len(paired),
        }
        for name in ("scene_graph", "label_map"):
            for metric in ("dice", "iou"):
                key = f"{name}_{metric}"
                summary[f"mean_{key}"] = float(np.mean([row[key] for row in paired])) if paired else None
        a, b = summary["mean_scene_graph_dice"], summary["mean_label_map_dice"]
        summary["mean_dice_difference_scene_graph_minus_label_map"] = a - b if paired else None
        by_horizon.append(summary)
        print(f"+{horizon}: Scene Graph Dice {a}, Label Map Dice {b} ({len(paired)} pairs)")
    write_json(output / "summary.json", {
        "organ": config["organ"], "split": "test", "target_label": target_label,
        "slice_size": [96, 128],
        "scoring": "Mean per-frame overlap on paired frames with target visible in ground truth",
        "by_horizon": by_horizon,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pancreas.yaml")
    parser.add_argument("--checkpoint", help="Defaults to the released Scene Graph checkpoint")
    parser.add_argument("--label-map-checkpoint", help="Also compare slices at label-map predicted poses")
    parser.add_argument("--list-samples", action="store_true", help="List selectable test samples")
    parser.add_argument("--all-test", action="store_true", help="Compare both models across the test split")
    parser.add_argument("--batch-size", type=int, default=16, help="Inference batch size for --all-test")
    parser.add_argument("--case", help="Filter --list-samples by case ID")
    parser.add_argument("--trajectory", help="Test trajectory ID or filter for --list-samples")
    parser.add_argument("--frame", type=int, help="Anchor frame within the trajectory (default: 9)")
    parser.add_argument("--sample-index", type=int, help="Select by index printed by --list-samples")
    parser.add_argument(
        "--horizons", type=int, nargs="+", default=DEFAULT_HORIZONS,
        help="Distinct future steps from 1 to 10 (default: 1 5 10)",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", default="outputs/scene_graph_pose_slices")
    args = parser.parse_args()
    horizons = np.asarray(args.horizons)
    if np.any((horizons < 1) | (horizons > 10)) or len(np.unique(horizons)) != len(horizons):
        parser.error("--horizons requires distinct steps between 1 and 10")
    config = load_config(args.config)
    cache = resolve_path(config["dataset"]) / "cache/test.h5"
    if args.all_test:
        if not args.label_map_checkpoint or args.batch_size < 1:
            parser.error("--all-test requires --label-map-checkpoint and a positive --batch-size")
        if any(value is not None for value in (args.sample_index, args.frame, args.trajectory, args.case)) or args.list_samples:
            parser.error("--all-test cannot be combined with sample selection or listing")
        evaluate_test(args, config, cache, horizons)
        return
    if args.list_samples:
        list_samples(cache, args.case, args.trajectory)
        return
    if args.case is not None:
        parser.error("--case is a filter for --list-samples")
    if args.sample_index is not None and (args.trajectory is not None or args.frame is not None):
        parser.error("Choose either --sample-index or --trajectory/--frame")
    with h5py.File(cache) as h5:
        trajectories = list(h5["trajectory_ids"].asstr()[:])
        samples = h5["samples"]
        if args.sample_index is not None:
            index = args.sample_index
            if not 0 <= index < len(samples["frame_idx"]):
                parser.error("--sample-index is outside the test split")
            args.trajectory = trajectories[int(samples["trajectory_index"][index])]
            args.frame = int(samples["frame_idx"][index])
        else:
            args.trajectory = args.trajectory or DEFAULT_TRAJECTORY
            args.frame = 9 if args.frame is None else args.frame
            if args.trajectory not in trajectories:
                parser.error("Trajectory ID is absent from the test split")
            indices = np.flatnonzero(
                (samples["trajectory_index"][:] == trajectories.index(args.trajectory))
                & (samples["frame_idx"][:] == args.frame)
            )
            if len(indices) != 1:
                parser.error("Anchor frame does not identify a unique test sample")
            index = int(indices[0])
        case = h5["case_ids"].asstr()[int(samples["case_index"][index])]
        slots = horizons - 1
        if not samples["future_valid_mask"][index][slots].all():
            parser.error("The selected anchor does not have all requested future steps")
        rows = samples["future_frame_index"][index][slots]
        truth_poses = h5["frames/pose_body_T"][:][rows]
        frame_ids = h5["frames/frame_idx"][:][rows]

    dataset = SceneGraphPoseDataset(cache)
    sample = dataset[index]
    dataset.close()
    device = select_device(args.device)
    batch = to_device(torch.utils.data.default_collate([sample]), device)
    model, _ = load_model(config, device, args.checkpoint)
    anchor = batch["history"]["pose_body_T"][:, -1]
    with torch.inference_mode():
        predicted_poses = predict_scene_graph_poses(
            model, batch, anchor, canonical_pairs(model.config["node_count"], device)
        )[0, slots]
    if not np.isfinite(predicted_poses).all():
        raise ValueError("Nonfinite predicted probe poses")
    sample_slices, fan = case_sampler(resolve_path("data"), case)
    reference, prediction = np.split(
        sample_slices(np.concatenate((truth_poses, predicted_poses))), 2
    )
    target_label, name = {"pancreas": (7, "Pancreas"), "gallbladder": (3, "Gallbladder")}[config["organ"]]
    metrics = score_slices(
        reference, prediction, predicted_poses, truth_poses, frame_ids, fan, target_label, horizons
    )
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    plot_rows = [("Scene Graph pose slice", prediction, metrics)]
    report = {
        "case_id": case, "trajectory_id": args.trajectory, "anchor_frame": args.frame,
        "label": target_label, "frames": metrics,
    }
    arrays = dict(
        ground_truth=reference, prediction=prediction, fan_mask=fan, frame_idx=frame_ids,
        horizons=horizons, truth_pose_body_T=truth_poses, predicted_pose_body_T=predicted_poses,
    )
    if args.label_map_checkpoint:
        label_model, label_data = load_label_map_model(
            config, cache, args.label_map_checkpoint, device
        )
        label_batch = to_device(torch.utils.data.default_collate([label_data[index]]), device)
        with torch.inference_mode():
            label_poses = predict_label_map_poses(label_model, label_batch, anchor)[0, slots]
        if not np.isfinite(label_poses).all():
            raise ValueError("Nonfinite label-map predicted probe poses")
        label_slices = sample_slices(label_poses)
        label_metrics = score_slices(
            reference, label_slices, label_poses, truth_poses, frame_ids, fan, target_label, horizons
        )
        plot_rows.append(("Label Map pose slice", label_slices, label_metrics))
        report["label_map_frames"] = label_metrics
        arrays.update(label_map_prediction=label_slices, label_map_predicted_pose_body_T=label_poses)
    draw_comparison(
        output / "comparison.png", reference, plot_rows, case, args.trajectory, args.frame, name
    )
    write_json(output / "metrics.json", report)
    np.savez_compressed(output / "slices.npz", **arrays)
    print(f"Saved slices and metrics to {output.resolve()}")


if __name__ == "__main__":
    main()
