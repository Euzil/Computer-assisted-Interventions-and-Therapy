"""Generate fixed-endpoint alternatives and append them to a training cache."""

import argparse
from contextlib import nullcontext
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import _bootstrap
import h5py
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import yaml

from export_trajectory_labelmaps import export_split
from sonograph.data.build_dataset import Stats, _future_statistics, pose_derived
from sonograph.data.graph import NODE_FIELDS, PAIR_FIELDS
from sonograph.scene_graph.extractor import SceneGraphExtractor
from sonograph.scene_graph.slice_sampler import DEFAULTS, probe_grid
from sonograph.simulation.environment import CTSurfaceEnvironment, load_body_frame_transform
from sonograph.utils import load_config, read_json, resolve_path, write_json

ROOT = _bootstrap.ROOT


def candidates(poses, env, target_visible):
    """Try local detours first, then retime rotations or apply a local fan sweep."""
    length = len(poses)
    end = max(2, length - min(4, max(1, length // 5)))
    if not target_visible[0]:
        visible = np.flatnonzero(target_visible)
        if len(visible) and visible[0] >= 2:
            end = min(end, visible[0])
    end = min(end, length - 1)
    if end < 2:
        return
    position = poses[:, :3, 3]
    rotations = Rotation.from_matrix(poses[:, :3, :3])
    spans = list(dict.fromkeys([(0, end), (end // 3, end), (0, length - 1)]))
    for mode in ("detour", "retime", "fan", "fan_orthogonal", "alternate_detour"):
        for start, stop in spans:
            if stop - start < 2:
                continue
            if mode in ("detour", "alternate_detour"):
                travel = position[stop, :2] - position[start, :2]
                if np.linalg.norm(travel) < 1:
                    continue
                side = np.array([-travel[1], travel[0]]) / np.linalg.norm(travel)
                amplitudes = (5, -5, 2.5, -2.5, 1, -1, 0.4, -0.4)
            elif mode == "retime":
                amplitudes = (0.50, -0.50, 0.25, -0.25)
            else:
                amplitudes = (4, -4, 2, -2, 1, -1, 0.4, -0.4)
            middle = np.arange(start + 1, stop)
            taper = np.sin(np.pi * (middle - start) / (stop - start)) ** 2
            for amplitude in amplitudes:
                new = poses.copy()
                if mode in ("detour", "alternate_detour"):
                    new[middle, :2, 3] += amplitude * taper[:, None] * side
                    for i in middle:
                        old_fit = env.local_fit(position[i, :2], position[i, 2])
                        fit = env.local_fit(new[i, :2, 3], position[i, 2])
                        if not (old_fit["valid"] and fit["valid"]):
                            break
                        new[i, 2, 3] += fit["z"] - old_fit["z"]
                    else:
                        yield mode, start, stop, amplitude, new
                elif mode == "retime":
                    neighbor = middle + (1 if amplitude > 0 else -1)
                    delta = (rotations[middle].inv() * rotations[neighbor]).as_rotvec()
                    new[middle, :3, :3] = (
                        rotations[middle]
                        * Rotation.from_rotvec(delta * abs(amplitude) * taper[:, None])
                    ).as_matrix()
                    yield mode, start, stop, amplitude, new
                else:
                    angles = np.zeros((len(middle), 3))
                    axis = 0 if mode == "fan_orthogonal" else 1
                    angles[:, axis] = amplitude * taper
                    new[middle, :3, :3] = (
                        rotations[middle] * Rotation.from_euler("xyz", angles, degrees=True)
                    ).as_matrix()
                    yield mode, start, stop, amplitude, new


def choose(poses, env, visible, needed):
    baseline = {}
    selected = []
    cfg = env.surface_config
    world = env.world_from_body
    bounds = (cfg.max_translation_mm, cfg.max_rotation_deg)
    for mode, start, stop, amount, new in candidates(poses, env, visible):
        if len(selected) == 1 and mode == selected[0][0] and mode in ("detour", "retime"):
            continue
        moved = np.flatnonzero(np.max(np.abs(new - poses), axis=(1, 2)) > 1e-8)
        if not len(moved):
            continue
        for previous in [poses, *(item[-1] for item in selected)]:
            distance = np.linalg.norm(new[:, :3, 3] - previous[:, :3, 3], axis=1).max()
            angle = np.degrees(
                Rotation.from_matrix(
                    previous[:, :3, :3].transpose(0, 2, 1) @ new[:, :3, :3]
                ).magnitude()
            ).max()
            if distance < 0.35 and angle < 0.35:
                break
        else:
            actions = np.linalg.inv(new[:-1]) @ new[1:]
            if np.linalg.norm(actions[:, :3, 3], axis=1).max() > bounds[0] + cfg.tolerance:
                continue
            if (
                np.degrees(Rotation.from_matrix(actions[:, :3, :3]).magnitude()).max()
                > bounds[1] + cfg.tolerance
            ):
                continue

            def admissible(original_pose, new_pose, key):
                if key not in baseline:
                    baseline[key] = env.contact_audit(world @ original_pose, checks_only=True)
                original = baseline[key]
                current = env.contact_audit(world @ new_pose, checks_only=True)
                return all(
                    passed or not original["checks"][check]
                    for check, passed in current["checks"].items()
                )

            if not all(admissible(poses[i], new[i], (int(i),)) for i in moved):
                continue
            edges = np.unique(np.r_[moved - 1, moved])

            def midpoint(path, i):
                left, right = path[i : i + 2]
                result = left.copy()
                result[:3, 3] = (left[:3, 3] + right[:3, 3]) / 2
                delta = Rotation.from_matrix(left[:3, :3].T @ right[:3, :3]).as_rotvec()
                result[:3, :3] = left[:3, :3] @ Rotation.from_rotvec(delta / 2).as_matrix()
                return result

            if not all(
                admissible(midpoint(poses, i), midpoint(new, i), (int(i), "edge")) for i in edges
            ):
                continue
            graphs = {int(i): env.observe(new[i])["packed_graph"] for i in moved}
            target = 3 if env.config["organ"] == "gallbladder" else 7
            # Keep visibility at an originally visible splice into the unchanged suffix.
            last = int(moved[-1])
            if visible[last] and visible[last + 1] and target not in graphs[last]["node_labels"]:
                continue
            selected.append((mode, start, stop, amount, graphs, new))
            if len(selected) == needed:
                break
    return selected


def append_variant(old, frames, samples, destination, poses, graphs, name):
    frame_target = destination["frames"]
    sample_target = destination["samples"]
    offset = len(frame_target["frame_idx"])
    trajectory = len(destination["trajectory_ids"])
    count = len(poses)
    frame_index = np.arange(count)
    current = frame_index[:-1]
    history_length = old.attrs["history_length"]
    future_horizon = old.attrs["future_horizon"]
    history = current[:, None] + np.arange(1 - history_length, 1)
    future = current[:, None] + np.arange(1, future_horizon + 1)
    history_valid = history >= 0
    future_valid = future < count
    inverse = np.linalg.inv(poses[:-1])
    delta = inverse @ poses[1:]
    relative = np.zeros((*future.shape, 4, 4))
    origins, steps = np.nonzero(future_valid)
    relative[origins, steps] = inverse[origins] @ poses[future[origins, steps]]
    # The source supplies all unchanged observations. Inserted frames always have a
    # freshly rendered graph, so their placeholder source row is replaced below.
    source_rows = (
        frames if count == len(frames) else frames[np.r_[0, np.zeros(count - 2, dtype=int), -1]]
    )
    frame_values = {
        "pose_body_T": poses,
        "pose_translation_rotation6d": np.asarray([pose_derived(pose) for pose in poses]),
        "trajectory_index": np.full(count, trajectory),
        "frame_idx": frame_index,
    }
    for key, dataset in frame_target.items():
        data = frame_values.get(key)
        if data is None:
            data = old[f"frames/{key}"][frames][np.searchsorted(frames, source_rows)]
            for local, graph in graphs.items():
                data[local] = graph[key]
        append(dataset, data)
    sample_values = {
        "case_index": np.full(count - 1, old["samples/case_index"][samples[0]]),
        "trajectory_index": np.full(count - 1, trajectory),
        "frame_idx": current,
        "history_frame_index": np.where(history_valid, offset + history, -1),
        "history_valid_mask": history_valid,
        "future_frame_index": np.where(future_valid, offset + future, -1),
        "future_valid_mask": future_valid,
        "condition_action_delta_T": delta,
        "condition_action_vector": np.c_[
            delta[:, :3, 3], Rotation.from_matrix(delta[:, :3, :3]).as_rotvec()
        ],
        "future_relative_pose_T": relative,
        "terminal_goal_index": np.full(count - 1, old["samples/terminal_goal_index"][samples[0]]),
        "sample_id": np.asarray(
            [f"{name}__t{i}" for i in current], dtype=sample_target["sample_id"].dtype
        ),
    }
    for key, dataset in sample_target.items():
        append(dataset, sample_values[key])
    append(
        destination["trajectory_ids"], np.asarray([name], dtype=destination["trajectory_ids"].dtype)
    )


def append(dataset, values):
    start = len(dataset)
    dataset.resize(start + len(values), axis=0)
    dataset[start:] = values


def copy_cache(source, target):
    target.attrs.update(source.attrs)
    for group in ("case_ids", "goals"):
        source.copy(group, target)
    for group in ("frames", "samples"):
        target.create_group(group)
        for key, data in source[group].items():
            target[group].create_dataset(
                key,
                data=data[:],
                compression="gzip",
                compression_opts=1,
                maxshape=(None, *data.shape[1:]),
            )
    target.create_dataset("trajectory_ids", data=source["trajectory_ids"][:], maxshape=(None,))


def normalize(output, source_config):
    norm = read_json(resolve_path(source_config["normalization"]))
    with h5py.File(output / "cache/train.h5") as f:
        frames, actions = f["frames"], f["samples/condition_action_vector"][:]
        for key, fields, values in (
            (
                "node_continuous",
                NODE_FIELDS,
                frames["node_features"][:][frames["node_valid_mask"][:].astype(bool)],
            ),
            (
                "pair_continuous",
                PAIR_FIELDS,
                frames["pair_features"][:][frames["pair_valid_mask"][:].astype(bool)],
            ),
            ("pose_translation_body_mm", ("x", "y", "z"), frames["pose_body_T"][:, :3, 3]),
            ("action_translation_local_mm", ("dx_mm", "dy_mm", "dz_mm"), actions[:, :3]),
            ("action_rotvec_local_rad", ("rx_rad", "ry_rad", "rz_rad"), actions[:, 3:]),
        ):
            fields = tuple(norm[key].get("fields", fields))
            stats = Stats(len(fields))
            stats.add(values)
            norm[key] = stats.payload(fields)
    norm["future_relative_translation_mm"] = _future_statistics(output / "cache/train.h5")
    write_json(output / "normalization.json", norm)


def init_worker(environment):
    global worker_environment
    worker_environment = environment


def generate(job):
    name, frames, samples, poses, visible = job
    if len(poses) > 2:
        return name, frames, samples, choose(poses, worker_environment, visible, 2)

    # A two-frame trajectory has no editable interior. Insert two poses along
    # its original transition before applying the same contact and SG checks.
    times = np.linspace(0, 1, 4)
    expanded = np.repeat(poses[:1], len(times), axis=0)
    expanded[:, :3, 3] = poses[0, :3, 3] + times[:, None] * (poses[1, :3, 3] - poses[0, :3, 3])
    expanded[:, :3, :3] = Slerp([0, 1], Rotation.from_matrix(poses[:, :3, :3]))(times).as_matrix()
    expanded[[0, -1]] = poses
    inserted = [worker_environment.observe(pose)["packed_graph"] for pose in expanded[1:-1]]
    target = 3 if worker_environment.config["organ"] == "gallbladder" else 7
    expanded_visible = np.r_[
        visible[0], [target in graph["node_labels"] for graph in inserted], visible[-1]
    ]
    variants = []
    for mode, start, stop, amplitude, graphs, variant in choose(
        expanded, worker_environment, expanded_visible, 2
    ):
        graphs = {1: inserted[0], 2: inserted[1], **graphs}
        variants.append((mode, start, stop, amplitude, graphs, variant))
    return name, frames, samples, variants


def jobs(source, case, target):
    frame_indices = source["frames/trajectory_index"][:]
    sample_indices = source["samples/trajectory_index"][:]
    for i, name in enumerate(source["trajectory_ids"].asstr()[:]):
        if not name.startswith(case + "__"):
            continue
        frames = np.flatnonzero(frame_indices == i)
        samples = np.flatnonzero(sample_indices == i)
        poses = source["frames/pose_body_T"][frames]
        visible = (source["frames/node_labels"][frames] == target).any(axis=1)
        yield name, frames, samples, poses, visible


def augment_case(config, data, source_path, destination_path, case, workers):
    with h5py.File(source_path) as source:
        target = 3 if config["organ"] == "gallbladder" else 7
        pending = list(jobs(source, case, target))
    extractor = SceneGraphExtractor(config, case, volume_dir=data / "ct_volumes" / case)
    env = CTSurfaceEnvironment(
        config,
        case,
        extractor=extractor,
        body_frame=load_body_frame_transform(data / "navigation/body_frames" / f"{case}.json"),
    )
    pool_context = (
        get_context("fork").Pool(workers, initializer=init_worker, initargs=(env,))
        if workers > 1
        else nullcontext()
    )
    report = {}
    init_worker(env)
    try:
        # Open HDF5 after forking so its handles are only used by the writer.
        with (
            pool_context as pool,
            h5py.File(source_path) as old,
            h5py.File(destination_path, "r+") as new,
        ):
            results = pool.imap(generate, pending) if pool else map(generate, pending)
            for name, frames, samples, variants in results:
                report[name] = []
                for number, (mode, start, stop, amplitude, graphs, variant) in enumerate(
                    variants, 1
                ):
                    variant_name = f"{name}__aug{number}"
                    append_variant(old, frames, samples, new, variant, graphs, variant_name)
                    report[name].append(
                        dict(
                            id=variant_name,
                            mode=mode,
                            start=int(start),
                            stop=int(stop),
                            amplitude=float(amplitude),
                        )
                    )
    finally:
        init_worker(None)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/gallbladder.yaml")
    parser.add_argument(
        "--source-labelmaps",
        type=Path,
        help="Original organ directory containing train and test label maps.",
    )
    parser.add_argument(
        "--case", action="append", help="Case ID, repeatable. Default: all cases in both splits."
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--sg-only", action="store_true", help="Skip label-map exports.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    output = args.output.resolve()
    if output.exists():
        parser.error("Output directory must not already exist")
    config = load_config(args.config)
    organ = config["organ"]
    source = resolve_path(config["dataset"])
    data = ROOT / "data"
    original_maps = (
        resolve_path(args.source_labelmaps)
        if args.source_labelmaps
        else data / "trajectory_labelmaps" / organ
    )
    if not args.sg_only and not all(
        (original_maps / split).is_dir() for split in ("train", "test")
    ):
        parser.error(f"Expected train and test directories under {original_maps}")
    splits = {}
    for split in ("train", "test"):
        with h5py.File(source / f"cache/{split}.h5") as h5:
            splits[split] = list(h5["case_ids"].asstr()[:])
    known = {case for cases in splits.values() for case in cases}
    selected = {case.zfill(5) for case in args.case} if args.case else known
    if missing := selected - known:
        parser.error(f"Cases absent from the source cache: {sorted(missing)}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "dataset"
        (staging / "cache").mkdir(parents=True)
        maps = staging / "labelmaps"
        links = Path(temp) / "export_input"
        links.mkdir()
        (links / f"{organ}_p4").symlink_to(staging, target_is_directory=True)
        for key in ("ct_volumes", "navigation"):
            (links / key).symlink_to(data / key, target_is_directory=True)
        x, z, fan = probe_grid(DEFAULTS["output_size"], DEFAULTS["probe"], DEFAULTS["t_far_mm"])
        flip_x, flip_z = DEFAULTS["local_axis_flip"]
        points = np.stack((x[fan] * flip_x, np.zeros(fan.sum()), z[fan] * flip_z))
        report = {
            "organ": organ,
            "splits": {},
            "source_dataset": str(source),
            "source_config": str(resolve_path(args.config)),
            "source_labelmaps": None if args.sg_only else str(original_maps),
            "contact_policy": "No new failed contact checks relative to the reference at frames and edge midpoints",
        }
        for split, cases in splits.items():
            source_path = source / f"cache/{split}.h5"
            destination_path = staging / f"cache/{split}.h5"
            split_report = report["splits"][split] = {}
            if selected.isdisjoint(cases):
                destination_path.symlink_to(source_path)
            else:
                with h5py.File(source_path) as old, h5py.File(destination_path, "w") as new:
                    copy_cache(old, new)
            for case in cases:
                parent_report = {}
                if case in selected:
                    print(f"{organ}/{split}/{case}: generating", flush=True)
                    parent_report = augment_case(
                        config, data, source_path, destination_path, case, args.workers
                    )
                    split_report[case] = parent_report
                    added = sum(map(len, parent_report.values()))
                    print(
                        f"{organ}/{split}/{case}: {added}/{2 * len(parent_report)} variants",
                        flush=True,
                    )
                if not args.sg_only:
                    original_case = original_maps / split / case
                    output_case = maps / organ / split / case
                    output_case.mkdir(parents=True)
                    for path in original_case.glob("*.npz"):
                        (output_case / path.name).symlink_to(path)
                    export_split(
                        links, maps, organ, split, case, None, points, fan, skip_existing=True
                    )
        normalize(staging, config)
        training_output = ROOT / "outputs" / output.name
        config.update(
            dataset=str(output),
            normalization=str(output / "normalization.json"),
            output_dir=str(training_output / "scene_graph"),
        )
        config.pop("label_maps", None)
        (staging / "training.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        if not args.sg_only:
            label_config = {
                **config,
                "output_dir": str(training_output / "label_maps"),
                "label_maps": {"root": str(output / "labelmaps"), "size": [96, 128]},
            }
            (staging / "training_labelmaps.yaml").write_text(
                yaml.safe_dump(label_config, sort_keys=False)
            )
        counts = {}
        for split, cases in report["splits"].items():
            parents = [variants for case in cases.values() for variants in case.values()]
            counts[split] = {
                "parents": len(parents),
                "added": sum(map(len, parents)),
                "incomplete": sum(len(variants) < 2 for variants in parents),
            }
        report["counts"] = counts
        write_json(staging / "augmentation.json", report)
        staging.rename(output)
    print(f"{output}: {counts}", flush=True)


if __name__ == "__main__":
    main()
