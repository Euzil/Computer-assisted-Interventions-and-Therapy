"""Install a generated trajectory extension at the original training paths."""

import argparse
from errno import EXDEV
import os
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

from _bootstrap import ROOT
import h5py
import numpy as np

from sonograph.utils import read_json


def inspect_split(original, extended, new_maps, original_maps, split):
    """Check that the extended cache preserves every existing record."""
    with h5py.File(original) as old, h5py.File(extended) as new:
        for key in ("case_ids", "trajectory_ids", "frames", "samples", "goals"):
            source = old[key]
            pairs = (
                [(source, new[key])]
                if isinstance(source, h5py.Dataset)
                else [(dataset, new[key][name]) for name, dataset in source.items()]
            )
            for before, after in pairs:
                if len(after) < len(before) or not np.array_equal(before[:], after[: len(before)]):
                    raise ValueError(f"{split}: changed original records in {before.name}")
                if key in ("case_ids", "goals") and len(after) != len(before):
                    raise ValueError(f"{split}: changed patient or goal set")
        count = len(old["trajectory_ids"])
        names = new["trajectory_ids"].asstr()[:]
        if len(set(names)) != len(names):
            raise ValueError(f"{split}: duplicate trajectory identifiers")
        frame_group = new["frames"]
        index = frame_group["trajectory_index"][:]
        local_frame = frame_group["frame_idx"][:]
        poses = frame_group["pose_body_T"][:]
        trajectories = []
        for trajectory, name in enumerate(names[count:], count):
            case = name.split("__", 1)[0]
            filename = f"{name}.npz"
            source = new_maps / split / case / filename
            target = original_maps / split / case / filename
            if os.path.lexists(target) or not target.parent.is_dir():
                raise FileExistsError(f"Unexpected installation target: {target}")
            rows = np.flatnonzero(index == trajectory)
            rows = rows[np.argsort(local_frame[rows])]
            with np.load(source) as item:
                if (
                    str(item["case_id"]) != case
                    or str(item["trajectory_id"]) != name
                    or not np.array_equal(item["frame_idx"], local_frame[rows])
                    or not np.array_equal(item["pose_body_T"], poses[rows])
                    or item["labels"].shape[0] != len(rows)
                ):
                    raise ValueError(f"Label map does not match cache: {source}")
            trajectories.append((source, target))
    return trajectories


def link_or_copy(source, target):
    try:
        os.link(source, target)
    except OSError as error:
        if error.errno != EXDEV:
            raise
        # Reserve the destination exclusively and remove partial copies on error.
        with target.open("xb"):
            pass
        try:
            copy2(source, target)
        except BaseException:
            target.unlink()
            raise


def install(extension, dataset, maps, organ):
    backup = dataset / "cache_before_augmentation"
    if backup.exists():
        raise FileExistsError(f"Original-cache backup already exists: {backup}")
    report_target = maps / "augmentation.json"
    if os.path.lexists(report_target):
        raise FileExistsError(f"Augmentation report already exists: {report_target}")
    originals = dataset / "cache"
    changes = {}
    for split in ("train", "test"):
        changes[split] = inspect_split(
            originals / f"{split}.h5",
            extension / "cache" / f"{split}.h5",
            extension / "labelmaps" / organ,
            maps,
            split,
        )
    if not any(changes.values()):
        raise ValueError("The generated caches contain no new trajectories")
    with TemporaryDirectory(dir=dataset) as temporary:
        stage = Path(temporary)
        for split, labels in changes.items():
            if labels:
                link_or_copy(extension / "cache" / f"{split}.h5", stage / f"{split}.h5")
        backup.mkdir()
        installed_labels = []
        installed_splits = []
        try:
            for split, labels in changes.items():
                if not labels:
                    continue
                cache_file = f"{split}.h5"
                os.link(originals / cache_file, backup / cache_file)
                for source, target in labels:
                    link_or_copy(source, target)
                    installed_labels.append(target)
                os.replace(stage / cache_file, originals / cache_file)
                installed_splits.append(split)
            link_or_copy(extension / "augmentation.json", report_target)
        except BaseException:
            for split in reversed(installed_splits):
                cache_file = f"{split}.h5"
                os.replace(backup / cache_file, originals / cache_file)
            for path in reversed(installed_labels):
                path.unlink()
            for path in backup.iterdir():
                path.unlink()
            backup.rmdir()
            raise
    print(f"Installed {len(changes['train'])} train and {len(changes['test'])} test trajectories")
    print(f"Original HDF5 backups: {backup}")
    print(f"Augmentation report: {report_target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("organ", choices=("gallbladder", "pancreas"))
    parser.add_argument("extension", type=Path)
    args = parser.parse_args()
    extension = args.extension.resolve()
    dataset = ROOT / "data" / f"{args.organ}_p4"
    report = read_json(extension / "augmentation.json")
    if report["organ"] != args.organ:
        parser.error(f"Expected a {args.organ} extension")
    for split in ("train", "test"):
        with h5py.File(dataset / "cache" / f"{split}.h5") as original:
            cases = set(original["case_ids"].asstr()[:])
        if set(report["splits"][split]) != cases:
            parser.error(f"The extension must cover all original {split} cases")
    install(extension, dataset, ROOT / "data/trajectory_labelmaps" / args.organ, args.organ)


if __name__ == "__main__":
    main()
