"""Sample the shared 3D label volumes at the original cached probe poses."""

import argparse
from pathlib import Path

from _bootstrap import ROOT

import h5py
import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates

from sonograph.scene_graph.slice_sampler import DEFAULTS, probe_grid
from sonograph.simulation.environment import load_body_frame_transform
from sonograph.utils import resolve_label_map_root


def export_split(data, output, organ, split, selected_case, limit, probe_points, fan, *, skip_existing=False):
    with h5py.File(data / f"{organ}_p4/cache/{split}.h5") as source:
        case_ids = source["case_ids"].asstr()[:]
        trajectory_ids = source["trajectory_ids"].asstr()[:]
        frames = source["frames"]
        trajectory_indices = frames["trajectory_index"][:]
        frame_indices = frames["frame_idx"][:]
        poses = frames["pose_body_T"][:]

    cases = [selected_case] if selected_case else case_ids
    for case in cases:
        target = output / organ / split / case
        trajectories = [
            i for i, name in enumerate(trajectory_ids)
            if name.split("__", 1)[0] == case
            and not (skip_existing and (target / f"{name}.npz").is_file())
        ][:limit]
        if not trajectories:
            continue
        label_image = nib.load(data / "ct_volumes" / case / "labelmap.nii.gz")
        volume = np.asarray(label_image.dataobj)
        voxel_from_body = np.linalg.inv(label_image.affine) @ load_body_frame_transform(
            data / "navigation/body_frames" / f"{case}.json"
        )
        target.mkdir(parents=True, exist_ok=True)
        for index in trajectories:
            rows = np.flatnonzero(trajectory_indices == index)
            rows = rows[np.argsort(frame_indices[rows])]
            if not len(rows):
                raise ValueError(f"No frames for {trajectory_ids[index]}")
            labels = np.zeros((len(rows), *fan.shape), dtype=volume.dtype)
            for image, row in zip(labels, rows):
                transform = voxel_from_body @ poses[row]
                coordinates = transform[:3, :3] @ probe_points + transform[:3, 3, None]
                image[fan] = map_coordinates(volume, coordinates, order=0, cval=0)
            np.savez_compressed(
                target / f"{trajectory_ids[index]}.npz",
                labels=labels,
                fan_mask=fan,
                frame_idx=frame_indices[rows],
                pose_body_T=poses[rows],
                case_id=case,
                trajectory_id=trajectory_ids[index],
            )
        print(f"{organ}/{split}/{case}: {len(trajectories)} trajectories", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "data/trajectory_labelmaps",
        help="Dataset output directory (default: data/trajectory_labelmaps)",
    )
    parser.add_argument("--organ", choices=("all", "gallbladder", "pancreas"), default="all")
    parser.add_argument("--split", choices=("all", "train", "test"), default="all")
    parser.add_argument("--case", help="Export one case, e.g. 00001")
    parser.add_argument("--limit-per-case", type=int)
    args = parser.parse_args()
    if args.limit_per_case is not None and args.limit_per_case < 1:
        parser.error("--limit-per-case must be positive")

    data = ROOT / "data"
    case = args.case.zfill(5) if args.case else None
    if case and not (data / "ct_volumes" / case / "labelmap.nii.gz").is_file():
        parser.error(f"Unknown case {case}")
    x, z, fan = probe_grid(DEFAULTS["output_size"], DEFAULTS["probe"], DEFAULTS["t_far_mm"])
    flip_x, flip_z = DEFAULTS["local_axis_flip"]
    probe_points = np.stack((x[fan] * flip_x, np.zeros(fan.sum()), z[fan] * flip_z))
    organs = ("gallbladder", "pancreas") if args.organ == "all" else (args.organ,)
    splits = ("train", "test") if args.split == "all" else (args.split,)
    output = resolve_label_map_root(args.output.absolute())
    for organ in organs:
        for split in splits:
            export_split(data, output, organ, split, case, args.limit_per_case, probe_points, fan)


if __name__ == "__main__":
    main()
