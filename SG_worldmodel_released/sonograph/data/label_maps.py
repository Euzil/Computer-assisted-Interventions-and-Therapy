"""Align exported label maps with the existing HDF5 temporal sample indices."""

import h5py
import numpy as np
from torch.utils.data import Dataset


class LabelMapPoseDataset(Dataset):
    def __init__(self, cache_path, export_path, size):
        history_keys = ("history_frame_index", "history_valid_mask")
        future_keys = ("future_frame_index", "future_valid_mask")
        with h5py.File(cache_path) as source:
            self.samples = {
                name: source["samples"][name][:]
                for name in (*history_keys, *future_keys, "case_index", "trajectory_index",
                             "terminal_goal_index", "condition_action_vector", "future_relative_pose_T")
            }
            self.pose_features = source["frames/pose_translation_rotation6d"][:]
            poses = source["frames/pose_body_T"][:]
            trajectory_indices = source["frames/trajectory_index"][:]
            frame_indices = source["frames/frame_idx"][:]
            cases = source["case_ids"].asstr()[:]
            trajectories = source["trajectory_ids"].asstr()[:]
            self.goal_valid = source["goals/goal_sg_valid_mask"][:].astype(bool)
        self.case_ids = set(cases)
        self.labels = np.empty((len(poses), *size), dtype=np.uint8)
        goal_rows = np.full(self.goal_valid.shape, -1, dtype=int)
        _, representatives = np.unique(self.samples["trajectory_index"], return_index=True)
        trajectory_samples = dict(zip(self.samples["trajectory_index"][representatives], representatives))
        empty_frames = 0
        empty_trajectories = 0
        for index, trajectory in enumerate(trajectories):
            sample = trajectory_samples[index]
            case = self.samples["case_index"][sample]
            goal = self.samples["terminal_goal_index"][sample]
            rows = np.flatnonzero(trajectory_indices == index)
            rows = rows[np.argsort(frame_indices[rows])]
            path = export_path / cases[case] / f"{trajectory}.npz"
            with np.load(path) as exported:
                if (str(exported["case_id"]) != cases[case]
                        or str(exported["trajectory_id"]) != trajectory
                        or not np.array_equal(exported["frame_idx"], frame_indices[rows])
                        or not np.array_equal(exported["pose_body_T"], poses[rows])):
                    raise ValueError(f"Export does not match HDF5: {path}")
                images = exported["labels"]
                if index == 0:
                    ys, xs = (
                        (np.arange(target) + 0.5).astype(float) * original / target
                        for original, target in zip(images.shape[1:], size)
                    )
                    ys, xs = ys.astype(int), xs.astype(int)
                    self.fan = exported["fan_mask"][ys[:, None], xs]
                if images.shape[0] != len(rows) or images.min() < 0 or images.max() > 15:
                    raise ValueError(f"Invalid frame count or label ID in {path}")
                if images.shape[1:] != exported["fan_mask"].shape:
                    raise ValueError(f"Image and fan mask dimensions differ in {path}")
                if not np.array_equal(self.fan, exported["fan_mask"][ys[:, None], xs]):
                    raise ValueError(f"Fan mask differs in {path}")
                self.labels[rows] = images[:, ys[:, None], xs]
                empty = ~self.labels[rows].any(axis=(1, 2))
                empty_frames += int(empty.sum())
                empty_trajectories += int(empty.all())
            last = rows[-1]
            previous = goal_rows[case, goal]
            if previous >= 0 and not (
                np.array_equal(poses[previous], poses[last])
                and np.array_equal(self.labels[previous], self.labels[last])
            ):
                raise ValueError(f"Inconsistent terminal view for {cases[case]}, goal {goal}")
            goal_rows[case, goal] = last
        if not np.array_equal(goal_rows >= 0, self.goal_valid):
            raise ValueError("Terminal frames do not cover the original goal set")
        self.goals = self.labels[goal_rows.clip(min=0)]
        self.goals[~self.goal_valid] = 0
        print(
            f"{export_path}: {len(cases)} cases, {len(trajectories)} trajectories, "
            f"{len(poses)} frames, {len(self)} samples, {empty_frames} empty frames, "
            f"{empty_trajectories} empty trajectories",
            flush=True,
        )

    def __len__(self):
        return len(self.samples["case_index"])

    def __getitem__(self, index):
        sample = {name: values[index] for name, values in self.samples.items()}
        history = sample["history_frame_index"].clip(min=0)
        future = sample["future_frame_index"].clip(min=0)
        case = sample["case_index"]
        return {
            "history": {"pose_translation_rotation6d": self.pose_features[history]},
            "history_labels": self.labels[history],
            "history_valid_mask": sample["history_valid_mask"].astype(bool),
            "goal_labels": self.goals[case],
            "goal_valid_mask": self.goal_valid[case],
            "condition_action_vector": sample["condition_action_vector"],
            "future_labels": self.labels[future],
            "future_valid_mask": sample["future_valid_mask"].astype(bool),
            "future_relative_pose_T": sample["future_relative_pose_T"],
        }

    def close(self):
        """The source files are closed during initialization."""
