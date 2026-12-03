#!/usr/bin/env python3
"""PyTorch random-access reader for the indexed P4-v2 HDF5 caches."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class SceneGraphPoseDataset(Dataset):
    """Assemble H10/F10 samples lazily without loading the full cache into RAM."""

    FRAME_KEYS = (
        "pose_body_T",
        "pose_translation_rotation6d",
        "node_features",
        "node_ids",
        "node_labels",
        "node_valid_mask",
        "triplet_index",
        "relation_type",
        "triplet_valid_mask",
        "pair_index",
        "pair_features",
        "pair_valid_mask",
    )

    def __init__(self, cache_path: str | Path, preload: bool = False):
        self.cache_path = str(Path(cache_path).resolve())
        self._h5 = None
        self.preload = bool(preload)
        self._frames = self._samples = self._goals = None
        with h5py.File(self.cache_path, "r") as h5:
            self.length = int(h5["samples/frame_idx"].shape[0])
            self._case_ids = [value.decode() for value in h5["case_ids"][:]]
            if self.preload:
                self._frames = {key: h5[f"frames/{key}"][:] for key in self.FRAME_KEYS}
                self._samples = {key: h5[f"samples/{key}"][:] for key in h5["samples"].keys()}
                self._goals = {
                    key: h5[f"goals/{key}"][:] for key in h5["goals"].keys() if key != "goal_ids"
                }

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_h5"] = None
        return state

    def __len__(self):
        return self.length

    def _file(self):
        if self._h5 is None:
            self._h5 = h5py.File(self.cache_path, "r", swmr=True)
        return self._h5

    @staticmethod
    def _tensor(array):
        values = np.asarray(array)
        if values.dtype == np.uint8:
            return torch.from_numpy(values.astype(np.bool_))
        return torch.from_numpy(values)

    def _window(self, indices: np.ndarray, valid: np.ndarray):
        h5 = self._file() if not self.preload else None
        result = {}
        for key in self.FRAME_KEYS:
            source = self._frames[key] if self.preload else h5[f"frames/{key}"]
            output = np.zeros((len(indices), *source.shape[1:]), dtype=source.dtype)
            if np.any(valid):
                output[valid] = source[indices[valid]]
            if key in {"node_ids", "node_labels", "triplet_index", "relation_type", "pair_index"}:
                output[~valid] = -1
            result[key] = self._tensor(output)
        return result

    def __getitem__(self, index: int):
        h5 = self._file() if not self.preload else None
        samples = self._samples if self.preload else h5["samples"]
        history_indices = np.asarray(samples["history_frame_index"][index])
        future_indices = np.asarray(samples["future_frame_index"][index])
        history_valid = np.asarray(samples["history_valid_mask"][index], dtype=bool)
        future_valid = np.asarray(samples["future_valid_mask"][index], dtype=bool)
        case_index = int(samples["case_index"][index])
        goals = self._goals if self.preload else h5["goals"]
        return {
            "sample_id": samples["sample_id"][index].decode(),
            "case_id": self._case_ids[case_index],
            "frame_idx": int(samples["frame_idx"][index]),
            "history": self._window(history_indices, history_valid),
            "history_valid_mask": self._tensor(history_valid),
            "condition_action_delta_T": self._tensor(samples["condition_action_delta_T"][index]),
            "condition_action_vector": self._tensor(samples["condition_action_vector"][index]),
            "goal_sg_set": {
                key: self._tensor(goals[key][case_index])
                for key in (
                    "node_features",
                    "node_ids",
                    "node_labels",
                    "node_valid_mask",
                    "triplet_index",
                    "relation_type",
                    "triplet_valid_mask",
                    "pair_index",
                    "pair_features",
                    "pair_valid_mask",
                )
            },
            "goal_sg_valid_mask": self._tensor(goals["goal_sg_valid_mask"][case_index]),
            "future": self._window(future_indices, future_valid),
            "future_valid_mask": self._tensor(future_valid),
            "future_relative_pose_T": self._tensor(samples["future_relative_pose_T"][index]),
            "terminal_goal_index_metadata": int(samples["terminal_goal_index"][index]),
        }

    def close(self):
        if getattr(self, "_h5", None) is not None:
            self._h5.close()
            self._h5 = None

    def __del__(self):
        self.close()
