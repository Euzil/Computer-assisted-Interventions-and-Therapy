"""Online History10 buffer with the frozen left-zero-padding semantics."""

from __future__ import annotations

from collections import deque

import numpy as np


GRAPH_KEYS = (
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
NEGATIVE_PAD_KEYS = {"node_ids", "node_labels", "triplet_index", "relation_type", "pair_index"}


def pose_translation_rotation6d(matrix) -> np.ndarray:
    pose = np.asarray(matrix, dtype=np.float64)
    return np.concatenate((pose[:3, 3], pose[:3, 0], pose[:3, 1])).astype(np.float32)


class HistoryBuffer:
    def __init__(self, capacity: int = 10):
        if capacity != 10:
            raise ValueError("Frozen P5 expects History H=10")
        self.capacity = capacity
        self._states = deque(maxlen=capacity)

    def append(self, packed_graph: dict[str, np.ndarray], T_body_probe) -> None:
        missing = set(GRAPH_KEYS) - set(packed_graph)
        if missing:
            raise KeyError(f"packed graph is missing {sorted(missing)}")
        self._states.append((packed_graph, np.asarray(T_body_probe, dtype=np.float64)))

    def __len__(self) -> int:
        return len(self._states)

    def as_numpy_batch(self) -> tuple[dict[str, np.ndarray], np.ndarray]:
        if not self._states:
            raise RuntimeError("History10 is empty")
        pad = self.capacity - len(self._states)
        sample_graph = self._states[0][0]
        history: dict[str, np.ndarray] = {}
        for key in GRAPH_KEYS:
            shape = sample_graph[key].shape
            values = np.zeros((1, self.capacity, *shape), dtype=sample_graph[key].dtype)
            if key in NEGATIVE_PAD_KEYS:
                values.fill(-1)
            for index, (graph, _) in enumerate(self._states, start=pad):
                values[0, index] = graph[key]
            history[key] = values
        pose = np.zeros((1, self.capacity, 4, 4), dtype=np.float64)
        derived = np.zeros((1, self.capacity, 9), dtype=np.float32)
        for index, (_, matrix) in enumerate(self._states, start=pad):
            pose[0, index] = matrix
            derived[0, index] = pose_translation_rotation6d(matrix)
        history["pose_body_T"] = pose
        history["pose_translation_rotation6d"] = derived
        valid = np.zeros((1, self.capacity), dtype=np.uint8)
        valid[0, pad:] = 1
        return history, valid
