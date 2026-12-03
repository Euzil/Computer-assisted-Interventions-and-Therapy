"""Convert observable scene graphs to the fixed training tensor schema."""

from __future__ import annotations
from typing import Any
import numpy as np

NODE_FIELDS = (
    "component_count",
    "bbox_norm.x",
    "bbox_norm.y",
    "bbox_norm.w",
    "bbox_norm.h",
    "centroid_norm.x",
    "centroid_norm.y",
    "area_ratio",
)
PAIR_FIELDS = ("relative_dx", "relative_depth", "normalized_distance", "adjacency_score")


def node_values(node: dict[str, Any]) -> list[float]:
    return [
        float(node["component_count"]),
        *map(float, node["bbox_norm"]),
        *map(float, node["centroid_norm"]),
        float(node["area_ratio"]),
    ]


def pair_values(pair: dict[str, Any]) -> list[float]:
    return [float(pair[field]) for field in PAIR_FIELDS]


def graph_arrays(
    graph: dict[str, Any],
    node_vocab: dict[str, int],
    relation_vocab: dict[str, int],
    nmax: int,
    emax: int,
    pmax: int,
) -> dict[str, np.ndarray]:
    node_features = np.zeros((nmax, len(NODE_FIELDS)), dtype=np.float32)
    node_ids = np.full(nmax, -1, dtype=np.int16)
    node_labels = np.full(nmax, -1, dtype=np.int16)
    node_mask = np.zeros(nmax, dtype=np.uint8)
    for node in graph.get("nodes", []):
        slot = node_vocab[str(node["node_id"])]
        node_features[slot] = node_values(node)
        node_ids[slot] = slot
        node_labels[slot] = int(node["label"])
        node_mask[slot] = 1
    triplet_index = np.full((emax, 2), -1, dtype=np.int16)
    relation_type = np.full(emax, -1, dtype=np.int16)
    triplet_mask = np.zeros(emax, dtype=np.uint8)
    for index, triplet in enumerate(graph.get("triplets", [])):
        triplet_index[index] = [
            node_vocab[str(triplet["subject"])],
            node_vocab[str(triplet["object"])],
        ]
        relation_type[index] = relation_vocab[str(triplet["predicate"])]
        triplet_mask[index] = 1
    pair_index = np.full((pmax, 2), -1, dtype=np.int16)
    pair_features = np.zeros((pmax, len(PAIR_FIELDS)), dtype=np.float32)
    pair_mask = np.zeros(pmax, dtype=np.uint8)
    for index, pair in enumerate(graph.get("pair_features", [])):
        pair_index[index] = [node_vocab[str(pair["subject"])], node_vocab[str(pair["object"])]]
        pair_features[index] = pair_values(pair)
        pair_mask[index] = 1
    return {
        "node_features": node_features,
        "node_ids": node_ids,
        "node_labels": node_labels,
        "node_valid_mask": node_mask,
        "triplet_index": triplet_index,
        "relation_type": relation_type,
        "triplet_valid_mask": triplet_mask,
        "pair_index": pair_index,
        "pair_features": pair_features,
        "pair_valid_mask": pair_mask,
    }
