"""Full scene-graph matching shared by imagined and observed states.

The paper specifies graph matching but does not provide numerical weights or a
threshold. Here the distance averages node-presence disagreement, standardized
node attributes, standardized pair attributes, and relation disagreement. The
threshold must be supplied explicitly, normally by train-only calibration.

Relation endpoints use the same unordered-pair multihot representation as the
released model's training targets. Consequently this representation does not
distinguish the direction of a left-of or superficial-to edge. Neither matching
nor threshold application accesses goal poses.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from sonograph.data.graph import graph_arrays

NODE_NAMES = ("organ_1", "organ_2", "organ_3", "organ_4", "organ_6", "organ_7", "spine")
RELATION_NAMES = ("is adjacent to", "is left of", "is superficial to")
COMPONENTS = ("presence", "node", "pair", "relation")
PAIRS = np.asarray([(a, b) for a in range(7) for b in range(a + 1, 7)], dtype=np.int64)
PAIR_LOOKUP = np.full((7, 7), -1, dtype=np.int64)
for _index, (_first, _second) in enumerate(PAIRS):
    PAIR_LOOKUP[_first, _second] = PAIR_LOOKUP[_second, _first] = _index


def _numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _graph_from_row(row: Mapping) -> Mapping:
    for key in ("clean_goal_sg", "observable_graph", "graph"):
        if key in row:
            return row[key]
    return row


def _arrays_from_graph(graph: Mapping) -> dict[str, np.ndarray]:
    return graph_arrays(
        graph,
        {name: index for index, name in enumerate(NODE_NAMES)},
        {name: index for index, name in enumerate(RELATION_NAMES)},
        7,
        max(1, len(graph.get("triplets", []))),
        max(1, len(graph.get("pair_features", []))),
    )


def _canonical_graph(graph: Mapping) -> tuple[dict[str, np.ndarray], tuple[int, ...]]:
    """Pack arbitrary leading dimensions into fixed canonical graph arrays."""
    nodes = _numpy(graph["node_features"]).astype(np.float64)
    if nodes.shape[-2:] != (7, 8):
        raise ValueError("node_features must end in (7, 8)")
    shape = nodes.shape[:-2]
    count = int(np.prod(shape)) if shape else 1
    nodes = nodes.reshape(count, 7, 8)
    node_valid = _numpy(graph["node_valid_mask"]).astype(bool).reshape(count, 7)
    features = _numpy(graph["pair_features"]).astype(np.float64)
    pair_count = features.shape[-2]
    features = features.reshape(count, pair_count, 4)
    if "pair_index" in graph:
        indices = _numpy(graph["pair_index"]).astype(np.int64).reshape(count, pair_count, 2)
    elif pair_count == len(PAIRS):
        indices = np.broadcast_to(PAIRS, (count, len(PAIRS), 2))
    else:
        raise ValueError("pair_index is required unless all 21 canonical pairs are present")
    pair_valid = _numpy(graph["pair_valid_mask"]).astype(bool).reshape(count, pair_count)
    endpoints_valid = ((indices >= 0) & (indices < 7)).all(-1)
    safe_indices = indices.clip(0, 6)
    slots = PAIR_LOOKUP[safe_indices[..., 0], safe_indices[..., 1]]
    pair_valid &= endpoints_valid & (slots >= 0)
    row = np.arange(count)[:, None]
    pair_valid &= node_valid[row, safe_indices[..., 0]] & node_valid[row, safe_indices[..., 1]]
    canonical_features = np.zeros((count, 21, 4), dtype=np.float64)
    canonical_valid = np.zeros((count, 21), dtype=bool)
    for source in range(pair_count):
        keep = pair_valid[:, source]
        target = slots[keep, source]
        values = features[keep, source].copy()
        # Pair differences describe first endpoint minus second endpoint.
        reverse = indices[keep, source, 0] > indices[keep, source, 1]
        values[reverse, :2] *= -1
        canonical_features[keep, target] = values
        canonical_valid[keep, target] = True

    endpoints = _numpy(graph["triplet_index"]).astype(np.int64)
    edge_count = endpoints.shape[-2]
    endpoints = endpoints.reshape(count, edge_count, 2)
    relation = _numpy(graph["relation_type"]).astype(np.int64).reshape(count, edge_count)
    edge_valid = _numpy(graph["triplet_valid_mask"]).astype(bool).reshape(count, edge_count)
    edge_valid &= ((endpoints >= 0) & (endpoints < 7)).all(-1)
    edge_valid &= (relation >= 0) & (relation < 3)
    safe_endpoints = endpoints.clip(0, 6)
    edge_slots = PAIR_LOOKUP[safe_endpoints[..., 0], safe_endpoints[..., 1]]
    edge_valid &= edge_slots >= 0
    relations = np.zeros((count, 21, 3), dtype=bool)
    frame, edge = np.nonzero(edge_valid)
    relations[frame, edge_slots[frame, edge], relation[frame, edge]] = True
    relations &= canonical_valid[..., None]
    finite = np.all(np.isfinite(nodes) | ~node_valid[..., None], axis=(1, 2))
    finite &= np.all(np.isfinite(canonical_features) | ~canonical_valid[..., None], axis=(1, 2))
    return {
        "node": nodes,
        "node_valid": node_valid,
        "pair": canonical_features,
        "pair_valid": canonical_valid,
        "relation": relations,
        "finite": finite,
    }, shape


def first_persistent_match(passing_goals: np.ndarray, persistence: int = 1):
    """Return a 1-based completion frame and goals sustained for that window."""
    if persistence < 1:
        raise ValueError("persistence must be positive")
    passing = np.asarray(passing_goals, dtype=bool)
    if passing.ndim != 2:
        raise ValueError("passing_goals must have shape (frames, goals)")
    streak = np.zeros(passing.shape[1], dtype=np.int64)
    for index, row in enumerate(passing):
        streak = np.where(row, streak + 1, 0)
        matching = np.flatnonzero(streak >= persistence)
        if len(matching):
            return index + 1, matching.tolist()
    return None, []


class GoalMatcher:
    """Compare complete SGs with an explicitly calibrated graph threshold.

    ``goals`` accepts raw goal rows or batched tensor-schema arrays ``[G, ...]``.
    ``match_arrays`` accepts graph arrays with arbitrary leading dimensions.
    Numerical features are compared on jointly present nodes/pairs; presence
    disagreement separately penalizes missing structures. No shared node/pair
    gives that component a distance of one. The target node must be visible in
    both graphs when ``require_target`` is true.
    """

    def __init__(
        self,
        organ: str,
        goals: Sequence[Mapping] | Mapping,
        normalization: Mapping,
        threshold: float,
        *,
        weights: Mapping[str, float] | None = None,
        require_target: bool = True,
        goal_ids: Sequence[str] | None = None,
        goal_valid_mask=None,
    ):
        if organ not in {"gallbladder", "pancreas"}:
            raise ValueError("organ must be gallbladder or pancreas")
        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError("threshold must be finite and nonnegative")
        self.organ = organ
        self.target_slot = 2 if organ == "gallbladder" else 5
        self.threshold = float(threshold)
        self.require_target = bool(require_target)
        self.weights = {name: float((weights or {}).get(name, 1.0)) for name in COMPONENTS}
        if any(not np.isfinite(v) or v < 0 for v in self.weights.values()):
            raise ValueError("component weights must be finite and nonnegative")
        if sum(self.weights.values()) <= 0:
            raise ValueError("at least one component weight must be positive")
        self.node_scale = np.asarray(normalization["node_continuous"]["std_safe"], float)
        self.pair_scale = np.asarray(normalization["pair_continuous"]["std_safe"], float)
        for scale, width in ((self.node_scale, 8), (self.pair_scale, 4)):
            if scale.shape != (width,) or not np.isfinite(scale).all() or np.any(scale <= 0):
                raise ValueError("normalization std_safe must be positive finite vectors")
        if isinstance(goals, Mapping):
            packed, shape = _canonical_graph(goals)
            if len(shape) != 1:
                raise ValueError("goal arrays must have exactly one leading goal dimension")
            names = list(goal_ids or [f"goal_{index}" for index in range(shape[0])])
        else:
            rows = list(goals)
            if not rows:
                raise ValueError("At least one goal graph is required")
            individual = [
                _canonical_graph(_arrays_from_graph(_graph_from_row(row)))[0] for row in rows
            ]
            packed = {
                key: np.concatenate([row[key] for row in individual]) for key in individual[0]
            }
            names = list(
                goal_ids or [str(row.get("goal_id", f"goal_{i}")) for i, row in enumerate(rows)]
            )
        count = len(packed["node"])
        if len(names) != count:
            raise ValueError("goal_ids must have one entry per goal graph")
        valid = packed["node_valid"].any(-1)
        if goal_valid_mask is not None:
            mask = _numpy(goal_valid_mask).astype(bool)
            if mask.shape != (count,):
                raise ValueError("goal_valid_mask must have one entry per goal graph")
            valid &= mask
        if np.any(valid & ~packed["finite"]):
            raise ValueError("Goal graphs contain nonfinite valid features")
        if self.require_target and np.any(valid & ~packed["node_valid"][:, self.target_slot]):
            raise ValueError("Every valid goal must contain the target organ")
        if not valid.any():
            raise ValueError("At least one valid goal graph is required")
        self.goals = {key: value[valid] for key, value in packed.items()}
        self.goal_ids = [name for name, keep in zip(names, valid) if keep]
        self.goal_count = len(self.goal_ids)

    def match_arrays(self, graph: Mapping) -> dict:
        """Return distances and match masks; the last axis enumerates goals."""
        current, shape = _canonical_graph(graph)
        goals = self.goals
        common_node = current["node_valid"][:, None] & goals["node_valid"][None]
        common_pair = current["pair_valid"][:, None] & goals["pair_valid"][None]
        components = {
            "presence": np.not_equal(
                current["node_valid"][:, None], goals["node_valid"][None]
            ).mean(-1)
        }
        for name, common, scale in (
            ("node", common_node, self.node_scale),
            ("pair", common_pair, self.pair_scale),
        ):
            delta = np.abs(current[name][:, None] - goals[name][None]) / scale
            total = np.where(common[..., None], delta, 0.0).sum(axis=(-2, -1))
            denominator = common.sum(-1) * len(scale)
            components[name] = np.divide(
                total, denominator, out=np.ones_like(total), where=denominator > 0
            )
        relation_delta = np.not_equal(current["relation"][:, None], goals["relation"][None])
        total = (relation_delta & common_pair[..., None]).sum(axis=(-2, -1)).astype(float)
        denominator = common_pair.sum(-1) * 3
        components["relation"] = np.divide(
            total, denominator, out=np.ones_like(total), where=denominator > 0
        )
        distances = sum(self.weights[name] * components[name] for name in COMPONENTS)
        distances /= sum(self.weights.values())
        distances[~current["finite"]] = np.inf
        target_visible = current["node_valid"][:, self.target_slot]
        passing = distances <= self.threshold
        if self.require_target:
            passing &= target_visible[:, None] & goals["node_valid"][None, :, self.target_slot]
        closest = distances.argmin(-1)
        best = distances[np.arange(len(distances)), closest]
        return {
            "matched": passing.any(-1).reshape(shape),
            "passing_goals": passing.reshape(*shape, self.goal_count),
            "goal_distances": distances.reshape(*shape, self.goal_count),
            "distance": best.reshape(shape),
            "closest_goal_index": closest.reshape(shape),
            "target_visible": target_visible.reshape(shape),
            "components": {
                key: value.reshape(*shape, self.goal_count) for key, value in components.items()
            },
        }

    def match_graph(self, graph: Mapping) -> dict:
        result = self.match_arrays(_arrays_from_graph(_graph_from_row(graph)))
        closest = int(result["closest_goal_index"])
        distance = float(result["distance"])
        return {
            "matched": bool(result["matched"]),
            "passing_goal_ids": [
                name for name, passed in zip(self.goal_ids, result["passing_goals"]) if passed
            ],
            "best_distance": distance,
            "closest_goal_id": self.goal_ids[closest] if np.isfinite(distance) else None,
            "target_visible": bool(result["target_visible"]),
            "goal_diagnostics": [
                {
                    "goal_id": name,
                    "distance": float(result["goal_distances"][index]),
                    "passed": bool(result["passing_goals"][index]),
                    "components": {
                        key: float(value[index]) for key, value in result["components"].items()
                    },
                }
                for index, name in enumerate(self.goal_ids)
            ],
        }

    def match_trace(self, trace: Mapping, persistence: int = 1) -> dict:
        """Match an imagination trace without its poses or probability scores."""
        mapping = {
            "node_features": "predicted_node_features_raw",
            "node_valid_mask": "predicted_node_valid_mask",
            "pair_features": "predicted_pair_features_raw",
            "pair_valid_mask": "predicted_pair_valid_mask",
            "triplet_index": "predicted_triplet_index",
            "relation_type": "predicted_relation_type",
            "triplet_valid_mask": "predicted_triplet_valid_mask",
        }
        result = self.match_arrays({key: trace[source] for key, source in mapping.items()})
        if result["matched"].ndim != 1:
            raise ValueError("trace arrays must have exactly one frame dimension")
        first, indices = first_persistent_match(result["passing_goals"], persistence)
        finite = np.flatnonzero(np.isfinite(result["distance"]))
        best = int(finite[np.argmin(result["distance"][finite])]) if len(finite) else None
        return result | {
            "first_match_frame": first,
            "first_match_goal_ids": [self.goal_ids[index] for index in indices],
            "best_distance": float(result["distance"][best]) if best is not None else float("inf"),
            "best_frame": best + 1 if best is not None else None,
        }
