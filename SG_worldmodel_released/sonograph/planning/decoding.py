"""Decode SG/pose predictions and construct recursive model history."""

from __future__ import annotations
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from sonograph.models.world_model import UnifiedFutureSGPoseTransformer, rotation_6d_to_matrix

PRESENCE_THRESHOLD = 0.5
HORIZON = 10
LABELS = (1, 2, 3, 4, 6, 7, 14)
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


def pose_derived_torch(pose: torch.Tensor) -> torch.Tensor:
    return torch.cat((pose[..., :3, 3], pose[..., :3, 0], pose[..., :3, 1]), dim=-1)


def recursive_action(poses: torch.Tensor) -> torch.Tensor:
    """Encode inv(P9)@P10 with the same translation+rotvec P4 convention.

    scipy's matrix-to-rotvec implementation avoids the previous helper's
    artificial acos(1-1e-7) floor for near-identity rotations.  The returned
    action remains float32 because that is the frozen P4/P5 model interface.
    """
    relative = torch.linalg.inv(poses[:, -2].double()) @ poses[:, -1].double()
    relative_np = relative.detach().cpu().numpy()
    rotvec = Rotation.from_matrix(relative_np[:, :3, :3]).as_rotvec()
    action = np.concatenate((relative_np[:, :3, 3], rotvec), axis=-1).astype(np.float32)
    return torch.from_numpy(action).to(poses.device)


def canonical_pairs(node_count: int, device: torch.device) -> torch.Tensor:
    return torch.tensor(
        [(a, b) for a in range(node_count) for b in range(a + 1, node_count)],
        dtype=torch.long,
        device=device,
    )


def model_output_to_state(
    model: UnifiedFutureSGPoseTransformer,
    model_output: dict[str, torch.Tensor],
    current_pose: torch.Tensor,
    pairs: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor]:
    """Decode P5-v3 output, including the P4-v3 Emax=53 history capacity."""
    batch, horizon = model_output["node_presence_logits"].shape[:2]
    node_probability = torch.sigmoid(model_output["node_presence_logits"])
    node_valid = node_probability >= PRESENCE_THRESHOLD
    node_normalized = model_output["node_continuous_normalized"]
    node_physical = node_normalized * model.node_std + model.node_mean
    pair_valid = node_valid[..., pairs[:, 0]] & node_valid[..., pairs[:, 1]]
    pair_normalized = model_output["pair_continuous_normalized"]
    pair_physical = pair_normalized * model.pair_std + model.pair_mean
    relation_probability = torch.sigmoid(model_output["relation_logits"])

    relative = torch.zeros((batch, horizon, 4, 4), dtype=torch.float32, device=current_pose.device)
    relative[..., 3, 3] = 1.0
    relative[..., :3, :3] = rotation_6d_to_matrix(model_output["relative_rotation6d"])
    relative[..., :3, 3] = (
        model_output["relative_translation_normalized"] * model.relative_translation_std
        + model.relative_translation_mean
    )
    poses = current_pose[:, None].float() @ relative

    node_ids = (
        torch.arange(model.config["node_count"], device=current_pose.device)
        .view(1, 1, -1)
        .expand(batch, horizon, -1)
        .clone()
    )
    node_ids.masked_fill_(~node_valid, -1)
    node_labels = (
        torch.tensor(LABELS, device=current_pose.device)
        .view(1, 1, -1)
        .expand(batch, horizon, -1)
        .clone()
    )
    node_labels.masked_fill_(~node_valid, -1)
    pair_index = pairs.view(1, 1, -1, 2).expand(batch, horizon, -1, -1).clone()
    pair_index.masked_fill_(~pair_valid[..., None], -1)

    relation_valid = (relation_probability >= 0.5) & pair_valid[..., None]
    scores = relation_probability.masked_fill(~relation_valid, -1.0).reshape(batch, horizon, -1)
    emax = int(model.config["edge_capacity_Emax"])
    top_scores, top_index = torch.topk(scores, min(emax, scores.shape[-1]), dim=-1)
    triplet_valid = top_scores >= 0.5
    selected_pair = top_index // int(model.config["relation_count"])
    relation_type = top_index % int(model.config["relation_count"])
    endpoints = pairs[selected_pair]
    endpoints.masked_fill_(~triplet_valid[..., None], -1)
    relation_type.masked_fill_(~triplet_valid, -1)
    if top_scores.shape[-1] < emax:
        pad = emax - top_scores.shape[-1]
        endpoints = torch.nn.functional.pad(endpoints, (0, 0, 0, pad), value=-1)
        relation_type = torch.nn.functional.pad(relation_type, (0, pad), value=-1)
        triplet_valid = torch.nn.functional.pad(triplet_valid, (0, pad), value=False)

    graph = {
        "node_features": node_physical,
        "node_ids": node_ids,
        "node_labels": node_labels,
        "node_valid_mask": node_valid,
        "triplet_index": endpoints,
        "relation_type": relation_type,
        "triplet_valid_mask": triplet_valid,
        "pair_index": pair_index,
        "pair_features": pair_physical,
        "pair_valid_mask": pair_valid,
    }
    descriptor = {
        "node_probability": node_probability,
        "node_valid": node_valid,
        "node_normalized": node_normalized,
        "pair_valid": pair_valid,
        "pair_normalized": pair_normalized,
        "relation_probability": relation_probability,
    }
    return graph, descriptor, poses
