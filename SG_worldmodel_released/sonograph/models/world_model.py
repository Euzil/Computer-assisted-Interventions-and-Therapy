#!/usr/bin/env python3
"""Unified action/Goal-SG conditioned future structured-SG + pose Transformer."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


def masked_mean(values: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    weights = mask.to(values.dtype).unsqueeze(-1)
    return (values * weights).sum(dim=dim) / weights.sum(dim=dim).clamp_min(1.0)


def rotation_6d_to_matrix(values: torch.Tensor) -> torch.Tensor:
    first = F.normalize(values[..., 0:3], dim=-1, eps=1.0e-6)
    second_raw = values[..., 3:6]
    second = F.normalize(
        second_raw - (first * second_raw).sum(-1, keepdim=True) * first, dim=-1, eps=1.0e-6
    )
    third = torch.cross(first, second, dim=-1)
    return torch.stack((first, second, third), dim=-1)


def graph_relation_multihot(graph: dict[str, torch.Tensor], relation_count: int) -> torch.Tensor:
    pair_index = graph["pair_index"].long()
    triplet_index = graph["triplet_index"].long()
    pair_valid = graph["pair_valid_mask"].bool()
    triplet_valid = graph["triplet_valid_mask"].bool()
    relation_type = graph["relation_type"].long()
    pair_sorted = torch.sort(pair_index.clamp_min(0), dim=-1).values
    triplet_sorted = torch.sort(triplet_index.clamp_min(0), dim=-1).values
    matches = (triplet_sorted.unsqueeze(-2) == pair_sorted.unsqueeze(-3)).all(dim=-1)
    matches &= triplet_valid.unsqueeze(-1) & pair_valid.unsqueeze(-2)
    output = []
    for relation in range(relation_count):
        output.append((matches & (relation_type == relation).unsqueeze(-1)).any(dim=-2))
    return torch.stack(output, dim=-1).to(graph["pair_features"].dtype)


class SGEncoder(nn.Module):
    def __init__(self, node_count: int, label_count: int, relation_count: int, d_model: int):
        super().__init__()
        self.relation_count = relation_count
        self.node_id_embedding = nn.Embedding(node_count + 1, d_model, padding_idx=0)
        self.label_embedding = nn.Embedding(label_count + 1, d_model, padding_idx=0)
        self.node_continuous = nn.Linear(8, d_model)
        self.node_mlp = nn.Sequential(nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.pair_continuous = nn.Linear(4, d_model)
        self.relation_linear = nn.Linear(relation_count, d_model, bias=False)
        self.edge_mlp = nn.Sequential(
            nn.Linear(d_model * 4, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
        )
        self.fusion = nn.Sequential(
            nn.Linear(d_model * 2, d_model), nn.GELU(), nn.LayerNorm(d_model)
        )

    def forward(self, graph: dict[str, torch.Tensor]) -> torch.Tensor:
        shape = graph["node_features"].shape[:-2]
        flat = {key: value.reshape(-1, *value.shape[len(shape) :]) for key, value in graph.items()}
        node_mask = flat["node_valid_mask"].bool()
        node_ids = (flat["node_ids"].long() + 1).clamp_min(0)
        labels = (flat["node_labels"].long() + 1).clamp_min(0)
        node = (
            self.node_id_embedding(node_ids)
            + self.label_embedding(labels)
            + self.node_continuous(flat["node_features"])
        )
        node = self.node_mlp(node) * node_mask.unsqueeze(-1)
        node_pool = masked_mean(node, node_mask, 1)
        pair_index = flat["pair_index"].long().clamp_min(0)
        subject = torch.gather(node, 1, pair_index[..., 0, None].expand(-1, -1, node.shape[-1]))
        object_ = torch.gather(node, 1, pair_index[..., 1, None].expand(-1, -1, node.shape[-1]))
        relation = graph_relation_multihot(flat, self.relation_count)
        edge = self.edge_mlp(
            torch.cat(
                (
                    subject,
                    object_,
                    self.pair_continuous(flat["pair_features"]),
                    self.relation_linear(relation),
                ),
                dim=-1,
            )
        )
        pair_mask = flat["pair_valid_mask"].bool()
        edge_pool = masked_mean(edge, pair_mask, 1)
        return self.fusion(torch.cat((node_pool, edge_pool), dim=-1)).reshape(*shape, -1)


class UnifiedFutureSGPoseTransformer(nn.Module):
    def __init__(
        self,
        config: dict[str, Any],
        normalization: dict[str, Any],
        relative_translation_stats: dict[str, Any],
    ):
        super().__init__()
        self.config = config
        d_model = int(config["d_model"])
        relation_count = int(config["relation_count"])
        self.sg_encoder = SGEncoder(
            int(config["node_count"]), int(config["label_count"]), relation_count, d_model
        )
        self.pose_encoder = nn.Sequential(
            nn.Linear(9, d_model), nn.GELU(), nn.Linear(d_model, d_model), nn.LayerNorm(d_model)
        )
        self.state_fusion = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.action_encoder = nn.Sequential(
            nn.Linear(6, d_model), nn.GELU(), nn.Linear(d_model, d_model), nn.LayerNorm(d_model)
        )
        self.state_time = nn.Parameter(torch.empty(10, d_model))
        self.future_query = nn.Parameter(torch.empty(10, d_model))
        self.future_time = nn.Parameter(torch.empty(10, d_model))
        self.type_embedding = nn.Embedding(3, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model,
            config["heads"],
            config["ffn_dim"],
            config["dropout"],
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model,
            config["heads"],
            config["ffn_dim"],
            config["dropout"],
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, config["encoder_layers"], norm=nn.LayerNorm(d_model)
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer, config["decoder_layers"], norm=nn.LayerNorm(d_model)
        )
        self.node_presence_head = nn.Linear(d_model, config["node_count"])
        self.node_continuous_head = nn.Linear(d_model, config["node_count"] * 8)
        self.pair_continuous_head = nn.Linear(d_model, config["pair_count"] * 4)
        self.relation_head = nn.Linear(d_model, config["pair_count"] * relation_count)
        self.pose_head = nn.Linear(d_model, 9)
        self.register_stats("node", normalization["node_continuous"])
        self.register_stats("pair", normalization["pair_continuous"])
        self.register_stats("pose", normalization["pose_translation_body_mm"])
        action_mean = (
            normalization["action_translation_local_mm"]["mean"]
            + normalization["action_rotvec_local_rad"]["mean"]
        )
        action_std = (
            normalization["action_translation_local_mm"]["std_safe"]
            + normalization["action_rotvec_local_rad"]["std_safe"]
        )
        self.register_buffer("action_mean", torch.tensor(action_mean, dtype=torch.float32))
        self.register_buffer("action_std", torch.tensor(action_std, dtype=torch.float32))
        self.register_stats("relative_translation", relative_translation_stats)
        nn.init.normal_(self.state_time, std=0.02)
        nn.init.normal_(self.future_query, std=0.02)
        nn.init.normal_(self.future_time, std=0.02)

    def register_stats(self, name: str, payload: dict[str, Any]):
        self.register_buffer(name + "_mean", torch.tensor(payload["mean"], dtype=torch.float32))
        self.register_buffer(name + "_std", torch.tensor(payload["std_safe"], dtype=torch.float32))

    def normalize_graph(self, graph: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        result = dict(graph)
        result["node_features"] = (graph["node_features"].float() - self.node_mean) / self.node_std
        result["pair_features"] = (graph["pair_features"].float() - self.pair_mean) / self.pair_std
        return result

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        history = self.normalize_graph(batch["history"])
        goals = self.normalize_graph(batch["goal_sg_set"])
        sg = self.sg_encoder(history)
        hidden = self.temporal_features(batch, sg, self.sg_encoder(goals), batch["goal_sg_valid_mask"])
        b, k = hidden.shape[:2]
        return {
            "node_presence_logits": self.node_presence_head(hidden),
            "node_continuous_normalized": self.node_continuous_head(hidden).reshape(
                b, k, self.config["node_count"], 8
            ),
            "pair_continuous_normalized": self.pair_continuous_head(hidden).reshape(
                b, k, self.config["pair_count"], 4
            ),
            "relation_logits": self.relation_head(hidden).reshape(
                b, k, self.config["pair_count"], self.config["relation_count"]
            ),
            **self.predict_pose(hidden),
        }

    def temporal_features(self, batch, state_tokens, goal_tokens, goal_valid):
        pose_values = batch["history"]["pose_translation_rotation6d"].float()
        pose_values = torch.cat(
            ((pose_values[..., :3] - self.pose_mean) / self.pose_std, pose_values[..., 3:]), dim=-1
        )
        pose = self.pose_encoder(pose_values)
        states = (
            self.state_fusion(torch.cat((state_tokens, pose), dim=-1))
            + self.state_time
            + self.type_embedding.weight[0]
        )
        action = (
            self.action_encoder(
                (batch["condition_action_vector"].float() - self.action_mean) / self.action_std
            ).unsqueeze(1)
            + self.type_embedding.weight[1]
        )
        goal_tokens = goal_tokens + self.type_embedding.weight[2]
        context = torch.cat((states, action, goal_tokens), dim=1)
        padding = torch.cat(
            (
                ~batch["history_valid_mask"].bool(),
                torch.zeros((states.shape[0], 1), dtype=torch.bool, device=states.device),
                ~goal_valid.bool(),
            ),
            dim=1,
        )
        memory = self.encoder(context, src_key_padding_mask=padding)
        queries = (
            (self.future_query + self.future_time).unsqueeze(0).expand(states.shape[0], -1, -1)
        )
        return self.decoder(queries, memory, memory_key_padding_mask=padding)

    def predict_pose(self, hidden):
        pose_output = self.pose_head(hidden)
        return {
            "relative_translation_normalized": pose_output[..., :3],
            "relative_rotation6d": pose_output[..., 3:],
        }


def canonical_pair_targets(
    graph: dict[str, torch.Tensor],
    pair_slot_map: torch.Tensor,
    pair_count: int,
    relation_count: int,
):
    pair_index = graph["pair_index"].long()
    pair_valid = graph["pair_valid_mask"].bool()
    shape = pair_index.shape[:-2]
    p = pair_index.shape[-2]
    flat_index = pair_index.reshape(-1, p, 2)
    flat_valid = pair_valid.reshape(-1, p)
    flat_features = graph["pair_features"].float().reshape(-1, p, 4)
    slots = pair_slot_map[flat_index[..., 0].clamp_min(0), flat_index[..., 1].clamp_min(0)]
    features = torch.zeros((flat_index.shape[0], pair_count, 4), device=flat_features.device)
    valid = torch.zeros(
        (flat_index.shape[0], pair_count), dtype=torch.bool, device=flat_features.device
    )
    for source_slot in range(p):
        keep = flat_valid[:, source_slot]
        target_slot = slots[:, source_slot].clamp_min(0)
        rows = torch.arange(flat_index.shape[0], device=flat_features.device)[keep]
        features[rows, target_slot[keep]] = flat_features[keep, source_slot]
        valid[rows, target_slot[keep]] = True
    relation_dynamic = graph_relation_multihot(
        {key: value.reshape(-1, *value.shape[len(shape) :]) for key, value in graph.items()},
        relation_count,
    )
    relations = torch.zeros(
        (flat_index.shape[0], pair_count, relation_count), device=flat_features.device
    )
    for source_slot in range(p):
        keep = flat_valid[:, source_slot]
        target_slot = slots[:, source_slot].clamp_min(0)
        rows = torch.arange(flat_index.shape[0], device=flat_features.device)[keep]
        relations[rows, target_slot[keep]] = relation_dynamic[keep, source_slot]
    return (
        features.reshape(*shape, pair_count, 4),
        valid.reshape(*shape, pair_count),
        relations.reshape(*shape, pair_count, relation_count),
    )


def compute_losses(
    model: UnifiedFutureSGPoseTransformer,
    batch: dict[str, Any],
    output: dict[str, torch.Tensor],
    pair_slot_map: torch.Tensor,
):
    future = batch["future"]
    future_mask = batch["future_valid_mask"].bool()
    node_valid = future["node_valid_mask"].bool()
    node_step_mask = future_mask.unsqueeze(-1)
    node_presence_target = node_valid.float()
    node_presence_raw = F.binary_cross_entropy_with_logits(
        output["node_presence_logits"], node_presence_target, reduction="none"
    )
    node_presence = (node_presence_raw * node_step_mask).sum() / (
        node_step_mask.sum() * node_valid.shape[-1]
    ).clamp_min(1)
    node_target = (future["node_features"].float() - model.node_mean) / model.node_std
    node_cont_mask = node_valid & node_step_mask
    node_cont_raw = F.smooth_l1_loss(
        output["node_continuous_normalized"], node_target, reduction="none"
    )
    node_cont = (node_cont_raw * node_cont_mask.unsqueeze(-1)).sum() / (
        node_cont_mask.sum() * 8
    ).clamp_min(1)
    pair_target_raw, pair_valid, relation_target = canonical_pair_targets(
        future, pair_slot_map, model.config["pair_count"], model.config["relation_count"]
    )
    pair_target = (pair_target_raw - model.pair_mean) / model.pair_std
    pair_mask = pair_valid & future_mask.unsqueeze(-1)
    pair_raw = F.smooth_l1_loss(output["pair_continuous_normalized"], pair_target, reduction="none")
    pair_cont = (pair_raw * pair_mask.unsqueeze(-1)).sum() / (pair_mask.sum() * 4).clamp_min(1)
    relation_raw = F.binary_cross_entropy_with_logits(
        output["relation_logits"], relation_target, reduction="none"
    )
    relation = (relation_raw * pair_mask.unsqueeze(-1)).sum() / (
        pair_mask.sum() * model.config["relation_count"]
    ).clamp_min(1)
    pose_translation, pose_rotation = future_pose_losses(model, batch, output)
    total = node_presence + node_cont + pair_cont + relation + pose_translation + pose_rotation
    return {
        "total": total,
        "node_presence": node_presence,
        "node_cont": node_cont,
        "pair_cont": pair_cont,
        "relation": relation,
        "pose_translation": pose_translation,
        "pose_rotation": pose_rotation,
        "pair_target_raw": pair_target_raw,
        "pair_valid": pair_valid,
        "relation_target": relation_target,
    }


def future_pose_losses(model, batch, output):
    future_mask = batch["future_valid_mask"].bool()
    relative = batch["future_relative_pose_T"].float()
    translation_target = (
        relative[..., :3, 3] - model.relative_translation_mean
    ) / model.relative_translation_std
    pose_translation_raw = F.smooth_l1_loss(
        output["relative_translation_normalized"], translation_target, reduction="none"
    )
    pose_translation = (pose_translation_raw * future_mask.unsqueeze(-1)).sum() / (
        future_mask.sum() * 3
    ).clamp_min(1)
    predicted_rotation = rotation_6d_to_matrix(output["relative_rotation6d"])
    target_rotation = relative[..., :3, :3]
    relative_error = predicted_rotation.transpose(-1, -2) @ target_rotation
    cosine = ((relative_error.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) / 2.0).clamp(
        -1.0 + 1.0e-6, 1.0 - 1.0e-6
    )
    angle = torch.acos(cosine)
    pose_rotation = (angle * future_mask).sum() / future_mask.sum().clamp_min(1)
    return pose_translation, pose_rotation
