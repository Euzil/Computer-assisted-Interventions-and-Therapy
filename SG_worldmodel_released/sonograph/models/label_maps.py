"""Dense label-map observations with SonoGraph's original temporal and pose heads."""

import torch
from torch import nn
from torch.nn import functional as F

from .world_model import UnifiedFutureSGPoseTransformer, future_pose_losses


class LabelMapPoseTransformer(UnifiedFutureSGPoseTransformer):
    class_count = 16

    def __init__(self, config, normalization, stats, size, fan):
        super().__init__(config, normalization, stats)
        del self.sg_encoder, self.node_presence_head, self.node_continuous_head
        del self.pair_continuous_head, self.relation_head
        self.register_buffer("fan", torch.as_tensor(fan))
        self.base_size = (size[0] // 16, size[1] // 16)
        d_model = config["d_model"]
        self.embedding = nn.Embedding(self.class_count, 8)
        self.image_encoder = nn.Sequential(
            nn.Conv2d(8, 24, 5, stride=4, padding=2), nn.GELU(),
            nn.Conv2d(24, 48, 4, stride=4), nn.GELU(),
            nn.Flatten(), nn.Linear(48 * self.base_size[0] * self.base_size[1], d_model),
            nn.LayerNorm(d_model),
        )
        self.image_projection = nn.Linear(d_model, 48 * self.base_size[0] * self.base_size[1])
        self.image_head = nn.Sequential(
            nn.ConvTranspose2d(48, 48, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose2d(48, 24, 4, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(24, self.class_count * 16, 3, padding=1), nn.PixelShuffle(4),
        )

    def encode_images(self, images, valid):
        tokens = self.image_encoder(self.embedding(images[valid].long()).permute(0, 3, 1, 2))
        return tokens.new_zeros((*valid.shape, tokens.shape[-1])).masked_scatter(
            valid[..., None], tokens
        )

    def forward(self, batch):
        history = self.encode_images(batch["history_labels"], batch["history_valid_mask"])
        goal_valid = batch["goal_valid_mask"]
        goals = self.encode_images(batch["goal_labels"], goal_valid)
        hidden = self.temporal_features(batch, history, goals, goal_valid)
        valid = batch["future_valid_mask"]
        logits = self.image_head(self.image_projection(hidden[valid]).reshape(-1, 48, *self.base_size))
        return {"label_logits": logits, **self.predict_pose(hidden)}

    def compute_losses(self, batch, output):
        target = batch["future_labels"][batch["future_valid_mask"]].long()
        labels = F.cross_entropy(output["label_logits"][:, :, self.fan], target[:, self.fan])
        translation, rotation = future_pose_losses(self, batch, output)
        return {
            "total": labels + translation + rotation,
            "pixel_ce": labels,
            "pose_translation": translation,
            "pose_rotation": rotation,
        }
