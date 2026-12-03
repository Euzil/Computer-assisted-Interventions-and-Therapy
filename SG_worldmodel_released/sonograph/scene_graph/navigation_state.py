"""CT-view state extraction for CT-only navigation experiments.

This module is intentionally separate from ``ct_labelmap_slice_sampler.py``.
It consumes a 2D labelmap slice plus pose metadata and returns a structured
state that can be used by retrieval, reward functions, RL, or an LLM planner.
"""

from __future__ import annotations


from dataclasses import dataclass, field


from typing import Any


import numpy as np


from scipy import ndimage


DEFAULT_STATE_CONFIG = {
    "min_component_area_px": 25,
    "relation_min_delta_px": 6,
    "adjacency_dilation_px": 3,
    "min_us_visible_area_px": 20,
    "min_us_visible_ratio": 0.10,
    "occluder_labels": [9, 14],
    "us_candidate_labels": [1, 2, 3, 4, 6, 7, 14],
}


@dataclass
class CTViewStateBuilder:
    label_name_lut: dict[int, str] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_STATE_CONFIG))

    def acoustic_shadow_mask(
        self,
        label_img: np.ndarray,
        scanline_indices: np.ndarray | None = None,
        ray_depth_mm: np.ndarray | None = None,
        valid_mask: np.ndarray | None = None,
        surface_tolerance_mm: float = 0.5,
    ) -> np.ndarray:
        """Approximate US acoustic shadow from CT labels.

        When curvilinear scanline geometry is supplied, pixels are grouped by
        physical fan ray.  Everything deeper than the first bone/air surface on
        that ray is invisible.  The column-wise path is retained as a fallback
        for older callers and linear images.
        """
        occluders = {int(v) for v in self.config.get("occluder_labels", [9, 14])}
        if not occluders:
            return np.zeros_like(label_img, dtype=bool)

        occluder_mask = np.isin(label_img, list(occluders))
        shadow = np.zeros_like(occluder_mask, dtype=bool)
        if scanline_indices is not None and ray_depth_mm is not None:
            scanlines = np.asarray(scanline_indices)
            depths = np.asarray(ray_depth_mm, dtype=np.float32)
            valid = (
                np.asarray(valid_mask, dtype=bool)
                if valid_mask is not None
                else np.ones_like(occluder_mask, dtype=bool)
            )
            if (
                scanlines.shape != label_img.shape
                or depths.shape != label_img.shape
                or valid.shape != label_img.shape
            ):
                raise ValueError("label/scanline/depth/valid geometry shape mismatch")
            for scanline in np.unique(scanlines[valid]):
                on_ray = valid & (scanlines == scanline)
                hits = on_ray & occluder_mask
                if not np.any(hits):
                    continue
                first_depth = float(np.min(depths[hits]))
                shadow |= on_ray & (depths > first_depth + float(surface_tolerance_mm))
            shadow[label_img == 0] = False
            return shadow

        for x in range(occluder_mask.shape[1]):
            hits = np.flatnonzero(occluder_mask[:, x])
            if hits.size:
                shadow[int(hits[0]) + 1 :, x] = True
        shadow[label_img == 0] = False
        return shadow

    def component_nodes(self, label_img: np.ndarray, shadow_mask: np.ndarray):
        min_area = int(self.config.get("min_component_area_px", 25))
        min_us_area = int(self.config.get("min_us_visible_area_px", 20))
        min_us_ratio = float(self.config.get("min_us_visible_ratio", 0.10))
        us_candidate_labels = {int(v) for v in self.config.get("us_candidate_labels", [])}

        nodes = []
        masks = {}
        labels = sorted(int(v) for v in np.unique(label_img).tolist() if int(v) != 0)
        for label in labels:
            cc, count = ndimage.label(label_img == label)
            components = []
            for component_idx in range(1, int(count) + 1):
                mask = cc == component_idx
                area = int(mask.sum())
                if area < min_area:
                    continue

                ys, xs = np.where(mask)
                visible_mask = mask & ~shadow_mask
                us_area = int(visible_mask.sum())
                visible_ratio = float(us_area / max(area, 1))
                bbox = [
                    int(xs.min()),
                    int(ys.min()),
                    int(xs.max() - xs.min() + 1),
                    int(ys.max() - ys.min() + 1),
                ]
                component = {
                    "label": label,
                    "label_name": self.label_name_lut.get(label, "Unknown"),
                    "bbox": bbox,
                    "centroid": [float(xs.mean()), float(ys.mean())],
                    "area_px": area,
                    "us_visible_area_px": us_area,
                    "us_visible_ratio": visible_ratio,
                    "us_visible": bool(
                        label in us_candidate_labels
                        and us_area >= min_us_area
                        and visible_ratio >= min_us_ratio
                    ),
                    "shadowed": bool(us_area < area),
                }
                components.append((area, component, mask))

            components.sort(
                key=lambda item: (-item[0], item[1]["centroid"][1], item[1]["centroid"][0])
            )
            for component_id, (_, component, mask) in enumerate(components):
                node_id = f"label_{component['label']}_component_{component_id}"
                component["component_id"] = int(component_id)
                component["node_id"] = node_id
                nodes.append(component)
                masks[node_id] = mask

        return nodes, masks

    def spatial_relations(
        self, nodes: list[dict[str, Any]], masks: dict[str, np.ndarray], use_us_visible: bool
    ):
        min_delta = float(self.config.get("relation_min_delta_px", 6))
        dilation_px = max(1, int(self.config.get("adjacency_dilation_px", 3)))
        active = [n for n in nodes if (n.get("us_visible", False) or not use_us_visible)]

        edges = []
        for i, a in enumerate(active):
            ax, ay = a["centroid"]
            for b in active[i + 1 :]:
                bx, by = b["centroid"]
                if abs(ax - bx) >= min_delta:
                    subj, obj = (a, b) if ax < bx else (b, a)
                    edges.append(self.edge(subj, "is left of", obj))
                if abs(ay - by) >= min_delta:
                    subj, obj = (a, b) if ay < by else (b, a)
                    edges.append(self.edge(subj, "is superficial to", obj))

                mask_a = masks.get(a["node_id"])
                mask_b = masks.get(b["node_id"])
                if mask_a is not None and mask_b is not None:
                    dilated = ndimage.binary_dilation(mask_a, iterations=dilation_px)
                    if bool(np.any(dilated & mask_b)):
                        edges.append(self.edge(a, "is adjacent to", b))
        return edges

    @staticmethod
    def edge(subject: dict[str, Any], predicate: str, obj: dict[str, Any]):
        return {
            "subject": subject["node_id"],
            "subject_label": int(subject["label"]),
            "predicate": predicate,
            "object": obj["node_id"],
            "object_label": int(obj["label"]),
        }

    def build_state(
        self,
        label_img: np.ndarray,
        pose: Any,
        case_index: str,
        base_index: int,
        variant_index: int,
        mode_2_sample: dict[str, Any] | None = None,
        manual: bool = False,
    ) -> dict[str, Any]:
        shadow = self.acoustic_shadow_mask(label_img)
        nodes, masks = self.component_nodes(label_img, shadow)
        us_nodes = [n for n in nodes if n["us_visible"]]
        valid_area = int(np.count_nonzero(label_img))
        shadow_area = int(np.count_nonzero(shadow))

        return {
            "state_id": f"{case_index}_b{int(base_index):04d}_v{int(variant_index)}",
            "case_index": str(case_index),
            "base_index": int(base_index),
            "variant_index": int(variant_index),
            "manual": bool(manual),
            "pose": pose_as_list(pose),
            "mode_2_sample": mode_2_sample or {},
            "occluder_labels": [int(v) for v in self.config.get("occluder_labels", [9, 14])],
            "shadow_area_px": shadow_area,
            "valid_label_area_px": valid_area,
            "shadow_area_ratio": float(shadow_area / max(valid_area, 1)),
            "ct_visible_labels": sorted(
                int(v) for v in np.unique(label_img).tolist() if int(v) != 0
            ),
            "us_visible_estimated_labels": sorted({int(n["label"]) for n in us_nodes}),
            "nodes": nodes,
            "us_visible_nodes": [n["node_id"] for n in us_nodes],
            "ct_edges": self.spatial_relations(nodes, masks, use_us_visible=False),
            "us_edges": self.spatial_relations(nodes, masks, use_us_visible=True),
        }


def pose_as_list(pose: Any) -> list[float]:
    if hasattr(pose, "as_list"):
        return [float(v) for v in pose.as_list()]
    arr = np.asarray(pose, dtype=np.float32).reshape(-1)
    return [float(v) for v in arr.tolist()]
