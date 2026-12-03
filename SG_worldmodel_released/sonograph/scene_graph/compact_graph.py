"""Convert an existing rich CT/observable SG frame to compact model schema V2."""

from __future__ import annotations


import math


from collections import defaultdict


ALLOWED_LABELS = {1, 2, 3, 4, 6, 7, 14}


WIDTH = 522.0


HEIGHT = 393.0


RELATION_MIN_DELTA_PX = 6.0


def _spine_component(nodes: list[dict]) -> dict | None:
    """Choose the deep, approximately central Bone component as the spine.

    Label 14 contains both ribs and spine.  Ribs must remain in the acoustic
    shadow calculation, but they are not navigation landmarks.  In the probe
    fan the vertebral component is the deepest component and is normally near
    the lateral centre.  A shallow-only bone view therefore yields no spine
    node rather than incorrectly promoting a rib.
    """
    bones = [node for node in nodes if int(node.get("label", -1)) == 14]
    candidates = []
    for node in bones:
        cx, cy = [float(value) for value in node["centroid"]]
        cy_norm = cy / HEIGHT
        cx_norm = cx / WIDTH
        if cy_norm < 0.68:
            continue
        score = cy_norm - 0.20 * abs(cx_norm - 0.5)
        candidates.append((score, float(node.get("area_px", 0)), node))
    if not candidates:
        return None
    return max(candidates, key=lambda row: (row[0], row[1]))[2]


def semantic_compact_graph(graph: dict) -> dict:
    """Merge components into stable organ nodes and keep only the spine.

    The raw component graph is still used internally for acoustic shadow and
    adjacency.  The returned graph is model-facing: one node per anatomical
    label, with component_count recording fragmentation.  Rib components are
    omitted from nodes/relations but remain active occluders upstream.
    """
    source_nodes = [
        node for node in graph.get("nodes", []) if int(node.get("label", -1)) in ALLOWED_LABELS
    ]
    spine = _spine_component(source_nodes)
    spine_id = str(spine["node_id"]) if spine is not None else None
    included_component_ids = {
        str(node["node_id"])
        for node in source_nodes
        if int(node["label"]) != 14 or str(node["node_id"]) == spine_id
    }
    grouped: dict[int, list[dict]] = defaultdict(list)
    for node in source_nodes:
        node_id = str(node["node_id"])
        if node_id not in included_component_ids:
            continue
        grouped[int(node["label"])].append(node)

    nodes = []
    summaries = {}
    for label in sorted(grouped):
        components = grouped[label]
        areas = [max(float(node.get("area_px", 0.0)), 0.0) for node in components]
        total_area = float(sum(areas))
        if total_area <= 0.0:
            continue
        cx = (
            sum(float(node["centroid"][0]) * area for node, area in zip(components, areas))
            / total_area
        )
        cy = (
            sum(float(node["centroid"][1]) * area for node, area in zip(components, areas))
            / total_area
        )
        x0 = min(float(node["bbox"][0]) for node in components)
        y0 = min(float(node["bbox"][1]) for node in components)
        x1 = max(float(node["bbox"][0]) + float(node["bbox"][2]) for node in components)
        y1 = max(float(node["bbox"][1]) + float(node["bbox"][3]) for node in components)
        node_id = "spine" if label == 14 else f"organ_{label}"
        label_name = "Spine" if label == 14 else str(components[0]["label_name"])
        result = {
            "node_id": node_id,
            "label": label,
            "label_name": label_name,
            "component_count": len(components),
            "bbox_norm": [x0 / WIDTH, y0 / HEIGHT, (x1 - x0) / WIDTH, (y1 - y0) / HEIGHT],
            "centroid_norm": [cx / WIDTH, cy / HEIGHT],
            "area_ratio": total_area / (WIDTH * HEIGHT),
        }
        nodes.append(result)
        summaries[label] = {"node": result, "cx": cx, "cy": cy}

    adjacency: dict[tuple[int, int], float] = defaultdict(float)
    component_by_id = {str(node["node_id"]): node for node in source_nodes}
    for row in graph.get("pair_features", []):
        subject = str(row.get("subject"))
        obj = str(row.get("object"))
        if subject not in included_component_ids or obj not in included_component_ids:
            continue
        subject_node = component_by_id.get(subject)
        object_node = component_by_id.get(obj)
        if subject_node is None or object_node is None:
            continue
        a = int(subject_node["label"])
        b = int(object_node["label"])
        if a == b or a not in summaries or b not in summaries:
            continue
        key = tuple(sorted((a, b)))
        adjacency[key] = max(adjacency[key], float(row.get("adjacency_score", 0.0)))

    triplets = []
    pairs = []
    labels = sorted(summaries)
    for index, low in enumerate(labels):
        for high in labels[index + 1 :]:
            first = summaries[low]
            second = summaries[high]
            dx_px = first["cx"] - second["cx"]
            depth_px = first["cy"] - second["cy"]
            first_id = first["node"]["node_id"]
            second_id = second["node"]["node_id"]
            if abs(dx_px) >= RELATION_MIN_DELTA_PX:
                subject, obj = (first_id, second_id) if dx_px < 0 else (second_id, first_id)
                triplets.append({"subject": subject, "predicate": "is left of", "object": obj})
            if abs(depth_px) >= RELATION_MIN_DELTA_PX:
                subject, obj = (first_id, second_id) if depth_px < 0 else (second_id, first_id)
                triplets.append(
                    {"subject": subject, "predicate": "is superficial to", "object": obj}
                )
            adjacency_score = min(max(adjacency.get((low, high), 0.0), 0.0), 1.0)
            if adjacency_score > 0.0:
                triplets.append(
                    {"subject": first_id, "predicate": "is adjacent to", "object": second_id}
                )
            dx = dx_px / WIDTH
            depth = depth_px / HEIGHT
            pairs.append(
                {
                    "subject": first_id,
                    "object": second_id,
                    "relative_dx": dx,
                    "relative_depth": depth,
                    "normalized_distance": math.hypot(dx, depth),
                    "adjacency_score": adjacency_score,
                }
            )
    triplets.sort(key=lambda row: (row["subject"], row["predicate"], row["object"]))
    return {"nodes": nodes, "triplets": triplets, "pair_features": pairs}
