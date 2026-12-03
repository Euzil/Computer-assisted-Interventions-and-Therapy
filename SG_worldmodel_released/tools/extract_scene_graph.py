"""Extract a CT-derived scene graph at a saved or supplied probe pose."""

import argparse

import _bootstrap  # noqa: F401
import numpy as np

from sonograph.scene_graph.extractor import SceneGraphExtractor
from sonograph.simulation.environment import load_case_goals
from sonograph.utils import load_config, read_json, resolve_path, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--case", choices=("00001", "00007", "00037", "00093"), default="00037")
    parser.add_argument("--pose", help="JSON file containing a world-frame 4x4 probe pose")
    parser.add_argument("--output", default="outputs/scene_graph.json")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.pose:
        pose = np.asarray(read_json(resolve_path(args.pose)), dtype=np.float64)
    else:
        rows = load_case_goals(config, args.case)
        pose = np.asarray(rows[0]["pose_world_T"], dtype=np.float64)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        parser.error("Pose must be a finite 4x4 world-frame transform")
    result = SceneGraphExtractor(config, args.case)(pose.tolist())
    write_json(
        resolve_path(args.output),
        {
            "organ": config["organ"],
            "case": args.case,
            "pose_world_T": pose.tolist(),
            **result,
        },
    )
    print(f"Saved scene graph with {len(result['observable_graph']['nodes'])} nodes")


if __name__ == "__main__":
    main()
