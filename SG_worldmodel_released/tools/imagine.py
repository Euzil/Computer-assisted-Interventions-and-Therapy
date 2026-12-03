"""Generate eight future trajectories offline from SG/pose history."""

import argparse

import _bootstrap  # noqa: F401
import numpy as np

from infer import load_inputs
from sonograph.models.checkpoint import load_model
from sonograph.planning.planner import TrajectoryPlanner
from sonograph.planning.goal_planner import GoalDirectedPlanner
from sonograph.planning.goal_matching import GoalMatcher
from sonograph.planning.modes import navigation_mode
from sonograph.utils import read_json
from sonograph.utils import load_config, resolve_path, select_device, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--input")
    parser.add_argument("--checkpoint")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default="outputs/imagination")
    args = parser.parse_args()
    config = load_config(args.config)
    model, _ = load_model(config, select_device(args.device), args.checkpoint)
    batch = load_inputs(resolve_path(args.input or config["smoke_input"]))

    def offline_precheck(pose, actions):
        # This entry generates model predictions only. The environment callback
        # is deliberately marked unevaluated; it cannot certify physical contact.
        return [{"valid": True, "status": "OFFLINE_SURFACE_UNCHECKED"} for _ in actions]

    mode = navigation_mode(config)
    if mode["mode"] == "legacy":
        planner = TrajectoryPlanner(model, config, offline_precheck)
    else:
        calibration = read_json(resolve_path(config["goal_matching"]["calibration"]))
        matcher = GoalMatcher(
            config["organ"],
            {key: value[0] for key, value in batch["goal_sg_set"].items()},
            read_json(resolve_path(config["normalization"])),
            calibration["threshold"],
            goal_valid_mask=batch["goal_sg_valid_mask"][0],
            weights=calibration.get("weights"),
        )
        config["planner"]["no_match_fallback"] = mode["no_match_fallback"]
        planner = GoalDirectedPlanner(model, config, matcher, offline_precheck)
    result = planner.plan(batch)
    output = resolve_path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for index, trace in enumerate(result["traces"], 1):
        np.savez_compressed(output / f"candidate_{index:02d}.npz", **trace)
    report = {
        "organ": config["organ"],
        "mode": "offline_model_prediction",
        "surface_checked": False,
        "physical_execution_validated": False,
        "selected_branch_id": result["selected_branch_id"],
        "candidate_actions": result["actions"].tolist(),
        "candidates": result["summaries"],
    }
    write_json(output / "summary.json", report)
    print(f"Saved eight imagined trajectories: {output}", flush=True)
    print("Offline predictions only; surface execution has not been evaluated.")


if __name__ == "__main__":
    main()
