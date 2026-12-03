"""CT-feedback navigation and auditable experiment artifacts."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import time

import h5py
import numpy as np
import torch

from sonograph.data.history import GRAPH_KEYS, HistoryBuffer
from sonograph.planning.candidates import transform_to_action
from sonograph.planning.goal_planner import bound_plan_action, continuation_action
from sonograph.planning.planner import bound_default_plan_center
from sonograph.utils import resolve_path, write_json


def json_value(value):
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def load_case_goals(config, case):
    """Load only goal graphs, with no reference poses or future trajectories."""
    with h5py.File(resolve_path(config["dataset"]) / "cache/test.h5", "r") as stream:
        cases = [value.decode() for value in stream["case_ids"][:]]
        index = cases.index(case)
        group = stream["goals"]
        arrays = {key: group[key][index] for key in GRAPH_KEYS}
        valid = group["goal_sg_valid_mask"][index].astype(bool)
        ids = [value.decode() for value in group["goal_ids"][index]]
    tensors = {key: torch.from_numpy(value[None].copy()) for key, value in arrays.items()}
    return arrays, valid, ids, tensors


def make_batch(history, goal_tensors, goal_mask):
    arrays, valid = history.as_numpy_batch()
    return {
        "history": {key: torch.from_numpy(value) for key, value in arrays.items()},
        "history_valid_mask": torch.from_numpy(valid),
        "goal_sg_set": goal_tensors,
        "goal_sg_valid_mask": torch.from_numpy(goal_mask[None].copy()),
    }


def run_episode(
    environment,
    planner,
    matcher,
    start_id,
    goal_tensors,
    goal_mask,
    directory,
    max_steps=120,
    execute_horizon=1,
    save_traces=True,
    on_progress=None,
    should_stop=None,
):
    """Navigate from one start with fresh CT observations and save ``episode.json``.

    ``on_progress(report)``, when given, receives the partial report (terminal
    status ``RUNNING``) after the initial observation, after each plan and after
    each executed step. ``should_stop()`` is checked before every plan; a true
    value ends the episode as ``STOPPED``. Neither changes navigation.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    default_planning = planner.config.get("planner", {}).get("selector") == "trajectory_consensus"
    if hasattr(matcher, "reset"):
        matcher.reset()
    observation = environment.reset(start_id)
    history = HistoryBuffer()
    history.append(observation["packed_graph"], observation["pose_body_T"])
    initial_match = getattr(matcher, "initial_match", matcher.match_graph)
    observed_match = initial_match(observation["graph"])
    states = [
        {
            "state_index": 0,
            "pose_body_T": observation["pose_body_T"],
            "pose_world_T": observation["pose_world_T"],
            "graph": observation["graph"],
            "goal_match": observed_match,
        }
    ]
    executed = planning_step = 0
    next_center = None
    status = "SUCCESS" if observed_match["matched"] else "MAX_EXECUTED_STEPS"
    path_length = 0.0
    plan_records = []

    def report(final_status, pending=None):
        result = {
            "schema": "sonograph_closed_loop_v1",
            "start_id": start_id,
            "case": environment.case,
            "organ": planner.config["organ"],
            "terminal_status": final_status,
            "success": final_status == "SUCCESS",
            "executed_steps": executed,
            "planning_steps": planning_step,
            "actual_path_length_mm": path_length,
            "execute_horizon": execute_horizon,
            "max_executed_steps": max_steps,
            "wall_seconds": time.monotonic() - started,
            "states": states,
            "planning": plan_records + ([pending] if pending is not None else []),
        }
        if hasattr(matcher, "summary"):
            result.update(matcher.summary())
        return result

    def progress(pending=None):
        if on_progress is not None:
            on_progress(json_value(report("RUNNING", pending)))

    progress()
    while executed < max_steps and status != "SUCCESS":
        if should_stop is not None and should_stop():
            status = "STOPPED"
            break
        planning_step += 1
        plan = planner.plan(
            make_batch(history, goal_tensors, goal_mask), planning_step, next_center
        )
        index = plan["selected_index"]
        step_dir = directory / "planning" / f"step_{planning_step:03d}"
        step_dir.mkdir(parents=True, exist_ok=True)
        if save_traces:
            for branch, trace in enumerate(plan["traces"], 1):
                np.savez_compressed(step_dir / f"candidate_{branch:02d}.npz", **trace)
        record = {
            "planning_step": planning_step,
            "state_index": executed,
            "selected_index": index,
            "selection_reason": plan["selection_reason"],
            "candidate_actions": plan["actions"],
            "candidates": plan["summaries"],
            "candidate_metadata": plan["candidate_metadata"],
            "execution": [],
        }
        if index is None:
            status = plan["selection_reason"]
            record["event"] = status
            write_json(step_dir / "selection.json", json_value(record))
            plan_records.append(record)
            break
        progress(record)
        poses = plan["first_chunks"][index]
        # The proposed action conditions the first transition. Subsequent
        # predicted relative transitions are re-grounded at the actual pose.
        proposed = plan["selected_action"]
        last_local = 0
        # A goal-reaching branch is executed at most up to its first imagined
        # match; a closest-graph fallback branch has no match frame.
        reaching_frame = (
            execute_horizon
            if default_planning
            else plan["summaries"][index]["first_match_frame"] or execute_horizon
        )
        for local_step in range(min(execute_horizon, max_steps - executed, reaching_frame)):
            if local_step > 0:
                raw = transform_to_action(np.linalg.inv(poses[local_step - 1]) @ poses[local_step])
                proposed = (
                    bound_default_plan_center(raw) if default_planning else bound_plan_action(raw)
                )
            before = np.asarray(observation["pose_body_T"])
            observation = environment.step(proposed)
            audit = observation["audit"]
            record["execution"].append(audit)
            if audit["status"] != "PASS":
                status = audit["status"]
                break
            executed += 1
            last_local = local_step
            current = np.asarray(observation["pose_body_T"])
            path_length += float(np.linalg.norm(current[:3, 3] - before[:3, 3]))
            history.append(observation["packed_graph"], current)
            observed_match = matcher.match_graph(observation["graph"])
            states.append(
                {
                    "state_index": executed,
                    "pose_body_T": current,
                    "pose_world_T": observation["pose_world_T"],
                    "graph": observation["graph"],
                    "goal_match": observed_match,
                }
            )
            if observed_match["matched"]:
                status = "SUCCESS"
            progress(record)
            if status == "SUCCESS":
                break
        record["event"] = status if status != "MAX_EXECUTED_STEPS" else "CONTINUE"
        write_json(step_dir / "selection.json", json_value(record))
        plan_records.append(record)
        if status not in {"MAX_EXECUTED_STEPS", "SUCCESS"}:
            break
        # Continue from the selected imagined segment following the last action
        # executed. Execute-10 uses the last predicted segment as its next center.
        left = min(last_local, len(poses) - 2)
        if default_planning:
            next_center = bound_default_plan_center(
                transform_to_action(np.linalg.inv(poses[left]) @ poses[left + 1])
            )
        else:
            next_center = continuation_action(poses, left, proposed)
        if executed % 10 == 0:
            parts = []
            if "persistence_count" in observed_match:
                parts.append(f"STOP streak={observed_match['persistence_count']}")
            if "best_distance" in observed_match:
                parts.append(f"graph distance={observed_match['best_distance']:.5f}")
            diagnostic = ", ".join(parts)
            print(
                f"  {start_id}: {executed} executed, {diagnostic}",
                flush=True,
            )
    final = report(status)
    final["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(directory / "episode.json", json_value(final))
    return final


def summarize(episodes, expected_count):
    groups = {}
    for case in sorted({ep["case"] for ep in episodes}):
        rows = [ep for ep in episodes if ep["case"] == case]
        groups[case] = {
            "episodes": len(rows),
            "successes": sum(ep["success"] for ep in rows),
            "status_counts": dict(Counter(ep["terminal_status"] for ep in rows)),
        }
    count = len(episodes)
    successes = sum(ep["success"] for ep in episodes)
    return {
        "expected_episodes": expected_count,
        "completed_episodes": count,
        "complete": count == expected_count,
        "successes": successes,
        "success_rate": successes / count if count else None,
        "status_counts": dict(Counter(ep["terminal_status"] for ep in episodes)),
        "by_case": groups,
        "total_executed_steps": sum(ep["executed_steps"] for ep in episodes),
        "total_planning_steps": sum(ep["planning_steps"] for ep in episodes),
        "episodes": [
            {
                key: ep[key]
                for key in (
                    "case",
                    "start_id",
                    "terminal_status",
                    "success",
                    "executed_steps",
                    "planning_steps",
                    "actual_path_length_mm",
                    "wall_seconds",
                )
            }
            for ep in episodes
        ],
    }
