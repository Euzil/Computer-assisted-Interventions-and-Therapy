"""Model, navigation mode and per-case components shared by batch and live runs.

``tools/run_closed_loop.py`` (batch) and ``tools/live_closed_loop.py`` (interactive)
build their planners, arrival criteria and saved inputs here, so both run the
same closed-loop navigation.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import platform
import shutil

import torch

from sonograph.engine.closed_loop import load_case_goals
from sonograph.models.checkpoint import load_model
from sonograph.planning.goal_matching import GoalMatcher
from sonograph.planning.goal_planner import GoalDirectedPlanner
from sonograph.planning.modes import navigation_mode
from sonograph.planning.planner import TrajectoryPlanner
from sonograph.simulation.environment import (
    CTSurfaceEnvironment,
    body_frame_transform,
    load_case_starts,
)
from sonograph.simulation.environment import load_case_goals as load_goal_views
from sonograph.stop.arrival import ArrivalCriterion
from sonograph.stop.controller import DefaultStopController
from sonograph.stop.frozen import RECORD as FROZEN_STOP_RECORD
from sonograph.stop.frozen import verify_frozen
from sonograph.utils import read_json, repository_root, resolve_path, sha256, write_json


class CaseComponents:
    """Goal inputs, environment, planner and arrival criterion of one CT case."""

    def __init__(self, session, case, environment=None):
        config = session.config
        self.case = case
        self.arrays, self.valid, self.ids, self.tensors = load_case_goals(config, case)
        self.starts = load_case_starts(config, case)
        self.environment = environment
        stop = DefaultStopController(config, load_goal_views(config, case), case=case)
        if session.legacy:
            self.matcher = stop
            self.goal_matcher = None
        else:
            calibration = session.calibration
            self.goal_matcher = GoalMatcher(
                config["organ"],
                self.arrays,
                read_json(resolve_path(config["normalization"])),
                threshold=calibration["threshold"],
                weights=calibration.get("weights"),
                goal_ids=self.ids,
                goal_valid_mask=self.valid,
            )
            self.matcher = ArrivalCriterion(self.goal_matcher, stop, session.mode["arrival"])
        self.stop = stop
        self.planner = None
        if environment is not None:
            self.attach(session, environment)

    def attach(self, session, environment):
        """Bind the CT environment and build the planner that uses its surface checks."""
        self.environment = environment
        if session.legacy:
            self.planner = TrajectoryPlanner(
                session.model, session.config, environment.surface_prechecks
            )
        else:
            self.planner = GoalDirectedPlanner(
                session.model, session.config, self.goal_matcher, environment.surface_prechecks
            )

    def inputs(self, config, starts=None) -> dict:
        """The saved ``inputs/<case>.json`` payload: goal SGs only, no goal poses."""
        return {
            "starts": self.starts if starts is None else starts,
            "goal_ids": self.ids,
            "goal_valid_mask": self.valid,
            "goal_arrays": self.arrays,
            "world_from_body": body_frame_transform(config, self.case),
            "stop_goals": [
                {"goal_id": goal.goal_id, "graph": goal.graph} for goal in self.stop.goals
            ],
        }


class NavigationSession:
    """Resolve the navigation mode, the frozen STOP rule and the calibration once."""

    def __init__(self, config: dict, calibration: str | None = None):
        self.config = config
        self.mode = navigation_mode(config)
        self.legacy = self.mode["mode"] == "legacy"
        if not self.legacy:
            # The planner reads the resolved options; record them in the manifest config.
            config["planner"]["no_match_fallback"] = self.mode["no_match_fallback"]
            config["planner"]["arrival"] = self.mode["arrival"]
        self.frozen_stop = verify_frozen(config["organ"], config["stop"])
        self.calibration_path = self.calibration = None
        if self.legacy and calibration:
            raise ValueError(
                "The default planner uses the configured organ STOP rule, not calibration"
            )
        if not self.legacy:
            self.calibration_path = resolve_path(
                calibration
                or config.get("goal_matching", {}).get(
                    "calibration", f"configs/goal_matching/{config['organ']}.json"
                )
            )
            self.calibration = read_json(self.calibration_path)
            if (
                self.calibration.get("organ") != config["organ"]
                or self.calibration.get("train_only") is not True
            ):
                raise ValueError("Calibration must be training-only and match the configured organ")
            if self.calibration["source"]["normalization_sha256"] != sha256(
                resolve_path(config["normalization"])
            ):
                raise ValueError(
                    "Calibration normalization does not match this model configuration"
                )
        self.model = None

    def load_model(self, device):
        self.model, _ = load_model(self.config, device)
        return self.model

    def protocol_fields(self) -> dict:
        """Mode-dependent protocol entries of ``run_manifest.json``."""
        mode, legacy = self.mode, self.legacy
        return {
            "mode": mode["mode"],
            "selector": "trajectory_consensus"
            if legacy
            else "first_sg_match_shortest_translation_path",
            "no_match_fallback": mode["no_match_fallback"],
            "no_match": "NO_VALID_TRAJECTORY"
            if legacy
            else "NO_GOAL_REACHED"
            if mode["no_match_fallback"] == "none"
            else "CLOSEST_GRAPH_FALLBACK",
            "arrival": mode["arrival"],
            "observed_stop": self.frozen_stop["rule_id"]
            if mode["arrival"] == "stop"
            else "same_full_sg_distance_single_frame",
            "recorded_secondary_criterion": None
            if legacy
            else "same_full_sg_distance_single_frame"
            if mode["arrival"] == "stop"
            else self.frozen_stop["rule_id"],
            "frozen_stop_rules_sha256": sha256(resolve_path(FROZEN_STOP_RECORD)),
        }

    def protocol(
        self, config_path, *, cases, starts, execute_horizon, max_steps, save_traces, script
    ) -> dict:
        """Protocol of ``run_manifest.json``; ``script`` is the running entry point."""
        config = self.config
        root = repository_root()
        sources = [
            path
            for path in (root / "sonograph").rglob("*.py")
            if "visualization" not in path.parts and path.name != "audit.py"
        ]
        code = {str(path.relative_to(root)): sha256(path) for path in sorted(sources)}
        script = Path(script).resolve()
        code[str(script.relative_to(root))] = sha256(script)
        return {
            "organ": config["organ"],
            "cases": list(cases),
            "starts": list(starts),
            "checkpoint_sha256": sha256(resolve_path(config["checkpoint"])),
            "config_sha256": sha256(resolve_path(config_path)),
            "calibration_sha256": sha256(self.calibration_path) if self.calibration_path else None,
            "test_cache_sha256": sha256(resolve_path(config["dataset"]) / "cache/test.h5"),
            "execute_horizon": execute_horizon,
            "max_executed_steps": max_steps,
            "max_imagined_frames": config["planner"]["imagination_length"],
            **self.protocol_fields(),
            "candidate_generation": "released_eight_proposals_with_bounded_plan_continuation",
            "goal_pose_input": False,
            "test_threshold_tuning": False,
            "save_traces": save_traces,
            "source_sha256": code,
        }

    def open_manifest(self, output, protocol, config_path, device) -> dict:
        """Create ``run_manifest.json`` with a source snapshot, or reopen a matching one."""
        output = Path(output)
        path = output / "run_manifest.json"
        if path.exists():
            previous = read_json(path)
            if previous["protocol"] != protocol:
                raise RuntimeError(f"Protocol or source hashes differ from {path}")
            return previous
        manifest = {
            "protocol": protocol,
            "calibration": self.calibration,
            "base_config": self.config,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": str(device),
            "environments": {},
        }
        write_json(path, manifest)
        root = repository_root()
        for name in protocol["source_sha256"]:
            destination = output / "source_snapshot" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / name, destination)
        shutil.copyfile(resolve_path(config_path), output / "config.yaml")
        return manifest

    def case(self, case: str, *, environment: bool = True) -> CaseComponents:
        """Components of one case; ``environment=False`` skips loading the CT volume."""
        if environment and self.model is None:
            raise RuntimeError("Load the model before building a planner")
        return CaseComponents(
            self, case, CTSurfaceEnvironment(self.config, case) if environment else None
        )
