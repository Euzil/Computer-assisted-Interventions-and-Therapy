"""Live closed-loop navigation in the 3D viewer: pick a start in the browser and run it.

The model is loaded once. Each run executes the same closed-loop navigation as
tools/run_closed_loop.py (same mode, planner, STOP rule and CT environment) in a
background thread and saves the episode after every plan and executed step, so
the viewer follows the probe while it moves. Episodes are kept in the output
directory and can be reopened later with tools/view_closed_loop.py.
"""

import argparse
from datetime import datetime
from pathlib import Path
import shutil
import socket
import threading
import traceback

import _bootstrap  # noqa: F401
from flask import jsonify, request
import numpy as np
import torch

from sonograph.engine.closed_loop import json_value, run_episode, summarize
from sonograph.engine.session import NavigationSession
from sonograph.simulation.environment import TEST_CASES
from sonograph.utils import (
    load_config,
    read_json,
    resolve_path,
    seed_everything,
    select_device,
    sha256,
)
from sonograph.utils import write_json
from sonograph.visualization.closed_loop import create_app
from sonograph.visualization.demo_catalog import demo_starts

ALL_STARTS = list(range(1, 31))


class LiveRunner:
    """One background navigation at a time, with the CT environment of one case loaded."""

    def __init__(
        self,
        session,
        output,
        cases,
        max_steps,
        execute_horizon,
        save_traces,
        *,
        allowed_starts=None,
        preferred=None,
    ):
        self.session, self.output = session, Path(output)
        self.max_steps, self.execute_horizon, self.save_traces = (
            max_steps,
            execute_horizon,
            save_traces,
        )
        self.cases = cases  # case -> CaseComponents (environment attached on demand)
        self.allowed_starts = allowed_starts
        self.preferred = preferred
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = None
        self.job = None
        self.version = 0

    def starts(self):
        rows = {}
        for case, components in self.cases.items():
            world = components.inputs(self.session.config)["world_from_body"]
            rows[case] = [
                {
                    "start_id": row["start_id"],
                    "ordinal": int(row["start_id"].rsplit("_", 1)[-1]),
                    "pose_world_T": (world @ np.asarray(row["pose_body_T"], float)).tolist(),
                }
                for row in components.starts
                if self.allowed_starts is None or row["start_id"] in self.allowed_starts[case]
            ]
            if self.preferred and case == self.preferred["case"]:
                rows[case].sort(key=lambda row: row["ordinal"] != self.preferred["start"])
        return rows

    def status(self):
        with self.lock:
            busy = self.thread is not None and self.thread.is_alive()
            return {"busy": busy, "version": self.version, "job": dict(self.job or {})}

    def _update(self, **values):
        with self.lock:
            self.job.update(values)
            self.version += 1

    def start(self, case, start_id):
        if case not in self.cases:
            return "Unknown case"
        if start_id not in {row["start_id"] for row in self.cases[case].starts}:
            return "Unknown start"
        if self.allowed_starts is not None and start_id not in self.allowed_starts[case]:
            return "This start is outside the curated demo catalog; restart with --all-starts"
        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                return "A navigation is already running"
            self.stop_event.clear()
            self.job = {"case": case, "start_id": start_id, "phase": "starting", "executed": 0}
            self.version += 1
            self.thread = threading.Thread(target=self._run, args=(case, start_id), daemon=True)
            self.thread.start()
        return None

    def stop(self):
        self.stop_event.set()

    def _components(self, case):
        components = self.cases[case]
        if components.environment is None:
            self._update(phase="loading CT")
            for other in self.cases.values():  # keep one CT volume in memory
                other.environment = other.planner = None
            environment = self.session.case(case).environment
            components.attach(self.session, environment)
        return components

    def _run(self, case, start_id):
        try:
            components = self._components(case)
            directory = self.output / "episodes" / case / start_id
            if directory.exists():
                previous = self.output / "previous_runs" / case / start_id
                previous.mkdir(parents=True, exist_ok=True)
                shutil.move(
                    str(directory), str(previous / datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
                )
            self._update(phase="running")

            def progress(report):
                write_json(directory / "episode.json", report)
                self._update(executed=report["executed_steps"], planning=report["planning_steps"])

            report = run_episode(
                components.environment,
                components.planner,
                components.matcher,
                start_id,
                components.tensors,
                components.valid,
                directory,
                self.max_steps,
                self.execute_horizon,
                save_traces=self.save_traces,
                on_progress=progress,
                should_stop=self.stop_event.is_set,
            )
            self.write_summary()
            self._update(
                phase="done",
                executed=report["executed_steps"],
                terminal_status=report["terminal_status"],
                success=report["success"],
                seconds=round(report["wall_seconds"], 1),
            )
            print(
                f"{case} {start_id}: {report['terminal_status']}, "
                f"{report['executed_steps']} executed, {report['wall_seconds']:.1f}s",
                flush=True,
            )
        except Exception as error:  # report to the page instead of killing the server
            traceback.print_exc()
            self._update(phase="error", error=f"{type(error).__name__}: {error}")

    def write_summary(self):
        episodes = [
            read_json(path) for path in sorted((self.output / "episodes").glob("*/*/episode.json"))
        ]
        episodes = [
            row
            for row in episodes
            if row["terminal_status"] not in {"RUNNING", "STOPPED", "INTERRUPTED"}
        ]
        write_json(self.output / "summary.json", json_value(summarize(episodes, len(episodes))))


def mark_interrupted(output):
    """Episodes left RUNNING by an earlier, stopped server are marked as interrupted."""
    for path in (output / "episodes").glob("*/*/episode.json"):
        report = read_json(path)
        if report.get("terminal_status") == "RUNNING":
            report["terminal_status"] = "INTERRUPTED"
            write_json(path, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="e.g. configs/pancreas.yaml")
    parser.add_argument("--calibration", help="Training-only goal-distance calibration JSON")
    parser.add_argument(
        "--output", help="Run directory; default outputs/live/<config>_<time>. Reuse to continue."
    )
    parser.add_argument("--cases", nargs="+", choices=TEST_CASES, default=list(TEST_CASES))
    parser.add_argument(
        "--all-starts",
        action="store_true",
        help="Expose all test starts; default hybrid + STOP / Execute-1 uses curated demos",
    )
    parser.add_argument(
        "--execute-horizon", type=int, choices=(1, 5, 10), help="Defaults to config"
    )
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--no-traces", action="store_true", help="Do not save imagined branches")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5198)
    args = parser.parse_args()
    if args.max_steps < 1 or args.threads < 1:
        parser.error("max-steps and threads must be positive")
    with socket.socket() as probe:  # fail before loading the model or creating a run
        try:
            probe.bind((args.host, args.port))
        except OSError:
            parser.error(f"Port {args.port} is in use; pass another --port (e.g. {args.port + 1})")
    config = load_config(args.config)
    try:
        session = NavigationSession(config, args.calibration)
    except ValueError as error:
        parser.error(str(error))
    execute_horizon = args.execute_horizon or config["planner"].get("execute_horizon", 1)
    allowed_starts, preferred = None, None
    if (
        not args.all_starts
        and session.mode["mode"] == "hybrid"
        and session.mode["arrival"] == "stop"
        and execute_horizon == 1
    ):
        try:
            allowed_starts, preferred = demo_starts(config["organ"], args.cases)
        except ValueError as error:
            parser.error(str(error))
    selected_cases = sorted(allowed_starts if allowed_starts is not None else set(args.cases))
    selected_ordinals = (
        sorted(
            {int(start.rsplit("_", 1)[-1]) for rows in allowed_starts.values() for start in rows}
        )
        if allowed_starts is not None
        else ALL_STARTS
    )
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = resolve_path(args.output or f"outputs/live/{Path(args.config).stem}_{stamp}")
    for protected in ("data", "checkpoints", "configs", "examples", "benchmarks"):
        if output == resolve_path(protected) or resolve_path(protected) in output.parents:
            parser.error(f"Choose an output outside {protected}")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    seed_everything(config["training"]["seed"])
    device = select_device(args.device)
    protocol = session.protocol(
        args.config,
        cases=selected_cases,
        starts=selected_ordinals,
        execute_horizon=execute_horizon,
        max_steps=args.max_steps,
        save_traces=not args.no_traces,
        script=__file__,
    )
    protocol["start_catalog"] = "curated" if allowed_starts is not None else "all_test_starts"
    if allowed_starts is not None:
        protocol["curated_start_ids"] = allowed_starts
        protocol["demo_catalog_sha256"] = sha256(resolve_path("configs/demo_catalog.json"))
    try:
        session.open_manifest(output, protocol, args.config, device)
    except RuntimeError as error:
        parser.error(f"{error}; choose a new --output")
    mark_interrupted(output)
    cases = {}
    for case in protocol["cases"]:
        cases[case] = session.case(case, environment=False)
        write_json(output / "inputs" / f"{case}.json", json_value(cases[case].inputs(config)))
    print(f"Loading the {config['organ']} model on {device} ...", flush=True)
    session.load_model(device)
    runner = LiveRunner(
        session,
        output,
        cases,
        args.max_steps,
        execute_horizon,
        not args.no_traces,
        allowed_starts=allowed_starts,
        preferred=preferred,
    )
    app = create_app(output)
    starts = runner.starts()

    def live_status():
        return jsonify(
            {
                **runner.status(),
                "starts": starts,
                "max_steps": args.max_steps,
                "execute_horizon": execute_horizon,
                "device": str(device),
                "start_catalog": protocol["start_catalog"],
            }
        )

    app.view_functions["playback_mode"] = live_status

    @app.post("/api/live/run")
    def live_run():
        body = request.get_json(silent=True) or {}
        error = runner.start(str(body.get("case", "")), str(body.get("start_id", "")))
        if error:
            return jsonify({"error": error}), 409 if "running" in error else 404
        return jsonify(runner.status())

    @app.post("/api/live/stop")
    def live_stop():
        runner.stop()
        return jsonify(runner.status())

    print(f"Live closed-loop navigation ({session.mode['mode']} mode): ", end="")
    print(f"http://{args.host}:{args.port}", flush=True)
    print(f"Episodes are saved in {output}", flush=True)
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
