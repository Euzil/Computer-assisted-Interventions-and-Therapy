"""Run closed-loop navigation with fresh CT observations, in either mode.

``planner.mode`` in the config selects the mode (docs/NAVIGATION.md):

* legacy  configs/baselines/<organ>_legacy.yaml: consensus branch selection, STOP-rule arrival;
* hybrid  configs/<organ>.yaml: imagined SG goal match -> shortest path,
          else the closest imagined SG; arrival by the frozen STOP rule.
          configs/baselines/<organ>_strict.yaml uses the paper-strict options
          (no fallback, full-SG arrival).

Both modes verify the frozen STOP rules (configs/stop/frozen_stop_rules.json).
"""

import argparse
import json

import _bootstrap  # noqa: F401
import torch

from sonograph.engine.closed_loop import json_value, run_episode, summarize
from sonograph.engine.session import NavigationSession
from sonograph.simulation.environment import TEST_CASES, load_case_starts
from sonograph.utils import (
    load_config,
    read_json,
    resolve_path,
    seed_everything,
    select_device,
    write_json,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--calibration", help="Training-only goal-distance calibration JSON")
    parser.add_argument("--cases", nargs="+", choices=TEST_CASES, default=list(TEST_CASES))
    parser.add_argument("--starts", nargs="+", type=int, help="Optional start ordinals, 1..30")
    parser.add_argument(
        "--execute-horizon", type=int, choices=(1, 5, 10), help="Defaults to config"
    )
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-traces", action="store_true")
    args = parser.parse_args()
    if args.max_steps < 1 or args.threads < 1:
        parser.error("max-steps and threads must be positive")
    if args.starts and any(i < 1 or i > 30 for i in args.starts):
        parser.error("start ordinals must be in 1..30")
    config = load_config(args.config)
    try:
        session = NavigationSession(config, args.calibration)
    except ValueError as error:
        parser.error(str(error))
    args.execute_horizon = args.execute_horizon or config["planner"].get("execute_horizon", 1)
    output = resolve_path(args.output)
    for protected in ("data", "checkpoints", "configs", "examples", "benchmarks"):
        if output == resolve_path(protected) or resolve_path(protected) in output.parents:
            parser.error(f"Choose an experiment output outside {protected}")
    if output.exists() and any(output.iterdir()) and not args.resume:
        parser.error("Output is nonempty; use --resume or a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    seed_everything(config["training"]["seed"])
    device = select_device(args.device)
    protocol = session.protocol(
        args.config,
        cases=sorted(set(args.cases)),
        starts=sorted(set(args.starts)) if args.starts else list(range(1, 31)),
        execute_horizon=args.execute_horizon,
        max_steps=args.max_steps,
        save_traces=not args.no_traces,
        script=__file__,
    )
    try:
        manifest = session.open_manifest(output, protocol, args.config, device)
    except RuntimeError as error:
        raise RuntimeError(
            "Resume protocol/source hashes differ from the saved experiment"
        ) from error
    manifest_path = output / "run_manifest.json"
    session.load_model(device)
    expected_count = len(protocol["cases"]) * len(protocol["starts"])
    episodes = []
    for case in protocol["cases"]:
        starts = [
            r
            for r in load_case_starts(config, case)
            if int(r["start_id"].rsplit("_", 1)[-1]) in protocol["starts"]
        ]
        components = None
        for start in starts:
            directory = output / "episodes" / case / start["start_id"]
            episode_path = directory / "episode.json"
            if args.resume and episode_path.exists():
                episodes.append(read_json(episode_path))
                continue
            if components is None:
                components = session.case(case)
                manifest["environments"][case] = components.environment.metadata
                write_json(manifest_path, json_value(manifest))
                write_json(
                    output / "inputs" / f"{case}.json",
                    json_value(components.inputs(config, starts)),
                )
            report = run_episode(
                components.environment,
                components.planner,
                components.matcher,
                start["start_id"],
                components.tensors,
                components.valid,
                directory,
                args.max_steps,
                args.execute_horizon,
                save_traces=not args.no_traces,
            )
            episodes.append(report)
            write_json(output / "summary.json", json_value(summarize(episodes, expected_count)))
            print(
                f"[{len(episodes)}/{expected_count}] {config['organ']} {start['start_id']}: "
                f"{report['terminal_status']}, {report['executed_steps']} executed, "
                f"{report['wall_seconds']:.1f}s",
                flush=True,
            )
        del components
    summary = summarize(episodes, expected_count)
    write_json(output / "summary.json", json_value(summary))
    print(
        json.dumps({k: v for k, v in summary.items() if k not in {"episodes", "by_case"}}, indent=2)
    )


if __name__ == "__main__":
    main()
