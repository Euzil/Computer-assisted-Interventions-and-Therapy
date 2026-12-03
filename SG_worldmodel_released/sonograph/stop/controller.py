"""Stateful adapter for the original organ-specific observed STOP rules."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import numpy as np

from sonograph.stop import gallbladder, pancreas


class DefaultStopController:
    """Count consecutive passing post-execution CT observations.

    Features and retained relations must pass against the same goal within a
    frame. Consecutive frames may pass against different goals, as in the
    original online render callbacks. The initial observation is diagnostic
    only: it neither advances persistence nor triggers STOP.
    """

    def __init__(self, config: dict, goal_rows: Iterable[dict], *, case=None):
        self.organ = config["organ"]
        if self.organ not in {"gallbladder", "pancreas"}:
            raise ValueError(f"Unsupported STOP organ: {self.organ}")
        self.module = gallbladder if self.organ == "gallbladder" else pancreas
        stop = config.get("stop", {})
        self.persistence = int(stop.get("persistence", self.module.PERSISTENCE))
        if self.persistence != self.module.PERSISTENCE:
            raise ValueError("The project-default STOP requires persistence=3")
        # These functions contain frozen constants. Reject a contradictory
        # configuration instead of silently reporting unused custom values.
        for key, expected in (
            ("normalized_thresholds", self.module.THRESHOLDS),
            ("feature_scales", self.module.SCALES),
        ):
            if key in stop and not np.array_equal(np.asarray(stop[key]), expected):
                raise ValueError(f"{key} differs from the canonical {self.organ} STOP rule")

        rows = list(goal_rows)
        cases = {str(row["case_id"]).zfill(5) for row in rows if row.get("case_id") is not None}
        if len(cases) > 1:
            raise ValueError("STOP goals must belong to one case")
        inferred_case = next(iter(cases), None)
        case = case if case is not None else config.get("case", inferred_case)
        self.case = None if case is None else str(case).zfill(5)
        if inferred_case is not None and self.case != inferred_case:
            raise ValueError("STOP case differs from goal case_id")

        if self.organ == "gallbladder":
            families = defaultdict(list)
            for row in rows:
                families[str(row["goal_id"]).split("__", 1)[0]].append(row)
            triples = [members for members in families.values() if len(members) == 3]
            if len(rows) != 5 or len(triples) != 1:
                raise ValueError(
                    "Gallbladder STOP requires the unique family of three among five goals"
                )
            rows = triples[0]
            if self.case is None:
                raise ValueError(
                    "Gallbladder STOP needs case to apply the Case00093 relation override"
                )
            self.ignored_relation_nodes = ("organ_4",) if self.case == "00093" else ()
        else:
            self.ignored_relation_nodes = ()

        # The environment loader uses clean_goal_sg for both organs, while the
        # original pancreas STOP module accepts observable_graph.
        rows = [
            {**row, "observable_graph": row.get("clean_goal_sg", row.get("observable_graph"))}
            for row in rows
        ]
        self.goals = self.module.prepare_goals(rows)
        if not all(np.isfinite(goal.features).all() for goal in self.goals):
            raise ValueError("STOP goals must contain finite target features")
        self.goal_ids = [goal.goal_id for goal in self.goals]
        if len(set(self.goal_ids)) != len(self.goal_ids):
            raise ValueError("STOP goal IDs must be unique")
        self.stop_goal_ids = self.goal_ids.copy()
        self.rule_id = self.module.RULE_ID
        self.status = getattr(self.module, "STOP_STATUS", "FROZEN")
        self.reset()

    def reset(self) -> None:
        """Start an independent episode with no counted observations."""
        self.persistence_count = 0
        self.observation_count = 0

    def _evaluate(self, graph: dict, *, advance: bool) -> dict:
        if self.organ == "gallbladder":
            row = gallbladder.frame_condition(graph, self.goals, self.ignored_relation_nodes)
            target_visible = row["gb_visible"]
        else:
            row = pancreas.frame_condition(graph, self.goals)
            target_visible = row["pancreas_visible"]
        if advance:
            self.observation_count += 1
            self.persistence_count = (
                self.persistence_count + 1 if row["single_frame_condition"] else 0
            )
        matched = bool(advance and self.persistence_count >= self.persistence)
        return {
            "matched": matched,
            "single_frame_condition": row["single_frame_condition"],
            "passing_goal_ids": row["passing_goal_ids"],
            "persistence_count": self.persistence_count,
            "persistence": self.persistence,
            "target_visible": target_visible,
            "rule_id": self.rule_id,
            "stop_status": self.status,
            "diagnostics": {
                "case": self.case,
                "counted_observation": advance,
                "post_execution_observation_count": self.observation_count,
                "stop_goal_ids": self.stop_goal_ids.copy(),
                "ignored_relation_nodes": list(self.ignored_relation_nodes),
                "goal_diagnostics": row["goal_diagnostics"],
            },
        }

    def initial_match(self, graph: dict) -> dict:
        """Inspect the start graph without treating it as an executed frame."""
        return self._evaluate(graph, advance=False)

    def update(self, graph: dict) -> dict:
        """Consume one accepted action's actual CT-derived scene graph."""
        return self._evaluate(graph, advance=True)

    def match_graph(self, graph: dict) -> dict:
        """Runner-compatible alias for :meth:`update`."""
        return self.update(graph)
