"""Arrival decision for hybrid navigation from actually observed scene graphs.

Every post-execution CT observation is scored by both criteria:

* ``stop``: the frozen organ STOP rule (three consecutive passing frames);
* ``full_sg``: the calibrated full-SG goal distance on a single frame.

``arrival`` selects the criterion that ends the episode; the first passing
step of each criterion is recorded either way. The initial observation can
satisfy the full-SG criterion but never advances STOP persistence.
"""

from __future__ import annotations

ARRIVALS = ("stop", "full_sg")


class ArrivalCriterion:
    def __init__(self, matcher, stop_controller, arrival: str = "stop"):
        if arrival not in ARRIVALS:
            raise ValueError(f"arrival must be one of {ARRIVALS}")
        self.matcher, self.stop, self.arrival = matcher, stop_controller, arrival
        self.reset()

    def reset(self) -> None:
        self.stop.reset()
        self.step = 0
        self.first = {"full_sg": None, "stop_rule": None}

    def _combine(self, full: dict, stop: dict) -> dict:
        for key, result in (("full_sg", full), ("stop_rule", stop)):
            if self.first[key] is None and result["matched"]:
                self.first[key] = self.step
        primary = full if self.arrival == "full_sg" else stop
        return {
            "matched": bool(primary["matched"]),
            "arrival": self.arrival,
            "best_distance": full["best_distance"],
            "target_visible": full["target_visible"],
            "persistence_count": stop["persistence_count"],
            "full_sg": full,
            "stop_rule": stop,
        }

    def initial_match(self, graph: dict) -> dict:
        return self._combine(self.matcher.match_graph(graph), self.stop.initial_match(graph))

    def match_graph(self, graph: dict) -> dict:
        self.step += 1
        return self._combine(self.matcher.match_graph(graph), self.stop.update(graph))

    def summary(self) -> dict:
        return {
            "arrival": self.arrival,
            "first_full_sg_match_step": self.first["full_sg"],
            "first_stop_rule_step": self.first["stop_rule"],
        }
