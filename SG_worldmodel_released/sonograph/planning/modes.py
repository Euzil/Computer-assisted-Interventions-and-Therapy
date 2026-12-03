"""The two closed-loop navigation modes and their options.

``legacy``  The supplied project's planner. Eight imagined branches; select
            the consensus (medoid) of their first 60 predicted positions.
            Predicted SGs do not take part in selection. Arrival: the frozen
            organ STOP rule on observed SGs.

``hybrid``  SG goal matching. If a branch's imagined SG passes the full-SG goal
            criterion, select the shortest predicted path to it (paper III-D).
            Otherwise ``no_match_fallback`` decides:
              closest_graph  select the branch whose imagined SG comes closest
                             to a goal (default);
              none           stop with NO_GOAL_REACHED (paper-strict).
            ``arrival`` decides which observed-SG criterion ends an episode:
              stop     frozen organ STOP rule (default);
              full_sg  full-SG goal criterion, single frame (paper-strict).
            The other criterion is recorded.

Configs set ``planner.mode``. Configs without it are read by ``selector``
(``trajectory_consensus`` -> legacy, ``goal_shortest_path`` -> hybrid).
"""

from __future__ import annotations

from sonograph.stop.arrival import ARRIVALS

MODES = ("legacy", "hybrid")
FALLBACKS = ("closest_graph", "none")
SELECTORS = {"legacy": "trajectory_consensus", "hybrid": "goal_shortest_path"}


def navigation_mode(config: dict) -> dict:
    planner = config["planner"]
    selector = planner.get("selector")
    mode = planner.get("mode")
    if mode is None:
        mode = {value: key for key, value in SELECTORS.items()}.get(selector)
    if mode not in MODES:
        raise ValueError(f"planner.mode must be one of {MODES}")
    if selector != SELECTORS[mode]:
        raise ValueError(f"{mode} mode requires planner.selector={SELECTORS[mode]}")
    if mode == "legacy":
        for key in ("no_match_fallback", "arrival"):
            if key in planner:
                raise ValueError(f"planner.{key} applies only to hybrid mode")
        return {"mode": mode, "selector": selector, "no_match_fallback": None, "arrival": "stop"}
    fallback = planner.get("no_match_fallback", "closest_graph")
    arrival = planner.get("arrival", "stop")
    if fallback not in FALLBACKS:
        raise ValueError(f"planner.no_match_fallback must be one of {FALLBACKS}")
    if arrival not in ARRIVALS:
        raise ValueError(f"planner.arrival must be one of {ARRIVALS}")
    return {"mode": mode, "selector": selector, "no_match_fallback": fallback, "arrival": arrival}
