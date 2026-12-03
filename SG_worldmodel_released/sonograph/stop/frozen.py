"""Frozen record of the organ STOP rules (configs/stop/frozen_stop_rules.json).

Both organs share one rule format: five target-organ features (area, centroid
x/y, bbox width/height) must each satisfy |current - goal| / scale < threshold,
the "is adjacent to" / "is left of" relations to jointly visible organs must
equal the goal's, and three consecutive post-execution frames must pass.

The record pins every parameter and the source hashes of the rule modules and
controller. Both navigation modes verify it before running, so later edits to
a rule cannot silently change results. Provenance notes:

* gallbladder: thresholds labelled P99 in the rule ID; test case 00093 ignores
  liver relations (an original case-specific override);
* pancreas: adopted unchanged from the module labelled ``DIAGNOSTIC_DEV``; its
  rule ID states it was developed on test case 00037, so pancreas results on
  that case are not independent. The module label is kept for compatibility
  with archived results; this record is the freeze.
"""

from __future__ import annotations

from sonograph.stop import gallbladder, pancreas
from sonograph.utils import read_json, repository_root, resolve_path, sha256, write_json

RECORD = "configs/stop/frozen_stop_rules.json"
FROZEN_ON = "2026-11-24"
NOTES = {
    "gallbladder": "Adopted unchanged. Rule ID indicates P99 thresholds. Test case 00093 ignores "
    "liver (organ_4) relations, an original case-specific override.",
    "pancreas": "Adopted unchanged from the DIAGNOSTIC_DEV module. Rule ID states it was "
    "developed on test case 00037, so pancreas results on that case are not independent.",
}
CHECKED = (
    "rule_id",
    "target_node",
    "features",
    "thresholds",
    "scales",
    "relations",
    "persistence",
    "goal_policy",
    "case_overrides",
    "source_sha256",
)


def describe(organ: str, stop_config: dict) -> dict:
    """Current rule parameters, from the module constants and the config ``stop`` section."""
    module = gallbladder if organ == "gallbladder" else pancreas
    root = repository_root()
    return {
        "organ": organ,
        "rule_id": module.RULE_ID,
        "module_label": getattr(module, "STOP_STATUS", "FROZEN"),
        "frozen_status": "FROZEN",
        "frozen_on": FROZEN_ON,
        "note": NOTES[organ],
        "target_node": module.TARGET_NODE,
        "features": list(module.FEATURES),
        "thresholds": module.THRESHOLDS.tolist(),
        "scales": module.SCALES.tolist(),
        "relations": sorted(module.RETAINED_RELATIONS),
        "persistence": int(module.PERSISTENCE),
        "goal_policy": stop_config.get("goal_policy"),
        "case_overrides": stop_config.get("case_overrides", {}),
        "source_sha256": {
            f"sonograph/stop/{organ}.py": sha256(root / f"sonograph/stop/{organ}.py"),
            "sonograph/stop/controller.py": sha256(root / "sonograph/stop/controller.py"),
        },
    }


def verify_frozen(organ: str, stop_config: dict) -> dict:
    """Return the frozen entry; raise if the rule in use differs from it."""
    frozen = read_json(resolve_path(RECORD))[organ]
    current = describe(organ, stop_config)
    for key in CHECKED:
        if current[key] != frozen[key]:
            raise RuntimeError(f"{organ} STOP rule differs from {RECORD}: {key}")
    return frozen


def write_record(configs: dict[str, dict]) -> bool:
    """Create the record once. Returns False (after verifying) if it already exists."""
    path = resolve_path(RECORD)
    if path.exists():
        for organ, config in configs.items():
            verify_frozen(organ, config["stop"])
        return False
    write_json(path, {organ: describe(organ, config["stop"]) for organ, config in configs.items()})
    return True
