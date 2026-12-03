"""Display-only selections; the benchmark split and navigation rules are unchanged."""

from sonograph.utils import read_json, resolve_path


def demo_starts(organ: str, cases: list[str]) -> tuple[dict[str, list[str]], dict]:
    """Return reviewed starts within the requested cases, plus the preferred demo."""
    catalog = read_json(resolve_path("configs/demo_catalog.json"))["organs"][organ]
    selected = {}
    for row in catalog["starts"]:
        if row["case"] in cases:
            selected.setdefault(row["case"], []).append(row["start_id"])
    if not selected:
        raise ValueError("No curated demo in these cases; use --all-starts for the full test set")
    return selected, catalog["preferred"]
