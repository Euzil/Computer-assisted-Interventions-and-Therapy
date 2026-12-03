"""Display selections must neither change benchmark inputs nor permit hidden starts."""

import importlib.util
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from sonograph.utils import resolve_path
from sonograph.visualization.demo_catalog import demo_starts


@pytest.mark.parametrize("organ", ["gallbladder", "pancreas"])
def test_catalog_has_four_unique_starts_and_a_preferred_replay(organ):
    selected, preferred = demo_starts(organ, ["00001", "00007", "00037", "00093"])
    pairs = [(case, sid) for case, starts in selected.items() for sid in starts]
    assert len(pairs) == len(set(pairs)) == 4
    preferred_id = f"{preferred['case']}_goal_radial_start_{preferred['start']:03d}"
    assert (preferred["case"], preferred_id) in pairs
    subset, _ = demo_starts(organ, [preferred["case"]])
    assert subset == {preferred["case"]: selected[preferred["case"]]}


def test_excluded_case_explains_full_test_access():
    with pytest.raises(ValueError, match="--all-starts"):
        demo_starts("pancreas", ["00037"])


def test_live_selection_filters_and_blocks_hidden_starts(tmp_path, monkeypatch):
    tools_dir = resolve_path("tools")
    monkeypatch.syspath_prepend(str(tools_dir))
    spec = importlib.util.spec_from_file_location(
        "live_catalog_test", tools_dir / "live_closed_loop.py"
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    case = "00037"
    starts = [
        {"start_id": f"{case}_goal_radial_start_{i:03d}", "pose_body_T": np.eye(4)}
        for i in range(1, 31)
    ]
    components = SimpleNamespace(
        starts=starts, inputs=lambda config: {"world_from_body": np.eye(4)}
    )
    allowed, preferred = demo_starts("gallbladder", [case])
    runner = module.LiveRunner(
        SimpleNamespace(config={}),
        tmp_path,
        {case: components},
        120,
        1,
        True,
        allowed_starts=allowed,
        preferred=preferred,
    )
    visible = runner.starts()[case]
    assert [s["ordinal"] for s in visible] == [25, 7, 13, 19]
    assert "--all-starts" in runner.start(case, starts[0]["start_id"])
    assert runner.thread is None and runner.job is None
    assert len(components.starts) == 30
    runner.allowed_starts = None
    assert len(runner.starts()[case]) == 30
