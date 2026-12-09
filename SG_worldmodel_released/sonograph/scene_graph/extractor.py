"""Extract clean observable anatomical scene graphs from a CT label map."""

from __future__ import annotations

import copy

from sonograph.utils import resolve_path
from .clean import CleanObservableSGGeneratorV1
from .slice_sampler import DEFAULTS, LiveSliceSampler


class SceneGraphExtractor:
    def __init__(self, config: dict, case: str, *, volume_dir=None):
        case = str(case).zfill(5)
        cfg = copy.deepcopy(DEFAULTS)
        cfg["case_index"] = case
        if volume_dir is None:
            root = resolve_path(config["ct_demo"])
            cfg["data_root_template"] = str(root / "sim_data" / "{case_index}")
            cfg["display_scanline_gate"]["exterior_background_cache_path"] = str(
                root / "support" / "exterior_mask_cache" / f"exterior_background_{case}.npy"
            )
        else:
            cfg["ct_path"] = str(volume_dir / "ct.nii.gz")
            cfg["label_path"] = str(volume_dir / "labelmap.nii.gz")
            cfg["display_scanline_gate"]["exterior_background_cache_path"] = None
        self.generator = CleanObservableSGGeneratorV1(case, sampler=LiveSliceSampler(cfg))

    def __call__(self, pose_world_T, include_arrays: bool = False):
        return self.generator.render(pose_world_T, include_arrays=include_arrays)
