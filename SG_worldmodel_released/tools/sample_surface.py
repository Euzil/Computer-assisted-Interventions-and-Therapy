"""Export skin points and scan poses from an original CT/label-map pair."""

import argparse

import _bootstrap  # noqa: F401

from sonograph.data.surface_sampling import export_surface_samples
from sonograph.utils import read_json, resolve_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, help="Patient ID, e.g. 00037")
    parser.add_argument("--data-root", default="data/ct_volumes")
    parser.add_argument("--output", required=True)
    parser.add_argument("--settings", help="JSON overrides for the original sampler settings")
    args = parser.parse_args()
    report = export_surface_samples(
        resolve_path(args.data_root),
        args.case,
        resolve_path(args.output),
        read_json(resolve_path(args.settings)) if args.settings else None,
    )
    print(f"Saved {report['skin_point_count']} skin points and {report['valid_pose_count']} poses")


if __name__ == "__main__":
    main()
