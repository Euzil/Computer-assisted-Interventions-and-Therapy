"""Pack existing SG/pose/action trajectory JSON files into training HDF5 caches."""

import argparse

import _bootstrap  # noqa: F401

from sonograph.data.build_dataset import build_dataset
from sonograph.utils import resolve_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Trajectory directory with a manifest")
    parser.add_argument("--output", required=True, help="New or empty dataset directory")
    parser.add_argument(
        "--manifest", help="Explicit source manifest; default: source/manifest.json"
    )
    parser.add_argument("--schema", help="Graph schema to preserve vocabulary order and capacities")
    args = parser.parse_args()
    report = build_dataset(
        resolve_path(args.source),
        resolve_path(args.output),
        manifest_path=resolve_path(args.manifest) if args.manifest else None,
        schema_path=resolve_path(args.schema) if args.schema else None,
    )
    print(f"{report['status']}: {report['total_cases']} cases, {report['total_samples']} samples")


if __name__ == "__main__":
    main()
