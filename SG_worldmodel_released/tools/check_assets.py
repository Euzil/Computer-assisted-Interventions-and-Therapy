"""Check packaged data, checkpoints and results against the local inventory."""

import argparse
import json

import _bootstrap  # noqa: F401
import h5py

from sonograph.utils import resolve_path, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full", action="store_true", help="Hash every saved artifact, including result arrays"
    )
    parser.add_argument("--output", default="outputs/asset_check.json")
    args = parser.parse_args()
    manifest = json.loads(resolve_path("metadata/assets.json").read_text())
    errors = []
    hashed = 0
    for record in manifest["files"]:
        path = resolve_path(record["path"])
        if not path.is_file():
            errors.append(f"Missing: {record['path']}")
        elif path.stat().st_size != record["bytes"]:
            errors.append(f"Size mismatch: {record['path']}")
        elif args.full or path.suffix in {".pt", ".h5"}:
            hashed += 1
            if sha256(path) != record["sha256"]:
                errors.append(f"Checksum mismatch: {record['path']}")
    datasets = {}
    for organ, counts in {"gallbladder": (84387, 17107), "pancreas": (38175, 8044)}.items():
        cases = {}
        for split, expected in zip(("train", "test"), counts):
            path = resolve_path(f"data/{organ}_p4/cache/{split}.h5")
            if not path.is_file():
                continue
            try:
                with h5py.File(path, "r") as handle:
                    actual = len(handle["samples/frame_idx"])
                    cases[split] = {x.decode() for x in handle["case_ids"][:]}
                    datasets[f"{organ}/{split}"] = actual
                    if actual != expected:
                        errors.append(f"Sample count mismatch: {organ}/{split}")
            except Exception as exc:
                errors.append(f"Cannot read {organ}/{split}: {exc}")
        if cases.get("train", set()) & cases.get("test", set()):
            errors.append(f"Patient split overlap: {organ}")
    report = {
        "status": "FAIL" if errors else "PASS",
        "files": len(manifest["files"]),
        "hashed_files": hashed,
        "full_hash_check": args.full,
        "samples": datasets,
        "errors": errors,
    }
    write_json(resolve_path(args.output), report)
    print(f"{report['status']}: {report['files']} files, {hashed} checksums, {len(errors)} errors")
    for error in errors[:20]:
        print(error)
    raise SystemExit(bool(errors))


if __name__ == "__main__":
    main()
