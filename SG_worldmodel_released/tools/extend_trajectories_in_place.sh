#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
organ=${1:-}
workers=${2:-12}
if [[ $# -gt 2 || ( "$organ" != gallbladder && "$organ" != pancreas ) || ! "$workers" =~ ^[1-9][0-9]*$ ]]; then
    printf 'Usage: %s [gallbladder|pancreas] [worker_count]\n' "$0" >&2
    exit 2
fi

staging_root="data/.trajectory_augmentation_stage"
extension="$staging_root/$organ"
mkdir -p data/augmentation_logs
exec 8>"data/augmentation_logs/.${organ}-augmentation.lock"
if ! flock -n 8; then
    printf '%s augmentation is already running.\n' "$organ" >&2
    exit 1
fi
printf '%s augmentation started at %s\n' "$organ" "$(date -Is)"
trap 'status=$?; printf "%s augmentation exited with status %s at %s\n" "$organ" "$status" "$(date -Is)"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [[ -d "data/${organ}_p4/cache_before_augmentation" ]]; then
    printf '%s augmentation has already been installed.\n' "$organ" >&2
    exit 1
fi

if [[ ! -d "$extension" ]]; then
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -u tools/augment_trajectories.py \
        --config "configs/$organ.yaml" \
        --source-labelmaps "data/trajectory_labelmaps/$organ" \
        --output "$extension" \
        --workers "$workers"
fi

mkdir -p outputs
exec 9>outputs/.label-map-launch.lock
flock 9
if pgrep -af '[p]ython .*tools/train[.]py' >/dev/null; then
    printf 'Training is running. Stop it before installing the augmented caches.\n' >&2
    exit 1
fi

.venv/bin/python -u tools/install_trajectory_augmentation.py "$organ" "$extension"

# The installer has published independent files to the original data directories.
rm -r -- "$extension"
rmdir -- "$staging_root" 2>/dev/null || true
