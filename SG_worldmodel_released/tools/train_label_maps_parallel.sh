#!/usr/bin/env bash
# Launch each organ in the background with its own log.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
mkdir -p outputs

# Serialize launch checks if the script is invoked twice at the same time.
exec 9>outputs/.label-map-launch.lock
flock 9

start_training() {
    local organ=$1
    local output="outputs/${organ}_label_maps"
    local checkpoint="$output/checkpoints/last.pt"
    local log="$output.log"
    local pid
    local -a resume=()

    if pgrep -af '[p]ython .*tools/train[.]py' |
        awk -v path="$output" '{
            for (i = 1; i < NF; i++) {
                if ($i == "--output" && $(i+1) == path) found = 1
            }
        } END { exit !found }'; then
        printf '%s is already running.\n' "$organ"
        return
    fi

    if [[ -f "$output/checkpoints/final.pt" ]]; then
        printf '%s already has a final checkpoint.\n' "$organ"
        return
    fi
    if [[ -f "$checkpoint" ]]; then
        resume=(--resume "$checkpoint")
    elif [[ -d "$output/checkpoints" ]]; then
        printf '%s: checkpoint directory exists without last.pt.\n' "$organ" >&2
        return 1
    fi

    nohup env OMP_NUM_THREADS=2 .venv/bin/python -u tools/train.py \
        --config "configs/$organ.yaml" \
        --device cuda \
        --label-maps outputs/trajectory_labelmaps \
        --output "$output" "${resume[@]}" \
        >>"$log" 2>&1 </dev/null 9>&- &
    pid=$!
    printf '%s started. PID %s, log %s\n' "$organ" "$pid" "$log"
}

case "${1:-all}" in
    gallbladder|pancreas) start_training "$1" ;;
    all)
        status=0
        start_training gallbladder || status=1
        start_training pancreas || status=1
        exit "$status"
        ;;
    *)
        printf 'Usage: %s [all|gallbladder|pancreas]\n' "$0" >&2
        exit 2
        ;;
esac
