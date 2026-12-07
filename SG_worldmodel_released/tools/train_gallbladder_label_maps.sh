#!/usr/bin/env bash
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/train_label_maps_parallel.sh" gallbladder
