#!/usr/bin/env bash

set -u

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT" || exit 1

if (( $# > 1 )); then
    printf 'Usage: %s [seed]\n' "$0" >&2
    exit 2
fi

SEED="${1:-0}"

# name:latent_dim:batch_size:preload_nchunks
EXPERIMENTS=(
    "baseline:20:8192:8192"
    "latent_8:8:8192:8192"
    "latent_12:12:8192:8192"
    "latent_32:32:8192:8192"
    "latent_64:64:8192:8192"
    "batch_2048:20:2048:8192"
    "batch_4096:20:4096:8192"
    "batch_6144:20:6144:6144"
    "batch_16384:20:16384:16384"
    "batch_40960:20:40960:40960"
    "batch_8192_preload_2x:20:8192:16384"
)

failed_runs=()

run_experiment() {
    local name="$1"
    local latent_dim="$2"
    local batch_size="$3"
    local preload_nchunks="$4"
    local plot_args=()

    printf '\n===== %s: latent=%s batch=%s preload=%s seed=%s =====\n' \
        "$name" "$latent_dim" "$batch_size" "$preload_nchunks" "$SEED"

    if ! uv run python scripts/train_cvae.py \
        --covid-path data/covid_cite.h5ad \
        --pbmc-path data/pbmc_seurat_v4.h5ad \
        --latent-dim "$latent_dim" \
        --batch-size "$batch_size" \
        --preload-nchunks "$preload_nchunks" \
        --target-accuracy 0.94 \
        --seed "$SEED" \
        "${plot_args[@]}"; then
        printf 'Run %s failed. Continuing with the next experiment.\n' "$name" >&2
        failed_runs+=("$name")
    fi
}

for experiment in "${EXPERIMENTS[@]}"; do
    IFS=':' read -r name latent_dim batch_size preload_nchunks <<< "$experiment"
    run_experiment "$name" "$latent_dim" "$batch_size" "$preload_nchunks"
done

if (( ${#failed_runs[@]} > 0 )); then
    printf '\nFailed runs: %s\n' "${failed_runs[*]}" >&2
    exit 1
fi

printf '\nAll experiments completed successfully.\n'
