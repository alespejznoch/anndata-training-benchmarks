#!/usr/bin/env bash

set -u

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT" || exit 1

if (( $# > 0 )); then
    SEEDS=("$@")
else
    SEEDS=(0 1 2)
fi

failed_seeds=()

for seed in "${SEEDS[@]}"; do
    printf '\n########## Seed %s ##########\n' "$seed"

    if ! bash scripts/run_cvae_experiments.sh "$seed"; then
        printf 'Seed %s failed. Continuing with the next seed.\n' "$seed" >&2
        failed_seeds+=("$seed")
    fi
done

if (( ${#failed_seeds[@]} > 0 )); then
    printf '\nFailed seeds: %s\n' "${failed_seeds[*]}" >&2
    exit 1
fi

printf '\nAll seed suites completed successfully.\n'
