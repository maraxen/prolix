#!/bin/bash
# Diagnostic for one Tier D check (sidecar: scripts/experiments/diag_flat_bottom_precision.bth.toml).
# CPU only. The caller exports PROLIX_GIT_SHA (the remote copy may have no .git).
set -euo pipefail

# shellcheck source=/dev/null
source "scripts/slurm/_bth_env.sh"

export PYTHONPATH="src:."
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

OUT="outputs/diag_flat_bottom_precision/result.json"
bth run \
    --tags prolix-tier-d-ood \
    --output-paths "${OUT}" \
    -- uv run --no-sync python scripts/experiments/diag_flat_bottom_precision.py --out "${OUT}"
