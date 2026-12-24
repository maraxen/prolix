#!/bin/bash
# Spec 261223 FR-8: 64^3 OpenMM 8.3.1 Reference gold from the 32^3 arrays. PREPARED, NOT SUBMITTED.
# Sidecar: scripts/experiments/emit_nl_1vii_grid.bth.toml (commit it before the run).
# Submit from the repository root:
#   myxcel submit engaging prolix scripts/slurm/emit_nl_1vii_grid.slurm --respect-directives
# Afterwards pull nl_1vii_g64.json and MANIFEST back and commit them.
#
#SBATCH --job-name=nl-1vii-g64
#SBATCH --partition=mit_normal
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G

set -euo pipefail

DRIVER="scripts/experiments/emit_nl_1vii_grid.py"
if [[ ! -f "${DRIVER}" ]]; then
    echo "submit from the repository root (not found in $(pwd))" >&2
    exit 2
fi
# shellcheck source=/dev/null
source "scripts/slurm/_bth_env.sh"

OUT="outputs/parity_ladder/emit_g64_${SLURM_JOB_ID:-local}.json"
mkdir -p "$(dirname "${OUT}")"

bth run \
    ${CAMPAIGN_ID:+--campaign-id "${CAMPAIGN_ID}"} \
    --tags parity-ladder \
    --output-paths "${OUT}" \
    -- uv run --no-sync python "${DRIVER}" \
    --openmm-python "${PWD}/scripts/slurm/openmm_cuda_python.sh" --out "${OUT}"
