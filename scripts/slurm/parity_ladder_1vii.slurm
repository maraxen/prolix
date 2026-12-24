#!/bin/bash
# Spec 261223 Task 6: parity diagnostic ladder on 1vii (CPU). PREPARED, NOT SUBMITTED.
# Sidecar: scripts/experiments/parity_ladder_1vii.bth.toml (commit it before the run).
# Order: emit_nl_1vii_grid.slurm, then (not concurrently: both rewrite MANIFEST)
# emit_nl_1vii_frames.slurm, commit both artifacts with MANIFEST,
# `bth campaign create "parity-ladder-1vii" --mode exploration --question "..."`, then:
#   myxcel submit engaging prolix scripts/slurm/parity_ladder_1vii.slurm --respect-directives
# A requeued or resubmitted job reuses finished units under PRLX_LADDER_UNITS.
# Afterwards build the private review page (spec Task 6.3).
#
#SBATCH --job-name=parity-ladder-1vii
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G

set -euo pipefail

DRIVER="scripts/experiments/parity_ladder_1vii.py"
if [[ ! -f "${DRIVER}" ]]; then
    echo "submit from the repository root (not found in $(pwd))" >&2
    exit 2
fi
# shellcheck source=/dev/null
source "scripts/slurm/_bth_env.sh"

export PYTHONPATH="src:."
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=1
export PROLIX_USE_PALLAS=0
unset PROLIX_PME_GRID_POINTS

OUT="outputs/parity_ladder/1vii.json"
UNITS="${PRLX_LADDER_UNITS:-outputs/parity_ladder/units}"
mkdir -p "$(dirname "${OUT}")" "${UNITS}"

# Gate logic check, not a finding, not under bth.
uv run --no-sync python "${DRIVER}" --self-test
# Both golds and the frame set, each matching its MANIFEST line, before any unit runs.
uv run --no-sync python "${DRIVER}" --preflight

bth run \
    ${CAMPAIGN_ID:+--campaign-id "${CAMPAIGN_ID}"} \
    --tags parity-ladder \
    --output-paths "${OUT}" \
    -- uv run --no-sync python "${DRIVER}" --units "${UNITS}" \
    --openmm-python "${PWD}/scripts/slurm/openmm_cuda_python.sh" --out "${OUT}"
