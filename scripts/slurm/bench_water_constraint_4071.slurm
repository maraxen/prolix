#!/bin/bash
# Debt #4071 rigid-water NVE spike (float64, CPU). PREPARED, NOT SUBMITTED.
# Sidecar: scripts/benchmarks/bench_water_constraint_4071.bth.toml.
#
# MUST be submitted through myxcel, not raw sbatch: myxcel provides the lock-keyed venv that the
# `uv run --no-sync` below relies on.
#   myxcel submit engaging prolix scripts/slurm/bench_water_constraint_4071.slurm --respect-directives   (--dry-run first)
#
# No --campaign-id: create the campaign first and attach the run after `bth sync engaging --pull`.
# A requeued or resubmitted job resumes from outputs/water_constraint_4071/units.
#
#SBATCH --job-name=water-constraint-4071
#SBATCH --partition=mit_normal
#SBATCH --nice=5000
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G

set -euo pipefail

if [[ ! -f scripts/benchmarks/bench_water_constraint_4071.py ]]; then
    echo "submit from the repository root (not found in $(pwd))" >&2
    exit 2
fi

# Provenance + bth env. Does not pin BTH_CATALOG_DIR (see _bth_env.sh).
# shellcheck source=/dev/null
source "scripts/slurm/_bth_env.sh"

export PYTHONPATH="src:."
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=1
export PROLIX_BAOAB_F64_INTERNAL=1
unset PROLIX_BAOAB_ACCUMULATOR

BASE="outputs/water_constraint_4071"
DRIVER="scripts/benchmarks/bench_water_constraint_4071.py"

# Smoke first (not a finding, not under bth): every unit once at production shapes. Exits nonzero,
# stopping the job here, on a parity or constraint failure or a projected wall time that does not fit.
uv run --no-sync python "${DRIVER}" --smoke --unit-dir "${BASE}/smoke_units" --out "${BASE}/smoke.json"

bth run \
    --tags debt-4071 \
    --tags water-constraint \
    --output-paths "${BASE}/result.json" \
    -- uv run --no-sync python "${DRIVER}" \
        --unit-dir "${BASE}/units" --out "${BASE}/result.json"
