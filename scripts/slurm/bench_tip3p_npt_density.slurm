#!/bin/bash
# Pre-registered TIP3P NPT density, Prolix vs OpenMM CUDA. PREPARED, NOT SUBMITTED.
# Sidecar: scripts/benchmarks/bench_tip3p_npt_density.bth.toml.
#
# MUST be submitted through myxcel, not raw sbatch: myxcel provides the lock-keyed venv that the
# `uv run --no-sync` below relies on.
#   myxcel submit engaging prolix scripts/slurm/bench_tip3p_npt_density.slurm --respect-directives   (--dry-run first)
#
# OpenMM units run through scripts/slurm/openmm_cuda_python.sh (conda-forge OpenMM CUDA; override the
# interpreter with PROLIX_OPENMM_PYTHON). The Prolix units keep the job environment.
#
# Campaign b956d472-7398-4149-a042-806c899744db (tip3p-npt-density), created before the first run.
# CAMPAIGN_ID is optional: set it only where that catalog knows the campaign (an unknown id makes
# `bth run` exit). Otherwise attach the run after `bth sync engaging --pull`.
# The smoke pass and self-test run outside bth on purpose: they are checks, not findings.
# A requeued or resubmitted job resumes from outputs/tip3p_npt_density/units.
#
#SBATCH --job-name=tip3p-npt-density
#SBATCH --partition=pi_so3,mit_preemptable
#SBATCH --requeue
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --mem=32G

set -euo pipefail

if [[ ! -f scripts/benchmarks/bench_tip3p_npt_density.py ]]; then
    echo "submit from the repository root (not found in $(pwd))" >&2
    exit 2
fi

# Provenance + bth env. Does not pin BTH_CATALOG_DIR (see _bth_env.sh).
# shellcheck source=/dev/null
source "scripts/slurm/_bth_env.sh"

export PYTHONPATH="src:."
export XLA_PYTHON_CLIENT_PREALLOCATE=false

CAMPAIGN_ARGS=()
if [[ -n "${CAMPAIGN_ID:-}" ]]; then CAMPAIGN_ARGS=(--campaign-id "${CAMPAIGN_ID}"); fi
OPENMM_PY="${PWD}/scripts/slurm/openmm_cuda_python.sh"

BASE="outputs/tip3p_npt_density"
DRIVER="scripts/benchmarks/bench_tip3p_npt_density.py"

# Fail in seconds, before any Prolix work, if the OpenMM interpreter has no working CUDA platform.
"${OPENMM_PY}" - <<'PY'
import sys
sys.path.insert(0, "scripts/benchmarks")
import openmm as mm
from openmm_cuda_guard import require_openmm_cuda_context
system = mm.System()
system.addParticle(1.0)
_, prov = require_openmm_cuda_context(system, mm.VerletIntegrator(0.001), expected_precision="mixed")
print("OpenMM CUDA preflight:", mm.__version__, prov["platform_name"], prov["device_name"])
PY

uv run --no-sync python "${DRIVER}" --self-test

# Smoke first (not a finding, not under bth): one unit per engine at production size. Exits nonzero,
# stopping the job here, on a failed unit, a settings or energy mismatch, or a projected wall time
# that does not fit a unit timeout (2 h) or the job limit (12 h).
uv run --no-sync python "${DRIVER}" --smoke --job-limit-h 12 --openmm-python "${OPENMM_PY}" \
    --unit-dir "${BASE}/smoke_units" --out "${BASE}/smoke.json"

bth run \
    "${CAMPAIGN_ARGS[@]}" \
    --tags tip3p-npt-density \
    --tags equilibration \
    --output-paths "${BASE}/result.json" \
    -- uv run --no-sync python "${DRIVER}" \
        --openmm-python "${OPENMM_PY}" --unit-dir "${BASE}/units" --out "${BASE}/result.json"
