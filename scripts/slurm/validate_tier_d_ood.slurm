#!/bin/bash
# Tier D OOD fast-path activation harness (backlog 7245). PREPARED, NOT SUBMITTED.
# Sidecar: scripts/validation/validate_tier_d_ood.bth.toml.
#
# Submit through myxcel, which provides the venv that `uv run --no-sync` relies on:
#   myxcel submit engaging prolix scripts/slurm/validate_tier_d_ood.slurm --respect-directives   (--dry-run first)
#
# The driver refuses a GPU run without a git SHA. It comes from, in order: a live git checkout,
# PROLIX_GIT_SHA, or a .git_sha file at the repository root (gitignored; append -dirty if the tree
# had uncommitted changes). Nothing in this repository writes .git_sha on deployment: if the remote
# copy has no .git, write it there before submitting.
#
# GPU mode (default) takes an optional CAMPAIGN_ID (a bathos campaign known to the cluster catalog).
# CPU harness check (no GPU, not under bth, not a finding): set TIER_D_MODE=cpu. It can run on a
# CPU partition, e.g. sbatch overrides --partition=mit_preemptable --gpus=0.
#
#SBATCH --job-name=tier-d-ood
#SBATCH --partition=pi_so3,mit_preemptable
#SBATCH --requeue
#SBATCH --nice=5000
# 10 units (8 regimes + 2 controls) at the 3600 s unit timeout is 10 h.
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --mem=64G

set -euo pipefail

DRIVER="scripts/validation/validate_tier_d_ood.py"
if [[ ! -f "${DRIVER}" ]]; then
    echo "submit from the repository root (not found in $(pwd))" >&2
    exit 2
fi

# Provenance, single-GPU visibility and XLA_FLAGS.
# shellcheck source=/dev/null
source "scripts/slurm/_bth_env.sh"

if [[ -z "${PROLIX_GIT_SHA:-}" && -f .git_sha ]]; then
    PROLIX_GIT_SHA="$(head -1 .git_sha | tr -d '[:space:]')"
    export PROLIX_GIT_SHA
fi
if [[ "${TIER_D_MODE:-gpu}" != "cpu" && -z "${PROLIX_GIT_SHA:-}" ]] &&
    ! git rev-parse HEAD >/dev/null 2>&1; then
    echo "no git SHA: set PROLIX_GIT_SHA or write .git_sha (see header)" >&2
    exit 2
fi
echo "PROLIX_GIT_SHA=${PROLIX_GIT_SHA:-from git}"

export PYTHONPATH="src:."
export XLA_PYTHON_CLIENT_PREALLOCATE=false

uv run --no-sync python "${DRIVER}" --self-test

if [[ "${TIER_D_MODE:-gpu}" == "cpu" ]]; then
    export JAX_PLATFORMS=cpu
    uv run --no-sync python "${DRIVER}" --cpu-smoke --out-dir outputs/tier_d_ood_cpu
    exit 0
fi

OPENMM_PY="${PWD}/scripts/slurm/openmm_cuda_python.sh"

# Fail early if either side has no GPU.
uv run --no-sync python -c "import jax, sys; sys.exit(0 if jax.default_backend() == 'gpu' else 'JAX has no GPU')"
"${OPENMM_PY}" - <<'PY'
import sys
sys.path.insert(0, "scripts/benchmarks")
import openmm as mm
from openmm_cuda_guard import require_openmm_cuda_context
system = mm.System()
system.addParticle(1.0)
require_openmm_cuda_context(system, mm.VerletIntegrator(0.001), expected_precision="double")
PY

OUT="outputs/tier_d_ood"
# CAMPAIGN_ID is optional: a campaign created off-cluster is unknown to the cluster catalog, so
# attach the run after `bth sync engaging --pull`.
bth run \
    ${CAMPAIGN_ID:+--campaign-id "${CAMPAIGN_ID}"} \
    --tags prolix-tier-d-ood \
    --output-paths "${OUT}/fast_path_activation_manifest.json" \
    -- uv run --no-sync python "${DRIVER}" --openmm-python "${OPENMM_PY}" --out-dir "${OUT}"
