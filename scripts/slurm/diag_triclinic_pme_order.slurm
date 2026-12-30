#!/bin/bash
# Diagnostic for the Tier D triclinic force error. Sidecar:
# scripts/experiments/triclinic_pme_order_discriminate.bth.toml. Changes no gate or default.
# FRAME_DIR: the saved reference directory of job 34474468 (triclinic_box).
#SBATCH --job-name=tric-pme-order
#SBATCH --partition=pi_so3,mit_normal_gpu,mit_preemptable
#SBATCH --requeue
#SBATCH --nice=10000
#SBATCH --time=00:25:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --mem=64G

set -euo pipefail

SCRIPT="scripts/experiments/triclinic_pme_order_discriminate.py"
if [[ ! -f "${SCRIPT}" ]]; then
    echo "submit from the repository root (not found in $(pwd))" >&2
    exit 2
fi
: "${FRAME_DIR:?set FRAME_DIR}"
# The prebuilt lock-keyed GPU venv (see _uv_env.sh). `myxcel submit` of a raw script does not export
# it; without it `uv run` builds a CPU-only .venv and JAX falls back to CPU (job 35056121).
: "${UV_PROJECT_ENVIRONMENT:?set UV_PROJECT_ENVIRONMENT to the lock-keyed venv}"
: "${MYXCEL_UV_READY:?set MYXCEL_UV_READY to its ready marker}"
[[ -e "${MYXCEL_UV_READY}" ]] || { echo "venv not ready: ${MYXCEL_UV_READY}" >&2; exit 2; }

# shellcheck source=/dev/null
source "scripts/slurm/_bth_env.sh"
if [[ -z "${PROLIX_GIT_SHA:-}" && -f .git_sha ]]; then
    PROLIX_GIT_SHA="$(head -1 .git_sha | tr -d '[:space:]')"
    export PROLIX_GIT_SHA
fi
echo "PROLIX_GIT_SHA=${PROLIX_GIT_SHA:-from git}"
export PYTHONPATH="src:."
export XLA_PYTHON_CLIENT_PREALLOCATE=false

uv run --no-sync python "${SCRIPT}" --self-test
# Fail before anything is recorded if JAX has no GPU.
uv run --no-sync python -c "import jax, sys; sys.exit(0 if jax.default_backend() == 'gpu' else 'JAX has no GPU')"

OUT="outputs/diag_triclinic_pme_order/rerun1/result.json"
mkdir -p "$(dirname "${OUT}")"
bth run \
    --tags prolix-triclinic-pme-order \
    --output-paths "${OUT}" \
    --output-paths "${OUT%.json}_forces.npz" \
    -- uv run --no-sync python "${SCRIPT}" --frame-dir "${FRAME_DIR}" \
    --openmm-python "${PWD}/scripts/slurm/openmm_cuda_python.sh" --out "${OUT}"
