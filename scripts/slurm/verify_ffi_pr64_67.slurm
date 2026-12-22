#!/bin/bash
# Verify the never-run-on-GPU CUDA FFI code from PR 64 (spme_cuda.cu) and PR 67
# (warp_nonbonded.cu): nvcc build with the ptxas spill report kept, then GPU tests.
# Gates are enforced by scripts/validation/verify_ffi_pr64_67.py (exit 1 on failure).
#
# Submit from the repository root (sbatch sets the cwd):
#   sbatch scripts/slurm/verify_ffi_pr64_67.slurm
#
# Prepared, not submitted. The bathos campaign "ffi-pr64-67-verify" must exist
# before the first run: bth campaign create "ffi-pr64-67-verify" --mode confirmation --question "..."
#
#SBATCH --job-name=verify-ffi-pr64-67
#SBATCH --partition=mit_preemptable
#SBATCH --nice=5000
#SBATCH --gres=gpu:l40s:1
#SBATCH --time=00:45:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G

set -euo pipefail

if [[ ! -f scripts/validation/verify_ffi_pr64_67.py ]]; then
    echo "run sbatch from the repository root (scripts/validation/verify_ffi_pr64_67.py not found in $(pwd))" >&2
    exit 2
fi

# Provenance + bth env. Does not pin BTH_CATALOG_DIR (see _bth_env.sh).
# shellcheck source=/dev/null
source "scripts/slurm/_bth_env.sh"

module load cuda/12.9.1

# Single-GPU visibility (Engaging W0-SLURM-HYGIENE).
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"

export PYTHONPATH="src:."
# Force the FFI paths on so the tests exercise the CUDA code, not the Pallas fallback.
# The checker also probes that both libraries load and fails the gate otherwise.
export PROLIX_FFI_NONBONDED=1
export PROLIX_FFI_SPME=1

LOG_DIR="${LOG_ROOT:-${TMPDIR:-/tmp}}/app/verify_ffi_pr64_67_${SLURM_JOB_ID:-local}"
mkdir -p "${LOG_DIR}"
OUT_JSON="${LOG_DIR}/verify_ffi_pr64_67.json"

echo "host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES} log_dir=${LOG_DIR} date=$(date -Is)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || true

# bth run records provenance; the checker exits nonzero on any gate failure,
# which propagates here through set -e.
bth run \
    --tags ffi-verify,pr64,pr67,gpu \
    --campaign-id ffi-pr64-67-verify \
    --output-paths "${OUT_JSON}" \
    -- uv run --no-sync python scripts/validation/verify_ffi_pr64_67.py \
        --out "${OUT_JSON}" --log-dir "${LOG_DIR}"
