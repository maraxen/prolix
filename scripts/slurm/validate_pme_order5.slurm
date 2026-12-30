#!/bin/bash
# Order-5 PME checks on one GPU: the order-5 and SPME tests, then the order-3/4 program comparison
# (scripts/validation/check_pme_programs_unchanged.py, pre-registered sidecar).
# BASE_TREE and BASE_TREE_COPY: two exports of commit 8b7e9f4.
#SBATCH --job-name=pme-order5-checks
#SBATCH --partition=pi_so3,mit_normal_gpu,mit_preemptable
#SBATCH --requeue
#SBATCH --nice=10000
#SBATCH --time=01:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --mem=64G

set -euo pipefail

[[ -f scripts/validation/check_pme_programs_unchanged.py ]] || {
    echo "submit from the repository root (not found in $(pwd))" >&2
    exit 2
}
: "${UV_PROJECT_ENVIRONMENT:?set UV_PROJECT_ENVIRONMENT to the lock-keyed venv}"
: "${BASE_TREE:?set BASE_TREE}"
: "${BASE_TREE_COPY:?set BASE_TREE_COPY}"
# shellcheck source=/dev/null
source "scripts/slurm/_bth_env.sh"
export PYTHONPATH="src:."
export XLA_PYTHON_CLIENT_PREALLOCATE=false

uv run --no-sync python -c "import jax, sys; sys.exit(0 if jax.default_backend() == 'gpu' else 'JAX has no GPU')"

# A test failure must not hide the program comparison; the job still exits non-zero.
status=0
uv run --no-sync python -m pytest -p no:cacheprovider -q -o addopts="" \
    tests/physics/test_pme_order5.py tests/physics/test_c2ospline3_spme.py \
    tests/physics/test_pme.py tests/test_pme.py tests/physics/test_lever4_soa_wiring.py \
    tests/test_export_roundtrip.py tests/test_stablehlo_export_guardrails.py \
    tests/test_redsox_openmm_knob_governance.py tests/governance \
    tests/physics/test_v37_lj_pme.py tests/test_pallas_ragged_queue.py \
    tests/test_import_architecture.py || status=1

OUT="outputs/pme_order5_programs/result.json"
mkdir -p "$(dirname "${OUT}")"
bth run \
    --tags prolix-pme-order5 \
    --output-paths "${OUT}" \
    -- uv run --no-sync python scripts/validation/check_pme_programs_unchanged.py \
    --base-tree "${BASE_TREE}" --base-tree-copy "${BASE_TREE_COPY}" --out "${OUT}"
exit "${status}"
