#!/bin/bash
# CPU order-3/4 program comparison. BASE_TREE, BASE_TREE_COPY: two exports of commit 8b7e9f4.
#SBATCH --job-name=pme-programs-cpu
#SBATCH --partition=mit_quicktest,mit_normal
#SBATCH --requeue
#SBATCH --nice=10000
#SBATCH --time=00:15:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G

set -euo pipefail

: "${UV_PROJECT_ENVIRONMENT:?set UV_PROJECT_ENVIRONMENT to the lock-keyed venv}"
: "${BASE_TREE:?set BASE_TREE}"
: "${BASE_TREE_COPY:?set BASE_TREE_COPY}"
# shellcheck source=/dev/null
source "scripts/slurm/_bth_env.sh"
export PYTHONPATH="src:."
export JAX_PLATFORMS=cpu
export PYTHONUNBUFFERED=1

OUT="outputs/pme_order5_programs_cpu/result.json"
mkdir -p "$(dirname "${OUT}")"
bth run \
    --tags prolix-pme-order5 \
    --output-paths "${OUT}" \
    -- uv run --no-sync python scripts/validation/check_pme_programs_unchanged_cpu.py \
    --base-tree "${BASE_TREE}" --base-tree-copy "${BASE_TREE_COPY}" --out "${OUT}"
