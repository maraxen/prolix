#!/bin/bash
# Debt #4076 ablation. PREPARED, NOT SUBMITTED: the sprint plan orders it after track A.
# Campaign lever4-pallas-ablation = 20db3216-09e3-4fa2-948e-f46636e96bbd; attach the run after
# `bth sync engaging --pull`.
#
# Submit through myxcel (it provides the lock-keyed venv that `uv run --no-sync` relies on).
# The source trees are made locally first, because the remote copy may not be a usable git repo:
#   python scripts/benchmarks/bench_ablation_4076.py --prepare --trees-dir outputs/ablation_4076/trees
#   myxcel submit engaging prolix scripts/slurm/bench_ablation_4076.slurm --respect-directives   (--dry-run first)
# Check in the dry run that the push includes outputs/ablation_4076/trees.
# A requeued or resubmitted job resumes from outputs/ablation_4076/cells.
#
#SBATCH --job-name=ablation-4076
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --nice=10000
#SBATCH --gres=gpu:l40s:1
#SBATCH --time=05:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G

set -euo pipefail

if [[ ! -f scripts/benchmarks/bench_ablation_4076.py ]]; then
    echo "submit from the repository root (not found in $(pwd))" >&2
    exit 2
fi

# shellcheck source=/dev/null
source "scripts/slurm/_bth_env.sh"
module load cuda/12.9.1

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"

BASE="outputs/ablation_4076"
DRIVER="scripts/benchmarks/bench_ablation_4076.py"
# No-op when the trees exist and match their manifests.
uv run --no-sync python "${DRIVER}" --prepare --trees-dir "${BASE}/trees"

# Smoke first: every cell once at B=1, so a broken cell fails in minutes.
uv run --no-sync python "${DRIVER}" --smoke --trees-dir "${BASE}/trees" \
    --cells-dir "${BASE}/smoke_cells" --out "${BASE}/smoke.json"

bth run \
    --tags ablation \
    --tags debt-4076 \
    --output-paths "${BASE}/result.json" \
    -- uv run --no-sync python "${DRIVER}" \
        --trees-dir "${BASE}/trees" --cells-dir "${BASE}/cells" --out "${BASE}/result.json"
