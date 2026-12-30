#!/bin/bash
# Backlog 5703: exact Ewald k-sum against smooth PME orders 4/5 on the 1vii gold arrays (NumPy, CPU).
# PREPARED, NOT SUBMITTED. Sidecar: scripts/experiments/nl_1vii_recip_discriminate.bth.toml.
#
# Submit through myxcel (it provides the lock-keyed venv that `uv run --no-sync` relies on):
#   myxcel submit engaging prolix scripts/slurm/nl_1vii_recip_discriminate.slurm --respect-directives   (--dry-run first)
#
# Commit the sidecar before the run. Campaign: nonbonded-omm-parity (backlog 4384); attach the run
# after `bth sync engaging --pull`.
#
#SBATCH --job-name=nl-1vii-recip
#SBATCH --partition=mit_normal
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G

set -euo pipefail

DRIVER="scripts/experiments/nl_1vii_recip_discriminate.py"
if [[ ! -f "${DRIVER}" ]]; then
    echo "submit from the repository root (not found in $(pwd))" >&2
    exit 2
fi

# Provenance + bth env. Does not pin BTH_CATALOG_DIR (see _bth_env.sh).
# shellcheck source=/dev/null
source "scripts/slurm/_bth_env.sh"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${OMP_NUM_THREADS}"
export MKL_NUM_THREADS="${OMP_NUM_THREADS}"

OUT="outputs/nonbonded_omm_parity/nl_1vii_recip_${SLURM_JOB_ID:-local}.json"
mkdir -p "$(dirname "${OUT}")"

# Synthetic-system logic check, not a finding, not under bth.
uv run --no-sync python "${DRIVER}" --self-test

bth run \
    --tags nonbonded-omm-parity \
    --tags debt-5703 \
    --output-paths "${OUT}" \
    -- uv run --no-sync python "${DRIVER}" --out "${OUT}"
