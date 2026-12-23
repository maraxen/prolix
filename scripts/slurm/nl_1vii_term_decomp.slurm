#!/bin/bash
# Backlog 5703/5020: per-term 1vii NL energy residual against OpenMM Reference (CPU).
# PREPARED, NOT SUBMITTED. Sidecar: scripts/experiments/nl_1vii_term_decomp.bth.toml.
#
# Submit through myxcel (it provides the lock-keyed venv that `uv run --no-sync` relies on):
#   myxcel submit engaging prolix scripts/slurm/nl_1vii_term_decomp.slurm --respect-directives   (--dry-run first)
#
# Commit the sidecar before the run. Campaign: nonbonded-omm-parity (backlog 4384). CAMPAIGN_ID is
# optional: set it only where that catalog knows the campaign (an unknown id makes `bth run` exit).
# Otherwise attach the run after `bth sync engaging --pull`.
#
#SBATCH --job-name=nl-1vii-terms
#SBATCH --partition=mit_normal
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G

set -euo pipefail

DRIVER="scripts/experiments/nl_1vii_term_decomp.py"
if [[ ! -f "${DRIVER}" ]]; then
    echo "submit from the repository root (not found in $(pwd))" >&2
    exit 2
fi

# Provenance + bth env. Does not pin BTH_CATALOG_DIR (see _bth_env.sh).
# shellcheck source=/dev/null
source "scripts/slurm/_bth_env.sh"

export PYTHONPATH="src:."
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=1
export PROLIX_USE_PALLAS=0
unset PROLIX_PME_GRID_POINTS

OUT="outputs/nonbonded_omm_parity/nl_1vii_terms_${SLURM_JOB_ID:-local}.json"
mkdir -p "$(dirname "${OUT}")"

# Gate logic check, not a finding, not under bth.
uv run --no-sync python "${DRIVER}" --self-test

CAMPAIGN_ARGS=()
if [[ -n "${CAMPAIGN_ID:-}" ]]; then CAMPAIGN_ARGS=(--campaign-id "${CAMPAIGN_ID}"); fi

bth run \
    "${CAMPAIGN_ARGS[@]}" \
    --tags nonbonded-omm-parity \
    --tags debt-5703 \
    --output-paths "${OUT}" \
    -- uv run --no-sync python "${DRIVER}" --out "${OUT}"
