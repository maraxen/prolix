#!/bin/bash
#SBATCH --job-name=dhfr_drift
#SBATCH --partition=pi_so3
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --nice=10000
#SBATCH --output=outputs/logs/dhfr_drift_%j.out
#SBATCH --error=outputs/logs/dhfr_drift_%j.err

# Pre-registered DHFR NVE drift against OpenMM (D-25 to D-28, debt 4071).
# Spec: .praxia/docs/specs/261223_dhfr-nve-drift.md
#
#   JOB=smoke|stage1|stage2|aggregate
#   UNIT_DIR=<dir>      this spec's Prolix units, required, no default
#   OMM_UNIT_DIR=<dir>  system export and OpenMM units, required, no default
#   WATER_DIR=<dir>     the water run's unit directory (read only); for smoke, optional overlap check
#   WATER_RESULT=<json> the water run's aggregate result; not for smoke
#   CAMPAIGN=<id>       bth campaign id; not for smoke
#   OMM_PYTHON=<path>   optional interpreter for the OpenMM worker only
#
# Only after the water run has finished cleanly (D-28): smoke (any time), stage1, stage2, aggregate.
# Every job resumes from the unit directories. The 24 h limit is not checked against the partition.
#
# REUSE OF THE WATER UNITS. Their hashes cover the code, the environment and the GPU model, so:
# - run from the same checkout path with the same virtual environment as the water jobs
#   (the installed protein.ff14SB.xml is keyed by its path relative to the checkout when the venv
#   is inside it, and by file name otherwise);
# - export no PROLIX_*, JAX_* or XLA_FLAGS value that the water jobs did not, including
#   PROLIX_OPENMM_PYTHON (use OMM_PYTHON);
# - use the same GPU model (pinned above).
#
# REQUIRED before the first sbatch in a checkout: mkdir -p outputs/logs
#
#   sbatch --export=ALL,JOB=stage1,CAMPAIGN=<id>,WATER_DIR=<dir>,WATER_RESULT=<json>,UNIT_DIR=<dir>,OMM_UNIT_DIR=<dir> \
#       scripts/slurm/bench_dhfr_nve_drift.slurm

set -euo pipefail

: "${JOB:?set JOB=smoke|stage1|stage2|aggregate}"
: "${UNIT_DIR:?set UNIT_DIR (no default)}"
: "${OMM_UNIT_DIR:?set OMM_UNIT_DIR (no default)}"

case "${JOB}" in
    smoke) ;;
    stage1|stage2|aggregate)
        : "${CAMPAIGN:?set CAMPAIGN=<bth campaign id>}"
        : "${WATER_DIR:?set WATER_DIR (no default)}"
        : "${WATER_RESULT:?set WATER_RESULT (no default)}"
        ;;
    *) echo "unknown JOB=${JOB}" >&2; exit 2 ;;
esac

# PWD wins (myxcel, see _common_env.sh); fall back to the submit directory only if PWD is not a checkout.
if [[ ! -f scripts/slurm/_bth_env.sh ]]; then
    cd "${SLURM_SUBMIT_DIR:?not in a checkout and SLURM_SUBMIT_DIR is unset}"
fi
# shellcheck disable=SC1091
source "scripts/slurm/_bth_env.sh"

unset PROLIX_BAOAB_ACCUMULATOR PROLIX_BAOAB_F64_INTERNAL PROLIX_FFI_NONBONDED PROLIX_FFI_SPME

SCRIPT=scripts/benchmarks/bench_dhfr_nve_drift.py
# Each job has its own output directory, so no run replaces files another run's record claims.
# The registered acceptance commands read the aggregate's outputs/dhfr_drift/result.json.
if [[ "${JOB}" == "aggregate" ]]; then
    OUT="outputs/dhfr_drift/result.json"
else
    OUT="outputs/dhfr_drift/${JOB}/result.json"
fi
SERIES="$(dirname "${OUT}")/series.npz"
mkdir -p "$(dirname "${OUT}")" outputs/logs

ARGS=(--out "${OUT}" --unit-dir "${UNIT_DIR}" --omm-unit-dir "${OMM_UNIT_DIR}")
if [[ -n "${OMM_PYTHON:-}" ]]; then
    ARGS+=(--omm-python "${OMM_PYTHON}")
fi

nvidia-smi --query-gpu=name --format=csv,noheader

if [[ "${JOB}" == "smoke" ]]; then
    if [[ -n "${WATER_DIR:-}" ]]; then
        ARGS+=(--water-dir "${WATER_DIR}")
    fi
    # Smoke is a gate, not a finding: its own scratch directories, smoke=true in the output.
    bth run --tags dhfr-drift-smoke --output-paths "${OUT}" -- \
        uv run --no-sync python "${SCRIPT}" --smoke --job-limit-s 86400 "${ARGS[@]}"
else
    bth run --tags dhfr-drift-prereg --campaign-id "${CAMPAIGN}" --output-paths "[\"${OUT}\",\"${SERIES}\"]" -- \
        uv run --no-sync python "${SCRIPT}" --stage "${JOB}" \
        --water-dir "${WATER_DIR}" --water-result "${WATER_RESULT}" "${ARGS[@]}"
fi
