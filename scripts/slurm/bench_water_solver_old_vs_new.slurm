#!/bin/bash
#SBATCH --job-name=water_solver
#SBATCH --partition=pi_so3
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=outputs/logs/water_solver_%j.out
#SBATCH --error=outputs/logs/water_solver_%j.err

# Pre-registered Horn vs reference-SHAKE comparison (D-11, D-13, debt 4071).
# Spec: .praxia/docs/specs/261223_water-solver-old-vs-new-prereg.md
#
# One job per group; every job reads and extends the same unit directory, so a resubmission
# resumes. The GPU model is pinned (spec D5). To use another, pass the same --gres to every job.
#
#   JOB=smoke|s0|s12|s3a|s3bcd|aggregate
#   CAMPAIGN=<bth campaign id>          required except for JOB=smoke
#   UNIT_DIR=<dir on group storage>     required, no default
#
# REQUIRED before the first sbatch in a checkout (Slurm opens the logs before this script runs):
#   mkdir -p outputs/logs
# All jobs must use identical PROLIX_* (PROLIX_ROOT aside), JAX_* and XLA_FLAGS, on an unedited
# tree while any job runs: the parent caches code hashes and unit processes import the live files.
#
#   sbatch --export=ALL,JOB=s0,CAMPAIGN=<id>,UNIT_DIR=<dir> scripts/slurm/bench_water_solver_old_vs_new.slurm
#
# Order: s0, smoke, then s12, s3a, s3bcd (any order), then aggregate.

set -euo pipefail

: "${JOB:?set JOB=smoke|s0|s12|s3a|s3bcd|aggregate}"
: "${UNIT_DIR:?set UNIT_DIR (no default)}"

case "${JOB}" in
    smoke)     STAGES="all" ;;
    s0)        STAGES="s0" ;;
    s12)       STAGES="s1,s1p,s2" ;;
    s3a)       STAGES="s3a" ;;
    s3bcd)     STAGES="s3b,s3c,s3d,s4" ;;
    aggregate) STAGES="aggregate" ;;
    *) echo "unknown JOB=${JOB}" >&2; exit 2 ;;
esac
if [[ "${JOB}" != "smoke" ]]; then
    : "${CAMPAIGN:?set CAMPAIGN=<bth campaign id>}"
fi

# PWD wins (myxcel, see _common_env.sh); fall back to the submit directory only if PWD is not a checkout.
if [[ ! -f scripts/slurm/_bth_env.sh ]]; then
    cd "${SLURM_SUBMIT_DIR:?not in a checkout and SLURM_SUBMIT_DIR is unset}"
fi
# shellcheck disable=SC1091
source "scripts/slurm/_bth_env.sh"

unset PROLIX_BAOAB_ACCUMULATOR PROLIX_BAOAB_F64_INTERNAL PROLIX_FFI_NONBONDED PROLIX_FFI_SPME

mkdir -p outputs/water_solver outputs/logs "${UNIT_DIR}"
SCRIPT=scripts/benchmarks/bench_water_solver_old_vs_new.py
NAME="${JOB}"
[[ "${JOB}" == "aggregate" ]] && NAME="result"
OUT="outputs/water_solver/${NAME}.json"

nvidia-smi --query-gpu=name --format=csv,noheader

if [[ "${JOB}" == "smoke" ]]; then
    # Smoke is a gate, not a finding: separate unit directory, smoke=true in the output.
    bth run --tags water-solver-smoke --output-paths "${OUT}" -- \
        uv run --no-sync python "${SCRIPT}" --smoke --stage "${STAGES}" --out "${OUT}" \
        --unit-dir "${UNIT_DIR}/smoke" --job-limit-s 43200
else
    bth run --tags water-solver-prereg --campaign-id "${CAMPAIGN}" --output-paths "${OUT}" -- \
        uv run --no-sync python "${SCRIPT}" --stage "${STAGES}" --out "${OUT}" \
        --unit-dir "${UNIT_DIR}"
fi
