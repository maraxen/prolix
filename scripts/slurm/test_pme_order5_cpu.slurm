#!/bin/bash
# CPU run of the PME order-5 and neighbouring tests (GPU-only tests are skipped here; the GPU job is
# scripts/slurm/validate_pme_order5.slurm).
#SBATCH --job-name=pme-order5-cpu
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --requeue
#SBATCH --nice=10000
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G

set -uo pipefail

: "${UV_PROJECT_ENVIRONMENT:?set UV_PROJECT_ENVIRONMENT to the lock-keyed venv}"
export PYTHONPATH="src:."
export JAX_PLATFORMS=cpu
export PYTHONUNBUFFERED=1
# TESTS narrows the run (space-separated paths).
TESTS="${TESTS:-tests/physics/test_pme_order5.py \
tests/physics/test_c2ospline3_spme.py \
tests/physics/test_pme.py \
tests/test_pme.py \
tests/physics/test_lever4_soa_wiring.py \
tests/test_export_roundtrip.py \
tests/test_stablehlo_export_guardrails.py \
tests/test_redsox_openmm_knob_governance.py \
tests/governance \
tests/physics/test_v37_lj_pme.py \
tests/test_pallas_ragged_queue.py \
tests/test_import_architecture.py}"

# Paths may be joined with ":" so that --export can pass several.
TESTS="${TESTS//:/ }"
# shellcheck disable=SC2086
uv run --no-sync python -m pytest -p no:cacheprovider -v -o addopts="" -rfs --durations=15 ${TESTS}
