#!/bin/bash
# Spec 261223 FR-3: 1vii frame set with OpenMM 8.3.1 CUDA. PREPARED, NOT SUBMITTED.
# Sidecar: scripts/experiments/emit_nl_1vii_frames.bth.toml (commit it before the run).
# Submit from the repository root:
#   myxcel submit engaging prolix scripts/slurm/emit_nl_1vii_frames.slurm --respect-directives
# A resubmission after preemption resumes from the frames under WORK.
# Afterwards pull nl_1vii_frames.npz and MANIFEST back and commit them.
#
#SBATCH --job-name=nl-1vii-frames
#SBATCH --partition=pi_so3,mit_preemptable
#SBATCH --requeue
#SBATCH --gpus=1
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G

set -euo pipefail

DRIVER="scripts/experiments/emit_nl_1vii_frames.py"
if [[ ! -f "${DRIVER}" ]]; then
    echo "submit from the repository root (not found in $(pwd))" >&2
    exit 2
fi
# shellcheck source=/dev/null
source "scripts/slurm/_bth_env.sh"

# The OpenMM venv has no proxide, so resolve the ff19SB XML in the project environment.
FF19SB="$(uv run --no-sync python -c 'import pathlib, proxide; print(pathlib.Path(proxide.__file__).parent / "assets" / "protein.ff19SB.xml")')"

WORK="${PRLX_LADDER_FRAME_WORK:-outputs/parity_ladder/frames_work}"
OUT="outputs/parity_ladder/emit_frames_${SLURM_JOB_ID:-local}.json"
mkdir -p "${WORK}" "$(dirname "${OUT}")"

bth run \
    ${CAMPAIGN_ID:+--campaign-id "${CAMPAIGN_ID}"} \
    --tags parity-ladder \
    --output-paths "${OUT}" \
    -- uv run --no-sync python "${DRIVER}" \
    --openmm-python "${PWD}/scripts/slurm/openmm_cuda_python.sh" \
    --ff19sb "${FF19SB}" --work "${WORK}" --out "${OUT}"
