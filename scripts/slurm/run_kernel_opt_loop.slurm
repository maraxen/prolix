#!/bin/bash
#SBATCH --job-name=prolix_kernel_opt_loop
#SBATCH --partition=mit_preemptable
#SBATCH --nice=5000
#SBATCH --gres=gpu:h200:1
#SBATCH --time=01:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=outputs/logs/slurm/%j.kernel_opt_loop.out
#SBATCH --error=outputs/logs/slurm/%j.kernel_opt_loop.err

# Closed-loop GPU kernel optimization harness (controls / baseline / compare).
# Submit via myxcel from the target checkout, e.g.:
#   BTH_CAMPAIGN_ID="<campaign-id>" PROBE_MODE=baseline \
#     myxcel submit-job engaging prolix gpu \
#     "PROBE_MODE=baseline bash scripts/slurm/run_kernel_opt_loop.slurm"

set -euo pipefail

_locate_root() {
    local cand
    for cand in \
        "${PWD}" \
        "${SLURM_SUBMIT_DIR:-}" \
        "${HOME}/projects/prolix"
    do
        if [[ -n "${cand}" && -f "${cand}/scripts/slurm/_bth_env.sh" ]]; then
            echo "${cand}"
            return 0
        fi
    done
    return 1
}

_PROJ="$(_locate_root)" || {
    echo "ERROR: cannot locate prolix root (PWD=${PWD} SUBMIT_DIR=${SLURM_SUBMIT_DIR:-unset})" >&2
    exit 1
}
cd "${_PROJ}"

# Sources _common_env.sh -> _uv_env.sh (prolix_uv_sync) and sets BTH_PROJECT_SLUG
# without pinning BTH_CATALOG_DIR.
source "scripts/slurm/_bth_env.sh"

export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-/tmp/prolix_jax_cache_${SLURM_JOB_ID:-local}}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/prolix_triton_cache_${SLURM_JOB_ID:-local}}"
mkdir -p "${JAX_COMPILATION_CACHE_DIR}" "${TRITON_CACHE_DIR}"

# Expose ptxas from nvidia-cuda-nvcc-cu12 (PEP 420 namespace package whose __file__ is None)
if ! command -v ptxas >/dev/null 2>&1; then
    _NVCC_BIN="$(uv run python -c 'import importlib.util, pathlib; spec = importlib.util.find_spec("nvidia.cuda_nvcc"); paths = list(spec.submodule_search_locations or []) if spec else []; hits = [str(pathlib.Path(p) / "bin") for p in paths if (pathlib.Path(p) / "bin" / "ptxas").is_file()]; print(hits[0] if hits else "")' 2>/dev/null || true)"
    if [[ -n "${_NVCC_BIN}" ]]; then
        export PATH="${_NVCC_BIN}:${PATH}"
        export CUDA_HOME="${CUDA_HOME:-$(dirname "${_NVCC_BIN}")}"
    fi
fi

if [[ -z "${PROLIX_GIT_SHA:-}" && -f "${_PROJ}/.git_sha" ]]; then
    PROLIX_GIT_SHA="$(head -1 "${_PROJ}/.git_sha" | tr -d '[:space:]')"
    export PROLIX_GIT_SHA
fi
if [[ -n "${PROLIX_GIT_SHA:-}" ]]; then
    export XTRAX_GIT_SHA="${PROLIX_GIT_SHA}"
elif git -C "${_PROJ}" rev-parse HEAD >/dev/null 2>&1; then
    _SHA="$(git -C "${_PROJ}" rev-parse HEAD)"
    if [[ -n "$(git -C "${_PROJ}" status --porcelain 2>/dev/null || true)" ]]; then
        _SHA="${_SHA}-dirty"
    fi
    export PROLIX_GIT_SHA="${_SHA}"
    export XTRAX_GIT_SHA="${_SHA}"
fi

PROBE_MODE="${PROBE_MODE:-baseline}"
OUT_JSON="${OUT_JSON:-outputs/profiling/summary_${PROBE_MODE}_${SLURM_JOB_ID:-local}.json}"
OUT_DIR="${OUT_DIR:-outputs/profiling/baselines}"
DIAG_DIR="${DIAG_DIR:-outputs/profiling/diagnostics}"
REJECTED_DIR="${REJECTED_DIR:-outputs/profiling/rejected}"
TELEMETRY_LOG_DIR="${TELEMETRY_LOG_DIR:-outputs/profiling/telemetry}"
RATCHET_POINTER="${RATCHET_POINTER:-}"
KERNELS="${KERNELS:-all}"
PRECISIONS="${PRECISIONS:-single,mixed}"
BATCH_SIZES="${BATCH_SIZES:-1,16}"
N_STEADY="${N_STEADY:-3}"
N_WALL="${N_WALL:-5}"
MICRO_N_WALL="${MICRO_N_WALL:-15}"
GPU_TAG="${GPU_TAG:-auto}"

mkdir -p \
    "$(dirname "${OUT_JSON}")" \
    "${OUT_DIR}" \
    "${DIAG_DIR}" \
    "${REJECTED_DIR}" \
    "${TELEMETRY_LOG_DIR}" \
    outputs/logs/slurm

echo "=== Prolix kernel-opt-loop (${PROBE_MODE}) ==="
echo "Host: $(hostname)  Job: ${SLURM_JOB_ID:-local}  CWD: ${_PROJ}"
echo "PROLIX_GIT_SHA=${PROLIX_GIT_SHA:-unset}  XTRAX_GIT_SHA=${XTRAX_GIT_SHA:-unset}"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -1)"
echo "PTXAS: $(command -v ptxas || echo unset)"
echo "Date: $(date -Is)"

CMD=(
    uv run python scripts/benchmarks/run_kernel_opt_probe.py
    --mode "${PROBE_MODE}"
    --kernels "${KERNELS}"
    --precisions "${PRECISIONS}"
    --batch-sizes "${BATCH_SIZES}"
    --n-steady "${N_STEADY}"
    --n-wall "${N_WALL}"
    --micro-n-wall "${MICRO_N_WALL}"
    --gpu-tag "${GPU_TAG}"
    --out "${OUT_JSON}"
    --out-dir "${OUT_DIR}"
    --diag-dir "${DIAG_DIR}"
    --rejected-dir "${REJECTED_DIR}"
    --telemetry-log-dir "${TELEMETRY_LOG_DIR}"
)

if [[ -n "${RATCHET_POINTER}" ]]; then
    CMD+=(--ratchet-pointer "${RATCHET_POINTER}")
fi

if [[ -n "${SYSTEMS:-}" ]]; then
    CMD+=(--systems "${SYSTEMS}")
fi
if [[ -n "${SMOKE_KERNEL:-}" ]]; then
    CMD+=(--smoke-kernel "${SMOKE_KERNEL}")
fi
if [[ -n "${BASELINE_JSON:-}" ]]; then
    CMD+=(--baseline "${BASELINE_JSON}")
fi
if [[ -n "${CANDIDATE_JSON:-}" ]]; then
    CMD+=(--candidate "${CANDIDATE_JSON}")
fi
if [[ -n "${FROM_TRIAGE_PROBE:-}" ]]; then
    CMD+=(--from-triage-probe "${FROM_TRIAGE_PROBE}")
fi
if [[ -n "${TRIAGE_CATEGORY:-}" ]]; then
    CMD+=(--triage-category "${TRIAGE_CATEGORY}")
fi
if [[ "${ALLOW_DIRTY:-0}" == "1" ]]; then
    CMD+=(--allow-dirty)
fi
if [[ "${CPU_SMOKE:-0}" == "1" ]]; then
    CMD+=(--cpu-smoke)
fi
if [[ "$#" -gt 0 ]]; then
    CMD+=("$@")
fi

bth run \
    --tags "${BTH_TAGS:-kernel-opt-loop}" \
    --campaign-id "${BTH_CAMPAIGN_ID:?BTH_CAMPAIGN_ID is required}" \
    --output-paths "${OUT_JSON}" \
    -- "${CMD[@]}"
