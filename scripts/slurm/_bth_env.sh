# Source from SLURM scripts wanting bath provenance tracking:
#   source "${SCRIPT_DIR}/_bth_env.sh"
# Expects: repository root as CWD (sbatch from repo root).
#
# Wraps the project's existing _common_env.sh (which sets up
# PROLIX_ROOT, LOG_ROOT, etc.) and adds the bath provenance env.
# bath auto-detects project_slug from .bth.toml; no env override needed
# unless running outside the project root.

# shellcheck source=_common_env.sh
source "$(dirname "${BASH_SOURCE[0]}")/_common_env.sh"

# bath conventions
export BTH_PROJECT_SLUG="${BTH_PROJECT_SLUG:-prolix}"
# Ensure user-installed `bth` (`uv tool install bathos`) is on PATH even under
# minimal non-login sbatch shells where ~/.bashrc is not sourced.
for _bth_dir in "${HOME}/.local/bin" "${HOME}/.local/share/uv/tools/bathos/bin"; do
    if [[ -d "${_bth_dir}" ]]; then
        case ":${PATH}:" in
            *":${_bth_dir}:"*) ;;
            *) export PATH="${_bth_dir}:${PATH}" ;;
        esac
    fi
done
unset _bth_dir
# SLURM_JOB_ID auto-captured by `bth run`.
#
# Do NOT pin BTH_CATALOG_DIR here. Since the bathos run-log cut-over (Engaging
# 2026-10-17), `bth run` appends to the project-local log (.bth/log/) of the
# project named by .bth.toml's [project] id. A per-project catalog dir never gets
# a cutover marker, so runs written there stay legacy-mode and are invisible to
# the run log (bathos 0.13.0a5 "foreign catalog" split brain). The old pin's
# ~/projects/prolix/.bth/catalog holds 21 pre-cut-over runs, all already in the
# run log. Pull cluster runs home with `bth sync engaging --pull`.

# Engaging W0-SLURM-HYGIENE: enforce single-GPU visibility & reproducible XLA_FLAGS.
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"
fi

_CMDBUF_FLAG="--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUDNN,CUSTOM_CALL,WHILE"
case " ${XLA_FLAGS:-} " in
    *"--xla_gpu_enable_command_buffer="*) ;;
    *) export XLA_FLAGS="${XLA_FLAGS:+${XLA_FLAGS} }${_CMDBUF_FLAG}" ;;
esac
unset _CMDBUF_FLAG

if command -v nvidia-smi >/dev/null 2>&1; then
    _GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)"
    case "${_GPU_NAME}" in
        *"PRO 6000"*|*"Blackwell"*|*"B200"*|*"B100"*)
            case " ${XLA_FLAGS:-} " in
                *"--xla_gpu_shard_autotuning="*) ;;
                *) export XLA_FLAGS="${XLA_FLAGS:+${XLA_FLAGS} }--xla_gpu_shard_autotuning=false" ;;
            esac
            ;;
    esac
    unset _GPU_NAME
fi
