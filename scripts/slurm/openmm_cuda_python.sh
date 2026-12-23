#!/bin/bash
# Run a Python with OpenMM CUDA. Sets the CUDA module and library paths for this process only, so
# they never reach the JAX/Prolix processes of the same job.
# Interpreter: PROLIX_OPENMM_PYTHON, else a pip venv with openmm[cuda12]==8.3.1 (decision D-09;
# the plain PyPI openmm wheel has no libOpenMMCUDA, the cuda12 extra adds it).
set -euo pipefail

PY="${PROLIX_OPENMM_PYTHON:-/orcd/pool/007/maarxaru/envs/openmm-cuda-8.3.1/bin/python}"
if [[ ! -x "${PY}" ]]; then
    echo "ERROR: OpenMM CUDA interpreter missing: ${PY}" >&2
    exit 1
fi
ENV_DIR="$(dirname "$(dirname "${PY}")")"

module load cuda/12.9.1 >/dev/null 2>&1 || true
# Only a conda-style env has lib/plugins; a pip install finds its own plugins.
if [[ -d "${ENV_DIR}/lib/plugins" ]]; then
    export OPENMM_PLUGIN_DIR="${ENV_DIR}/lib/plugins"
    export LD_LIBRARY_PATH="${ENV_DIR}/lib${CUDA_HOME:+:${CUDA_HOME}/lib64}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
unset PYTHONPATH

exec "${PY}" "$@"
