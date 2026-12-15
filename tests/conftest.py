"""Root pytest hooks for CI memory hygiene across sharded JAX test suites."""

from __future__ import annotations

import gc
import os
import sys

import pytest


def _clear_jax_caches_enabled() -> bool:
    return os.environ.get("PROLIX_CI_CLEAR_JAX_CACHES", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


@pytest.fixture(scope="module", autouse=True)
def _ci_clear_jax_caches_after_module():
    """Release JAX in-memory compilation caches between modules when enabled in CI."""
    yield
    if not _clear_jax_caches_enabled():
        return
    jax_mod = sys.modules.get("jax")
    if jax_mod is not None and hasattr(jax_mod, "clear_caches"):
        jax_mod.clear_caches()
    gc.collect()
