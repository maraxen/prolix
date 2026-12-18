"""Fast unit tests for CUDA FFI SPME cache hygiene (LRU cap + release hook)."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import pytest

import prolix.ffi as ffi_pkg
from prolix.ffi import prolix_ffi_release_caches as prolix_ffi_release_caches_pkg
from prolix.ffi import spme as spme_mod

pytestmark = pytest.mark.fast

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SPME_CUDA_CU = _REPO_ROOT / "src" / "prolix" / "ffi" / "spme_cuda.cu"


class _FakeReleaseFn:
    """ctypes-like callable that records argtypes/restype assignment and invocation."""

    def __init__(self, ret: int = 3) -> None:
        self.argtypes: list[Any] | None = None
        self.restype: Any = None
        self.calls = 0
        self._ret = ret

    def __call__(self) -> int:
        self.calls += 1
        return self._ret


class _FakeCdll:
    def __init__(self, fn: _FakeReleaseFn | None) -> None:
        if fn is not None:
            self.ProlixSpmeReleaseCaches = fn


def test_prolix_ffi_release_caches_exported() -> None:
    """prolix.ffi and prolix.ffi.spme both export prolix_ffi_release_caches."""
    assert callable(spme_mod.prolix_ffi_release_caches)
    assert callable(prolix_ffi_release_caches_pkg)
    assert prolix_ffi_release_caches_pkg is spme_mod.prolix_ffi_release_caches
    assert "prolix_ffi_release_caches" in ffi_pkg.__all__


def test_release_caches_noop_when_so_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    """Return 0 when the CUDA FFI shared library cannot be loaded."""
    monkeypatch.setattr(spme_mod, "_SPME_FFI_STATE", {**spme_mod._SPME_FFI_STATE, "cdll": None})
    monkeypatch.setattr(spme_mod, "_load_cuda_ffi_cdll", lambda: None)
    assert spme_mod.prolix_ffi_release_caches() == 0


def test_release_caches_noop_when_symbol_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    """Return 0 when the loaded library does not export ProlixSpmeReleaseCaches."""
    monkeypatch.setattr(
        spme_mod,
        "_SPME_FFI_STATE",
        {**spme_mod._SPME_FFI_STATE, "cdll": _FakeCdll(None)},
    )
    assert spme_mod.prolix_ffi_release_caches() == 0


def test_release_caches_ctypes_dispatch_when_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    """Invoke ProlixSpmeReleaseCaches via ctypes when the symbol is present."""
    fake_fn = _FakeReleaseFn(ret=7)
    monkeypatch.setattr(
        spme_mod,
        "_SPME_FFI_STATE",
        {**spme_mod._SPME_FFI_STATE, "cdll": _FakeCdll(fake_fn)},
    )
    assert spme_mod.prolix_ffi_release_caches() == 7
    assert fake_fn.calls == 1
    assert fake_fn.argtypes == []
    assert fake_fn.restype is ctypes.c_int32


def test_spme_cuda_source_lru_cap_and_release_export() -> None:
    """spme_cuda.cu bounds CachedSpmePlan to 4/device and exports ProlixSpmeReleaseCaches."""
    src = _SPME_CUDA_CU.read_text(encoding="utf-8")
    assert "kMaxSpmePlansPerDevice = 4" in src
    assert "EvictLruSpmePlanForDeviceLocked" in src
    assert "EvictSpmePlansToCapLocked" in src
    assert "TouchSpmePlanLocked" in src
    assert "last_used" in src
    assert 'extern "C" int32_t ProlixSpmeReleaseCaches(void)' in src
    assert 'extern "C" int32_t ProlixSpmeCacheSize(int32_t device_ordinal)' in src
    assert "cufft.destroy(plan->r2c_plan)" in src
    assert "cufft.destroy(plan->c2r_plan)" in src
    assert "cudaFree(plan->work_area)" in src
    assert "cudaFree(plan->mesh_buf)" in src
    assert "cudaFree(plan->qhat_buf)" in src
    assert "cudaSetDevice" in src
