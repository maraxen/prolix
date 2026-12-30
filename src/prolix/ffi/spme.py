"""Python wrapper for the CUDA XLA FFI graph-capturable fused SPME kernel."""

from __future__ import annotations

import ctypes
import os
import sys
import sysconfig
import threading
import warnings
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

FFI_SPME_TARGET_NAME: str = "prolix_spme_fused_f32"
_FFI_SPME_INSTANTIATE_SYMBOL: str = "ProlixSpmeFusedInstantiateF32"
_FFI_SPME_EXECUTE_SYMBOL: str = "ProlixSpmeFusedExecuteF32"
_FFI_SPME_RELEASE_CACHES_SYMBOL: str = "ProlixSpmeReleaseCaches"

_SPME_FFI_LOCK = threading.Lock()
_SPME_FFI_STATE: dict[str, Any] = {
    "so_path": None,
    "cdll": None,
    "registered": False,
    "last_error": None,
    "warned": False,
}


def _in_export_context() -> bool:
    """Check ``prolix.export.in_export_context()`` without importing ``prolix.*``."""
    mod = sys.modules.get("prolix.export")
    fn = getattr(mod, "in_export_context", None) if mod is not None else None
    return bool(fn()) if callable(fn) else False


def _find_cuda_ffi_so() -> Path | None:
    """Locate the compiled CUDA FFI shared library alongside this module."""
    pkg_dir = Path(__file__).resolve().parent
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    preferred = pkg_dir / f"_prolix_ffi_cuda{ext_suffix}"
    if preferred.is_file():
        return preferred
    candidates = sorted(pkg_dir.glob("_prolix_ffi_cuda*.so"))
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def ffi_spme_last_error() -> str | None:
    """Return the most recent SPME FFI shared-library load/registration error, if any."""
    err = _SPME_FFI_STATE.get("last_error")
    return str(err) if err is not None else None


def prolix_ffi_release_caches() -> int:
    """Release cached CUDA SPME plans and return the number of plans destroyed.

    Returns 0 when ``_prolix_ffi_cuda*.so`` is not loaded or ``ProlixSpmeReleaseCaches``
    is absent, so CPU-only and non-FFI environments can call this unconditionally.
    """
    lib = _SPME_FFI_STATE.get("cdll")
    if lib is None:
        lib = _load_cuda_ffi_cdll()
    if lib is None:
        return 0
    fn = getattr(lib, _FFI_SPME_RELEASE_CACHES_SYMBOL, None)
    if fn is None:
        return 0
    try:
        fn.argtypes = []
        fn.restype = ctypes.c_int32
        return int(fn())
    except Exception:
        return 0


def _load_cuda_ffi_cdll() -> ctypes.CDLL | None:
    """Lazily load ``_prolix_ffi_cuda*.so`` via ``ctypes.CDLL``, returning None if unavailable."""
    with _SPME_FFI_LOCK:
        so_path = _find_cuda_ffi_so()
        if so_path is None:
            _SPME_FFI_STATE["last_error"] = "Compiled _prolix_ffi_cuda*.so not found"
            return None
        if _SPME_FFI_STATE["cdll"] is not None and _SPME_FFI_STATE["so_path"] == so_path:
            return _SPME_FFI_STATE["cdll"]
        try:
            lib = ctypes.CDLL(str(so_path), mode=ctypes.RTLD_LOCAL)
        except OSError as exc:
            _SPME_FFI_STATE["last_error"] = f"ctypes.CDLL({so_path}) failed: {exc}"
            return None
        _SPME_FFI_STATE["so_path"] = so_path
        _SPME_FFI_STATE["cdll"] = lib
        _SPME_FFI_STATE["last_error"] = None
        return lib


def _ensure_spme_ffi_registered() -> bool:
    """Register the CUDA XLA FFI SPME instantiate/execute handlers once per process."""
    if _SPME_FFI_STATE["registered"]:
        return True
    lib = _load_cuda_ffi_cdll()
    if lib is None:
        return False
    with _SPME_FFI_LOCK:
        if _SPME_FFI_STATE["registered"]:
            return True
        inst_sym = getattr(lib, _FFI_SPME_INSTANTIATE_SYMBOL, None)
        exec_sym = getattr(lib, _FFI_SPME_EXECUTE_SYMBOL, None)
        if inst_sym is None or exec_sym is None:
            missing = (
                _FFI_SPME_INSTANTIATE_SYMBOL if inst_sym is None else _FFI_SPME_EXECUTE_SYMBOL
            )
            _SPME_FFI_STATE["last_error"] = (
                f"Missing symbol {missing!r} in {_SPME_FFI_STATE['so_path']}"
            )
            return False
        try:
            jax.ffi.register_ffi_target(
                FFI_SPME_TARGET_NAME,
                {
                    "instantiate": jax.ffi.pycapsule(inst_sym),
                    "execute": jax.ffi.pycapsule(exec_sym),
                },
                platform="CUDA",
                api_version=1,
            )
        except Exception as exc:
            _SPME_FFI_STATE["last_error"] = f"jax.ffi.register_ffi_target failed: {exc}"
            return False
        _SPME_FFI_STATE["registered"] = True
        _SPME_FFI_STATE["last_error"] = None
        return True


def ffi_spme_enabled() -> bool:
    """Return True when opt-in ``PROLIX_FFI_SPME`` dispatch is enabled."""
    raw = os.environ.get("PROLIX_FFI_SPME", "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def ffi_spme_available() -> bool:
    """Return True when running on CUDA GPU outside export context with the SPME FFI .so loaded."""
    if sys.platform != "linux" or _in_export_context():
        return False
    try:
        if jax.default_backend() != "gpu":
            return False
    except Exception:
        return False
    ok = _ensure_spme_ffi_registered()
    if (not ok) and ffi_spme_enabled() and (not _SPME_FFI_STATE["warned"]):
        _SPME_FFI_STATE["warned"] = True
        warnings.warn(
            f"PROLIX_FFI_SPME is enabled on GPU, but FFI failed to load "
            f"({ffi_spme_last_error()}); falling back to Pallas/JAX.",
            RuntimeWarning,
            stacklevel=2,
        )
    return ok


def can_use_ffi_spme(
    *,
    interpret: bool = False,
    in_export: bool = False,
    dtype: Any = jnp.float32,
    is_triclinic: bool = False,
    order: int = 4,
    backend: str = "auto",
) -> bool:
    """Return True when SPME FFI dispatch is enabled, available, and supports the requested mode."""
    if backend in ("pallas", "jax"):
        return False
    if backend not in ("auto", "cuda_ffi"):
        raise ValueError(f"Unsupported FFI backend value: {backend!r}")
    if (
        interpret
        or in_export
        or _in_export_context()
        or jnp.dtype(dtype) != jnp.float32
        or is_triclinic
    ):
        return False
    if int(order) not in (3, 4):
        # The CUDA FFI kernel has no order-5 stencil. Say so when the caller would otherwise have
        # used it; the Pallas kernels then run the same order.
        if backend == "cuda_ffi" or ffi_spme_enabled():
            warnings.warn(
                f"CUDA FFI SPME does not support pme_order={int(order)}; using the Pallas SPME "
                "kernels at the same order.",
                RuntimeWarning,
                stacklevel=2,
            )
        return False
    if backend == "auto" and not ffi_spme_enabled():
        return False
    return ffi_spme_available()


def require_ffi_spme(
    *,
    interpret: bool = False,
    in_export: bool = False,
    dtype: Any = jnp.float32,
    is_triclinic: bool = False,
    order: int = 4,
) -> None:
    """Validate preconditions and runtime availability for pinned ``backend='cuda_ffi'`` SPME dispatch."""
    reasons: list[str] = []
    if interpret:
        reasons.append("pallas_interpret=True")
    if in_export or _in_export_context():
        reasons.append("StableHLO export_context()")
    if jnp.dtype(dtype) != jnp.float32:
        reasons.append(f"force_dtype={jnp.dtype(dtype)} (expected float32)")
    if is_triclinic:
        reasons.append("is_triclinic=True")
    if int(order) not in (3, 4):
        reasons.append(f"pme_order={int(order)} (expected 3 or 4)")
    if reasons:
        raise ValueError(
            "backend='cuda_ffi' cannot run SPME for configuration: " + ", ".join(reasons)
        )
    if sys.platform != "linux":
        raise RuntimeError(f"backend='cuda_ffi' requires Linux, got platform={sys.platform!r}")
    try:
        dev_backend = jax.default_backend()
    except Exception as exc:
        raise RuntimeError(f"backend='cuda_ffi' failed querying JAX backend: {exc}") from exc
    if dev_backend != "gpu":
        raise RuntimeError(f"backend='cuda_ffi' requires a GPU backend, got {dev_backend!r}")
    if not _ensure_spme_ffi_registered():
        raise RuntimeError(
            f"backend='cuda_ffi' requested, but SPME FFI shared library failed to load: {ffi_spme_last_error()}"
        )


def ffi_spme_fused_f32(  # noqa: PLR0913
    px_m: jax.Array,
    py_m: jax.Array,
    pz_m: jax.Array,
    q_m: jax.Array,
    mask_m: jax.Array,
    box_flat: jax.Array,
    G_grid: jax.Array,
    fx_in: jax.Array,
    fy_in: jax.Array,
    fz_in: jax.Array,
    *,
    B: int,
    n_act_pad: int,
    grid_dims: tuple[int, int, int],
    order: int = 4,
    s_q: int | None = None,
    s_msk: int | None = None,
    s_box: int = 3,
    coulomb_constant: float = 332.06371329919216,
    compute_energy: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Invoke the CUDA XLA FFI graph-capturable fused SPME kernel."""
    if int(order) not in (3, 4):
        raise ValueError(f"ffi_spme_fused_f32 supports order in (3, 4), got {order}")
    if not ffi_spme_available():
        raise RuntimeError(
            "Prolix CUDA FFI SPME library is not available. "
            "Build with `scripts/build_ffi_cuda.py` or `setup.py build_ext --inplace` in a CUDA environment."
        )

    kx, ky, kz = (int(grid_dims[0]), int(grid_dims[1]), int(grid_dims[2]))
    kz_r = kz // 2 + 1
    g_plane = kx * ky * kz_r

    q_arr = jnp.asarray(q_m, dtype=jnp.float32)
    mask_arr = jnp.asarray(mask_m, dtype=jnp.int32)
    box_arr = jnp.asarray(box_flat, dtype=jnp.float32)
    g_arr = jnp.asarray(G_grid, dtype=jnp.float32)

    if s_q is None:
        eff_s_q = n_act_pad if (B > 1 and int(q_arr.size) >= B * n_act_pad) else 0
    else:
        eff_s_q = int(s_q)

    if s_msk is None:
        eff_s_msk = n_act_pad if (B > 1 and int(mask_arr.size) >= B * n_act_pad) else 0
    else:
        eff_s_msk = int(s_msk)

    eff_s_box = 0 if (B > 1 and int(s_box) == 3 and int(box_arr.size) == 3) else int(s_box)

    if g_arr.ndim == 4:
        if g_arr.shape[0] == B and B > 1:
            eff_s_g = g_plane
        elif g_arr.shape[0] == 1:
            eff_s_g = 0
        else:
            raise ValueError(f"G_grid batch dim {g_arr.shape[0]} incompatible with B={B}")
    elif g_arr.ndim == 3:
        eff_s_g = 0
    else:
        eff_s_g = g_plane if (B > 1 and int(g_arr.size) >= B * g_plane) else 0

    out_shapes = (
        jax.ShapeDtypeStruct((B,), jnp.float32),
        jax.ShapeDtypeStruct((B * n_act_pad,), jnp.float32),
        jax.ShapeDtypeStruct((B * n_act_pad,), jnp.float32),
        jax.ShapeDtypeStruct((B * n_act_pad,), jnp.float32),
    )
    res = jax.ffi.ffi_call(
        FFI_SPME_TARGET_NAME,
        out_shapes,
        vmap_method="sequential",
        input_output_aliases={7: 1, 8: 2, 9: 3},
    )(
        jnp.asarray(px_m, dtype=jnp.float32).reshape(-1),
        jnp.asarray(py_m, dtype=jnp.float32).reshape(-1),
        jnp.asarray(pz_m, dtype=jnp.float32).reshape(-1),
        q_arr.reshape(-1),
        mask_arr.reshape(-1),
        box_arr.reshape(-1),
        g_arr.reshape(-1),
        jnp.asarray(fx_in, dtype=jnp.float32).reshape(-1),
        jnp.asarray(fy_in, dtype=jnp.float32).reshape(-1),
        jnp.asarray(fz_in, dtype=jnp.float32).reshape(-1),
        B=np.int32(B),
        n_act_pad=np.int32(n_act_pad),
        kx=np.int32(kx),
        ky=np.int32(ky),
        kz=np.int32(kz),
        order=np.int32(order),
        s_q=np.int32(eff_s_q),
        s_msk=np.int32(eff_s_msk),
        s_box=np.int32(eff_s_box),
        s_g=np.int32(eff_s_g),
        coulomb_constant=np.float32(coulomb_constant),
        compute_energy=np.int32(1 if compute_energy else 0),
    )
    e_out, fx_out, fy_out, fz_out = res
    return e_out, fx_out, fy_out, fz_out
