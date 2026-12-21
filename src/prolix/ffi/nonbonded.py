"""Python wrapper for the CUDA XLA FFI 1-atom-per-lane warp-shuffle nonbonded kernel."""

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

FFI_TARGET_NAME: str = "prolix_warp_nonbonded_fwd_f32"
_FFI_SYMBOL_NAME: str = "ProlixWarpNonbondedFwdF32"

ELEC_MODE_EWALD: int = 0
ELEC_MODE_PROLATE_P1: int = 1
ELEC_MODE_RF: int = 2
ELEC_MODE_COULOMB: int = 3

FLAG_COMPUTE_ENERGY: int = 1 << 0
FLAG_UNIT_LAM: int = 1 << 1
FLAG_INCLUDE_EXCL_ERF: int = 1 << 2
FLAG_IS_GEOM: int = 1 << 3
FLAG_IS_TRICLINIC: int = 1 << 4
FLAG_HAS_CHUNK_MASK: int = 1 << 5
FLAG_HAS_LJPME: int = 1 << 6
FLAG_INC_LJPME_EX: int = 1 << 7

# pair_chunk_mask bit layout: bits 0..3 = 8-atom j-quarter active flags, bit 4 = any exclusion,
# bit 5 = pair has LJ (both tiles contain at least one epsilon>0 atom).
CHUNK_MASK_QUARTER_BITS: int = 0xF
CHUNK_MASK_HAS_EXCL: int = 1 << 4
CHUNK_MASK_HAS_LJ: int = 1 << 5

_FFI_LOCK = threading.Lock()
_FFI_STATE: dict[str, Any] = {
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


def ffi_last_error() -> str | None:
    """Return the most recent FFI shared-library load/registration error, if any."""
    err = _FFI_STATE.get("last_error")
    return str(err) if err is not None else None


def _load_cuda_ffi_cdll() -> ctypes.CDLL | None:
    """Lazily load ``_prolix_ffi_cuda*.so`` via ``ctypes.CDLL``, returning None if unavailable."""
    with _FFI_LOCK:
        so_path = _find_cuda_ffi_so()
        if so_path is None:
            _FFI_STATE["last_error"] = "Compiled _prolix_ffi_cuda*.so not found"
            return None
        if _FFI_STATE["cdll"] is not None and _FFI_STATE["so_path"] == so_path:
            return _FFI_STATE["cdll"]
        try:
            lib = ctypes.CDLL(str(so_path), mode=ctypes.RTLD_LOCAL)
        except OSError as exc:
            _FFI_STATE["last_error"] = f"ctypes.CDLL({so_path}) failed: {exc}"
            return None
        _FFI_STATE["so_path"] = so_path
        _FFI_STATE["cdll"] = lib
        _FFI_STATE["last_error"] = None
        return lib


def _ensure_ffi_registered() -> bool:
    """Register the CUDA XLA FFI handler symbol once per process."""
    if _FFI_STATE["registered"]:
        return True
    lib = _load_cuda_ffi_cdll()
    if lib is None:
        return False
    with _FFI_LOCK:
        if _FFI_STATE["registered"]:
            return True
        sym = getattr(lib, _FFI_SYMBOL_NAME, None)
        if sym is None:
            _FFI_STATE["last_error"] = f"Missing symbol {_FFI_SYMBOL_NAME!r} in {_FFI_STATE['so_path']}"
            return False
        try:
            jax.ffi.register_ffi_target(
                FFI_TARGET_NAME,
                jax.ffi.pycapsule(sym),
                platform="CUDA",
                api_version=1,
            )
        except Exception as exc:
            _FFI_STATE["last_error"] = f"jax.ffi.register_ffi_target failed: {exc}"
            return False
        _FFI_STATE["registered"] = True
        _FFI_STATE["last_error"] = None
        return True


def ffi_enabled() -> bool:
    """Return True when opt-in ``PROLIX_FFI_NONBONDED`` dispatch is enabled."""
    raw = os.environ.get("PROLIX_FFI_NONBONDED", "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def ffi_available() -> bool:
    """Return True when running on CUDA GPU outside export context with the FFI .so loaded."""
    if sys.platform != "linux" or _in_export_context():
        return False
    try:
        if jax.default_backend() != "gpu":
            return False
    except Exception:
        return False
    ok = _ensure_ffi_registered()
    if (not ok) and ffi_enabled() and (not _FFI_STATE["warned"]):
        _FFI_STATE["warned"] = True
        warnings.warn(
            f"PROLIX_FFI_NONBONDED is enabled on GPU, but FFI failed to load "
            f"({ffi_last_error()}); falling back to Pallas.",
            RuntimeWarning,
            stacklevel=2,
        )
    return ok


def can_use_ffi_nonbonded(
    *,
    interpret: bool = False,
    in_export: bool = False,
    det_f: bool = False,
    dtype: Any = jnp.float32,
    is_triclinic: bool = False,
    unit_lam: bool = False,
    has_ljpme: bool = False,
    lj_switch_width: float = 0.0,
    elec_mode: int = ELEC_MODE_EWALD,
    backend: str = "auto",
) -> bool:
    """Return True when FFI dispatch is enabled, available, and supports the requested Phase 1 mode."""
    if backend in ("pallas", "jax"):
        return False
    if backend not in ("auto", "cuda_ffi"):
        raise ValueError(f"Unsupported FFI backend value: {backend!r}")
    if (
        interpret
        or in_export
        or _in_export_context()
        or det_f
        or jnp.dtype(dtype) != jnp.float32
        or is_triclinic
        or (not unit_lam)
        or has_ljpme
        or float(lj_switch_width) > 0.0
        or elec_mode
        not in (
            ELEC_MODE_EWALD,
            ELEC_MODE_PROLATE_P1,
            ELEC_MODE_RF,
            ELEC_MODE_COULOMB,
        )
    ):
        return False
    if backend == "auto" and not ffi_enabled():
        return False
    return ffi_available()


def require_ffi_nonbonded(
    *,
    interpret: bool = False,
    in_export: bool = False,
    det_f: bool = False,
    dtype: Any = jnp.float32,
    is_triclinic: bool = False,
    unit_lam: bool = False,
    has_ljpme: bool = False,
    lj_switch_width: float = 0.0,
    elec_mode: int = ELEC_MODE_EWALD,
) -> None:
    """Validate preconditions and runtime availability for pinned ``backend='cuda_ffi'`` nonbonded dispatch."""
    reasons: list[str] = []
    if interpret:
        reasons.append("pallas_interpret=True")
    if in_export or _in_export_context():
        reasons.append("StableHLO export_context()")
    if det_f:
        reasons.append("deterministic_forces=True")
    if jnp.dtype(dtype) != jnp.float32:
        reasons.append(f"force_dtype={jnp.dtype(dtype)} (expected float32)")
    if is_triclinic:
        reasons.append("is_triclinic=True")
    if not unit_lam:
        reasons.append("non-unit alchemical lambda")
    if has_ljpme:
        reasons.append("use_lj_pme=True")
    if float(lj_switch_width) > 0.0:
        reasons.append(f"lj_switch_width={float(lj_switch_width)} > 0")
    if elec_mode not in (
        ELEC_MODE_EWALD,
        ELEC_MODE_PROLATE_P1,
        ELEC_MODE_RF,
        ELEC_MODE_COULOMB,
    ):
        reasons.append(f"unsupported elec_mode={elec_mode}")
    if reasons:
        raise ValueError(
            "backend='cuda_ffi' cannot run nonbonded tile pairs for configuration: "
            + ", ".join(reasons)
        )
    if sys.platform != "linux":
        raise RuntimeError(f"backend='cuda_ffi' requires Linux, got platform={sys.platform!r}")
    try:
        dev_backend = jax.default_backend()
    except Exception as exc:
        raise RuntimeError(f"backend='cuda_ffi' failed querying JAX backend: {exc}") from exc
    if dev_backend != "gpu":
        raise RuntimeError(f"backend='cuda_ffi' requires a GPU backend, got {dev_backend!r}")
    if not _ensure_ffi_registered():
        raise RuntimeError(
            f"backend='cuda_ffi' requested, but FFI shared library failed to load: {ffi_last_error()}"
        )


def ffi_nonbonded_tile_pairs_fwd(  # noqa: PLR0913
    px_m: jax.Array,
    py_m: jax.Array,
    pz_m: jax.Array,
    q_m: jax.Array,
    sig_eff_m: jax.Array,
    sq_eps_m: jax.Array,
    mask_m: jax.Array,
    tp_i_flat: jax.Array,
    tp_j_flat: jax.Array,
    ef_flat: jax.Array,
    e14_flat: jax.Array,
    n_valid_flat: jax.Array,
    box_flat: jax.Array,
    lam_flat: jax.Array,
    cmask_flat: jax.Array,
    *,
    B: int,
    n_act_pad: int,
    n_act_blocks: int,
    max_pairs: int,
    tp_group: int,
    s_q: int,
    s_sig: int,
    s_eps: int,
    s_msk: int,
    s_box: int,
    s_lam: int,
    elec_mode: int,
    flags: int,
    pme_alpha: float,
    cutoff: float,
    coulomb_constant: float,
    lj_switch_width: float,
    softcore_alpha: float,
    softcore_exponent: int,
    lj_pme_alpha: float,
    scale_14_vdw: float,
    scale_14_elec: float,
    k_rf: float,
    c_rf: float,
    cutoff_elec: float | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Invoke the CUDA XLA FFI warp-shuffle 32x32 nonbonded forward kernel."""
    if not ffi_available():
        raise RuntimeError(
            "Prolix CUDA FFI nonbonded library is not available. "
            "Build with `setup.py build_ext --inplace` in a CUDA environment."
        )

    out_shapes = (
        jax.ShapeDtypeStruct((B,), jnp.float32),
        jax.ShapeDtypeStruct((B * n_act_pad,), jnp.float32),
        jax.ShapeDtypeStruct((B * n_act_pad,), jnp.float32),
        jax.ShapeDtypeStruct((B * n_act_pad,), jnp.float32),
    )
    res = jax.ffi.ffi_call(
        FFI_TARGET_NAME,
        out_shapes,
        vmap_method="sequential",
    )(
        jnp.asarray(px_m, dtype=jnp.float32).reshape(-1),
        jnp.asarray(py_m, dtype=jnp.float32).reshape(-1),
        jnp.asarray(pz_m, dtype=jnp.float32).reshape(-1),
        jnp.asarray(q_m, dtype=jnp.float32).reshape(-1),
        jnp.asarray(sig_eff_m, dtype=jnp.float32).reshape(-1),
        jnp.asarray(sq_eps_m, dtype=jnp.float32).reshape(-1),
        jnp.asarray(mask_m, dtype=jnp.int32).reshape(-1),
        jnp.asarray(tp_i_flat, dtype=jnp.int32).reshape(-1),
        jnp.asarray(tp_j_flat, dtype=jnp.int32).reshape(-1),
        jnp.asarray(ef_flat, dtype=jnp.int32).reshape(-1),
        jnp.asarray(e14_flat, dtype=jnp.int32).reshape(-1),
        jnp.asarray(n_valid_flat, dtype=jnp.int32).reshape(-1),
        jnp.asarray(box_flat, dtype=jnp.float32).reshape(-1),
        jnp.asarray(lam_flat, dtype=jnp.float32).reshape(-1),
        jnp.asarray(cmask_flat, dtype=jnp.int32).reshape(-1),
        B=np.int32(B),
        n_act_pad=np.int32(n_act_pad),
        n_act_blocks=np.int32(n_act_blocks),
        max_pairs=np.int32(max_pairs),
        tp_group=np.int32(tp_group),
        s_q=np.int32(s_q),
        s_sig=np.int32(s_sig),
        s_eps=np.int32(s_eps),
        s_msk=np.int32(s_msk),
        s_box=np.int32(s_box),
        s_lam=np.int32(s_lam),
        elec_mode=np.int32(elec_mode),
        flags=np.int32(flags),
        pme_alpha=np.float32(pme_alpha),
        cutoff=np.float32(cutoff),
        cutoff_elec=np.float32(cutoff_elec if cutoff_elec is not None else cutoff),
        coulomb_constant=np.float32(coulomb_constant),
        lj_switch_width=np.float32(lj_switch_width),
        softcore_alpha=np.float32(softcore_alpha),
        softcore_exponent=np.int32(softcore_exponent),
        lj_pme_alpha=np.float32(lj_pme_alpha),
        scale_14_vdw=np.float32(scale_14_vdw),
        scale_14_elec=np.float32(scale_14_elec),
        k_rf=np.float32(k_rf),
        c_rf=np.float32(c_rf),
    )
    e_out, fx_out, fy_out, fz_out = res
    return e_out, fx_out, fy_out, fz_out
