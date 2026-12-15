"""Tests for CUDA XLA FFI graph-capturable fused SPME kernel."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from prolix.constants import COULOMB_CONSTANT
from prolix.export import export_context
from prolix.ffi import (
    FFI_SPME_TARGET_NAME,
    can_use_ffi_spme,
    ffi_spme_available,
    ffi_spme_enabled,
    ffi_spme_fused_f32,
    ffi_spme_last_error,
)
from prolix.physics.pme import (
    _gather_reference,
    _spread_charges_reference,
    influence_function,
    make_spme_energy_fn,
)

pytestmark = pytest.mark.fast

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CUSTOM_CALL_RE = re.compile(r"stablehlo\.custom_call\s+@([\w.$\-]+)")
_TARGET_NAME_RE = re.compile(r'call_target_name\s*=\s*"([^"]+)"')
_FORBIDDEN_SUBSTRINGS = (
    "triton",
    "mosaic",
    "pallas",
    "tpu_custom_call",
    "xla.gpu",
    "lapack",
    "cusolver",
    "cublas",
    "cudnn",
)


def _custom_call_targets(text: str) -> set[str]:
    return set(_CUSTOM_CALL_RE.findall(text)) | set(_TARGET_NAME_RE.findall(text))


def _make_spme_fixture(
    *,
    B: int = 1,
    n_atoms: int = 48,
    n_act_pad: int = 64,
    grid_dims: tuple[int, int, int] = (24, 24, 24),
    box_len: float = 28.0,
    seed: int = 7,
    varied_boxes: bool = False,
):
    rng = np.random.default_rng(seed)
    pos = np.zeros((B, n_act_pad, 3), dtype=np.float32)
    # Include coordinates outside [0, box_len) to exercise periodic wrapping in CUDA.
    pos[:, :n_atoms, :] = rng.uniform(-4.0, box_len + 4.0, size=(B, n_atoms, 3)).astype(np.float32)

    q = np.zeros((B, n_act_pad), dtype=np.float32)
    q_real = rng.uniform(-0.8, 0.8, size=(B, n_atoms)).astype(np.float32)
    q_real -= np.mean(q_real, axis=-1, keepdims=True)
    # Leave a few real atoms with exact zero charge to verify zero-charge skip.
    q_real[:, :2] = 0.0
    q[:, :n_atoms] = q_real

    mask = np.zeros((B, n_act_pad), dtype=np.int32)
    mask[:, :n_atoms] = 1

    if varied_boxes:
        scales = np.linspace(0.95, 1.1, B, dtype=np.float32)[:, None]
        box = np.broadcast_to(np.array([box_len, box_len * 1.05, box_len * 0.92], dtype=np.float32), (B, 3)) * scales
    else:
        box = np.array([box_len, box_len, box_len], dtype=np.float32)

    return (
        jnp.asarray(pos),
        jnp.asarray(q),
        jnp.asarray(mask),
        jnp.asarray(box),
        grid_dims,
    )


def _jax_spme_reference(
    pos: jax.Array,
    q: jax.Array,
    mask: jax.Array,
    box: jax.Array,
    G_grid: jax.Array,
    grid_dims: tuple[int, int, int],
    order: int,
) -> tuple[jax.Array, jax.Array]:
    """Reference reciprocal energy and forces using exact pme.py B-splines + rfftn/irfftn."""
    B = pos.shape[0]
    kx, ky, kz = grid_dims
    n_grid = float(kx * ky * kz)
    box_b = jnp.broadcast_to(box[None, :], (B, 3)) if box.ndim == 1 else box
    g_b = jnp.broadcast_to(G_grid[None, ...], (B, *G_grid.shape)) if G_grid.ndim == 3 else G_grid

    Q = _spread_charges_reference(pos, q, mask, box_b, grid_dims=grid_dims, order=order)
    Q_hat = jnp.fft.rfftn(Q, s=grid_dims, axes=(-3, -2, -1))
    theta = jnp.fft.irfftn(Q_hat * g_b, s=grid_dims, axes=(-3, -2, -1))
    theta_norm = theta * jnp.asarray(n_grid, dtype=pos.dtype)
    e_rec = jnp.asarray(0.5 * COULOMB_CONSTANT, dtype=pos.dtype) * jnp.sum(
        Q * theta_norm, axis=(-3, -2, -1)
    )
    forces, _ = _gather_reference(
        pos,
        q,
        mask,
        box_b,
        theta_norm,
        grid_dims=grid_dims,
        order=order,
        force_scale=-COULOMB_CONSTANT,
    )
    return e_rec, forces


def test_ffi_spme_leaf_has_zero_prolix_imports():
    """prolix.ffi.spme must remain a strict zero-prolix-dependency leaf module."""
    assert FFI_SPME_TARGET_NAME == "prolix_spme_fused_f32"
    script_path = _REPO_ROOT / "scripts" / "ci" / "import_graph.py"
    spec = importlib.util.spec_from_file_location("prolix_import_graph_spme_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    graph = mod.build(_REPO_ROOT / "src" / "prolix")
    assert graph.top.get("prolix.ffi.spme", set()) == set()
    assert graph.lazy.get("prolix.ffi.spme", []) == []


def test_ffi_spme_env_and_fallback_gates(monkeypatch):
    """Verify ffi_spme_enabled, ffi_spme_available, and can_use_ffi_spme gates."""
    monkeypatch.delenv("PROLIX_FFI_SPME", raising=False)
    assert not ffi_spme_enabled()
    monkeypatch.setenv("PROLIX_FFI_SPME", "1")
    assert ffi_spme_enabled()

    if jax.default_backend() != "gpu":
        assert not ffi_spme_available()

    monkeypatch.setattr("prolix.ffi.spme.ffi_spme_available", lambda: True)
    assert can_use_ffi_spme(
        interpret=False,
        in_export=False,
        dtype=jnp.float32,
        is_triclinic=False,
        order=4,
    )
    assert can_use_ffi_spme(order=3)
    assert not can_use_ffi_spme(interpret=True, order=4)
    assert not can_use_ffi_spme(in_export=True, order=4)
    assert not can_use_ffi_spme(dtype=jnp.float64, order=4)
    assert not can_use_ffi_spme(is_triclinic=True, order=4)
    assert not can_use_ffi_spme(order=2)
    assert not can_use_ffi_spme(order=5)

    with export_context():
        assert not can_use_ffi_spme(order=4)


def test_ffi_spme_cpu_error_and_export_clean(monkeypatch):
    """CPU/missing-.so raises RuntimeError cleanly; export_context produces 0 custom_call."""
    monkeypatch.setenv("PROLIX_FFI_SPME", "1")
    pos, q, mask, box, grid_dims = _make_spme_fixture(B=1, n_atoms=16, n_act_pad=32, grid_dims=(16, 16, 16))
    G_grid = influence_function(grid_dims, box, alpha=0.34, order=4)
    z = jnp.zeros((32,), dtype=jnp.float32)

    with pytest.raises(ValueError, match="order in \\(3, 4\\)"):
        ffi_spme_fused_f32(
            pos[0, :, 0], pos[0, :, 1], pos[0, :, 2],
            q[0], mask[0], box, G_grid, z, z, z,
            B=1, n_act_pad=32, grid_dims=grid_dims, order=5,
        )

    if jax.default_backend() != "gpu":
        with pytest.raises(RuntimeError, match="CUDA FFI"):
            ffi_spme_fused_f32(
                pos[0, :, 0], pos[0, :, 1], pos[0, :, 2],
                q[0], mask[0], box, G_grid, z, z, z,
                B=1, n_act_pad=32, grid_dims=grid_dims, order=4,
            )

    monkeypatch.setattr("prolix.ffi.spme.ffi_spme_available", lambda: True)
    spme_fn = make_spme_energy_fn(box, alpha=0.34, grid_dims=grid_dims, order=4, return_forces=True)
    with export_context():
        assert not can_use_ffi_spme(order=4)
        hlo = jax.jit(spme_fn).lower(pos[0], q[0], mask[0]).as_text()
    assert _custom_call_targets(hlo) == set()
    low = hlo.lower()
    assert not [s for s in _FORBIDDEN_SUBSTRINGS if s in low]


def test_gpu_ffi_spme_loaded_when_env_enabled():
    """Fail loudly if PROLIX_FFI_SPME=1 on GPU and SPME FFI fails to load."""
    if jax.default_backend() == "gpu" and ffi_spme_enabled():
        assert ffi_spme_available(), f"SPME FFI enabled on GPU but failed: {ffi_spme_last_error()}"


@pytest.mark.skipif(
    jax.default_backend() != "gpu" or not ffi_spme_available(),
    reason="Requires CUDA GPU and built _prolix_ffi_cuda extension",
)
@pytest.mark.parametrize("order", [3, 4])
@pytest.mark.parametrize("compute_energy", [True, False])
@pytest.mark.parametrize("B", [1, 16])
@pytest.mark.parametrize("g_mode", ["ewald", "prolate"])
def test_gpu_ffi_spme_parity(order: int, compute_energy: bool, B: int, g_mode: str):
    """GPU fused SPME parity vs pme.py reference for order 3/4, Ewald/Prolate G_grid, B=1/16."""
    varied_boxes = B > 1 and g_mode == "prolate"
    grid_dims = (24, 24, 24)
    pos, q, mask, box, _ = _make_spme_fixture(
        B=B, n_atoms=44, n_act_pad=64, grid_dims=grid_dims, varied_boxes=varied_boxes, seed=42 + order
    )
    if box.ndim == 2:
        G_grid = jax.vmap(lambda b: influence_function(grid_dims, b, alpha=0.34, order=order))(box)
        s_box = 3
    else:
        G_grid = influence_function(grid_dims, box, alpha=0.34, order=order)
        s_box = 0 if B > 1 else 3

    if g_mode == "prolate":
        # Exercise arbitrary real reciprocal Green's function (synthetic Prolate-like taper).
        kx, ky, kz_r = G_grid.shape[-3:]
        taper = jnp.linspace(1.0, 0.2, kz_r, dtype=jnp.float32)
        G_grid = G_grid * taper

    e_ref, f_ref = _jax_spme_reference(pos, q, mask, box, G_grid, grid_dims, order)

    n_act_pad = pos.shape[1]
    z = jnp.zeros((B * n_act_pad,), dtype=jnp.float32)
    e_ffi, fx_ffi, fy_ffi, fz_ffi = ffi_spme_fused_f32(
        pos[:, :, 0],
        pos[:, :, 1],
        pos[:, :, 2],
        q,
        mask,
        box,
        G_grid,
        z,
        z,
        z,
        B=B,
        n_act_pad=n_act_pad,
        grid_dims=grid_dims,
        order=order,
        s_box=s_box,
        coulomb_constant=COULOMB_CONSTANT,
        compute_energy=compute_energy,
    )
    f_ffi = jnp.stack([fx_ffi, fy_ffi, fz_ffi], axis=-1).reshape(B, n_act_pad, 3)

    if compute_energy:
        np.testing.assert_allclose(np.asarray(e_ffi), np.asarray(e_ref), rtol=1e-4, atol=1e-4)
    else:
        np.testing.assert_array_equal(np.asarray(e_ffi), np.zeros((B,), dtype=np.float32))
    np.testing.assert_allclose(np.asarray(f_ffi), np.asarray(f_ref), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(
    jax.default_backend() != "gpu" or not ffi_spme_available(),
    reason="Requires CUDA GPU and built _prolix_ffi_cuda extension",
)
def test_gpu_ffi_spme_inplace_force_accumulation():
    """Verify fx_in/fy_in/fz_in != 0 accumulates in-place via input_output_aliases."""
    grid_dims = (24, 24, 24)
    pos, q, mask, box, _ = _make_spme_fixture(B=2, n_atoms=40, n_act_pad=64, grid_dims=grid_dims, seed=19)
    G_grid = influence_function(grid_dims, box, alpha=0.34, order=4)
    e_ref, f_ref = _jax_spme_reference(pos, q, mask, box, G_grid, grid_dims, order=4)

    rng = np.random.default_rng(314)
    f_init = jnp.asarray(rng.uniform(-5.0, 5.0, size=(2, 64, 3)).astype(np.float32))

    e_ffi, fx_ffi, fy_ffi, fz_ffi = ffi_spme_fused_f32(
        pos[:, :, 0],
        pos[:, :, 1],
        pos[:, :, 2],
        q,
        mask,
        box,
        G_grid,
        f_init[:, :, 0].reshape(-1),
        f_init[:, :, 1].reshape(-1),
        f_init[:, :, 2].reshape(-1),
        B=2,
        n_act_pad=64,
        grid_dims=grid_dims,
        order=4,
        s_box=0,
        coulomb_constant=COULOMB_CONSTANT,
        compute_energy=True,
    )
    f_ffi = jnp.stack([fx_ffi, fy_ffi, fz_ffi], axis=-1).reshape(2, 64, 3)
    np.testing.assert_allclose(np.asarray(e_ffi), np.asarray(e_ref), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(f_ffi), np.asarray(f_init + f_ref), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(
    jax.default_backend() != "gpu" or not ffi_spme_available(),
    reason="Requires CUDA GPU and built _prolix_ffi_cuda extension",
)
def test_gpu_ffi_spme_cuda_graph_fori_loop():
    """jax.jit(lax.fori_loop) executes cleanly under CUDA Graph / command buffer capture."""
    grid_dims = (24, 24, 24)
    pos, q, mask, box, _ = _make_spme_fixture(B=2, n_atoms=40, n_act_pad=64, grid_dims=grid_dims, seed=88)
    G_grid = influence_function(grid_dims, box, alpha=0.34, order=4)
    e_ref, f_ref = _jax_spme_reference(pos, q, mask, box, G_grid, grid_dims, order=4)

    n_steps = 4
    px_f = pos[:, :, 0].reshape(-1)
    py_f = pos[:, :, 1].reshape(-1)
    pz_f = pos[:, :, 2].reshape(-1)

    @jax.jit
    def _run_loop(px, py, pz):
        def _body(_i, carry):
            fx, fy, fz, e_acc = carry
            e_step, fx_next, fy_next, fz_next = ffi_spme_fused_f32(
                px,
                py,
                pz,
                q,
                mask,
                box,
                G_grid,
                fx,
                fy,
                fz,
                B=2,
                n_act_pad=64,
                grid_dims=grid_dims,
                order=4,
                s_box=0,
                coulomb_constant=COULOMB_CONSTANT,
                compute_energy=True,
            )
            return fx_next, fy_next, fz_next, e_acc + e_step

        z = jnp.zeros((2 * 64,), dtype=jnp.float32)
        e0 = jnp.zeros((2,), dtype=jnp.float32)
        return jax.lax.fori_loop(0, n_steps, _body, (z, z, z, e0))

    fx_tot, fy_tot, fz_tot, e_tot = _run_loop(px_f, py_f, pz_f)
    f_tot = jnp.stack([fx_tot, fy_tot, fz_tot], axis=-1).reshape(2, 64, 3)
    np.testing.assert_allclose(np.asarray(e_tot), np.asarray(n_steps * e_ref), rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(np.asarray(f_tot), np.asarray(n_steps * f_ref), rtol=1e-4, atol=1e-3)
