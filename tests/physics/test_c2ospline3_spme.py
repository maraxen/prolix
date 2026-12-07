"""Clean-room verification tests for Lever 1 C2OSpline<3> (pme_order=3) SPME."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import integrate
from xtrax.intent import Context

from prolix import export
from prolix.constants import C2OSPLINE3_S_COEFFS
from prolix.knob_surface import KnobSurface, NonbondedControls
from prolix.openmm.config import ProlixOpenMMConfig, parse_platform_properties
from prolix.physics.pbc import triclinic_box_from_lengths_angles
from prolix.physics.pme import (
    _bspline_modulation,
    _bspline_stencil,
    _c2ospline3,
    _c2ospline3_deriv,
    _gather_reference,
    _spread_charges_reference,
    influence_function,
    make_spme_energy_fn,
    spme_energy_with_forces,
    spme_forces,
)
from prolix.physics.pme_pallas import (
    _c2ospline3_deriv_vec,
    _c2ospline3_vec,
    gather_pallas,
    make_gather_op,
    make_spread_op,
    spread_charges_pallas,
)
from prolix.physics.prolate_splitting import (
    prolate_p1_influence_function,
    prolate_spme_electrostatics,
)

if TYPE_CHECKING:
    from collections.abc import Generator

FORBIDDEN_STABLEHLO_SUBSTRINGS = (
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
_CUSTOM_CALL_RE = re.compile(r"stablehlo\.custom_call\s+@([\w.$\-]+)")
_TARGET_NAME_RE = re.compile(r'call_target_name\s*=\s*"([^"]+)"')


@pytest.fixture(autouse=True)
def _enable_x64() -> Generator[None]:
    prev = bool(jax.config.read("jax_enable_x64"))
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


def _assert_portable_stablehlo(mlir_text: str, label: str) -> None:
    non_loc = "\n".join(
        line for line in mlir_text.splitlines() if not line.lstrip().startswith("#loc")
    ).lower()
    leaked = [s for s in FORBIDDEN_STABLEHLO_SUBSTRINGS if s in non_loc]
    assert not leaked, f"{label}: forbidden StableHLO substrings: {leaked}"
    targets = set(_CUSTOM_CALL_RE.findall(mlir_text)) | set(
        _TARGET_NAME_RE.findall(mlir_text)
    )
    assert not targets, f"{label}: unexpected custom_call targets: {sorted(targets)}"


def _f_wing(t: jnp.ndarray) -> jnp.ndarray:
    """Outer wing polynomial f(t) on t in [0, 1]."""
    c3, c4, c5 = C2OSPLINE3_S_COEFFS
    s = t * (1.0 - t)
    return 0.5 * t + s * (-0.5 + s * (-0.5 + s * (c3 + s * (c4 + c5 * s))))


def _phi_left(x: jnp.ndarray) -> jnp.ndarray:
    return _f_wing(x + 1.5)


def _phi_inner(x: jnp.ndarray) -> jnp.ndarray:
    return 1.0 - _f_wing(0.5 + x) - _f_wing(0.5 - x)


def _phi_right(x: jnp.ndarray) -> jnp.ndarray:
    return _f_wing(1.5 - x)


def _phi_scalar(x: float) -> float:
    ax = abs(x)
    if ax >= 1.5:
        return 0.0
    if ax >= 0.5:
        t = 1.5 - ax
        c3, c4, c5 = C2OSPLINE3_S_COEFFS
        s = t * (1.0 - t)
        return float(0.5 * t + s * (-0.5 + s * (-0.5 + s * (c3 + s * (c4 + c5 * s)))))
    c3, c4, c5 = C2OSPLINE3_S_COEFFS
    t1 = 0.5 + x
    s1 = t1 * (1.0 - t1)
    t2 = 0.5 - x
    s2 = t2 * (1.0 - t2)
    f1 = 0.5 * t1 + s1 * (-0.5 + s1 * (-0.5 + s1 * (c3 + s1 * (c4 + c5 * s1))))
    f2 = 0.5 * t2 + s2 * (-0.5 + s2 * (-0.5 + s2 * (c3 + s2 * (c4 + c5 * s2))))
    return float(1.0 - f1 - f2)


# =============================================================================
# 1. Mathematical Properties: PoU, C^2 Continuity, Derivatives, Strang-Fix, RMS
# =============================================================================


def test_c2ospline3_partition_of_unity_and_nonnegativity() -> None:
    u = jnp.linspace(0.0, 1.0, 2001, endpoint=False, dtype=jnp.float64)
    w = _c2ospline3(u)
    assert w.shape == (3, 2001)
    pou_err = float(jnp.max(jnp.abs(jnp.sum(w, axis=0) - 1.0)))
    assert pou_err < 1e-14, f"Partition of unity error too large: {pou_err}"
    assert float(jnp.min(w)) >= -1e-15

    # Vector Pallas evaluator matches reference
    w_vec = jnp.stack(_c2ospline3_vec(u))
    np.testing.assert_allclose(w_vec, w, rtol=1e-14, atol=1e-14)


def test_c2ospline3_c0_c1_c2_continuity_and_linear_precision() -> None:
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    # Check C^0, C^1, C^2 at knots x = -1.5, -0.5, +0.5, +1.5
    knots = [
        (-1.5, lambda x: zero, _phi_left),
        (-0.5, _phi_left, _phi_inner),
        (0.5, _phi_inner, _phi_right),
        (1.5, _phi_right, lambda x: zero),
    ]
    for xk_val, f_l, f_r in knots:
        xk = jnp.asarray(xk_val, dtype=jnp.float64)
        for deriv_order in (0, 1, 2):
            gl = f_l if deriv_order == 0 else (
                jax.grad(f_l) if deriv_order == 1 else jax.grad(jax.grad(f_l))
            )
            gr = f_r if deriv_order == 0 else (
                jax.grad(f_r) if deriv_order == 1 else jax.grad(jax.grad(f_r))
            )
            jump = abs(float(gl(xk)) - float(gr(xk)))
            assert jump < 1e-13, f"C^{deriv_order} jump at x={xk_val}: {jump}"

    # Strang-Fix order-2 linear precision: sum_k (u - k + 1) * w_k(u) == 0 -> exact moment
    u = jnp.linspace(0.0, 1.0, 501, endpoint=False, dtype=jnp.float64)
    w = _c2ospline3(u)
    # Nodes relative to delta = u - 0.5 are: x0 = delta + 1 = u + 0.5, x1 = u - 0.5, x2 = u - 1.5
    first_moment = (u + 0.5) * w[0] + (u - 0.5) * w[1] + (u - 1.5) * w[2]
    assert float(jnp.max(jnp.abs(first_moment))) < 1e-14


def test_c2ospline3_derivative_finite_difference() -> None:
    u = jnp.linspace(1e-4, 1.0 - 1e-4, 1001, dtype=jnp.float64)
    eps = 1e-6
    fd = (_c2ospline3(u + eps) - _c2ospline3(u - eps)) / (2.0 * eps)
    ana = _c2ospline3_deriv(u)
    max_err = float(jnp.max(jnp.abs(ana - fd)))
    assert max_err < 1e-9, f"Derivative FD mismatch: {max_err}"

    ana_vec = jnp.stack(_c2ospline3_deriv_vec(u))
    np.testing.assert_allclose(ana_vec, ana, rtol=1e-14, atol=1e-14)


def test_c2ospline3_modulation_ik_rms16_and_parseval() -> None:
    k_dim = 16
    freqs = jnp.fft.rfftfreq(k_dim, dtype=jnp.float64)
    b_rms = _bspline_modulation(freqs, k_dim, order=3, deconv_mode="ik_rms16")
    assert float(b_rms[0]) == pytest.approx(1.0, abs=1e-14)
    assert float(b_rms[-1]) > 0.35, f"Nyquist ik_rms16 modulus too small: {float(b_rms[-1])}"
    assert float(b_rms[-1]) == pytest.approx(0.36487, abs=1e-4)

    # Verify Parseval equivalence: sqrt(sum_{m=-6..6} |hat_phi(2*pi*(f+m))|^2)
    def phi_hat(omega: float) -> complex:
        re, _ = integrate.quad(
            lambda x: _phi_scalar(x) * np.cos(omega * x),
            -1.5,
            1.5,
            points=[-0.5, 0.5],
            epsabs=1e-12,
            epsrel=1e-12,
            limit=200,
        )
        return complex(re, 0.0)

    for idx in (1, 3, k_dim // 2):
        f_val = float(freqs[idx])
        parseval_sq = sum(
            abs(phi_hat(2.0 * np.pi * (f_val + m))) ** 2 for m in range(-6, 7)
        )
        # 16-point sub-grid RMS matches continuous Parseval sum within ~2.3e-6 discretization residual
        assert abs(float(b_rms[idx]) - np.sqrt(parseval_sq)) < 1e-5

    # Euler mode sanity & even-grid Nyquist continuity floor
    b_euler = _bspline_modulation(freqs, k_dim, order=3, deconv_mode="euler")
    assert float(b_euler[0]) == pytest.approx(1.0, abs=1e-14)
    assert float(b_euler[k_dim // 2]) == pytest.approx(float(b_euler[k_dim // 2 - 1]), abs=1e-14)


# =============================================================================
# 2. Pallas vs Pure-JAX Reference Parity (Single, Batched, Ortho, Triclinic)
# =============================================================================


@pytest.mark.parametrize("is_triclinic", [False, True])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_pallas_3pt_spread_and_gather_parity(is_triclinic: bool, dtype: jnp.dtype) -> None:
    rng = np.random.default_rng(123 if not is_triclinic else 456)
    n_atoms = 37  # non-multiple of 16
    n_real = 31
    grid_dims = (16, 18, 20)  # mixed power-of-2 and non-power-of-2
    if is_triclinic:
        box = triclinic_box_from_lengths_angles(22.0, 24.0, 26.0, 82.0, 88.0, 76.0).astype(dtype)
        pos = jnp.asarray(rng.uniform(0.0, 20.0, (n_atoms, 3)), dtype=dtype)
    else:
        box = jnp.array([22.0, 24.0, 26.0], dtype=dtype)
        pos = jnp.asarray(rng.uniform(0.0, 26.0, (n_atoms, 3)), dtype=dtype)
    charges = jnp.asarray(rng.uniform(-0.8, 0.8, (n_atoms,)), dtype=dtype)
    mask = jnp.arange(n_atoms) < n_real

    tol = 1e-5 if dtype == jnp.float32 else 1e-12

    q_pallas = spread_charges_pallas(
        pos, charges, mask, box, grid_dims, order=3, interpret=True, is_triclinic=is_triclinic
    )
    q_ref = _spread_charges_reference(
        pos, charges, mask, box, grid_dims=grid_dims, order=3
    )
    np.testing.assert_allclose(q_pallas, q_ref, rtol=tol, atol=tol)
    # Total spread charge equals sum of masked charges
    assert float(jnp.sum(q_pallas)) == pytest.approx(
        float(jnp.sum(charges * mask.astype(dtype))), abs=1e-4 if dtype == jnp.float32 else 1e-11
    )

    theta = jnp.asarray(rng.standard_normal(grid_dims), dtype=dtype)
    f_pal, dq_pal = gather_pallas(
        pos,
        charges,
        mask,
        box,
        theta,
        grid_dims,
        order=3,
        interpret=True,
        compute_dq=True,
        force_scale=-2.5,
        pot_scale=1.7,
        is_triclinic=is_triclinic,
    )
    f_ref, dq_ref = _gather_reference(
        pos,
        charges,
        mask,
        box,
        theta,
        grid_dims=grid_dims,
        order=3,
        force_scale=-2.5,
        pot_scale=1.7,
    )
    np.testing.assert_allclose(f_pal, f_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(dq_pal, dq_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(f_pal[n_real:]), 0.0, atol=1e-7)
    np.testing.assert_allclose(np.asarray(dq_pal[n_real:]), 0.0, atol=1e-7)

    # force_accum + compute_dq=False
    f_init = jnp.asarray(rng.standard_normal((n_atoms, 3)), dtype=dtype)
    f_acc, dq_zero = gather_pallas(
        pos,
        charges,
        mask,
        box,
        theta,
        grid_dims,
        order=3,
        interpret=True,
        compute_dq=False,
        force_accum=f_init,
        is_triclinic=is_triclinic,
    )
    f_ref0, _ = _gather_reference(
        pos, charges, mask, box, theta, grid_dims=grid_dims, order=3
    )
    np.testing.assert_allclose(f_acc, f_ref0 + f_init, rtol=tol, atol=tol)
    np.testing.assert_allclose(dq_zero, 0.0, atol=1e-12)


def test_pallas_3pt_vmap_and_xtrax_ops() -> None:
    rng = np.random.default_rng(77)
    B, N = 3, 21
    box = jnp.array([20.0, 21.0, 22.0], dtype=jnp.float32)
    grid_dims = (16, 16, 16)
    pos_b = jnp.asarray(rng.uniform(1.0, 19.0, size=(B, N, 3)).astype(np.float32))
    q_b = jnp.asarray(rng.uniform(-0.5, 0.5, size=(B, N)).astype(np.float32))
    mask_b = jnp.ones((B, N), dtype=bool).at[:, -3:].set(False)
    theta_b = jnp.asarray(rng.standard_normal((B, *grid_dims)).astype(np.float32))

    q_vmap = jax.vmap(
        lambda p, q, m: spread_charges_pallas(p, q, m, box, grid_dims, order=3, interpret=True)
    )(pos_b, q_b, mask_b)
    q_ref = _spread_charges_reference(pos_b, q_b, mask_b, box, grid_dims=grid_dims, order=3)
    np.testing.assert_allclose(q_vmap, q_ref, rtol=1e-5, atol=1e-5)

    f_vmap, dq_vmap = jax.vmap(
        lambda p, q, m, th: gather_pallas(p, q, m, box, th, grid_dims, order=3, interpret=True)
    )(pos_b, q_b, mask_b, theta_b)
    f_ref, dq_ref = _gather_reference(pos_b, q_b, mask_b, box, theta_b, grid_dims=grid_dims, order=3)
    np.testing.assert_allclose(f_vmap, f_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(dq_vmap, dq_ref, rtol=1e-5, atol=1e-5)

    spread_op = make_spread_op(grid_dims, order=3, context=Context(kernels=True, backend="cpu"))
    gather_op = make_gather_op(grid_dims, order=3, context=Context(kernels=True, backend="cpu"))
    np.testing.assert_allclose(
        spread_op(pos_b[0], q_b[0], mask_b[0], box), q_ref[0], rtol=1e-5, atol=1e-5
    )
    f_op, dq_op = gather_op(pos_b[0], q_b[0], mask_b[0], box, theta_b[0])
    np.testing.assert_allclose(f_op, f_ref[0], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(dq_op, dq_ref[0], rtol=1e-5, atol=1e-5)


def test_order_validation_rejects_unsupported_orders() -> None:
    pos = jnp.zeros((4, 3), dtype=jnp.float32)
    q = jnp.zeros((4,), dtype=jnp.float32)
    mask = jnp.ones((4,), dtype=bool)
    box = jnp.array([10.0, 10.0, 10.0], dtype=jnp.float32)
    theta = jnp.zeros((8, 8, 8), dtype=jnp.float32)

    for bad_order in (2, 5):
        with pytest.raises(NotImplementedError):
            _bspline_stencil(pos, q, mask, box, (8, 8, 8), order=bad_order)
        with pytest.raises(NotImplementedError):
            _bspline_modulation(jnp.fft.rfftfreq(8), 8, order=bad_order)
        with pytest.raises(NotImplementedError):
            spread_charges_pallas(pos, q, mask, box, (8, 8, 8), order=bad_order, interpret=True)
        with pytest.raises(NotImplementedError):
            gather_pallas(pos, q, mask, box, theta, (8, 8, 8), order=bad_order, interpret=True)
        with pytest.raises(ValueError):
            prolate_p1_influence_function((8, 8, 8), box, 9.0, order=bad_order)
        with pytest.raises(ValueError):
            prolate_spme_electrostatics(pos, q, box, grid_dims=(8, 8, 8), order=bad_order)


# =============================================================================
# 3. Float64 Custom-VJP Finite-Difference Gradient Checks (r, q, box)
# =============================================================================


@pytest.mark.parametrize("is_triclinic", [False, True])
def test_spme_order3_float64_grad_fd_ortho_and_triclinic(is_triclinic: bool) -> None:
    rng = np.random.default_rng(2025 if not is_triclinic else 2026)
    n = 12
    grid_dims = (16, 16, 16)
    alpha = 0.34
    if is_triclinic:
        box = triclinic_box_from_lengths_angles(18.0, 19.0, 20.0, 82.0, 87.0, 78.0).astype(jnp.float64)
    else:
        box = jnp.array([18.0, 19.0, 20.0], dtype=jnp.float64)
    pos = jnp.asarray(rng.uniform(1.0, 16.0, (n, 3)), dtype=jnp.float64)
    q_raw = rng.uniform(-0.6, 0.6, (n,))
    q = jnp.asarray(q_raw - np.mean(q_raw), dtype=jnp.float64)
    mask = jnp.ones((n,), dtype=bool)

    def energy_fn(r: jnp.ndarray, chg: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
        return spme_energy_with_forces(
            r, chg, mask, b, grid_dims, alpha, 3, False, deconv_mode="ik_rms16"
        )

    grad_r, grad_q, grad_b = jax.grad(energy_fn, argnums=(0, 1, 2))(pos, q, box)

    # Direct spme_forces must match -grad_r
    forces_direct = spme_forces(
        pos, q, mask, box, grid_dims, alpha, order=3, use_pallas_pme=False, deconv_mode="ik_rms16"
    )
    np.testing.assert_allclose(forces_direct, -grad_r, rtol=1e-12, atol=1e-12)

    eps = 1e-6
    # Finite-difference checks on coordinates, charges, and box
    for atom_i in (0, 5):
        for axis in range(3):
            dp = jnp.zeros_like(pos).at[atom_i, axis].set(eps)
            fd_r = (energy_fn(pos + dp, q, box) - energy_fn(pos - dp, q, box)) / (2.0 * eps)
            assert abs(float(grad_r[atom_i, axis]) - float(fd_r)) < 1e-6

    for atom_i in (0, 5):
        dq_vec = jnp.zeros_like(q).at[atom_i].set(eps)
        fd_q = (energy_fn(pos, q + dq_vec, box) - energy_fn(pos, q - dq_vec, box)) / (2.0 * eps)
        assert abs(float(grad_q[atom_i]) - float(fd_q)) < 1e-6

    if is_triclinic:
        for i, j in ((0, 0), (1, 0), (1, 1), (2, 1), (2, 2)):
            db = jnp.zeros_like(box).at[i, j].set(eps)
            fd_b = (energy_fn(pos, q, box + db) - energy_fn(pos, q, box - db)) / (2.0 * eps)
            assert abs(float(grad_b[i, j]) - float(fd_b)) < 1e-6
    else:
        for d in range(3):
            db = jnp.zeros_like(box).at[d].set(eps)
            fd_b = (energy_fn(pos, q, box + db) - energy_fn(pos, q - 0.0, box - db)) / (2.0 * eps)
            assert abs(float(grad_b[d]) - float(fd_b)) < 1e-6


@pytest.mark.parametrize("is_triclinic", [False, True])
def test_prolate_spme_order3_float64_grad_fd(is_triclinic: bool) -> None:
    rng = np.random.default_rng(303 if not is_triclinic else 404)
    n = 10
    r_c = 8.0
    grid_dims = (24, 24, 24)
    if is_triclinic:
        box = triclinic_box_from_lengths_angles(24.0, 25.0, 26.0, 82.0, 88.0, 77.0).astype(jnp.float64)
    else:
        box = jnp.array([24.0, 25.0, 26.0], dtype=jnp.float64)
    pos = jnp.asarray(rng.uniform(2.0, 20.0, (n, 3)), dtype=jnp.float64)
    q_raw = rng.uniform(-0.7, 0.7, (n,))
    q = jnp.asarray(q_raw - np.mean(q_raw), dtype=jnp.float64)

    def energy_fn(r: jnp.ndarray, chg: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
        return prolate_spme_electrostatics(
            r,
            chg,
            b,
            r_c=r_c,
            grid_dims=grid_dims,
            order=3,
            is_triclinic=is_triclinic,
            use_pallas_pme=False,
        )

    grad_r, grad_q, grad_b = jax.grad(energy_fn, argnums=(0, 1, 2))(pos, q, box)
    eps = 1e-6

    for atom_i in (0, 4):
        for axis in range(3):
            dp = jnp.zeros_like(pos).at[atom_i, axis].set(eps)
            fd_r = (energy_fn(pos + dp, q, box) - energy_fn(pos - dp, q, box)) / (2.0 * eps)
            assert abs(float(grad_r[atom_i, axis]) - float(fd_r)) < 1e-6

    for atom_i in (0, 4):
        dq_vec = jnp.zeros_like(q).at[atom_i].set(eps)
        fd_q = (energy_fn(pos, q + dq_vec, box) - energy_fn(pos, q - dq_vec, box)) / (2.0 * eps)
        assert abs(float(grad_q[atom_i]) - float(fd_q)) < 1e-6

    if is_triclinic:
        for i, j in ((0, 0), (1, 0), (2, 2)):
            db = jnp.zeros_like(box).at[i, j].set(eps)
            fd_b = (energy_fn(pos, q, box + db) - energy_fn(pos, q, box - db)) / (2.0 * eps)
            assert abs(float(grad_b[i, j]) - float(fd_b)) < 1e-6
    else:
        for d in range(3):
            db = jnp.zeros_like(box).at[d].set(eps)
            fd_b = (energy_fn(pos, q, box + db) - energy_fn(pos, q, box - db)) / (2.0 * eps)
            assert abs(float(grad_b[d]) - float(fd_b)) < 1e-6

    # Order-3 vs order-4 energy agreement on grid (~0.03% relative on 24^3)
    e3 = float(energy_fn(pos, q, box))
    e4 = float(
        prolate_spme_electrostatics(
            pos, q, box, r_c=r_c, grid_dims=grid_dims, order=4, is_triclinic=is_triclinic
        )
    )
    assert abs(e3 - e4) / max(abs(e4), 1.0) < 1e-3


# =============================================================================
# 4. Portable StableHLO Export Guardrail (Zero Forbidden custom_call Targets)
# =============================================================================


def test_c2ospline3_stablehlo_export_zero_custom_calls() -> None:
    n = 16
    rng = np.random.default_rng(9)
    pos = jnp.asarray(rng.uniform(1.0, 14.0, (n, 3)).astype(np.float32))
    q = jnp.asarray(rng.uniform(-0.5, 0.5, n).astype(np.float32))
    mask = jnp.ones((n,), dtype=bool)
    box = jnp.full((3,), 16.0, dtype=jnp.float32)
    grid = (16, 16, 16)
    theta = jnp.ones(grid, dtype=jnp.float32)

    def spme_e(p: jnp.ndarray) -> jnp.ndarray:
        return spme_energy_with_forces(p, q, mask, box, grid, 0.34, 3, True, deconv_mode="ik_rms16")

    def prolate_e(p: jnp.ndarray) -> jnp.ndarray:
        return prolate_spme_electrostatics(
            p, q, box, r_c=7.0, grid_dims=grid, order=3, atom_mask=mask, use_pallas_pme=True
        )

    with export.export_context():
        _assert_portable_stablehlo(
            jax.jit(spme_e).lower(pos).as_text(), "spme order=3 primal (use_pallas_pme=True)"
        )
        _assert_portable_stablehlo(
            jax.jit(jax.grad(spme_e)).lower(pos).as_text(), "spme order=3 grad (use_pallas_pme=True)"
        )
        _assert_portable_stablehlo(
            jax.jit(prolate_e).lower(pos).as_text(), "prolate order=3 primal (use_pallas_pme=True)"
        )
        _assert_portable_stablehlo(
            jax.jit(jax.grad(prolate_e)).lower(pos).as_text(),
            "prolate order=3 grad (use_pallas_pme=True)",
        )
        _assert_portable_stablehlo(
            jax.jit(lambda p: spread_charges_pallas(p, q, mask, box, grid, order=3))
            .lower(pos)
            .as_text(),
            "spread_charges_pallas order=3",
        )
        _assert_portable_stablehlo(
            jax.jit(lambda p: gather_pallas(p, q, mask, box, theta, grid, order=3)[0])
            .lower(pos)
            .as_text(),
            "gather_pallas order=3",
        )


# =============================================================================
# 5. Config, KnobSurface, and Make-FN Wiring
# =============================================================================


def test_pme_order_config_and_knob_surface_wiring() -> None:
    ks = KnobSurface(nonbonded=NonbondedControls(pme_order=3))
    assert ks.nonbonded.pme_order == 3
    assert KnobSurface().nonbonded.pme_order == 4

    cfg = parse_platform_properties({"PmeOrder": "3"})
    assert cfg.pme_order == 3
    cfg2 = parse_platform_properties({"pmeorder": "3"})
    assert cfg2.pme_order == 3
    assert ProlixOpenMMConfig().pme_order == 4

    for bad in (2, 5, True):
        with pytest.raises(ValueError):
            ProlixOpenMMConfig(pme_order=bad)  # type: ignore[arg-type]

    box = jnp.array([18.0, 18.0, 18.0], dtype=jnp.float64)
    fn_e3 = make_spme_energy_fn(box, alpha=0.34, order=3, grid_dims=(16, 16, 16), deconv_mode="ik_rms16")
    fn_f3 = make_spme_energy_fn(
        box, alpha=0.34, order=3, grid_dims=(16, 16, 16), return_forces=True, deconv_mode="ik_rms16"
    )
    pos = jnp.array([[2.0, 3.0, 4.0], [9.0, 10.0, 11.0]], dtype=jnp.float64)
    q = jnp.array([0.5, -0.5], dtype=jnp.float64)
    mask = jnp.ones((2,), dtype=bool)
    grad_e3 = jax.grad(fn_e3)(pos, q, mask)
    f3 = fn_f3(pos, q, mask)
    np.testing.assert_allclose(f3, -grad_e3, rtol=1e-12, atol=1e-12)
    g3 = influence_function((16, 16, 16), box, 0.34, order=3, deconv_mode="ik_rms16")
    assert g3.shape == (16, 16, 9)
