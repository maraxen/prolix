"""Track C3 verification tests for Pallas C2OSpline<3> SPME brick spread & 3-plane gather."""

from __future__ import annotations

import ast
import pathlib
import re
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from prolix import export
from prolix.physics.pbc import triclinic_box_from_lengths_angles
from prolix.physics.pme import (
    _gather_reference,
    _spread_charges_reference,
    spme_energy_with_forces,
)
from prolix.physics.pme_pallas import (
    _gather_3pt_pallas_soa,
    _pme_compiler_params,
    _spread_charges_3pt_pallas_soa,
    compute_pme_spatial_perm,
    gather_pallas,
    spread_charges_pallas,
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
_PME_PALLAS_PATH = pathlib.Path(__file__).resolve().parents[2] / "src/prolix/physics/pme_pallas.py"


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
    targets = set(_CUSTOM_CALL_RE.findall(mlir_text)) | set(_TARGET_NAME_RE.findall(mlir_text))
    assert not targets, f"{label}: unexpected custom_call targets: {sorted(targets)}"


# =============================================================================
# 1. MK-70 8x8x8 Register-Brick Coalescing Parity for C2OSpline<3> Spread
# =============================================================================


@pytest.mark.parametrize("is_triclinic", [False, True])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("brick_mode", ["force", "disable"])
def test_c3_spread_3pt_brick_and_fallback_parity(
    monkeypatch: pytest.MonkeyPatch,
    is_triclinic: bool,
    dtype: jnp.dtype,
    brick_mode: str,
) -> None:
    """Verify both 8x8x8 brick path and 3-plane fallback match pure-JAX C2OSpline<3> spread."""
    if brick_mode == "force":
        monkeypatch.setenv("PROLIX_PME_FORCE_BRICK", "1")
        monkeypatch.delenv("PROLIX_PME_DISABLE_BRICK", raising=False)
    else:
        monkeypatch.delenv("PROLIX_PME_FORCE_BRICK", raising=False)
        monkeypatch.setenv("PROLIX_PME_DISABLE_BRICK", "1")

    rng = np.random.default_rng(301 if not is_triclinic else 302)
    n_atoms = 37
    n_real = 31
    grid_dims = (18, 20, 24)
    if is_triclinic:
        box = triclinic_box_from_lengths_angles(22.0, 24.0, 26.0, 82.0, 88.0, 76.0).astype(dtype)
        # Cluster two CTAs tightly so they fit inside an 8x8x8 brick
        c1 = rng.uniform(5.0, 7.5, (16, 3))
        c2 = rng.uniform(12.0, 14.5, (n_atoms - 16, 3))
        pos = jnp.asarray(np.concatenate([c1, c2], axis=0), dtype=dtype)
    else:
        box = jnp.array([22.0, 24.0, 26.0], dtype=dtype)
        c1 = rng.uniform(4.0, 6.5, (16, 3))
        c2 = rng.uniform(14.0, 17.0, (n_atoms - 16, 3))
        pos = jnp.asarray(np.concatenate([c1, c2], axis=0), dtype=dtype)

    charges = jnp.asarray(rng.uniform(-0.8, 0.8, (n_atoms,)), dtype=dtype)
    mask = jnp.arange(n_atoms) < n_real

    q_pallas = spread_charges_pallas(
        pos, charges, mask, box, grid_dims, order=3, interpret=True, is_triclinic=is_triclinic
    )
    q_ref = _spread_charges_reference(pos, charges, mask, box, grid_dims=grid_dims, order=3)

    tol = 1e-5 if dtype == jnp.float32 else 1e-12
    np.testing.assert_allclose(q_pallas, q_ref, rtol=tol, atol=tol)
    assert float(jnp.sum(q_pallas)) == pytest.approx(
        float(jnp.sum(charges * mask.astype(dtype))),
        abs=1e-4 if dtype == jnp.float32 else 1e-11,
    )


@pytest.mark.parametrize("span_cells", [0, 2, 5, 6])
@pytest.mark.parametrize("grid_dims", [(8, 8, 8), (16, 16, 16), (18, 20, 22)])
def test_c3_spread_3pt_brick_span_boundaries_and_periodic_wrap(
    monkeypatch: pytest.MonkeyPatch,
    span_cells: int,
    grid_dims: tuple[int, int, int],
) -> None:
    """Exercise span=0, 2, 5 (fits 8x8x8 brick) and span=6 (fallback), plus PBC wraparound."""
    monkeypatch.setenv("PROLIX_PME_FORCE_BRICK", "1")
    monkeypatch.delenv("PROLIX_PME_DISABLE_BRICK", raising=False)

    rng = np.random.default_rng(400 + span_cells + grid_dims[0])
    box = jnp.array([float(grid_dims[0]), float(grid_dims[1]), float(grid_dims[2])], dtype=jnp.float64)
    # Place atoms straddling the periodic boundary (x near Kx - 0.8 .. +span_cells)
    # including unwrapped negative and > L coordinates.
    n_atoms = 16
    base_coords = np.zeros((n_atoms, 3), dtype=np.float64)
    # First atom near upper periodic edge, second atom wrapped to 0 + span_cells - 1
    offsets = np.linspace(0.0, float(span_cells), n_atoms)
    for axis in range(3):
        jitter = rng.uniform(-0.2, 0.2, size=(n_atoms,))
        base_coords[:, axis] = (grid_dims[axis] - 1.0) + offsets + jitter
    # Shift half the atoms by integer multiples of the box length to test unwrapped coords
    base_coords[0::3] -= np.array(grid_dims, dtype=np.float64) * 2.0
    base_coords[1::3] += np.array(grid_dims, dtype=np.float64) * 3.0

    pos = jnp.asarray(base_coords, dtype=jnp.float64)
    charges = jnp.asarray(rng.uniform(-0.9, 0.9, (n_atoms,)), dtype=jnp.float64)
    mask = jnp.ones((n_atoms,), dtype=bool)

    q_brick = spread_charges_pallas(pos, charges, mask, box, grid_dims, order=3, interpret=True)
    q_ref = _spread_charges_reference(pos, charges, mask, box, grid_dims=grid_dims, order=3)
    np.testing.assert_allclose(q_brick, q_ref, rtol=1e-12, atol=1e-12)


def test_c3_spread_3pt_brick_ghost_zero_charge_and_small_grid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ghost atoms, zero-charge atoms, empty CTAs, and K < 8 grids never corrupt spread."""
    monkeypatch.setenv("PROLIX_PME_FORCE_BRICK", "1")
    monkeypatch.delenv("PROLIX_PME_DISABLE_BRICK", raising=False)

    rng = np.random.default_rng(505)
    # 48 atoms = 3 CTAs: CTA 0 has compact real + wild ghost + wild q=0; CTA 1 all inactive; CTA 2 compact
    n_atoms = 48
    grid_dims = (18, 18, 18)
    box = jnp.array([18.0, 18.0, 18.0], dtype=jnp.float64)
    pos_np = rng.uniform(5.0, 7.0, (n_atoms, 3))
    q_np = rng.uniform(-0.7, 0.7, (n_atoms,))
    mask_np = np.ones((n_atoms,), dtype=bool)

    # CTA 0: lane 0 is ghost with huge coords, lane 1 is q=0 with huge coords
    mask_np[0] = False
    pos_np[0] = np.array([1e4, -1e4, 5e3])
    q_np[0] = 99.0
    q_np[1] = 0.0
    pos_np[1] = np.array([-5e3, 2e4, -3e3])

    # CTA 1 (16..31): completely masked out
    mask_np[16:32] = False
    pos_np[16:32] = 999.0

    # CTA 2 (32..47): single active atom at lane 47
    mask_np[32:47] = False

    pos = jnp.asarray(pos_np, dtype=jnp.float64)
    q = jnp.asarray(q_np, dtype=jnp.float64)
    mask = jnp.asarray(mask_np, dtype=bool)

    q_brick = spread_charges_pallas(pos, q, mask, box, grid_dims, order=3, interpret=True)
    q_ref = _spread_charges_reference(pos, q, mask, box, grid_dims=grid_dims, order=3)
    np.testing.assert_allclose(q_brick, q_ref, rtol=1e-12, atol=1e-12)

    # Sub-brick grid K < 8 must cleanly bypass brick path even with PROLIX_PME_FORCE_BRICK=1
    small_dims = (6, 6, 6)
    small_box = jnp.array([12.0, 12.0, 12.0], dtype=jnp.float64)
    pos_s = jnp.asarray(rng.uniform(0.0, 12.0, (20, 3)), dtype=jnp.float64)
    q_s = jnp.asarray(rng.uniform(-0.5, 0.5, (20,)), dtype=jnp.float64)
    m_s = jnp.arange(20) < 17
    q_small = spread_charges_pallas(pos_s, q_s, m_s, small_box, small_dims, order=3, interpret=True)
    q_small_ref = _spread_charges_reference(pos_s, q_s, m_s, small_box, grid_dims=small_dims, order=3)
    np.testing.assert_allclose(q_small, q_small_ref, rtol=1e-12, atol=1e-12)


def test_c3_spread_3pt_spatial_sort_and_batched_soa(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify spatially sorted batched SoA spread matches pure-JAX reference."""
    monkeypatch.setenv("PROLIX_PME_FORCE_BRICK", "1")
    monkeypatch.delenv("PROLIX_PME_DISABLE_BRICK", raising=False)

    rng = np.random.default_rng(606)
    B, N = 3, 64
    grid_dims = (20, 20, 20)
    box = jnp.array([[22.0, 22.0, 22.0], [23.0, 21.0, 22.0], [21.5, 22.5, 23.5]], dtype=jnp.float32)
    pos = jnp.asarray(rng.uniform(0.0, 21.0, (B, N, 3)), dtype=jnp.float32)
    q = jnp.asarray(rng.uniform(-0.6, 0.6, (B, N)), dtype=jnp.float32)
    mask = jnp.ones((B, N), dtype=bool).at[:, -5:].set(False)

    perm, _ = compute_pme_spatial_perm(pos, box, grid_dims, atom_mask=mask)
    pos_p = pos[:, perm, :]
    q_p = q[:, perm]
    m_p = mask[:, perm]

    mesh_soa = _spread_charges_3pt_pallas_soa(
        B,
        (True, True, True, True),
        pos_p[:, :, 0].reshape(-1),
        pos_p[:, :, 1].reshape(-1),
        pos_p[:, :, 2].reshape(-1),
        q_p.reshape(-1),
        m_p.astype(jnp.int32).reshape(-1),
        box.reshape(-1),
        grid_dims,
        N,
        N,
        interpret=True,
    )
    mesh_ref = _spread_charges_reference(pos, q, mask, box, grid_dims=grid_dims, order=3)
    np.testing.assert_allclose(mesh_soa, mesh_ref, rtol=1e-5, atol=1e-5)


# =============================================================================
# 2. Streamed 3-Plane Gather Parity & End-to-End @jax.custom_vjp Parity
# =============================================================================


@pytest.mark.parametrize("is_triclinic", [False, True])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("compute_dq", [False, True])
def test_c3_gather_3pt_streamed_3plane_parity(
    is_triclinic: bool,
    dtype: jnp.dtype,
    compute_dq: bool,
) -> None:
    """Verify streamed 3-plane (16, 16) gather_3pt matches pure-JAX reference across all modes."""
    rng = np.random.default_rng(701 if not is_triclinic else 702)
    n_atoms = 37
    n_real = 31
    grid_dims = (18, 20, 24)
    if is_triclinic:
        box = triclinic_box_from_lengths_angles(22.0, 24.0, 26.0, 81.0, 86.0, 77.0).astype(dtype)
        pos = jnp.asarray(rng.uniform(-10.0, 35.0, (n_atoms, 3)), dtype=dtype)
    else:
        box = jnp.array([22.0, 24.0, 26.0], dtype=dtype)
        pos = jnp.asarray(rng.uniform(-30.0, 60.0, (n_atoms, 3)), dtype=dtype)
    charges = jnp.asarray(rng.uniform(-0.8, 0.8, (n_atoms,)), dtype=dtype)
    # Include an active real atom with exact zero charge to verify compute_dq still evaluates it
    charges = charges.at[4].set(jnp.asarray(0.0, dtype=dtype))
    mask = jnp.arange(n_atoms) < n_real
    theta = jnp.asarray(rng.standard_normal(grid_dims), dtype=dtype)
    f_init = jnp.asarray(rng.standard_normal((n_atoms, 3)), dtype=dtype)

    f_pal, dq_pal = gather_pallas(
        pos,
        charges,
        mask,
        box,
        theta,
        grid_dims,
        order=3,
        interpret=True,
        compute_dq=compute_dq,
        force_scale=-2.25,
        pot_scale=1.5,
        force_accum=f_init,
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
        force_scale=-2.25,
        pot_scale=1.5,
    )
    tol = 5e-5 if (dtype == jnp.float32 and not is_triclinic) else (1e-5 if dtype == jnp.float32 else 1e-12)
    np.testing.assert_allclose(f_pal, f_ref + f_init, rtol=tol, atol=tol)
    if compute_dq:
        np.testing.assert_allclose(dq_pal, dq_ref, rtol=tol, atol=tol)
        # Active q=0 atom still gets non-zero electrostatic potential when compute_dq=True
        assert abs(float(dq_pal[4]) - float(dq_ref[4])) < tol
    else:
        np.testing.assert_allclose(dq_pal, 0.0, atol=1e-12)
    # Ghost atoms receive zero force contribution (so f_pal == f_init) and zero potential
    np.testing.assert_allclose(f_pal[n_real:], f_init[n_real:], rtol=tol, atol=tol)
    np.testing.assert_allclose(dq_pal[n_real:], 0.0, atol=1e-12)


def test_c3_gather_3pt_soa_batched_force_accum() -> None:
    """Verify batched SoA _gather_3pt_pallas_soa with in-place force_accum matches reference."""
    rng = np.random.default_rng(777)
    B, N = 2, 32
    grid_dims = (16, 18, 20)
    box = jnp.array([[20.0, 21.0, 22.0], [21.0, 22.0, 20.0]], dtype=jnp.float32)
    pos = jnp.asarray(rng.uniform(0.0, 20.0, (B, N, 3)), dtype=jnp.float32)
    q = jnp.asarray(rng.uniform(-0.7, 0.7, (B, N)), dtype=jnp.float32)
    mask = jnp.ones((B, N), dtype=bool).at[:, -4:].set(False)
    theta = jnp.asarray(rng.standard_normal((B, *grid_dims)), dtype=jnp.float32)
    f0 = jnp.asarray(rng.standard_normal((B, N, 3)), dtype=jnp.float32)

    fx, fy, fz, dq = _gather_3pt_pallas_soa(
        B,
        (True, True, True, True, True),
        pos[:, :, 0].reshape(-1),
        pos[:, :, 1].reshape(-1),
        pos[:, :, 2].reshape(-1),
        q.reshape(-1),
        mask.astype(jnp.int32).reshape(-1),
        box.reshape(-1),
        theta.reshape(-1),
        grid_dims,
        N,
        N,
        N // 16,
        interpret=True,
        compute_dq=True,
        force_scale=-1.75,
        pot_scale=0.5,
        force_accum=(
            f0[:, :, 0].reshape(-1),
            f0[:, :, 1].reshape(-1),
            f0[:, :, 2].reshape(-1),
        ),
    )
    assert dq is not None
    f_got = jnp.stack([fx.reshape(B, N), fy.reshape(B, N), fz.reshape(B, N)], axis=-1)
    dq_got = dq.reshape(B, N)
    f_ref, dq_ref = _gather_reference(
        pos, q, mask, box, theta, grid_dims=grid_dims, order=3, force_scale=-1.75, pot_scale=0.5
    )
    np.testing.assert_allclose(f_got, f_ref + f0, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(dq_got, dq_ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("is_triclinic", [False, True])
def test_c3_spme_order3_custom_vjp_end_to_end_parity(
    monkeypatch: pytest.MonkeyPatch,
    is_triclinic: bool,
) -> None:
    """Verify end-to-end spme_energy_with_forces @custom_vjp (r, q, box) under brick mode."""
    monkeypatch.setenv("PROLIX_PME_FORCE_BRICK", "1")
    monkeypatch.delenv("PROLIX_PME_DISABLE_BRICK", raising=False)

    rng = np.random.default_rng(808 if not is_triclinic else 809)
    n_atoms = 24
    grid_dims = (16, 16, 16)
    alpha = 0.34
    if is_triclinic:
        box = triclinic_box_from_lengths_angles(18.0, 19.0, 20.0, 82.0, 87.0, 78.0).astype(
            jnp.float64
        )
        pos = jnp.asarray(rng.uniform(4.0, 8.0, (n_atoms, 3)), dtype=jnp.float64)
    else:
        box = jnp.array([18.0, 19.0, 20.0], dtype=jnp.float64)
        pos = jnp.asarray(rng.uniform(4.0, 8.0, (n_atoms, 3)), dtype=jnp.float64)
    q_raw = rng.uniform(-0.6, 0.6, (n_atoms,))
    charges = jnp.asarray(q_raw - np.mean(q_raw), dtype=jnp.float64)
    mask = jnp.arange(n_atoms) < 20

    def e_pallas(r: jax.Array, q: jax.Array, b: jax.Array) -> jax.Array:
        return spme_energy_with_forces(
            r, q, mask, b, grid_dims, alpha, 3, True, deconv_mode="ik_rms16"
        )

    def e_ref(r: jax.Array, q: jax.Array, b: jax.Array) -> jax.Array:
        return spme_energy_with_forces(
            r, q, mask, b, grid_dims, alpha, 3, False, deconv_mode="ik_rms16"
        )

    val_p, (gr_p, gq_p, gb_p) = jax.value_and_grad(e_pallas, argnums=(0, 1, 2))(pos, charges, box)
    val_r, (gr_r, gq_r, gb_r) = jax.value_and_grad(e_ref, argnums=(0, 1, 2))(pos, charges, box)

    # _spme_fwd/_spme_bwd cast ortho use_pallas_pme=True inputs to float32 (mixed-precision SPME),
    # whereas triclinic stays in float64.
    tol = 1e-11 if is_triclinic else 1e-4
    np.testing.assert_allclose(val_p, val_r, rtol=tol, atol=tol)
    np.testing.assert_allclose(gr_p, gr_r, rtol=tol, atol=tol)
    np.testing.assert_allclose(gq_p, gq_r, rtol=tol, atol=tol)
    np.testing.assert_allclose(gb_p, gb_r, rtol=tol, atol=tol)


# =============================================================================
# 3. Triton, Blackwell sm_120, Import, and Portable StableHLO Guardrails
# =============================================================================


def test_c3_triton_compiler_params_blackwell_guardrail(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure Pallas SPME keeps num_stages=1 by default and on Blackwell sm_120 (cc >= 10.0)."""
    monkeypatch.delenv("PROLIX_PALLAS_NUM_WARPS", raising=False)
    monkeypatch.delenv("PROLIX_PALLAS_NUM_STAGES", raising=False)
    cp = _pme_compiler_params(grid_blocks=2048)
    assert cp.num_warps == 4
    assert cp.num_stages == 1

    cp_bw = export.resolve_pallas_compiler_params(
        "pme", grid_blocks=4096, compute_capability=10.0
    )
    assert cp_bw.num_warps == 4
    assert cp_bw.num_stages == 1

    cp_sm120 = export.resolve_pallas_compiler_params(
        "pme", grid_blocks=4096, compute_capability=12.0
    )
    assert cp_sm120.num_warps == 4
    assert cp_sm120.num_stages == 1


def test_c3_pme_pallas_ast_triton_and_import_guardrails() -> None:
    """Verify zero unary '-' on jnp.asarray, zero lazy prolix imports, and no 32-wide 3pt stencil."""
    src = _PME_PALLAS_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)

    # 1. No unary '-' applied directly to jnp.asarray(...)
    for node in ast.walk(tree):
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            operand = node.operand
            if (
                isinstance(operand, ast.Call)
                and isinstance(operand.func, ast.Attribute)
                and operand.func.attr == "asarray"
            ):
                pytest.fail(f"Unary '-' on jnp.asarray at pme_pallas.py:{node.lineno}")

    # 2. Zero function-level prolix.* lazy imports
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for child in ast.walk(node):
                if isinstance(child, ast.ImportFrom) and (child.module or "").startswith("prolix"):
                    pytest.fail(
                        f"Lazy prolix import '{child.module}' inside {node.name} at line {child.lineno}"
                    )
                if isinstance(child, ast.Import):
                    for alias in child.names:
                        if alias.name.startswith("prolix"):
                            pytest.fail(
                                f"Lazy prolix import '{alias.name}' inside {node.name} at line {child.lineno}"
                            )

    # 3. Verify _spread_charges_3pt_pallas_soa and _gather_3pt_pallas_soa no longer allocate arange(32)
    fn_by_name = {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
    }
    for fn_name in ("_spread_charges_3pt_pallas_soa", "_gather_3pt_pallas_soa"):
        fn_node = fn_by_name[fn_name]
        for child in ast.walk(fn_node):
            if (
                isinstance(child, ast.Call)
                and isinstance(child.func, ast.Attribute)
                and child.func.attr == "arange"
                and child.args
                and isinstance(child.args[0], ast.Constant)
                and child.args[0].value == 32
            ):
                pytest.fail(
                    f"{fn_name} still materializes arange(32) stencil at line {child.lineno}"
                )


def test_c3_export_context_lowers_portably_for_order3(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify order=3 spread, gather, and grad(spme_energy_with_forces) emit portable StableHLO."""
    monkeypatch.setenv("PROLIX_PME_FORCE_BRICK", "1")
    rng = np.random.default_rng(909)
    n_atoms = 16
    grid_dims = (16, 16, 16)
    box = jnp.array([20.0, 20.0, 20.0], dtype=jnp.float32)
    pos = jnp.asarray(rng.uniform(2.0, 18.0, (n_atoms, 3)), dtype=jnp.float32)
    q = jnp.asarray(rng.uniform(-0.5, 0.5, (n_atoms,)), dtype=jnp.float32)
    mask = jnp.ones((n_atoms,), dtype=bool)
    theta = jnp.asarray(rng.standard_normal(grid_dims), dtype=jnp.float32)

    with export.export_context():
        spread_mlir = (
            jax.jit(lambda r, c, m, b: spread_charges_pallas(r, c, m, b, grid_dims, order=3))
            .lower(pos, q, mask, box)
            .as_text()
        )
        gather_mlir = (
            jax.jit(lambda r, c, m, b, t: gather_pallas(r, c, m, b, t, grid_dims, order=3))
            .lower(pos, q, mask, box, theta)
            .as_text()
        )
        vg_mlir = (
            jax.jit(
                jax.value_and_grad(
                    lambda r, c: spme_energy_with_forces(
                        r, c, mask, box, grid_dims, 0.34, 3, True
                    ),
                    argnums=(0, 1),
                )
            )
            .lower(pos, q)
            .as_text()
        )

    _assert_portable_stablehlo(spread_mlir, "spread_charges_pallas(order=3)")
    _assert_portable_stablehlo(gather_mlir, "gather_pallas(order=3)")
    _assert_portable_stablehlo(vg_mlir, "value_and_grad(spme_energy_with_forces, order=3)")
