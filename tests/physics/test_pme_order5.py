"""PME B-spline interpolation order 5 (owner decision D-31).

The oracle is a NumPy smooth PME that imports neither Prolix kernels nor OpenMM (Cox-de Boor
splines and moduli from ``scripts/validation/_ewald_reference.py``, general-box mesh from branch
``diag/261228-triclinic-pme-order``). Negative control: the order-4 oracle must fail the tolerance
the order-5 comparison passes.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from xtrax.intent import Context

from prolix import export
from prolix.api.ensemble_plan import EnsemblePlan
from prolix.api.knob_lowering import lower_knob_surface
from prolix.ffi.spme import can_use_ffi_spme, require_ffi_spme
from prolix.knob_surface import KnobSurface, NonbondedControls
from prolix.openmm import ProlixContext
from prolix.openmm.config import ProlixOpenMMConfig, parse_platform_properties
from prolix.physics.pallas_bonded import _triton_gpu_available
from prolix.physics.pallas_ragged_queue import gather_pallas_ragged, spread_charges_pallas_ragged
from prolix.physics.pme import (
    _bspline_modulation,
    _bspline_stencil,
    _spread_charges_reference,
    make_spme_energy_fn,
    spme_energy_with_forces,
    spme_reciprocal_energy,
)
from prolix.physics.pme_pallas import (
    gather_pallas,
    make_gather_op,
    make_spread_op,
    spread_charges_pallas,
)

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "scripts" / "validation"))
sys.path.insert(0, str(_ROOT / "tests"))
from _ewald_reference import (  # noqa: E402
    COULOMB_CONSTANT,
    bspline,
    exact_reciprocal,
    spline_moduli,
)
from test_ensemble_plan_skin_rebuild import _make_test_bundle  # noqa: E402

ALPHA = 0.34
ORTHO = np.array([12.0, 13.0, 11.0])
TRICLINIC = np.array([[12.0, 0.0, 0.0], [1.8, 12.5, 0.0], [5.0, 4.0, 10.5]])
BOXES = {"ortho": ORTHO, "triclinic": TRICLINIC}
# One even and one odd grid: odd-order splines need a Nyquist rule only on even grids.
GRIDS = {"even": (16, 18, 16), "odd": (15, 15, 25)}


@pytest.fixture(autouse=True)
def _x64():
    previous = bool(jax.config.read("jax_enable_x64"))
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", previous)


def oracle(pos, q, box, dims, order, alpha=ALPHA):
    """Reciprocal energy and forces (kcal/mol, A) in a general box; rows of ``box`` are vectors."""
    box = np.diag(box) if np.ndim(box) == 1 else np.asarray(box)
    inv = np.linalg.inv(box)
    dims = np.array(dims)
    u = ((pos @ inv) % 1.0) * dims
    base = np.floor(u).astype(np.int64)
    w, dw, idx = [], [], []
    for a in range(3):
        x = (u[:, a] - base[:, a])[:, None] + np.arange(order)
        w.append(bspline(order, x))
        dw.append(bspline(order - 1, x) - bspline(order - 1, x - 1.0))
        idx.append((base[:, a, None] - np.arange(order)) % dims[a])
    flat = (idx[0][:, :, None, None] * dims[1] + idx[1][:, None, :, None]) * dims[2]
    flat = flat + idx[2][:, None, None, :]

    def outer(a, b, c):
        return a[:, :, None, None] * b[:, None, :, None] * c[:, None, None, :]

    grid = np.bincount(
        flat.ravel(), (q[:, None, None, None] * outer(*w)).ravel(), minlength=dims.prod()
    ).reshape(dims)
    freq = [np.fft.fftfreq(k, 1.0 / k) for k in dims]
    m = np.stack(np.meshgrid(*freq, indexing="ij"), -1) @ inv.T
    m2 = (m**2).sum(-1)
    m2[0, 0, 0] = 1.0
    green = np.exp(-(np.pi**2) * m2 / alpha**2) / m2
    green[0, 0, 0] = 0.0
    mods = [spline_moduli(int(k), order) for k in dims]
    green /= mods[0][:, None, None] * mods[1][None, :, None] * mods[2][None, None, :]
    green *= COULOMB_CONSTANT / (np.pi * abs(np.linalg.det(box)))
    phi = np.real(np.fft.ifftn(green * np.fft.fftn(grid))) * dims.prod()
    local = phi.ravel()[flat]
    parts = ((dw[0], w[1], w[2]), (w[0], dw[1], w[2]), (w[0], w[1], dw[2]))
    grad = np.stack(
        [(local * outer(*p)).sum((1, 2, 3)) * dims[a] for a, p in enumerate(parts)], axis=-1
    )
    return 0.5 * float((grid * phi).sum()), -q[:, None] * (grad @ inv.T)


def system(box, n=40, seed=0):
    rng = np.random.default_rng(seed)
    cell = np.diag(box) if np.ndim(box) == 1 else box
    pos = rng.random((n, 3)) @ cell
    q = rng.standard_normal(n)
    q -= q.mean()
    return pos, q


def rel(a, b):
    return float(np.linalg.norm(np.asarray(a) - b) / np.linalg.norm(b))


def jx(*arrays, dtype=jnp.float64):
    return tuple(jnp.asarray(a, dtype=dtype) for a in arrays)


@pytest.mark.parametrize("grid", sorted(GRIDS))
@pytest.mark.parametrize("shape", sorted(BOXES))
def test_order5_energy_and_forces_match_oracle(shape, grid):
    box, dims = BOXES[shape], GRIDS[grid]
    pos, q = system(box)
    p, qj, b = jx(pos, q, box)
    mask = jnp.ones(len(q), dtype=bool)
    e_ref, f_ref = oracle(pos, q, box, dims, 5)

    def energy(x):
        return spme_reciprocal_energy(x, qj, mask, b, dims, ALPHA, 5)

    e, g = jax.value_and_grad(energy)(p)  # autodiff of the plain mesh path
    f_vjp = -jax.grad(
        lambda x: spme_energy_with_forces(x, qj, mask, b, dims, ALPHA, 5, False)
    )(p)
    assert abs(float(e) - e_ref) <= 1e-9 * abs(e_ref)
    assert rel(-g, f_ref) < 1e-8
    assert rel(f_vjp, f_ref) < 1e-8

    e4, f4 = oracle(pos, q, box, dims, 4)  # negative control
    assert rel(f_vjp, f4) > 1e-5
    assert abs(float(e) - e4) > 1e-7 * abs(e4)


@pytest.mark.parametrize("shape", sorted(BOXES))
def test_order5_cached_force_fn_matches_oracle(shape):
    box, dims = BOXES[shape], GRIDS["even"]
    pos, q = system(box)
    p, qj = jx(pos, q)
    fn = make_spme_energy_fn(
        jnp.asarray(box), alpha=ALPHA, order=5, grid_dims=dims, return_forces=True,
        use_pallas_pme=False,
    )  # fmt: skip
    f = fn(p, qj, jnp.ones(len(q), dtype=bool))
    assert rel(f, oracle(pos, q, box, dims, 5)[1]) < 1e-8


def test_order5_converges_to_exact_k_sum():
    pos, q = system(ORTHO, n=20)
    p, qj, b = jx(pos, q, ORTHO)
    mask = jnp.ones(len(q), dtype=bool)
    e_exact, f_exact = exact_reciprocal(pos, q, ORTHO, ALPHA, 14)
    errors = {}
    for order in (4, 5):
        _, g = jax.value_and_grad(
            lambda x, o=order: spme_reciprocal_energy(x, qj, mask, b, (32, 32, 32), ALPHA, o)
        )(p)
        errors[order] = rel(-g, f_exact)
    assert errors[5] < 1e-4
    assert errors[5] < errors[4]


@pytest.mark.parametrize("shape", sorted(BOXES))
def test_order5_custom_vjp_gradients_match_finite_differences(shape):
    box, dims = BOXES[shape], GRIDS["even"]
    pos, q = system(box, n=12)
    p, qj, b = jx(pos, q, box)
    mask = jnp.ones(len(q), dtype=bool)

    def energy(x, c, bx):
        return spme_energy_with_forces(x, c, mask, bx, dims, ALPHA, 5, False)

    grads = jax.grad(energy, argnums=(0, 1, 2))(p, qj, b)
    rng = np.random.default_rng(1)
    h = 1e-5
    for arg, grad in enumerate(grads):
        args = [p, qj, b]
        direction = rng.standard_normal(args[arg].shape)
        if arg == 2 and direction.ndim == 2:
            direction = np.tril(direction)
        plus, minus = list(args), list(args)
        plus[arg] = args[arg] + h * direction
        minus[arg] = args[arg] - h * direction
        fd = (energy(*plus) - energy(*minus)) / (2 * h)
        np.testing.assert_allclose(float(jnp.sum(grad * direction)), float(fd), rtol=1e-6)


@pytest.mark.parametrize("shape", sorted(BOXES))
def test_order5_pallas_interpret_matches_oracle(shape):
    box, dims = BOXES[shape], GRIDS["even"]
    tri = shape == "triclinic"
    pos, q = system(box, n=40)
    p, qj, b = jx(pos, q, box)
    mask = jnp.ones(len(q), dtype=bool)
    ref_mesh = _spread_charges_reference(p, qj, mask, b, grid_dims=dims, order=5)
    mesh = spread_charges_pallas(p, qj, mask, b, dims, 5, interpret=True, is_triclinic=tri)
    np.testing.assert_allclose(mesh, ref_mesh, rtol=1e-10, atol=1e-10)

    e_ref, f_ref = oracle(pos, q, box, dims, 5)
    with jax.ensure_compile_time_eval():
        from prolix.physics.pme import influence_function

        green = influence_function(dims, b, ALPHA, 5)
    theta = jnp.fft.irfftn(jnp.fft.rfftn(mesh) * green, s=dims, axes=(0, 1, 2)) * np.prod(dims)
    assert abs(0.5 * COULOMB_CONSTANT * float(jnp.sum(mesh * theta)) - e_ref) <= 1e-8 * abs(e_ref)
    dpos, dq = gather_pallas(p, qj, mask, b, theta, dims, 5, interpret=True, is_triclinic=tri)
    assert rel(-COULOMB_CONSTANT * dpos, f_ref) < 1e-8  # gather returns dE/dr, not the force
    assert abs(0.5 * COULOMB_CONSTANT * float(jnp.sum(qj * dq)) - e_ref) <= 1e-8 * abs(e_ref)

    f_op, dq_op = make_gather_op(dims, 5, is_triclinic=tri, context=Context(kernels=False))(
        p, qj, mask, b, theta
    )
    np.testing.assert_allclose(f_op, dpos, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(dq_op, dq, rtol=1e-10, atol=1e-10)
    op_mesh = make_spread_op(dims, 5, is_triclinic=tri, context=Context(kernels=False))(
        p, qj, mask, b
    )
    np.testing.assert_allclose(op_mesh, ref_mesh, rtol=1e-10, atol=1e-10)


def _clusters(span: int, dims, box):
    """32 atoms in two blocks of 16 whose base cells span exactly ``span`` cells per axis.

    The second block sits across the periodic boundary.
    """
    rng = np.random.default_rng(5)
    cells = []
    for start in (3, dims[0] - 2):
        offsets = rng.integers(0, span + 1, size=(16, 3))
        offsets[0], offsets[1] = 0, span
        cells.append(start + offsets)
    frac = (np.vstack(cells) + rng.uniform(0.05, 0.95, size=(32, 3))) / np.array(dims)
    q = rng.standard_normal(32)
    return (frac % 1.0) * box, q - q.mean()


def _brick_case(span, interpret, dtype):
    dims = (16, 16, 16)
    pos, q = _clusters(span, dims, ORTHO)
    p, qj, b = jx(pos, q, ORTHO, dtype=dtype)
    mask = jnp.ones(len(q), dtype=bool)
    mesh = spread_charges_pallas(p, qj, mask, b, dims, 5, interpret=interpret)
    ref = _spread_charges_reference(*jx(pos, q), mask, jnp.asarray(ORTHO), grid_dims=dims, order=5)
    return np.asarray(mesh, dtype=np.float64), np.asarray(ref)


@pytest.mark.parametrize("span", [3, 4])
@pytest.mark.parametrize("brick", ["on", "off"])
def test_order5_brick_spread_interpret(monkeypatch, span, brick):
    """Span 3 is the widest that fits the 8-cell brick at order 5; span 4 must fall back."""
    monkeypatch.setenv("PROLIX_PME_FORCE_BRICK" if brick == "on" else "PROLIX_PME_DISABLE_BRICK", "1")
    mesh, ref = _brick_case(span, True, jnp.float64)
    np.testing.assert_allclose(mesh, ref, rtol=1e-10, atol=1e-10)


@pytest.mark.skipif(not _triton_gpu_available(), reason="needs a Triton GPU")
@pytest.mark.parametrize("span", [3, 4])
@pytest.mark.parametrize("brick", ["on", "off"])
def test_order5_brick_spread_gpu(monkeypatch, span, brick):
    if brick == "off":
        monkeypatch.setenv("PROLIX_PME_DISABLE_BRICK", "1")
    mesh, ref = _brick_case(span, False, jnp.float32)
    np.testing.assert_allclose(mesh, ref, rtol=0, atol=5e-6)


@pytest.mark.skipif(not _triton_gpu_available(), reason="needs a Triton GPU")
@pytest.mark.parametrize("n_replicas", [1, 3])
@pytest.mark.parametrize("shape", sorted(BOXES))
def test_order5_pallas_gpu_matches_oracle(shape, n_replicas):
    box, dims = BOXES[shape], (24, 24, 24)
    tri = shape == "triclinic"
    systems = [system(box, n=200, seed=s) for s in range(n_replicas)]
    pos = np.stack([s[0] for s in systems])
    q = np.stack([s[1] for s in systems])
    mask = jnp.ones(q.shape, dtype=bool)
    boxes = jnp.asarray(np.broadcast_to(box, (n_replicas, *box.shape)), dtype=jnp.float32)
    p, qj = jx(pos, q, dtype=jnp.float32)
    mesh = spread_charges_pallas(p, qj, mask, boxes, dims, 5, interpret=False, is_triclinic=tri)
    from prolix.physics.pme import influence_function

    green = influence_function(dims, jnp.asarray(box), ALPHA, 5)
    theta = jnp.fft.irfftn(
        jnp.fft.rfftn(mesh.astype(jnp.float64), axes=(1, 2, 3)) * green, s=dims, axes=(1, 2, 3)
    ) * np.prod(dims)
    dpos, dq = gather_pallas(
        p, qj, mask, boxes, theta.astype(jnp.float32), dims, 5, interpret=False, is_triclinic=tri
    )
    for i in range(n_replicas):
        e_ref, f_ref = oracle(pos[i], q[i], box, dims, 5)
        assert rel(-COULOMB_CONSTANT * np.asarray(dpos[i], np.float64), f_ref) < 1e-5
        e = 0.5 * COULOMB_CONSTANT * float(np.sum(q[i] * np.asarray(dq[i], np.float64)))
        assert abs(e - e_ref) <= 1e-5 * abs(e_ref)
        assert rel(-COULOMB_CONSTANT * np.asarray(dpos[i], np.float64), oracle(pos[i], q[i], box, dims, 4)[1]) > 1e-5


def test_order5_lowered_stablehlo_is_portable():
    pos, q = system(ORTHO)
    p, qj, b = jx(pos, q, ORTHO)
    mask = jnp.ones(len(q), dtype=bool)

    def energy(x, c):
        return spme_energy_with_forces(x, c, mask, b, (16, 16, 16), ALPHA, 5, True)

    with export.export_context():
        text = jax.jit(jax.value_and_grad(energy, argnums=(0, 1))).lower(p, qj).as_text()
    for marker in ("triton", "mosaic", "pallas", "xla.gpu", "cublas", "cusolver"):
        assert marker not in text.lower()


def test_order5_accepted_by_config_and_knobs_order6_rejected():
    assert ProlixOpenMMConfig(pme_order=5).pme_order == 5
    assert parse_platform_properties({"PmeOrder": "5"}).pme_order == 5
    assert ProlixOpenMMConfig().pme_order == 4
    assert KnobSurface().nonbonded.pme_order == 4
    assert lower_knob_surface(KnobSurface(nonbonded=NonbondedControls(pme_order=5)))["pme_order"] == 5
    with pytest.raises(ValueError):
        ProlixOpenMMConfig(pme_order=6)
    with pytest.raises(ValueError):
        lower_knob_surface(KnobSurface(nonbonded=NonbondedControls(pme_order=6)))


def test_paths_without_order5_fail_loudly():
    pos, q = system(ORTHO, n=8)
    p, qj, b = jx(pos, q, ORTHO, dtype=jnp.float32)
    mask = jnp.ones(8, dtype=bool)
    assert not can_use_ffi_spme(order=5)
    with pytest.raises(ValueError, match="pme_order=5"):
        require_ffi_spme(order=5)
    with pytest.raises(NotImplementedError):
        spread_charges_pallas_ragged(p[None], qj[None], mask[None], b[None], (16, 16, 16), order=5)
    with pytest.raises(NotImplementedError):
        gather_pallas_ragged(
            p[None], qj[None], mask[None], b[None], jnp.zeros((1, 16, 16, 16)), (16, 16, 16), order=5
        )
    with pytest.raises(NotImplementedError, match="ik_rms16|euler"):
        _bspline_modulation(jnp.fft.rfftfreq(16), 16, 5, deconv_mode="ik_rms16")
    with pytest.raises(NotImplementedError):
        _bspline_stencil(p, qj, mask, b, (16, 16, 16), order=6)


@pytest.mark.parametrize("run_mode_pinned", ["jax", "ragged_tile_pairs"])
def test_ensemble_plan_runner_without_order5_raises(run_mode_pinned):
    """Runners that build their energy from ``bundle_md`` must refuse order 5, not run order 4."""
    bundle = _make_test_bundle(cutoff=9.0, seed=1)
    ks = KnobSurface(nonbonded=NonbondedControls(pme_order=5, pme_grid_dims=(24, 24, 24)))
    plan = EnsemblePlan.from_bundle(bundle, knob_surface=ks, use_pallas=False)
    with pytest.raises((NotImplementedError, ValueError), match="pme_order=5|ragged"):
        if run_mode_pinned == "jax":
            plan.run(2, 0.5, 0.6, run_mode="inference")
        else:
            plan.run(2, 0.5, 0.6, run_mode="inference", nonbonded_engine="ragged_tile_pairs")


@pytest.mark.parametrize("run_mode_pinned", ["jax", "ragged_tile_pairs"])
def test_ensemble_plan_runner_without_order3_raises(run_mode_pinned):
    """Order 3 is guarded like order 5: non-Morton runners compute order 4 and must refuse.

    Args:
        run_mode_pinned: Runner to pin, ``"jax"`` for the default path or ``"ragged_tile_pairs"``.

    Returns:
        None. Asserts that the run raises ``NotImplementedError`` or ``ValueError``.
    """
    bundle = _make_test_bundle(cutoff=9.0, seed=1)
    ks = KnobSurface(nonbonded=NonbondedControls(pme_order=3, pme_grid_dims=(24, 24, 24)))
    plan = EnsemblePlan.from_bundle(bundle, knob_surface=ks, use_pallas=False)
    with pytest.raises((NotImplementedError, ValueError), match="pme_order=3|ragged"):
        if run_mode_pinned == "jax":
            plan.run(2, 0.5, 0.6, run_mode="inference")
        else:
            plan.run(2, 0.5, 0.6, run_mode="inference", nonbonded_engine="ragged_tile_pairs")


@pytest.mark.parametrize("pme_order", [3, 5])
def test_pme_order_guard_rejects_non_default_orders(pme_order):
    """The guard refuses every order other than the default 4 on a periodic explicit bundle.

    Args:
        pme_order: Requested PME order, 3 or 5.

    Returns:
        None. Asserts that the guard raises ``NotImplementedError``.
    """
    bundle = _make_test_bundle(cutoff=9.0, seed=1)
    ks = KnobSurface(nonbonded=NonbondedControls(pme_order=pme_order, pme_grid_dims=(24, 24, 24)))
    plan = EnsemblePlan.from_bundle(bundle, knob_surface=ks, use_pallas=False)
    with pytest.raises(NotImplementedError, match=f"pme_order={pme_order} is not supported"):
        plan._require_pme_order_path([bundle], "ragged tile-pair")


def test_pme_order_guard_accepts_default_order4():
    """Order 4 (the default) must pass the guard on the same periodic explicit bundle.

    Args:
        None.

    Returns:
        None. Asserts that the guard returns without raising.
    """
    bundle = _make_test_bundle(cutoff=9.0, seed=1)
    ks = KnobSurface(nonbonded=NonbondedControls(pme_order=4, pme_grid_dims=(24, 24, 24)))
    plan = EnsemblePlan.from_bundle(bundle, knob_surface=ks, use_pallas=False)
    plan._require_pme_order_path([bundle], "ragged tile-pair")


@pytest.mark.parametrize(("bundle_order", "raises"), [(3, True), (4, False), (5, True)])
def test_pme_order_guard_reads_bundle_order_without_knob(bundle_order, raises):
    """With no knob surface the guard resolves the bundle's own ``pme_order``, as Morton does.

    Args:
        bundle_order: ``pme_order`` carried by the bundle object.
        raises: Whether the guard must raise for that order.

    Returns:
        None. Asserts the guard raises ``NotImplementedError`` only when ``raises`` is True.
    """
    bundle = _make_test_bundle(cutoff=9.0, seed=1)
    plan = EnsemblePlan.from_bundle(bundle, use_pallas=False)
    assert plan.knob_surface is None
    tagged = SimpleNamespace(shape_spec=bundle.shape_spec, pme_order=bundle_order)
    if raises:
        with pytest.raises(NotImplementedError, match=f"pme_order={bundle_order} is not supported"):
            plan._require_pme_order_path([tagged], "ragged tile-pair")
    else:
        plan._require_pme_order_path([tagged], "ragged tile-pair")


@pytest.mark.parametrize(("knob_order", "bundle_order", "raises"), [(4, 3, False), (3, 4, True)])
def test_pme_order_guard_knob_takes_precedence_over_bundle(knob_order, bundle_order, raises):
    """With a knob surface the knob's ``pme_order`` wins over the bundle field, as in Morton.

    Args:
        knob_order: ``pme_order`` on the knob surface.
        bundle_order: ``pme_order`` carried by the bundle object.
        raises: Whether the guard must raise.

    Returns:
        None. Asserts the guard raises ``NotImplementedError`` only when ``raises`` is True.
    """
    bundle = _make_test_bundle(cutoff=9.0, seed=1)
    ks = KnobSurface(nonbonded=NonbondedControls(pme_order=knob_order, pme_grid_dims=(24, 24, 24)))
    plan = EnsemblePlan.from_bundle(bundle, knob_surface=ks, use_pallas=False)
    tagged = SimpleNamespace(shape_spec=bundle.shape_spec, pme_order=bundle_order)
    if raises:
        with pytest.raises(NotImplementedError, match=f"pme_order={knob_order} is not supported"):
            plan._require_pme_order_path([tagged], "ragged tile-pair")
    else:
        plan._require_pme_order_path([tagged], "ragged tile-pair")


@pytest.mark.skipif(not _triton_gpu_available(), reason="needs a Triton GPU")
def test_ensemble_plan_morton_runner_uses_requested_order():
    """The Morton SoA runner must build different forces for orders 4 and 5."""
    forces = {}
    for order in (4, 5):
        bundle = _make_test_bundle(cutoff=9.0, dtype=jnp.float32, seed=1)
        ks = KnobSurface(
            nonbonded=NonbondedControls(
                pme_order=order, cutoff_angstrom=9.0, pme_grid_dims=(24, 24, 24)
            )
        )
        plan = EnsemblePlan.from_bundle(
            bundle, knob_surface=ks, nonbonded_engine="morton_tile_pairs", precision="single"
        )
        traj = plan.run(3, 0.5, 0.6, seed=0, run_mode="inference", use_neighbor_list=True)
        forces[order] = np.asarray(traj.positions)
    assert np.max(np.abs(forces[5] - forces[4])) > 0.0
    assert np.all(np.isfinite(forces[5]))


@pytest.mark.parametrize("order", [4, 5])
def test_openmm_context_host_path_uses_requested_order(order):
    """``ProlixContext`` PME forces follow ``pme_order``: order 5 matches the order-5 oracle."""
    openmm = pytest.importorskip("openmm")
    unit = pytest.importorskip("openmm.unit")
    n, box_nm, dims = 30, 2.4, (24, 24, 24)
    pos, q = system(np.full(3, box_nm * 10.0), n=n, seed=3)
    q *= 0.3
    q -= q.mean()
    sys_omm = openmm.System()
    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.PME)
    nb.setCutoffDistance(0.9)
    nb.setPMEParameters(ALPHA * 10.0, *dims)
    for i in range(n):
        sys_omm.addParticle(16.0)
        nb.addParticle(float(q[i]), 0.3, 0.0)
    sys_omm.addForce(nb)
    sys_omm.setDefaultPeriodicBoxVectors(
        openmm.Vec3(box_nm, 0, 0), openmm.Vec3(0, box_nm, 0), openmm.Vec3(0, 0, box_nm)
    )

    def forces(pme_order):
        ctx = ProlixContext(
            sys_omm,
            openmm.VerletIntegrator(0.001),
            config=ProlixOpenMMConfig(pme_order=pme_order, precision="double"),
        )
        ctx.setPositions(pos * 0.1 * unit.nanometer)
        state = ctx.getState(getForces=True)
        return np.asarray(
            state.getForces(asNumpy=True).value_in_unit(unit.kilocalories_per_mole / unit.angstrom)
        )

    # Direct space does not depend on the order, so the difference is the reciprocal difference.
    if order == 4:
        assert np.linalg.norm(forces(4) - forces(3)) > 0.0
        return
    box = np.full(3, box_nm * 10.0)
    expected = oracle(pos, q, box, dims, 5)[1] - oracle(pos, q, box, dims, 4)[1]
    assert rel(forces(5) - forces(4), expected) < 1e-4
