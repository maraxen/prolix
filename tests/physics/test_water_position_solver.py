"""Water position solver option (D-11, debt 4071): "horn" (default) vs "reference_shake".

Both solvers give exact bond lengths, so lengths alone cannot tell them apart. The option is pinned
by (a) agreement with an independent numpy SHAKE (arm D of ``bench_water_constraint_4071``),
(b) the mass-weighted correction lying along the REFERENCE bonds and (c) differing from Horn.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from prolix.knob_surface import ConstraintControls
from prolix.openmm.config import ProlixOpenMMConfig
from prolix.physics import settle
from prolix.physics.constraints import make_constraint
from prolix.physics.fltflt_pallas import ff_from_float64, ff_to_float64

SHAKE = "reference_shake"
ROH, RHH, MO, MH = 0.9572, 1.5139, 15.999, 1.008
MASSES = np.array([MO, MH, MH])
INCIDENCE = np.array([[-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0], [0.0, -1.0, 1.0]])  # O-H1, O-H2, H1-H2
LENGTHS = np.array([ROH, ROH, RHH])

ORTHO = np.array([9.0, 10.0, 11.0])
TRICLINIC = np.array([[9.0, 0.0, 0.0], [2.0, 10.0, 0.0], [-1.5, 2.5, 11.0]])


def _template() -> np.ndarray:
    half = RHH / 2.0
    mid = np.sqrt(ROH**2 - half**2)
    xyz = np.array([[0.0, 0.0, 0.0], [half, -mid, 0.0], [-half, -mid, 0.0]])
    return xyz - MASSES @ xyz / MASSES.sum()


def _rotations(axes: np.ndarray, angles: np.ndarray) -> np.ndarray:
    a = axes / np.linalg.norm(axes, axis=1, keepdims=True)
    k = np.zeros((len(a), 3, 3))
    k[:, 0, 1], k[:, 0, 2], k[:, 1, 2] = -a[:, 2], a[:, 1], -a[:, 0]
    k -= np.swapaxes(k, 1, 2)
    s, c = np.sin(angles)[:, None, None], np.cos(angles)[:, None, None]
    return np.eye(3) + s * k + (1.0 - c) * (k @ k)


def _waters(n: int = 64, angle: float = 0.12, noise: float = 0.02, seed: int = 0):
    """Rigid reference waters and a rotated, perturbed unconstrained copy, both (n, 3, 3)."""
    rng = np.random.default_rng(seed)
    orient = _rotations(rng.normal(size=(n, 3)), rng.uniform(0.0, np.pi, n))
    old = np.einsum("nij,aj->nai", orient, _template())
    old = old + rng.uniform(2.0, 7.0, size=(n, 1, 3))
    com = np.einsum("a,nai->ni", MASSES, old) / MASSES.sum()
    step = _rotations(rng.normal(size=(n, 3)), np.full(n, angle))
    new = np.einsum("nij,naj->nai", step, old - com[:, None]) + com[:, None]
    return old, new + rng.normal(scale=noise, size=new.shape)


def _reference_shake(old: np.ndarray, new: np.ndarray, iters: int = 12) -> np.ndarray:
    """Independent numpy SHAKE along the old bonds."""
    coupling = (INCIDENCE / MASSES) @ INCIDENCE.T
    s = INCIDENCE @ old
    g = np.zeros((len(new), 3))
    for _ in range(iters):
        x = new + (INCIDENCE.T @ (g[..., None] * s)) / MASSES[:, None]
        r = INCIDENCE @ x
        sigma = np.sum(r * r, axis=-1) - LENGTHS**2
        jac = 2.0 * coupling * (r @ np.swapaxes(s, -1, -2))
        g = g - np.linalg.solve(jac, sigma[..., None])[..., 0]
    return new + (INCIDENCE.T @ (g[..., None] * s)) / MASSES[:, None]


def _bond_error(x: np.ndarray) -> float:
    return float(np.max(np.abs(np.linalg.norm(INCIDENCE @ x, axis=-1) - LENGTHS)))


def _flat(x: np.ndarray) -> jnp.ndarray:
    return jnp.asarray(x.reshape(-1, 3), dtype=jnp.float64)


def _indices(n: int) -> jnp.ndarray:
    return jnp.arange(3 * n, dtype=jnp.int32).reshape(n, 3)


def _settle(old, new, box=None, **kw) -> np.ndarray:
    n = len(old)
    box_j = None if box is None else jnp.asarray(box, dtype=jnp.float64)
    out = settle.settle_positions(_flat(new), _flat(old), _indices(n), box=box_j, **kw)
    return np.asarray(out).reshape(n, 3, 3)


def _lanes(x: np.ndarray, dtype=jnp.float64) -> tuple[Any, Any, Any]:
    """(n, 3, 3) -> three atoms of three component lanes."""
    atoms = [tuple(jnp.asarray(x[:, a, c], dtype=dtype) for c in range(3)) for a in range(3)]
    return atoms[0], atoms[1], atoms[2]


def _unlanes(atoms) -> np.ndarray:
    return np.stack([np.stack([np.asarray(v) for v in atom], axis=-1) for atom in atoms], axis=1)


def _box_tuple(box: np.ndarray) -> Any:
    """``(Lx, Ly, Lz)`` or, in ``tril`` order, ``(ax, bx, by, cx, cy, cz)``."""
    vals = box if box.ndim == 1 else box[np.tril_indices(3)]
    return tuple(jnp.asarray(float(v), dtype=jnp.float64) for v in vals)


def _lattice(box: np.ndarray) -> np.ndarray:
    return np.diag(box) if box.ndim == 1 else box


def _min_image_np(d: np.ndarray, box: np.ndarray) -> np.ndarray:
    lat = _lattice(box)
    frac = d @ np.linalg.inv(lat)
    return (frac - np.floor(frac + 0.5)) @ lat


def _wrap_atoms(x: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Wrap every atom independently into the cell, as ``shift_fn`` does."""
    lat = _lattice(box)
    frac = x @ np.linalg.inv(lat)
    return (frac - np.floor(frac)) @ lat


def test_settle_positions_option_matches_reference_and_old_bond_directions():
    """The option equals the numpy SHAKE and corrects along the old bonds, unlike Horn."""
    old, new = _waters()
    got = _settle(old, new, water_position_solver=SHAKE)
    np.testing.assert_allclose(got, _reference_shake(old, new), rtol=0, atol=1e-12)
    assert _bond_error(got) < 1e-12

    # m * dx must be a combination of the three OLD bond vectors (net zero momentum).
    impulse = (got - new) * MASSES[:, None]
    np.testing.assert_allclose(impulse.sum(axis=1), 0.0, rtol=0, atol=1e-12)
    normal = np.cross(old[:, 1] - old[:, 0], old[:, 2] - old[:, 0])
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    assert np.max(np.abs(np.einsum("nai,ni->na", impulse, normal))) < 1e-11

    horn = _settle(old, new)
    assert _bond_error(horn) < 1e-8
    assert np.max(np.abs(horn - got)) > 1e-5


def test_default_is_horn():
    """Omitting the option is bit-for-bit the explicit Horn path."""
    old, new = _waters()
    np.testing.assert_array_equal(_settle(old, new), _settle(old, new, water_position_solver="horn"))
    assert ConstraintControls().water_position_solver == "horn"
    assert ProlixOpenMMConfig().water_position_solver == "horn"


def test_rigid_rotation_is_not_damped():
    """A pure rigid rotation already satisfies the constraints and is returned unchanged."""
    old, new = _waters(angle=0.3, noise=0.0)
    np.testing.assert_allclose(_settle(old, new, water_position_solver=SHAKE), new, rtol=0, atol=1e-12)


def test_non_rigid_reference_still_reaches_target_lengths():
    """A mildly distorted reference only changes directions, not the target lengths."""
    old, new = _waters()
    old = old + np.random.default_rng(5).normal(scale=0.03, size=old.shape)
    assert _bond_error(_settle(old, new, water_position_solver=SHAKE)) < 1e-12


@pytest.mark.parametrize("box", [ORTHO, TRICLINIC], ids=["ortho", "triclinic"])
@pytest.mark.parametrize("path", ["settle_positions", "vec3", "fltflt"])
def test_face_straddling_waters_match_unwrapped(box, path):
    """Independently wrapped old and new atoms give the unwrapped answer modulo the lattice."""
    old, new = _waters(n=64)
    # Put each oxygen next to a cell face/corner so most molecules are split by wrapping.
    rng = np.random.default_rng(3)
    target = (rng.integers(0, 2, size=(64, 3)) + rng.uniform(-0.02, 0.02, size=(64, 3))) @ _lattice(box)
    shift = (target - old[:, 0])[:, None]
    old, new = old + shift, new + shift
    old_w, new_w = _wrap_atoms(old, box), _wrap_atoms(new, box)
    split = np.linalg.norm(old_w[:, 1] - old_w[:, 0], axis=-1) > 2.0
    assert split.any()

    want = _reference_shake(old, new)
    if path == "settle_positions":
        got = _settle(old_w, new_w, box=box, water_position_solver=SHAKE)
    elif path == "vec3":
        atoms = settle._settle_water_vec3(
            *_lanes(old_w), *_lanes(new_w), ROH, RHH, MO, MH, _box_tuple(box), True,
            water_position_solver=SHAKE,
        )
        got = _unlanes(atoms)
    else:
        def lift(x) -> tuple[Any, Any, Any]:
            """Component lanes as FltFlt pairs."""
            a, b, c = (tuple(ff_from_float64(v) for v in atom) for atom in _lanes(x))
            return a, b, c

        box_f32 = tuple(v.astype(jnp.float32) for v in _box_tuple(box))  # exact for these cells
        atoms = settle._settle_water_fltflt_vec3(
            *lift(old_w), *lift(new_w), ROH, RHH, MO, MH, box_f32, True,
            water_position_solver=SHAKE,
        )
        got = _unlanes([[ff_to_float64(v) for v in atom] for atom in atoms])

    atol = 1e-6 if path == "fltflt" else 1e-10
    np.testing.assert_allclose(_min_image_np(got - want, box), 0.0, rtol=0, atol=atol)
    np.testing.assert_allclose(got - got[:, :1], want - want[:, :1], rtol=0, atol=atol)


@pytest.mark.parametrize(
    ("dtype", "use_f32_math", "atol"),
    [(jnp.float64, False, 1e-12), (jnp.float64, True, 1e-12), (jnp.float32, False, 5e-6)],
)
def test_vec3_precision_modes(dtype, use_f32_math, atol):
    """The Pallas helper in float64, hybrid float32-Jacobian and float32 modes."""
    old, new = _waters()
    atoms = settle._settle_water_vec3(
        *_lanes(old, dtype), *_lanes(new, dtype), ROH, RHH, MO, MH, None, False,
        use_f32_math=use_f32_math, water_position_solver=SHAKE,
    )
    got = _unlanes(atoms).astype(np.float64)
    np.testing.assert_allclose(got, _reference_shake(old, new), rtol=0, atol=atol)


def test_padded_row_is_inert_with_finite_gradient():
    """A zero-filled padding row changes nothing and leaks no NaN into gradients."""
    old, new = _waters(n=1)
    wi = jnp.asarray([[0, 1, 2], [0, 0, 0]], dtype=jnp.int32)
    mask = jnp.asarray([True, False])

    def loss(x):
        """Scalar of the constrained positions."""
        out = settle.settle_positions(
            x, _flat(old), wi, water_mask=mask, water_position_solver=SHAKE
        )
        return jnp.sum(out**2)

    out = settle.settle_positions(
        _flat(new), _flat(old), wi, water_mask=mask, water_position_solver=SHAKE
    )
    np.testing.assert_allclose(np.asarray(out), _reference_shake(old, new)[0], rtol=0, atol=1e-12)
    assert np.all(np.isfinite(np.asarray(jax.grad(loss)(_flat(new)))))


def _kernel_pre_force(x, p, dt, solver, accumulator_mode=None):
    n = x.shape[0] // 3
    mass = jnp.asarray(np.tile(MASSES, n)[:, None])
    out = settle.pallas_baoab_pre_force(
        x, p, jnp.zeros_like(x), mass, jax.random.PRNGKey(0), _indices(n), None, None, dt, 0.0, 0.0,
        interpret=True, accumulator_mode=accumulator_mode, water_position_solver=solver,
    )
    return np.asarray(out[0]).reshape(n, 3, 3), np.asarray(out[1]).reshape(n, 3, 3)


def _rigid_body_momenta(x: np.ndarray, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    com = np.einsum("a,nai->ni", MASSES, x) / MASSES.sum()
    omega = rng.normal(scale=0.5, size=(len(x), 1, 3))
    vel = rng.normal(scale=0.1, size=(len(x), 1, 3)) + np.cross(omega, x - com[:, None])
    return vel * MASSES[:, None]


def test_kernel_matches_helper_composition_at_gamma_zero():
    """gamma=0, zero force: two constrained half drifts, each followed by the R step."""
    x0, _ = _waters(n=16)
    p0 = _rigid_body_momenta(x0)
    dt = 0.04
    h = 0.5 * dt
    got_x, got_p = _kernel_pre_force(_flat(x0), _flat(p0), dt, SHAKE)

    origin = x0[:, :1]
    q = x0 - origin
    p = p0
    ones = jnp.ones((16,), dtype=jnp.float64)
    for _ in range(2):
        unc = q + h * p / MASSES[:, None]
        con = _unlanes(
            settle._settle_water_vec3(
                *_lanes(q), *_lanes(unc), ROH, RHH, MO, MH, None, False, water_position_solver=SHAKE
            )
        )
        p = _unlanes(
            settle._r_step_and_am_vec3(
                *_lanes(unc), *_lanes(con), *_lanes(p), MO * ones, MH * ones, MH * ones,
                jnp.asarray(h), MO, MH, None, False, inv_half_dt_in=jnp.asarray(1.0 / h),
            )
        )
        q = con
    np.testing.assert_allclose(got_x, origin + q, rtol=0, atol=1e-10)
    np.testing.assert_allclose(got_p, p, rtol=0, atol=1e-10)

    horn_x, _ = _kernel_pre_force(_flat(x0), _flat(p0), dt, "horn")
    assert np.max(np.abs(horn_x - got_x)) > 1e-7


def test_fltflt_kernel_path_receives_option():
    """The fltflt accumulator mode honours the option (interpret mode runs the pure-JAX mirror)."""
    x0, _ = _waters(n=16)
    p0 = _rigid_body_momenta(x0)
    shake_x, _ = _kernel_pre_force(_flat(x0), _flat(p0), 0.04, SHAKE, accumulator_mode="fltflt")
    horn_x, _ = _kernel_pre_force(_flat(x0), _flat(p0), 0.04, "horn", accumulator_mode="fltflt")
    ref_x, _ = _kernel_pre_force(_flat(x0), _flat(p0), 0.04, SHAKE)
    assert _bond_error(shake_x) < 1e-6
    np.testing.assert_allclose(shake_x, ref_x, rtol=0, atol=1e-6)
    assert np.max(np.abs(horn_x - shake_x)) > 1e-7


def test_settle_langevin_pure_jax_path_keeps_constraints():
    """The pure-JAX integrator path honours the option."""
    old, _ = _waters(n=4)
    old = old + np.arange(4)[:, None, None] * np.array([8.0, 0.0, 0.0])
    x = _flat(old)

    def energy(r, **_):
        """Weak harmonic well."""
        return 0.5 * 0.01 * jnp.sum(r**2)

    def run(solver):
        """Five steps with the given solver."""
        init, apply = settle.settle_langevin(
            energy, lambda r, dr: r + dr, dt=0.02, kT=0.6, gamma=1.0,
            mass=jnp.asarray(np.tile(MASSES, 4)), water_indices=_indices(4), use_pallas=False,
            water_position_solver=solver,
        )
        state = init(jax.random.PRNGKey(0), x)
        for _ in range(5):
            state = apply(state)
        return np.asarray(state.positions).reshape(4, 3, 3)

    shake, horn = run(SHAKE), run("horn")
    assert _bond_error(shake) < 1e-11
    assert np.max(np.abs(shake - horn)) > 1e-9


def test_constraint_factory_config_and_validation():
    """make_constraint forwards the option and unknown names are rejected."""
    old, new = _waters()
    algo = make_constraint(water_indices=_indices(64), water_position_solver=SHAKE)
    mass = jnp.asarray(np.tile(MASSES, 64)[:, None])
    got = np.asarray(algo.apply_positions(_flat(old), _flat(new), mass)).reshape(64, 3, 3)
    np.testing.assert_allclose(got, _reference_shake(old, new), rtol=0, atol=1e-12)

    with pytest.raises(ValueError, match="water_position_solver"):
        ProlixOpenMMConfig(water_position_solver="shake")
    with pytest.raises(ValueError, match="water_position_solver"):
        _settle(old, new, water_position_solver="shake")
    with pytest.raises(ValueError, match="water_position_solver"):
        make_constraint(water_indices=_indices(64), water_position_solver="nope")


@pytest.mark.parametrize(
    ("dtype", "use_f32_math", "bond_tol"),
    [(jnp.float64, False, 1e-12), (jnp.float64, True, 1e-12), (jnp.float32, False, 2e-6)],
)
def test_stated_convergence_bound(dtype, use_f32_math, bond_tol):
    """The docstring bound: 0.5 rad rotation plus 0.05 A noise converges in the fixed iterations."""
    old, new = _waters(n=2048, angle=0.5, noise=0.05, seed=11)
    atoms = settle._settle_water_vec3(
        *_lanes(old, dtype), *_lanes(new, dtype), ROH, RHH, MO, MH, None, False,
        use_f32_math=use_f32_math, water_position_solver=SHAKE,
    )
    assert _bond_error(_unlanes(atoms).astype(np.float64)) < bond_tol


# --- Failure detection -------------------------------------------------------------------------


@pytest.mark.parametrize("path", ["settle_positions", "vec3", "fltflt"])
def test_unconverged_water_is_non_finite_not_silently_wrong(path):
    """Grossly distorted waters come back non-finite; every finite water satisfies its bonds."""
    old, new = _waters(n=2048, angle=0.0, noise=0.3, seed=7)
    if path == "settle_positions":
        got = _settle(old, new, water_position_solver=SHAKE)
    elif path == "vec3":
        got = _unlanes(
            settle._settle_water_vec3(
                *_lanes(old), *_lanes(new), ROH, RHH, MO, MH, None, False,
                water_position_solver=SHAKE,
            )
        )
    else:
        def lift(x) -> tuple[Any, Any, Any]:
            """Component lanes as FltFlt pairs."""
            a, b, c = (tuple(ff_from_float64(v) for v in atom) for atom in _lanes(x))
            return a, b, c

        atoms = settle._settle_water_fltflt_vec3(
            *lift(old), *lift(new), ROH, RHH, MO, MH, None, False, water_position_solver=SHAKE
        )
        got = _unlanes([[ff_to_float64(v) for v in atom] for atom in atoms])
    finite = np.isfinite(got).all(axis=(1, 2))
    assert (~finite).any() and finite.any()
    assert _bond_error(got[finite]) < 1e-5
    with pytest.raises(FloatingPointError, match="reference_shake"):
        settle.check_water_positions_finite(jnp.asarray(got))


def test_degenerate_reference_is_reported():
    """A collinear, zero-length reference cannot be solved and must not pass."""
    old, new = _waters(n=2)
    old[1] = old[1, :1]
    got = _settle(old, new, water_position_solver=SHAKE)
    assert np.isfinite(got[0]).all()
    assert not np.isfinite(got[1]).any()


# --- Routing through the public objects --------------------------------------------------------


def test_every_kernel_call_site_passes_the_option():
    """Static guard for call sites that CPU tests cannot execute (Pallas fltflt and vec3)."""
    tree = ast.parse(Path(settle.__file__).read_text())
    names = {"_settle_water_vec3", "_settle_water_fltflt_vec3", "_settle_water_batch"}
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in names
    ]
    assert {c.func.id for c in calls if isinstance(c.func, ast.Name)} == names
    from prolix.api import ensemble_plan
    from prolix.openmm import context as context_module

    for module in (ensemble_plan, context_module):
        calls += [
            node
            for node in ast.walk(ast.parse(Path(module.__file__).read_text()))
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_pallas_baoab_pre_force_batch"
        ]
    for call in calls:
        values = [k.value for k in call.keywords if k.arg == "water_position_solver"]
        assert values, f"line {call.lineno}: water_position_solver not passed"
        # A forwarded variable, not a hard-coded name.
        assert not isinstance(values[0], ast.Constant), f"line {call.lineno}: hard-coded solver"


def _compiled_runner_keys(source: str, names: set[str]) -> list[ast.expr]:
    """Tuples that key a compiled runner: assignments to ``names`` and the key builders."""
    keys: list[ast.expr] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Tuple):
            if {getattr(t, "id", "") for t in node.targets} & names:
                keys.append(node.value)
        elif isinstance(node, ast.FunctionDef) and node.name in {
            "_make_cache_key",
            "_make_stacked_cache_key",
        }:
            keys.extend(
                r.value
                for r in ast.walk(node)
                if isinstance(r, ast.Return) and isinstance(r.value, ast.Tuple)
            )
    return keys


def test_every_compiled_runner_key_includes_the_solver():
    """Static guard: the Morton, ragged and context keys cannot all be reached on CPU."""
    from prolix.api import ensemble_plan
    from prolix.openmm import context as context_module

    # ensemble_plan's ``gb_key`` indexes a neighbor-list cache, not a compiled runner.
    keys = _compiled_runner_keys(Path(ensemble_plan.__file__).read_text(), {"cache_key"})
    keys += _compiled_runner_keys(Path(context_module.__file__).read_text(), {"r_key", "gb_key"})
    assert len(keys) == 6  # morton_soa, ragged, stacked, single, context Morton and GBSA
    for key in keys:
        used = {getattr(n, "id", getattr(n, "attr", None)) for n in ast.walk(key)}
        assert "water_position_solver" in used, f"key at line {key.lineno} omits the solver"


@pytest.mark.skipif(jax.default_backend() != "gpu", reason="compiled Pallas kernels need a GPU")
@pytest.mark.parametrize("accumulator_mode", [None, "fltflt"], ids=["default", "fltflt"])
def test_compiled_kernel_call_sites_honour_option(accumulator_mode):
    """The compiled kernels (not the interpret mirror) give the SHAKE answer, not Horn."""
    x0, _ = _waters(n=16)
    p0 = _rigid_body_momenta(x0)

    def run(solver, interpret, mode):
        """One compiled or interpreted pre-force call."""
        mass = jnp.asarray(np.tile(MASSES, 16)[:, None])
        out = settle.pallas_baoab_pre_force(
            _flat(x0), _flat(p0), jnp.zeros((48, 3)), mass, jax.random.PRNGKey(0), _indices(16),
            None, None, 0.04, 0.0, 0.0, interpret=interpret, accumulator_mode=mode,
            water_position_solver=solver,
        )
        return np.asarray(out[0]).reshape(16, 3, 3)

    shake = run(SHAKE, False, accumulator_mode)
    np.testing.assert_allclose(shake, run(SHAKE, True, None), rtol=0, atol=1e-5)
    assert np.max(np.abs(shake - run("horn", False, accumulator_mode))) > 1e-7


def _openmm_waters(n_side: int = 2) -> tuple[Any, Any, np.ndarray]:
    """A small periodic rigid-water box as ``(topology, system, positions_nm)``."""
    openmm = pytest.importorskip("openmm")
    app, unit = openmm.app, openmm.unit
    box_nm = 2.2
    system = openmm.System()
    system.setDefaultPeriodicBoxVectors(
        openmm.Vec3(box_nm, 0, 0), openmm.Vec3(0, box_nm, 0), openmm.Vec3(0, 0, box_nm)
    )
    topology = app.Topology()
    topology.setUnitCellDimensions(openmm.Vec3(box_nm, box_nm, box_nm) * unit.nanometer)
    chain = topology.addChain()
    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.PME)
    nb.setCutoffDistance(0.85 * unit.nanometer)
    template = _template() / 10.0
    positions = []
    for w in range(n_side**3):
        res = topology.addResidue("HOH", chain)
        atoms = [
            topology.addAtom(name, app.Element.getBySymbol(name[0]), res)
            for name in ("O", "H1", "H2")
        ]
        topology.addBond(atoms[0], atoms[1])
        topology.addBond(atoms[0], atoms[2])
        base = 3 * w
        for mass, charge, sigma, eps in ((MO, -0.834, 0.315, 0.636), (MH, 0.417, 0.04, 0.0),
                                         (MH, 0.417, 0.04, 0.0)):
            system.addParticle(mass)
            nb.addParticle(charge, sigma, eps)
        for i, j, length in ((0, 1, ROH), (0, 2, ROH), (1, 2, RHH)):
            system.addConstraint(base + i, base + j, length / 10.0)
            nb.addException(base + i, base + j, 0.0, 0.1, 0.0)
        cell = np.array([w % n_side, (w // n_side) % n_side, w // n_side**2])
        positions.append(template + (cell + 0.5) * box_nm / n_side)
    system.addForce(nb)
    return topology, system, np.concatenate(positions)


def _assert_option_reached(run) -> None:
    """Horn, SHAKE, Horn in one process (stale caches would repeat the first).

    The second Horn run is the control: it measures run-to-run scatter, so a difference from
    SHAKE cannot be noise from an unseeded generator.
    """
    horn, shake, again = run("horn"), run(SHAKE), run("horn")
    assert np.isfinite(shake).all()
    scatter = np.max(np.abs(horn - again))
    assert scatter < 1e-7
    assert np.max(np.abs(horn - shake)) > max(1e-6, 10.0 * scatter)


def _plan_positions(plan, **run_kw) -> np.ndarray:
    out = plan.run(10, dt=2.0, kT=0.6, seed=3, gamma=1.0, **run_kw)
    trajs = out if isinstance(out, list) else [out]
    return np.concatenate([np.asarray(t.positions)[-1] for t in trajs])


# Run modes chosen to cross the module-level plan caches. Which cache the Morton and ragged
# runners hit depends on the backend; this list does not force them.
_PLAN_CASES = {
    "trajectory": ((2,), {}),
    "inference": ((2,), {"run_mode": "inference"}),
    "inference_two_same": ((2, 2), {"run_mode": "inference"}),
    "inference_two_sizes": ((2, 3), {"run_mode": "inference"}),
}


@pytest.mark.parametrize("case", list(_PLAN_CASES))
@pytest.mark.parametrize("use_pallas", [False, True], ids=["pure_jax", "pallas_interpret"])
def test_from_openmm_systems_honours_config_solver(use_pallas, case):
    """``config.water_position_solver`` reaches the run without an explicit knob surface."""
    from prolix.api.ensemble_plan import EnsemblePlan

    sides, run_kw = _PLAN_CASES[case]
    boxes = [_openmm_waters(n) for n in sides]

    def run(solver):
        """Final positions for one solver."""
        plan = EnsemblePlan.from_openmm_systems(
            [b[1] for b in boxes],
            [b[2] for b in boxes],
            config=ProlixOpenMMConfig(water_position_solver=solver, pallas_interpret=True),
            use_pallas=use_pallas,
            use_pallas_pme=False,
        )
        assert plan.water_position_solver == solver
        return _plan_positions(plan, **run_kw)

    _assert_option_reached(run)


@pytest.mark.parametrize("form", ["bare_nm", "quantity_nm", "quantity_angstrom"])
def test_from_openmm_systems_reads_bare_positions_as_nm(form):
    """First-seen and repeated Systems both place the same coordinates, in Angstrom.

    Bare nm arrays were once read as Angstrom for the first-seen System only, giving 0.096 A
    O-H reference bonds that ``reference_shake`` cannot solve (Horn ignores the reference).
    """
    openmm = pytest.importorskip("openmm")
    from prolix.api.ensemble_plan import EnsemblePlan

    unit = openmm.unit
    _, system, pos = _openmm_waters()
    given = {
        "bare_nm": pos,
        "quantity_nm": pos * unit.nanometer,
        "quantity_angstrom": 10.0 * pos * unit.angstrom,
    }[form]
    plan = EnsemblePlan.from_openmm_systems([system, system], [given, given])

    for bundle in plan.bundles:
        got = np.asarray(bundle.positions)[: len(pos)]
        np.testing.assert_allclose(got, 10.0 * pos, rtol=0, atol=1e-5)
        assert np.linalg.norm(got[1] - got[0]) == pytest.approx(ROH, abs=1e-5)


def test_from_openmm_systems_rejects_conflicting_knob_surface():
    """A SHAKE config with a Horn knob surface is an error, not a silent Horn run."""
    from prolix.api.ensemble_plan import EnsemblePlan
    from prolix.knob_surface import KnobSurface

    _, system, pos = _openmm_waters()
    with pytest.raises(ValueError, match="disagrees"):
        EnsemblePlan.from_openmm_systems(
            [system],
            [pos],
            config=ProlixOpenMMConfig(water_position_solver=SHAKE),
            knob_surface=KnobSurface(),
        )


def test_context_honours_option_and_rejects_brownian():
    """``ProlixContext.step`` uses the solver; Brownian dynamics refuses it."""
    openmm = pytest.importorskip("openmm")
    from prolix.openmm.context import ProlixContext

    unit = openmm.unit
    _, system, pos = _openmm_waters()

    def context(integrator, solver):
        """A context at the starting positions."""
        ctx = ProlixContext(
            system,
            integrator,
            config=ProlixOpenMMConfig(
                water_position_solver=solver, pallas_interpret=True, precision="mixed"
            ),
        )
        ctx.setPositions(pos * unit.nanometer)
        return ctx

    def run(solver):
        """Ten Langevin steps from fixed velocities."""
        integrator = openmm.LangevinMiddleIntegrator(300.0, 1.0, 0.002)
        integrator.setRandomNumberSeed(5)
        ctx = context(integrator, solver)
        ctx.setVelocitiesToTemperature(300.0 * unit.kelvin, 11)
        ctx.step(10)
        positions_nm = ctx.getState(getPositions=True).getPositions(asNumpy=True)._value
        return 10.0 * np.asarray(positions_nm)  # Angstrom, as the other helpers

    _assert_option_reached(run)
    with pytest.raises(ValueError, match="brownian"):
        context(openmm.BrownianIntegrator(300.0, 1.0, 0.002), SHAKE).step(1)


def test_batch_simulation_honours_option():
    """``ProlixBatchSimulation.step`` uses the solver."""
    openmm = pytest.importorskip("openmm")
    from prolix.openmm.simulation import ProlixBatchSimulation

    _, system, pos = _openmm_waters()

    def run(solver):
        """Ten steps of two replicas."""
        sim = ProlixBatchSimulation(
            [system, system],
            openmm.LangevinMiddleIntegrator(300.0, 1.0, 0.002),
            positions_list=[pos, pos],
            config=ProlixOpenMMConfig(water_position_solver=solver, pallas_interpret=True),
        )
        sim.step(10)
        return np.asarray(sim._positions_akma[0])

    _assert_option_reached(run)
