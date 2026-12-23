"""Water position solver option (D-11, debt 4071): "horn" (default) vs "reference_shake".

Both solvers give exact bond lengths, so lengths alone cannot tell them apart. The option is pinned
by (a) agreement with an independent numpy SHAKE (arm D of ``bench_water_constraint_4071``),
(b) the mass-weighted correction lying along the REFERENCE bonds and (c) differing from Horn.
"""

from __future__ import annotations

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
    """The fltflt accumulator path honours the option."""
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
