"""NumPy-only nonbonded reference for the parity ladder (spec 261223 FR-5).

Imports neither engine (no prolix, JAX or OpenMM). Terms, named as in the ladder:

* ``lj_direct``      switched Lorentz-Berthelot LJ pairs, exception pairs excluded
* ``coulomb_direct`` erfc pairs plus the -erf exclusion term of every exception pair
* ``reciprocal``     exact k-sum or smooth PME, plus self energy and neutralising background
* ``exceptions``     1-4 LJ plus bare Coulomb

Each term is returned as ``(energy kcal/mol, forces kcal/(mol A))``. Direct space uses the
minimum image, so every cutoff must stay below half the shortest box edge.

The B-spline, moduli (with OpenMM's Nyquist rule) and energy code are copied from
``scripts/experiments/nl_1vii_recip_discriminate.py``, which is left untouched. The Coulomb
constant is the Prolix value, so this reference cannot see a wrong constant in Prolix.

Self-test::

    python3 scripts/validation/_ewald_reference.py
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace

import numpy as np

log = logging.getLogger("_ewald_reference")

COULOMB_CONSTANT = 332.06371329919216
MODULUS_FLOOR = 1e-7
NACL_MADELUNG = 1.747564594633182
TERMS = ("lj_direct", "coulomb_direct", "reciprocal", "exceptions")

# Controls, fixed before use on the 1vii arrays.
MADELUNG_TOL = 1e-6
ALPHA_INVARIANCE_TOL = 1e-6
KSUM_CONV_TOL = 1e-3
FD_TOL = 1e-6
HAND_TOL = 1e-9

_erfc_ufunc = np.frompyfunc(math.erfc, 1, 1)


def erfc(x: np.ndarray) -> np.ndarray:
    return np.asarray(_erfc_ufunc(x), dtype=np.float64)


@dataclass(frozen=True)
class System:
    """Orthorhombic periodic nonbonded system. Lengths A, charges e, energies kcal/mol."""

    positions: np.ndarray  # (N, 3)
    box: np.ndarray  # (3,)
    charges: np.ndarray
    sigmas: np.ndarray
    epsilons: np.ndarray
    exceptions: np.ndarray  # (M, 5): i, j, chargeprod, sigma, epsilon
    alpha: float
    cutoff: float = 9.0
    switch: float | None = 8.0

    def moved(self, positions: np.ndarray) -> System:
        return replace(self, positions=positions)


def min_image(delta: np.ndarray, box: np.ndarray) -> np.ndarray:
    return delta - box * np.round(delta / box)


def _check_cutoff(box: np.ndarray, cutoff: float) -> None:
    if cutoff > 0.5 * float(np.min(box)):
        raise ValueError(f"cutoff {cutoff} exceeds half the box {np.min(box) / 2}")


def neighbor_pairs(
    pos: np.ndarray, box: np.ndarray, cutoff: float, block: int = 256
):
    """Yield ``(i, j, r_vec, r)`` blocks of minimum-image pairs i < j with r < cutoff."""
    _check_cutoff(box, cutoff)
    n = len(pos)
    for start in range(0, n, block):
        rows = np.arange(start, min(start + block, n))
        delta = min_image(pos[rows, None, :] - pos[None, :, :], box)
        r2 = np.einsum("ijk,ijk->ij", delta, delta)
        keep = (r2 < cutoff * cutoff) & (np.arange(n)[None, :] > rows[:, None])
        a, b = np.nonzero(keep)
        yield rows[a], b, delta[a, b], np.sqrt(r2[a, b])


def _scatter(forces: np.ndarray, i: np.ndarray, j: np.ndarray, pair_force: np.ndarray) -> None:
    """Add ``pair_force`` (on atom i) to i and its negative to j."""
    n = len(forces)
    for d in range(3):
        forces[:, d] += np.bincount(i, pair_force[:, d], n) - np.bincount(j, pair_force[:, d], n)


def switch_function(r: np.ndarray, r_switch: float, r_cut: float):
    """OpenMM quintic switch S(r) and dS/dr."""
    x = np.clip((r - r_switch) / (r_cut - r_switch), 0.0, 1.0)
    s = 1.0 + x**3 * (-10.0 + x * (15.0 - 6.0 * x))
    ds = x**2 * (-30.0 + x * (60.0 - 30.0 * x)) / (r_cut - r_switch)
    return s, ds


def direct_terms(system: System, coulomb_cutoff: float | None = None) -> dict:
    """LJ direct and Coulomb direct (erfc pairs, without the exclusion term).

    ``coulomb_cutoff`` widens only the Coulomb sum (exact reference); LJ keeps its cutoff and
    switch because they are part of the Hamiltonian.
    """
    pos, box, n = system.positions, system.box, len(system.positions)
    q, sig, eps = system.charges, system.sigmas, system.epsilons
    rc_c = system.cutoff if coulomb_cutoff is None else coulomb_cutoff
    exc = system.exceptions[:, :2].astype(np.int64)
    excluded = np.sort(exc.min(axis=1) * n + exc.max(axis=1))
    e_lj = e_c = 0.0
    f_lj = np.zeros((n, 3))
    f_c = np.zeros((n, 3))
    for bi, bj, bvec, br in neighbor_pairs(pos, box, max(rc_c, system.cutoff)):
        keep = ~np.isin(bi * n + bj, excluded)
        i, j, vec, r = bi[keep], bj[keep], bvec[keep], br[keep]

        c = r < rc_c
        ic, jc, rr = i[c], j[c], r[c]
        qq = COULOMB_CONSTANT * q[ic] * q[jc]
        ar = system.alpha * rr
        ef = erfc(ar)
        e_c += float(np.sum(qq * ef / rr))
        mag = qq * (ef / rr + 2.0 * system.alpha / math.sqrt(math.pi) * np.exp(-ar * ar)) / rr**2
        _scatter(f_c, ic, jc, mag[:, None] * vec[c])

        m = r < system.cutoff
        il, jl, rr = i[m], j[m], r[m]
        e4 = 4.0 * np.sqrt(eps[il] * eps[jl])
        sr6 = (0.5 * (sig[il] + sig[jl]) / rr) ** 6
        u = e4 * (sr6 * sr6 - sr6)
        du = e4 * (-12.0 * sr6 * sr6 + 6.0 * sr6) / rr
        if system.switch is not None:
            s, ds = switch_function(rr, system.switch, system.cutoff)
            u, du = u * s, du * s + u * ds
        e_lj += float(np.sum(u))
        _scatter(f_lj, il, jl, (-du / rr)[:, None] * vec[m])
    return {"lj_direct": (e_lj, f_lj), "coulomb_direct": (e_c, f_c)}


def exclusion_term(system: System) -> tuple[float, np.ndarray]:
    """-C qi qj erf(alpha r) / r over every exception pair, at any distance."""
    n = len(system.positions)
    forces = np.zeros((n, 3))
    if len(system.exceptions) == 0:
        return 0.0, forces
    i, j = system.exceptions[:, 0].astype(np.int64), system.exceptions[:, 1].astype(np.int64)
    vec = min_image(system.positions[i] - system.positions[j], system.box)
    r = np.linalg.norm(vec, axis=1)
    qq = COULOMB_CONSTANT * system.charges[i] * system.charges[j]
    ar = system.alpha * r
    erf = 1.0 - erfc(ar)
    energy = float(-np.sum(qq * erf / r))
    mag = qq * (2.0 * system.alpha / math.sqrt(math.pi) * np.exp(-ar * ar) - erf / r) / r**2
    _scatter(forces, i, j, mag[:, None] * vec)
    return energy, forces


def exception_term(system: System) -> tuple[float, np.ndarray]:
    """1-4 LJ plus bare Coulomb; no switch, no cutoff."""
    n = len(system.positions)
    forces = np.zeros((n, 3))
    exc = system.exceptions
    exc = exc[(exc[:, 2] != 0.0) | (exc[:, 4] != 0.0)]
    if len(exc) == 0:
        return 0.0, forces
    i, j = exc[:, 0].astype(np.int64), exc[:, 1].astype(np.int64)
    vec = min_image(system.positions[i] - system.positions[j], system.box)
    r = np.linalg.norm(vec, axis=1)
    coul = COULOMB_CONSTANT * exc[:, 2] / r
    sr6 = (exc[:, 3] / r) ** 6
    energy = float(np.sum(4.0 * exc[:, 4] * (sr6 * sr6 - sr6) + coul))
    mag = (24.0 * exc[:, 4] * (2.0 * sr6 * sr6 - sr6) + coul) / r**2
    _scatter(forces, i, j, mag[:, None] * vec)
    return energy, forces


def self_background(q: np.ndarray, alpha: float, volume: float) -> float:
    self_e = -alpha / math.sqrt(math.pi) * COULOMB_CONSTANT * float(np.sum(q * q))
    back = -math.pi * float(np.sum(q)) ** 2 / (2.0 * alpha**2 * volume) * COULOMB_CONSTANT
    return self_e + back


def exact_reciprocal(
    pos: np.ndarray, q: np.ndarray, box: np.ndarray, alpha: float, nmax: int
) -> tuple[float, np.ndarray]:
    """Factorised k-sum over 0 < |n| <= nmax: mesh energy and forces (no self/background)."""
    n = np.arange(-nmax, nmax + 1)
    s = pos / box
    ex, ey, ez = (np.exp(2j * np.pi * np.outer(n, s[:, d])) for d in range(3))
    mx, my, mz = (n / box[d] for d in range(3))
    volume = float(np.prod(box))
    pref = COULOMB_CONSTANT / (2.0 * np.pi * volume)
    energy = 0.0
    forces = np.zeros((len(q), 3))
    for nx in range(nmax + 1):
        qx = q * ex[nx + nmax]
        sf = (ey * qx) @ ez.T
        n2 = nx * nx + n[:, None] ** 2 + n[None, :] ** 2
        keep = (n2 > 0) & (n2 <= nmax * nmax)
        m2 = mx[nx + nmax] ** 2 + my[:, None] ** 2 + mz[None, :] ** 2
        m2 = np.where(keep, m2, 1.0)
        g = np.where(keep, np.exp(-(np.pi**2) * m2 / alpha**2) / m2, 0.0)
        weight = 1.0 if nx == 0 else 2.0  # S(-n) = conj S(n)
        energy += weight * float(np.sum(g * (sf.real**2 + sf.imag**2)))
        t = g * np.conj(sf)
        u = t @ ez
        uz = (t * mz[None, :]) @ ez
        # d|S|^2/dr_j = -4 pi q_j m Im(conj(S) exp(2 pi i m.r_j))
        fx = mx[nx + nmax] * np.imag(qx * np.sum(ey * u, axis=0))
        fy = np.imag(qx * np.sum(ey * my[:, None] * u, axis=0))
        fz = np.imag(qx * np.sum(ey * uz, axis=0))
        forces += weight * np.stack([fx, fy, fz], axis=1)
    return pref * energy, pref * 4.0 * np.pi * forces


def bspline(order: int, x: np.ndarray) -> np.ndarray:
    """Cardinal B-spline M_order(x), support (0, order), by the Cox-de Boor recursion."""
    if order == 2:
        return np.maximum(0.0, 1.0 - np.abs(x - 1.0))
    lower = x * bspline(order - 1, x) + (order - x) * bspline(order - 1, x - 1.0)
    return lower / (order - 1)


def spline_moduli(k: int, order: int) -> np.ndarray:
    """|sum_j M_order(j) exp(2 pi i m j / k)|^2 for m in 0..k-1, with OpenMM's Nyquist rule."""
    j = np.arange(1, order)
    values = bspline(order, j.astype(np.float64))
    mod = np.abs(np.exp(2j * np.pi * np.outer(np.arange(k), j) / k) @ values) ** 2
    for i in np.flatnonzero(mod < MODULUS_FLOOR):
        mod[i] = 0.5 * (mod[(i - 1) % k] + mod[(i + 1) % k])
    return mod


def spme_reciprocal(
    pos: np.ndarray, q: np.ndarray, box: np.ndarray, alpha: float, k: int, order: int
) -> tuple[float, np.ndarray]:
    """Smooth PME on a k^3 grid: mesh energy and its analytic forces (no self/background)."""
    frac = np.mod(pos / box, 1.0) * k
    base = np.floor(frac).astype(np.int64)
    offsets = np.arange(order)
    u = (frac - base)[:, :, None] + offsets  # (N, 3, order)
    w = bspline(order, u)
    dw = (bspline(order - 1, u) - bspline(order - 1, u - 1.0)) * (k / box)[None, :, None]
    idx = (base[:, :, None] - offsets) % k
    flat = (
        (idx[:, 0, :, None, None] * k + idx[:, 1, None, :, None]) * k + idx[:, 2, None, None, :]
    ).ravel()

    def outer(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        return q[:, None, None, None] * a[:, :, None, None] * b[:, None, :, None] * c[:, None, None, :]

    wx, wy, wz = w[:, 0], w[:, 1], w[:, 2]
    grid = np.bincount(flat, outer(wx, wy, wz).ravel(), minlength=k**3).reshape(k, k, k)
    fq = np.fft.rfftn(grid)
    mx = np.fft.fftfreq(k) * k / box[0]
    my = np.fft.fftfreq(k) * k / box[1]
    mz = np.fft.rfftfreq(k) * k / box[2]
    m2 = mx[:, None, None] ** 2 + my[None, :, None] ** 2 + mz[None, None, :] ** 2
    m2[0, 0, 0] = 1.0
    green = np.exp(-(np.pi**2) * m2 / alpha**2) / m2
    green[0, 0, 0] = 0.0
    mod = spline_moduli(k, order)
    green /= mod[:, None, None] * mod[None, :, None] * mod[None, None, : mz.size]
    hermitian = np.full(mz.size, 2.0)
    hermitian[0] = 1.0
    if k % 2 == 0:
        hermitian[-1] = 1.0
    pref = COULOMB_CONSTANT / (2.0 * np.pi * float(np.prod(box)))
    energy = pref * float(np.sum(green * (fq.real**2 + fq.imag**2) * hermitian[None, None, :]))
    # theta = dE/dQ on the grid; irfftn divides by k^3.
    theta = (2.0 * pref * k**3 * np.fft.irfftn(green * fq, s=(k, k, k), axes=(0, 1, 2))).ravel()
    local = theta[flat].reshape(len(q), order, order, order)
    forces = np.stack(
        [
            -np.sum(outer(*parts) * local, axis=(1, 2, 3))
            for parts in ((dw[:, 0], wy, wz), (wx, dw[:, 1], wz), (wx, wy, dw[:, 2]))
        ],
        axis=1,
    )
    return energy, forces


def evaluate(
    system: System,
    *,
    grid: int | None = None,
    order: int | None = None,
    nmax: int = 28,
    coulomb_cutoff: float | None = None,
) -> dict:
    """The four terms. ``order`` selects SPME on ``grid``; ``order=None`` the exact k-sum."""
    out = direct_terms(system, coulomb_cutoff)
    e_excl, f_excl = exclusion_term(system)
    e_c, f_c = out["coulomb_direct"]
    out["coulomb_direct"] = (e_c + e_excl, f_c + f_excl)
    pos, q, box, alpha = system.positions, system.charges, system.box, system.alpha
    if order is None:
        e_rec, f_rec = exact_reciprocal(pos, q, box, alpha, nmax)
    else:
        if grid is None:
            raise ValueError("SPME needs a grid")
        e_rec, f_rec = spme_reciprocal(pos, q, box, alpha, grid, order)
    out["reciprocal"] = (e_rec + self_background(q, alpha, float(np.prod(box))), f_rec)
    out["exceptions"] = exception_term(system)
    return out


def exact(system: System, nmax: int = 28) -> dict:
    """X: converged direct (out to half the box) and reciprocal Coulomb sums."""
    reach = min(0.5 * float(np.min(system.box)) - 1e-6, max(6.0 / system.alpha, system.cutoff))
    return evaluate(system, nmax=nmax, coulomb_cutoff=reach)


def total(terms: dict) -> tuple[float, np.ndarray]:
    return sum(t[0] for t in terms.values()), sum(t[1] for t in terms.values())


# --------------------------------------------------------------------------- controls
def _periodic_ewald(pos: np.ndarray, q: np.ndarray, a: float, alpha: float, nmax: int) -> float:
    """Total Ewald energy with periodic images; small cubic systems only."""
    reach = math.ceil(6.0 / alpha / a) + 1
    shifts = np.arange(-reach, reach + 1) * a
    images = np.stack(np.meshgrid(shifts, shifts, shifts, indexing="ij"), axis=-1).reshape(-1, 3)
    r = np.linalg.norm(pos[:, None, None] - pos[None, :, None] + images[None, None], axis=-1)
    keep = (r > 1e-12) & (r < 6.0 / alpha)
    qq = np.broadcast_to((q[:, None] * q[None, :])[:, :, None], r.shape)[keep]
    real = 0.5 * COULOMB_CONSTANT * float(np.sum(qq * erfc(alpha * r[keep]) / r[keep]))
    box = np.full(3, a)
    return real + exact_reciprocal(pos, q, box, alpha, nmax)[0] + self_background(q, alpha, a**3)


def toy_system(seed: int = 5703, n_mol: int = 10, length: float = 14.0) -> System:
    """Neutral water-like molecules on a jittered lattice, with exceptions within a molecule."""
    rng = np.random.default_rng(seed)
    cells = np.stack(np.meshgrid(*[np.arange(3)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    origin = (cells[: min(n_mol, 27)] + 0.5) * length / 3 + rng.uniform(-0.3, 0.3, (min(n_mol, 27), 3))
    n_mol = len(origin)
    legs = np.array([[0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
    pos = np.concatenate([np.vstack([o, o + legs]) for o in origin])
    q = np.tile([-0.834, 0.417, 0.417], n_mol)
    sig = np.tile([3.15, 1.0, 1.0], n_mol)
    eps = np.tile([0.152, 0.0, 0.0], n_mol)
    exc = []
    for m in range(n_mol):
        o = 3 * m
        exc += [[o, o + 1, 0.0, 1.0, 0.0], [o, o + 2, 0.0, 1.0, 0.0]]
        exc.append([o + 1, o + 2, 0.08, 1.2, 0.02])  # a scaled 1-4-like pair
    return System(pos, np.full(3, length), q, sig, eps, np.array(exc), alpha=0.55,
                  cutoff=6.0, switch=5.0)


def _fd_error(energy_forces, system: System, atoms: tuple[int, ...] = (0, 4, 8), h: float = 1e-5):
    """Largest |finite difference - analytic| force component over ``atoms``."""
    forces = energy_forces(system)[1]
    worst = 0.0
    for a in atoms:
        for d in range(3):
            step = np.zeros_like(system.positions)
            step[a, d] = h
            plus = energy_forces(system.moved(system.positions + step))[0]
            minus = energy_forces(system.moved(system.positions - step))[0]
            worst = max(worst, abs(-(plus - minus) / (2 * h) - forces[a, d]))
    return worst


def two_body_checks() -> dict[str, float]:
    """Errors against hand-computed two-atom values (switch, excluded pair, scaled 1-4)."""
    box = np.full(3, 40.0)
    pos = np.array([[1.0, 1.0, 1.0], [9.5, 1.0, 1.0]])
    q = np.array([0.5, -0.5])
    sig = np.array([3.0, 3.0])
    eps = np.array([0.2, 0.2])
    base = System(pos, box, q, sig, eps, np.zeros((0, 5)), alpha=0.34)
    sr6 = (3.0 / 8.5) ** 6
    # x = 0.5 at r = 8.5 gives S = 1 - 6/32 + 15/16 - 10/8 = 0.5
    lj_hand = 4.0 * 0.2 * (sr6 * sr6 - sr6) * 0.5
    d_switch = direct_terms(base)["lj_direct"][0] - lj_hand

    near = replace(base, positions=np.array([[1.0, 1.0, 1.0], [3.0, 1.0, 1.0]]),
                   exceptions=np.array([[0, 1, -0.1, 2.5, 0.05]]))
    direct = direct_terms(near)
    d_removed = abs(direct["lj_direct"][0]) + abs(direct["coulomb_direct"][0])
    excl_hand = -COULOMB_CONSTANT * (-0.25) * math.erf(0.34 * 2.0) / 2.0
    d_excl = exclusion_term(near)[0] - excl_hand
    r6 = (2.5 / 2.0) ** 6
    exc_hand = 4.0 * 0.05 * (r6 * r6 - r6) + COULOMB_CONSTANT * (-0.1) / 2.0
    d_14 = exception_term(near)[0] - exc_hand
    return {"switch": d_switch, "excluded_removed": d_removed, "excluded_erf": d_excl,
            "scaled_14": d_14}


def reference_controls() -> tuple[dict[str, bool], dict[str, float]]:
    """All FR-5 controls on synthetic inputs. Returns (passed, measured errors)."""
    a = 5.64
    basis = np.array([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=np.float64)
    cation = basis * a / 2.0
    nacl = np.concatenate([cation, (cation + np.array([a / 2.0, 0, 0])) % a])
    q_nacl = np.repeat([1.0, -1.0], 4)
    madelung = -4.0 * NACL_MADELUNG * COULOMB_CONSTANT / (a / 2.0)
    d_madelung = _periodic_ewald(nacl, q_nacl, a, 1.0, 20) - madelung

    rng = np.random.default_rng(5703)
    pos = rng.uniform(0.0, 12.0, (16, 3))
    q = rng.uniform(-1.0, 1.0, 16)
    q += 0.1 - q.mean()
    d_alpha = _periodic_ewald(pos, q, 12.0, 0.6, 24) - _periodic_ewald(pos, q, 12.0, 0.9, 24)

    box = np.full(3, 12.0)
    ladder = [exact_reciprocal(pos, q, box, 0.6, n)[0] for n in (8, 12, 16, 20)]
    d_ksum = ladder[-1] - ladder[-2]

    system = toy_system()
    fd = {
        "fd_exact": _fd_error(lambda s: total(evaluate(s, nmax=12)), system),
        "fd_spme4": _fd_error(lambda s: total(evaluate(s, grid=24, order=4)), system),
        "fd_spme5": _fd_error(lambda s: total(evaluate(s, grid=24, order=5)), system),
    }
    hand = two_body_checks()
    values = {"madelung": d_madelung, "alpha_invariance": d_alpha, "ksum_last_step": d_ksum,
              **fd, **hand}
    controls = {
        "control_madelung": abs(d_madelung) <= MADELUNG_TOL,
        "control_alpha_invariance": abs(d_alpha) <= ALPHA_INVARIANCE_TOL,
        "control_ksum_ladder": abs(d_ksum) <= KSUM_CONV_TOL,
        "control_finite_difference": bool(max(fd.values()) <= FD_TOL),
        "control_two_body": max(abs(v) for v in hand.values()) <= HAND_TOL,
    }
    return controls, {k: float(v) for k, v in values.items()}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    passed, measured = reference_controls()
    log.info("%s", measured)
    log.info("%s", passed)
    raise SystemExit(0 if all(passed.values()) else 1)
