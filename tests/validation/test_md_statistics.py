"""Synthetic controls with known answers for the Tier C statistics core.

Spec: ``.praxia/docs/specs/261222_tier-c-statistics-tooling.md``. NumPy/SciPy only.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats
from scipy.signal import lfilter
from scipy.spatial.transform import Rotation

from scripts.validation._md_statistics import (
    _compare_sums,
    _mean_from_sums,
    compare_dielectric,
    compare_means,
    dielectric_from_sums,
    dipole_sums,
    pooled_statistical_inefficiency,
    statistical_inefficiency,
    water_box_dipoles,
)
from scripts.validation._md_statistics_controls import run_c8_control

ROOT = Path(__file__).resolve().parents[2]

KT = 0.0019872041 * 300.0
COULOMB = 332.06371329919216
VOLUME = 27000.0
EPS_REF = 90.0
PHI_DIPOLE = float(np.exp(-0.5 / 7.0))  # tau 7 ps, frame 0.5 ps
N_EXPERIMENTS = 1000
N_BUILDS = 8
N_FRAMES = 2800
MARGIN = 0.10


def _ar1(rng: np.random.Generator, shape: tuple[int, ...], phi: float) -> np.ndarray:
    """Stationary unit-variance AR(1) along the last axis."""
    noise = rng.standard_normal(shape)
    noise[..., 1:] *= np.sqrt(1.0 - phi**2)
    return lfilter([1.0], [1.0, -phi], noise, axis=-1)


# --- statistical inefficiency ----------------------------------------------


def test_inefficiency_white_noise() -> None:
    g = statistical_inefficiency(np.random.default_rng(1).standard_normal(20000))
    assert 1.0 <= g <= 1.15, g


def test_inefficiency_ar1() -> None:
    g = statistical_inefficiency(_ar1(np.random.default_rng(2), (100000,), 0.9))
    assert abs(g - 19.0) <= 0.2 * 19.0, g


def test_inefficiency_pooled() -> None:
    rng = np.random.default_rng(3)
    lengths = [5000, 7000, 9000, 11000, 13000, 15000, 17000, 23000]
    series = [_ar1(rng, (n,), 0.9) + 3.0 * j for j, n in enumerate(lengths)]
    g = pooled_statistical_inefficiency(series)
    assert abs(g - 19.0) <= 0.2 * 19.0, g


def test_inefficiency_batched_equals_looped() -> None:
    x = _ar1(np.random.default_rng(4), (2, 3, 500), 0.8)
    looped = np.array([[statistical_inefficiency(row) for row in block] for block in x])
    np.testing.assert_allclose(statistical_inefficiency(x), looped, rtol=1e-12)


@pytest.mark.parametrize("bad", [np.arange(3.0), np.full(10, 0.1), np.r_[1.0, np.nan, 2.0, 3.0]])
def test_inefficiency_refuses(bad: np.ndarray) -> None:
    refusal = "frames|variance|constant|non-finite"
    with pytest.raises(ValueError, match=refusal):
        statistical_inefficiency(bad)
    with pytest.raises(ValueError, match=refusal):
        pooled_statistical_inefficiency([bad])


def test_inefficiency_pooled_tolerates_one_constant_trajectory() -> None:
    noise = np.random.default_rng(5).standard_normal(100)
    assert pooled_statistical_inefficiency([np.full(100, 0.1), noise]) >= 1.0


# --- equivalence: exact ----------------------------------------------------


def _exact_sums(sign: float) -> tuple[np.ndarray, np.ndarray]:
    n = 10.0
    ref = np.array([[n, 0.0]] * 6)
    test = np.array([[n, sign * n * m] for m in range(1, 7)])
    return ref, test


@pytest.mark.parametrize(
    ("margin", "verdict"), [(6.0, "equivalent"), (3.0, "inconclusive"), (1.0, "different")]
)
def test_equivalence_exact(margin: float, verdict: str) -> None:
    ref, test = _exact_sums(1.0)
    res = _compare_sums(
        ref, test, estimator=_mean_from_sums, contrast="difference", margin=margin
    )
    assert res.verdict == verdict
    assert res.estimate == pytest.approx(3.5, rel=1e-6)
    assert res.se == pytest.approx(0.763763, rel=1e-6)
    assert res.ci90 == pytest.approx((1.960981, 5.039019), rel=1e-6)
    assert res.ci95 == pytest.approx((1.536685, 5.463315), rel=1e-6)
    paired = stats.ttest_rel(np.arange(1.0, 7.0), np.zeros(6))
    for level, ci in ((0.90, res.ci90), (0.95, res.ci95)):
        scipy_ci = paired.confidence_interval(level)
        assert ci == pytest.approx((scipy_ci.low, scipy_ci.high), rel=1e-12)


def test_equivalence_negative_shift() -> None:
    ref, test = _exact_sums(-1.0)
    res = _compare_sums(ref, test, estimator=_mean_from_sums, contrast="difference", margin=1.0)
    assert res.verdict == "different"


@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["above", "below"])
def test_equivalence_log_ratio_limit_is_log1p(sign: float) -> None:
    # The 90% interval, about 0.0972 to 0.0988, lies between ln(1.1) = 0.0953 and 0.1.
    means = np.exp(sign * (0.098 + 0.001 * np.array([-1.0, -0.6, -0.2, 0.2, 0.6, 1.0])))
    res = _compare_sums(
        np.ones((6, 2)),
        np.stack([np.ones(6), means], axis=1),
        estimator=_mean_from_sums,
        contrast="log_ratio",
        margin=MARGIN,
    )
    bounds = sorted(abs(x) for x in res.ci90)
    assert np.log1p(MARGIN) < bounds[0] < bounds[1] < MARGIN, res.ci90
    assert res.verdict == "different"


# --- equivalence: Monte Carlo ----------------------------------------------


def test_equivalence_build_unit() -> None:
    rng = np.random.default_rng(11)
    n_frames = 2000
    covered = within_covered = 0
    for _ in range(N_EXPERIMENTS):
        series = rng.normal(0.0, 0.3, (2, N_BUILDS, 1)) + _ar1(rng, (2, N_BUILDS, n_frames), 0.9)
        res = compare_means(
            dict(enumerate(series[0])),
            dict(enumerate(series[1])),
            contrast="difference",
            margin=1.0,
        )
        covered += res.ci90[0] <= 0.0 <= res.ci90[1]
        se_within = np.sqrt(np.sum(series.var(axis=-1) * res.g / n_frames)) / N_BUILDS
        within_covered += abs(res.estimate) <= stats.norm.ppf(0.95) * se_within
    assert 0.86 <= covered / N_EXPERIMENTS <= 0.94, covered / N_EXPERIMENTS
    assert within_covered / N_EXPERIMENTS < 0.65, within_covered / N_EXPERIMENTS


def _dipole_experiments(ratio: float, seed: int) -> list:
    """Run the public dielectric comparison on OU dipoles at ``eps_test = ratio * EPS_REF``."""
    rng = np.random.default_rng(seed)
    sigma_ref = np.sqrt((EPS_REF - 1.0) * VOLUME * KT / (4.0 * np.pi * COULOMB))
    sigma_test = sigma_ref * np.sqrt((ratio * EPS_REF - 1.0) / (EPS_REF - 1.0))
    volumes = dict.fromkeys(range(N_BUILDS), VOLUME)
    results = []
    for _ in range(N_EXPERIMENTS):
        series = np.swapaxes(_ar1(rng, (2, N_BUILDS, 3, N_FRAMES), PHI_DIPOLE), -1, -2)
        results.append(
            compare_dielectric(
                dict(enumerate(sigma_ref * series[0])),
                dict(enumerate(sigma_test * series[1])),
                volume_ref=volumes,
                volume_test=volumes,
                kT=KT,
                coulomb_constant=COULOMB,
                margin=MARGIN,
            )
        )
    assert not any(r.verdict == "descriptive_only" for r in results)
    return results


def _fraction(results: list, verdict: str) -> float:
    return sum(r.verdict == verdict for r in results) / len(results)


@pytest.mark.slow
def test_equivalence_coverage() -> None:
    results = _dipole_experiments(1.0, seed=21)
    coverage = sum(r.ci90[0] <= 0.0 <= r.ci90[1] for r in results) / len(results)
    assert 0.86 <= coverage <= 0.94, coverage


@pytest.mark.slow
@pytest.mark.parametrize(
    ("ratio", "seed"), [(1.10, 22), (1.0 / 1.10, 23)], ids=["upper_margin", "lower_margin"]
)
def test_equivalence_at_margin(ratio: float, seed: int) -> None:
    fraction = _fraction(_dipole_experiments(ratio, seed), "equivalent")
    assert fraction <= 0.08, fraction


@pytest.mark.slow
def test_equivalence_power() -> None:
    fraction = _fraction(_dipole_experiments(1.0, seed=24), "equivalent")
    assert fraction >= 0.70, fraction


@pytest.mark.slow
@pytest.mark.parametrize(
    ("ratio", "seed"), [(1.30, 25), (1.0 / 1.30, 26)], ids=["spike_high", "spike_low"]
)
def test_equivalence_spike_in(ratio: float, seed: int) -> None:
    fraction = _fraction(_dipole_experiments(ratio, seed), "different")
    assert fraction >= 0.95, fraction


# --- equivalence: refusals and descriptive-only ----------------------------


@pytest.mark.parametrize("seed", [31, 32, 33])
def test_equivalence_one_build(seed: int) -> None:
    rng = np.random.default_rng(seed)
    res = compare_means(
        {"b0": rng.standard_normal((3, 2000))},
        {"b0": rng.standard_normal((3, 2000))},
        contrast="difference",
        margin=1.0,
    )
    assert res.verdict == "descriptive_only"
    assert np.isnan(res.ci90).all()


def test_equivalence_short_run() -> None:
    rng = np.random.default_rng(34)
    ref, test = _ar1(rng, (2, 8, 100), 0.9)
    res = compare_means(
        dict(enumerate(ref)), dict(enumerate(test)), contrast="difference", margin=10.0
    )
    assert res.verdict == "descriptive_only"


def test_equivalence_build_ids_must_match() -> None:
    series = np.random.default_rng(35).standard_normal(100)
    with pytest.raises(ValueError, match="build ids"):
        compare_means({"a": series}, {"b": series}, contrast="difference", margin=1.0)


def test_equivalence_pairs_builds_by_id_not_order() -> None:
    rng = np.random.default_rng(36)
    ref = {i: rng.standard_normal(500) + i for i in range(6)}
    test = {i: ref[i] + 0.01 * rng.standard_normal(500) for i in reversed(range(6))}
    res = compare_means(ref, test, contrast="difference", margin=0.1)
    assert res.verdict == "equivalent"
    assert res.between_build_sd < 0.01


def test_equivalence_non_finite_raises() -> None:
    rng = np.random.default_rng(37)
    good = rng.standard_normal(100)
    bad = good.copy()
    bad[3] = np.nan
    M = rng.standard_normal((100, 3))
    bad_M = M.copy()
    bad_M[3, 1] = np.nan
    vol = {0: VOLUME}
    constants = {"kT": KT, "coulomb_constant": COULOMB}
    calls = [
        lambda: statistical_inefficiency(bad),
        lambda: pooled_statistical_inefficiency([good, bad]),
        lambda: compare_means({0: bad}, {0: good}, contrast="difference", margin=1.0),
        lambda: compare_means({0: good}, {0: bad}, contrast="difference", margin=1.0),
        lambda: _compare_sums(
            np.array([[1.0, np.nan]]),
            np.array([[1.0, 0.0]]),
            estimator=_mean_from_sums,
            contrast="difference",
            margin=1.0,
        ),
        lambda: dipole_sums(bad_M, VOLUME),
        lambda: dielectric_from_sums(np.full(6, np.nan), **constants),
        lambda: compare_dielectric(
            {0: bad_M}, {0: M}, volume_ref=vol, volume_test=vol, margin=0.1, **constants
        ),
        lambda: compare_dielectric(
            {0: M}, {0: bad_M}, volume_ref=vol, volume_test=vol, margin=0.1, **constants
        ),
        lambda: compare_dielectric(
            {0: M}, {0: M}, volume_ref={0: np.nan}, volume_test=vol, margin=0.1, **constants
        ),
    ]
    for call in calls:
        with pytest.raises(ValueError, match="non-finite"):
            call()


# --- dielectric ------------------------------------------------------------


def test_dielectric_hand_computed() -> None:
    sums = dipole_sums(np.array([[1.0, 0, 0], [3.0, 0, 0]]), 10.0) + dipole_sums(
        np.array([[-1.0, 2, 0], [-1.0, 4, 0]]), 20.0
    )
    eps = dielectric_from_sums(sums, kT=1.0, coulomb_constant=1.0)
    assert eps == pytest.approx(1.0 + 22.0 * np.pi / 45.0, rel=1e-12)


def test_dielectric_unequal_volume() -> None:
    rng = np.random.default_rng(41)
    M = {i: 10.0 * rng.standard_normal((200, 3)) for i in range(6)}
    res = compare_dielectric(
        M,
        M,
        volume_ref=dict.fromkeys(M, VOLUME),
        volume_test=dict.fromkeys(M, 2.0 * VOLUME),
        kT=KT,
        coulomb_constant=COULOMB,
        margin=MARGIN,
    )
    assert res.test_value - 1.0 == pytest.approx((res.ref_value - 1.0) / 2.0, rel=1e-12)
    np.testing.assert_allclose(res.per_build_test - 1.0, (res.per_build_ref - 1.0) / 2.0)
    assert res.n_eff == pytest.approx([1200 / res.g] * 2)


# --- whole-water dipoles (FR-4) and C-8 (FR-5) -----------------------------

N_WATERS = 895
BOX = np.full(3, 30.0)
Q_O, Q_H = -0.834, 0.417
R_OH, HOH_DEG = 0.9572, 104.52
CHARGES = np.tile([Q_O, Q_H, Q_H], N_WATERS)
WATERS = np.arange(3 * N_WATERS).reshape(N_WATERS, 3)


def _tip3p_frames(rng: np.random.Generator, n_frames: int) -> np.ndarray:
    """Molecule-whole rigid TIP3P frames with random oxygen positions and orientations."""
    half = np.radians(HOH_DEG) / 2.0
    local = R_OH * np.array(
        [[0, 0, 0], [np.sin(half), np.cos(half), 0], [-np.sin(half), np.cos(half), 0]]
    )
    rot = Rotation.random(n_frames * N_WATERS, rng).as_matrix()
    sites = np.einsum("mij,aj->mai", rot, local).reshape(n_frames, N_WATERS, 3, 3)
    oxygen = rng.uniform(0.0, BOX, (n_frames, N_WATERS, 1, 3))
    return (oxygen + sites).reshape(n_frames, 3 * N_WATERS, 3)


def test_dielectric_exact_rejoin() -> None:
    whole = _tip3p_frames(np.random.default_rng(51), 50)
    wrapped = np.mod(whole, BOX)
    unwrapped_m = np.einsum("a,tad->td", CHARGES, whole)
    rejoined = water_box_dipoles(wrapped, CHARGES, WATERS, BOX)
    assert np.abs(rejoined - unwrapped_m).max() <= 1e-8
    assert np.abs(np.einsum("a,tad->td", CHARGES, wrapped) - unwrapped_m).max() > 1.0


def test_dielectric_chunked_equals_single_chunk() -> None:
    whole = _tip3p_frames(np.random.default_rng(52), 10)
    boxes = np.tile(BOX, (10, 1))
    np.testing.assert_allclose(
        water_box_dipoles(whole, CHARGES, WATERS, boxes, chunk_frames=3),
        water_box_dipoles(whole, CHARGES, WATERS, BOX),
        rtol=1e-12,
    )


def test_dielectric_not_pure_water() -> None:
    whole = _tip3p_frames(np.random.default_rng(53), 4)
    extra = np.concatenate([whole, np.zeros((4, 1, 3))], axis=1)
    with pytest.raises(ValueError, match="pure water"):
        water_box_dipoles(extra, np.r_[CHARGES, 0.0], WATERS, BOX)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"charges": np.r_[Q_O + 0.01, CHARGES[1:]]}, "net charge"),
        ({"water_indices": WATERS[:, [1, 0, 2]]}, "oxygen"),
        ({"water_indices": np.r_[WATERS[:1], WATERS[:-1]]}, "pure water"),
        ({"box": np.diag(BOX)}, "orthorhombic"),
        ({"box": np.array([30.0, np.nan, 30.0])}, "finite"),
        ({"positions": "stretched"}, "O-H"),
        ({"positions": "nan"}, "non-finite"),
    ],
)
def test_dielectric_refusals(change: dict, match: str) -> None:
    whole = _tip3p_frames(np.random.default_rng(54), 4)
    args = {"positions": whole, "charges": CHARGES, "water_indices": WATERS, "box": BOX} | change
    if isinstance(args["positions"], str):
        broken = whole.copy()
        broken[0, 1, 0] += 3.0 if args["positions"] == "stretched" else np.nan
        args["positions"] = broken
    with pytest.raises(ValueError, match=match):
        water_box_dipoles(**args)


def test_dielectric_closed_form() -> None:
    whole = _tip3p_frames(np.random.default_rng(55), 1000)
    M = water_box_dipoles(whole, CHARGES, WATERS, BOX)
    eps = dielectric_from_sums(
        dipole_sums(M, np.prod(BOX)), kT=KT, coulomb_constant=COULOMB
    )
    mu = 2.0 * Q_H * R_OH * np.cos(np.radians(HOH_DEG) / 2.0)
    expected = 1.0 + 4.0 * np.pi * COULOMB * N_WATERS * mu**2 / (3.0 * np.prod(BOX) * KT)
    assert eps == pytest.approx(expected, rel=0.10)


def _c8(n_builds: int, *, wrap_input: bool) -> dict:
    rng = np.random.default_rng(56)
    pos, M_ref = {}, {}
    for b in range(n_builds):
        whole = _tip3p_frames(rng, 100)
        M_ref[b] = water_box_dipoles(whole, CHARGES, WATERS, BOX)
        pos[b] = np.mod(whole, BOX) if wrap_input else whole
    return run_c8_control(
        pos,
        M_ref,
        box_by_build=dict.fromkeys(pos, BOX),
        charges=CHARGES,
        water_indices=WATERS,
        volume_ref_by_build=dict.fromkeys(pos, np.prod(BOX)),
        kT=KT,
        coulomb_constant=COULOMB,
        margin=MARGIN,
    )


@pytest.mark.parametrize("wrap_input", [True, False], ids=["wrapped", "whole"])
def test_c8_negative(wrap_input: bool) -> None:
    out = _c8(N_BUILDS, wrap_input=wrap_input)
    assert out["corrupted_over_ref"] >= 5.0, out
    assert out["verdict"] == "different", out
    assert out["controls_held"] is True


def test_c8_one_build() -> None:
    out = _c8(1, wrap_input=True)
    assert out["verdict"] == "descriptive_only"
    assert out["controls_held"] is False


@pytest.mark.parametrize(
    "constants",
    [
        {"kT": 300.0},  # a temperature in K
        {"kT": 2.494},  # kJ/mol
        {"kT": 0.02585},  # eV
        {"kT": 0.0},
        {"kT": -KT},
        {"coulomb_constant": 0.0},
        {"coulomb_constant": 1.0},
        {"coulomb_constant": 1389.35},  # kJ A/(mol e^2)
    ],
)
def test_dielectric_wrong_constants_raise(constants: dict) -> None:
    rng = np.random.default_rng(42)
    ref = {i: 20.0 * rng.standard_normal((2000, 3)) for i in range(6)}
    test = {i: 1.15 * ref[i] for i in ref}
    volumes = dict.fromkeys(ref, VOLUME)
    good = {"kT": KT, "coulomb_constant": COULOMB}
    kwargs = {"volume_ref": volumes, "volume_test": volumes, "margin": MARGIN}
    assert compare_dielectric(ref, test, **kwargs, **good).verdict == "different"
    with pytest.raises(ValueError, match=r"kT|coulomb_constant"):
        compare_dielectric(ref, test, **kwargs, **(good | constants))


# --- pure import (FR-8) ----------------------------------------------------


def test_core_is_pure() -> None:
    code = (
        "import sys; import scripts.validation._md_statistics; "
        "print([m for m in ('jax', 'openmm', 'pymbar') if m in sys.modules])"
    )
    out = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]"
