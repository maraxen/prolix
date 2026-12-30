"""Tier C wiring in the release observables helpers (spec 261222, FR-6 and FR-7)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy import stats
from scipy.signal import lfilter

pytest.importorskip("openmm")

from scripts.validation._md_statistics import (
    dielectric_from_sums,
    dipole_sums,
    pooled_statistical_inefficiency,
    water_box_dipoles,
)
from scripts.validation._release_observables_helpers import (
    compare_protein_ensembles,
    compute_water_static_dielectric,
    format_pearson_r,
)

N_WATERS = 20
BOX_L = 12.0
CHARGES = np.tile([-0.834, 0.417, 0.417], N_WATERS)
WATERS = np.arange(3 * N_WATERS).reshape(N_WATERS, 3)


def _spec(**overrides) -> SimpleNamespace:
    # The bundle is padded: one extra atom and one extra water row beyond the real counts.
    bundle = SimpleNamespace(
        water_indices=np.vstack([WATERS, [[0, 0, 0]]]), charges=np.r_[CHARGES, 0.0]
    )
    fields = {
        "electrostatics": "pme",
        "n_waters": N_WATERS,
        "n_real_atoms": 3 * N_WATERS,
        "bundle_f64": bundle,
    }
    return SimpleNamespace(**(fields | overrides))


def _positions(n_replicas: int, n_frames: int) -> np.ndarray:
    rng = np.random.default_rng(61)
    oxygen = rng.uniform(0.0, BOX_L, (n_replicas, n_frames, N_WATERS, 1, 3))
    bonds = rng.standard_normal((n_replicas, n_frames, N_WATERS, 2, 3))
    bonds *= 0.9572 / np.linalg.norm(bonds, axis=-1, keepdims=True)
    sites = np.concatenate([oxygen, oxygen + bonds], axis=-2)
    return np.mod(sites, BOX_L).reshape(n_replicas, n_frames, 3 * N_WATERS, 3)


def test_static_dielectric_pools_replicas_by_build() -> None:
    pos = _positions(12, 200)
    build_ids = np.repeat(np.arange(6), 2)
    out = compute_water_static_dielectric(
        pos, _spec(), box_L=BOX_L, build_ids=build_ids, temperature_k=300.0
    )
    assert out["n_builds"] == 6
    assert len(out["per_build_eps"]) == 6
    assert out["descriptive_only"] is False
    assert out["n_eff"] == pytest.approx(12 * 200 / out["g"])
    sums = sum(
        dipole_sums(water_box_dipoles(p, CHARGES, WATERS, np.full(3, BOX_L)), BOX_L**3)
        for p in pos
    )
    expected = dielectric_from_sums(
        sums, kT=0.00198720425864083 * 300.0, coulomb_constant=332.06371329919216
    )
    assert out["eps"] == pytest.approx(float(expected), rel=1e-12)


@pytest.mark.parametrize("box_L", [np.full(2, BOX_L), np.full((2, 50), BOX_L)])
def test_static_dielectric_box_shapes(box_L: np.ndarray) -> None:
    pos = _positions(2, 50)
    kwargs = {"build_ids": [0, 1], "temperature_k": 300.0}
    got = compute_water_static_dielectric(pos, _spec(), box_L=box_L, **kwargs)
    scalar = compute_water_static_dielectric(pos, _spec(), box_L=BOX_L, **kwargs)
    assert got["eps"] == pytest.approx(scalar["eps"], rel=1e-12)
    assert got["descriptive_only"] is True


@pytest.mark.parametrize(
    "overrides", [{"electrostatics": "rf"}, {"n_real_atoms": 3 * N_WATERS + 1}]
)
def test_static_dielectric_refusals(overrides: dict) -> None:
    pos = _positions(2, 10)
    if "n_real_atoms" in overrides:
        pos = np.concatenate([pos, np.zeros((2, 10, 1, 3))], axis=2)
    with pytest.raises(ValueError, match=r"PME|pure water"):
        compute_water_static_dielectric(
            pos, _spec(**overrides), box_L=BOX_L, build_ids=[0, 1], temperature_k=300.0
        )


def test_static_dielectric_refuses_wrong_temperature() -> None:
    with pytest.raises(ValueError, match="kT"):
        compute_water_static_dielectric(
            _positions(2, 10),
            _spec(),
            box_L=BOX_L,
            build_ids=[0, 1],
            temperature_k=300.0 * 0.0019872,  # kT passed as a temperature
        )


def _ar1(seed: int, shape: tuple[int, int]) -> np.ndarray:
    noise = np.random.default_rng(seed).standard_normal(shape) * np.sqrt(1.0 - 0.9**2)
    return lfilter([1.0], [1.0, -0.9], noise, axis=-1)


def _obs(seed: int, *, ligand: bool, shape: tuple[int, int] = (4, 2000)) -> dict:
    obs = {
        "n_replicas": shape[0],
        "n_frames_per_replica": shape[1],
        "_ca_rmsd_pooled": _ar1(seed, shape).ravel(),
        "_rg_pooled": _ar1(seed + 1, shape).ravel(),
        "ca_rmsd_mean_A": 0.0,
        "ca_rmsd_se_A": 0.1,
        "rg_mean_A": 0.0,
        "rg_se_A": 0.1,
        "ca_rmsf_mean_profile_A": [1.0, 2.0, 3.0],
        "hbond_intact_count_mean": 1.0,
        "_hbond_persistence_vec": np.array([0.5, 0.9]),
    }
    if ligand:
        obs["_lig_rmsd_pooled"] = _ar1(seed + 2, shape).ravel()
        obs["holo_ligand"] = {
            "pocket_heavy_rmsd_mean_A": 1.0,
            "pocket_heavy_rmsd_se_A": 0.1,
            "key_contacts": [],
        }
    return obs


@pytest.mark.parametrize("ligand", [False, True])
def test_protein_comparison_reports_decorrelated_keys(ligand: bool) -> None:
    obs_a, obs_b = _obs(71, ligand=ligand), _obs(81, ligand=ligand)
    res = compare_protein_ensembles(obs_a, obs_b)
    names = ["ca_rmsd", "rg"] + (["lig_rmsd"] if ligand else [])
    for name in names:
        assert 10.0 < res[f"{name}_g"] < 30.0
        assert res[f"{name}_n_eff_a"] == pytest.approx(8000 / res[f"{name}_g"])
        assert res[f"{name}_n_eff_b"] == pytest.approx(8000 / res[f"{name}_g"])
        a, b = (obs[f"_{name}_pooled"].reshape(4, 2000) for obs in (obs_a, obs_b))
        g = max(pooled_statistical_inefficiency(list(x)) for x in (a, b))
        assert res[f"{name}_g"] == pytest.approx(g, rel=1e-12)
        step = int(np.ceil(g))
        thinned = stats.ks_2samp(a[:, ::step].ravel(), b[:, ::step].ravel()).statistic
        assert res[f"{name}_ks_stat_decorrelated"] == pytest.approx(thinned, rel=1e-12)
        # Neither no thinning nor thinning across replica boundaries gives this number.
        for wrong_a, wrong_b in ((a.ravel(), b.ravel()), (a.ravel()[::step], b.ravel()[::step])):
            assert abs(stats.ks_2samp(wrong_a, wrong_b).statistic - thinned) > 1e-6
    assert ("lig_rmsd_g" in res) is ligand
    assert "ca_rmsd_ks_pvalue" in res


def test_protein_comparison_short_run_reports_none() -> None:
    res = compare_protein_ensembles(
        _obs(71, ligand=False, shape=(2, 3)), _obs(81, ligand=False, shape=(2, 3))
    )
    assert res["ca_rmsd_g"] is None
    assert res["rg_ks_stat_decorrelated"] is None
    assert "rg_ks_stat" in res


@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.parametrize("name", ["ca_rmsd", "rg", "lig_rmsd"])
def test_protein_comparison_non_finite_is_flagged_not_raised(name: str, bad: float) -> None:
    obs_a, obs_b = _obs(71, ligand=True), _obs(81, ligand=True)
    obs_a[f"_{name}_pooled"][5] = bad
    with pytest.raises(ValueError, match="non-finite"):
        pooled_statistical_inefficiency(list(obs_a[f"_{name}_pooled"].reshape(4, 2000)))
    res = compare_protein_ensembles(obs_a, obs_b)
    for key in ("g", "n_eff_a", "n_eff_b", "ks_stat_decorrelated"):
        assert res[f"{name}_{key}"] is None
    assert res[f"{name}_nonfinite"] is True
    for other in {"ca_rmsd", "rg", "lig_rmsd"} - {name}:
        assert res[f"{other}_g"] > 1.0
        assert f"{other}_nonfinite" not in res


_R_KEY = {
    "ca_rmsf_mean_profile_A": "ca_rmsf_pearson_r",
    "_hbond_persistence_vec": "hbond_persistence_pearson_r",
}


def _compare_with(field: str, a: list[float], b: list[float]) -> dict:
    obs_a, obs_b = _obs(71, ligand=False), _obs(81, ligand=False)
    obs_a[field], obs_b[field] = np.array(a), np.array(b)
    return compare_protein_ensembles(obs_a, obs_b)


@pytest.mark.parametrize("field", list(_R_KEY))
@pytest.mark.parametrize(
    ("a", "b", "why"),
    [
        ([0.2, np.nan, 0.9], [0.2, 0.5, 0.9], "nonfinite"),
        ([0.2, 0.5, 0.9], [0.2, np.inf, 0.9], "nonfinite"),
        ([0.5, 0.5, 0.5], [0.2, 0.5, 0.9], "constant"),
        ([0.5], [0.7], "fewer_than_2_points"),
    ],
)
def test_protein_comparison_undefined_pearson(field: str, a: list, b: list, why: str) -> None:
    key = _R_KEY[field]
    res = _compare_with(field, a, b)
    assert res[key] is None
    assert res[f"{key}_undefined"] == why
    assert format_pearson_r(res, key) == f"n/a ({why})"


@pytest.mark.parametrize(
    ("a", "b", "why"),
    [
        ([0.0, 0.01], [0.02, 0.0], "no_active_bond"),
        ([], [], "no_active_bond"),
        # NaN fails the > 0.05 mask, so it must be caught before masking.
        ([np.nan, 0.5, 0.9], [0.0, 0.5, 0.9], "nonfinite"),
    ],
)
def test_protein_comparison_undefined_hbond_mae(a: list, b: list, why: str) -> None:
    res = _compare_with("_hbond_persistence_vec", a, b)
    assert res["hbond_persistence_mae"] is None
    assert res["hbond_persistence_mae_undefined"] == why
    assert res["hbond_persistence_pearson_r"] is None


def test_protein_comparison_defined_pearson_has_no_flags() -> None:
    res = _compare_with("_hbond_persistence_vec", [0.2, 0.5, 0.9], [0.9, 0.5, 0.2])
    assert res["hbond_persistence_pearson_r"] < 0.0
    assert res["hbond_persistence_mae"] == pytest.approx(1.4 / 3.0)
    assert res["ca_rmsf_pearson_r"] == pytest.approx(1.0)
    assert format_pearson_r(res, "ca_rmsf_pearson_r") == "1.000"
    assert not [k for k in res if k.endswith("_undefined")]
