"""Controls of the NumPy reference used by the parity ladder (spec 261223 FR-5)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "scripts" / "validation"))

import _ewald_reference as ref  # noqa: E402


@pytest.fixture(scope="module")
def controls():
    return ref.reference_controls()


@pytest.mark.parametrize(
    "name",
    [
        "control_madelung",
        "control_alpha_invariance",
        "control_ksum_ladder",
        "control_finite_difference",
        "control_two_body",
    ],
)
def test_reference_control(controls, name):
    passed, values = controls
    assert passed[name], values


def test_two_body_control_detects_a_wrong_switch(monkeypatch):
    monkeypatch.setattr(ref, "switch_function", lambda r, a, b: (np.ones_like(r), np.zeros_like(r)))
    assert abs(ref.two_body_checks()["switch"]) > ref.HAND_TOL


def test_forces_sum_to_zero_for_every_analytic_term():
    terms = ref.evaluate(ref.toy_system(), nmax=12)
    for name, (_, forces) in terms.items():
        np.testing.assert_allclose(forces.sum(axis=0), 0.0, atol=1e-8, err_msg=name)


def test_order5_matches_vendored_openmm_reference_gold():
    """Independent code against OpenMM 8.3.1 Reference on the 1vii arrays, same grid and order."""
    path = _REPO / "data" / "oracles" / "openmm_8.3.1" / "nl_1vii.json"
    rec = json.loads(path.read_text())
    system = ref.System(
        np.array(rec["positions_A"]), np.array(rec["box_A"]), np.array(rec["charges"]),
        np.array(rec["sigmas_A"]), np.array(rec["epsilons_kcal"]),
        np.array(rec["omm_exceptions"]), alpha=rec["pme_alpha_per_angstrom"],
        cutoff=rec["cutoff_angstrom"], switch=rec["switch_distance_angstrom"],
    )  # fmt: skip
    energy, forces = ref.total(ref.evaluate(system, grid=rec["pme_grid_points"], order=5))
    gold = np.array(rec["forces_kcal_mol_A"])
    assert abs(energy - rec["energy_kcal"]) <= 0.01
    assert np.linalg.norm(forces - gold) / np.linalg.norm(gold) <= 1e-6
