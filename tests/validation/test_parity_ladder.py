"""Parity diagnostic ladder (spec 261223).

Metric, gate and verdict logic runs on toy inputs. Tests of a cluster-made artifact (64^3 gold,
frame set) skip with the reason while it is absent; they never pass without it. A skipped
acceptance command (FR-3, FR-8) is not met, although pytest exits 0.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "scripts" / "validation"))

import _parity_adapters as adapters  # noqa: E402
import _parity_ladder as ladder  # noqa: E402

_ORACLE = _REPO / "data" / "oracles" / "openmm_8.3.1"


def _artifact(name: str, job: str) -> Path:
    path = _ORACLE / name
    if not path.is_file():
        pytest.skip(f"{name} has not been generated yet; submit scripts/slurm/{job}")
    lines = dict(x.split() for x in (_ORACLE / "MANIFEST").read_text().splitlines()
                 if len(x.split()) == 2)  # fmt: skip
    assert lines.get(name) == hashlib.sha256(path.read_bytes()).hexdigest(), "MANIFEST mismatch"
    return path


def _gold32() -> dict:
    return json.loads((_ORACLE / "nl_1vii.json").read_text())


def test_static_metrics_atom_classes_cover_1vii():
    inputs = adapters.inputs_from_record(_gold32(), 32)
    classes = adapters.atom_classes(inputs["charges"], inputs["exceptions"])
    counts = {name: int(mask.sum()) for name, mask in classes.items()}
    assert counts == {"water": 6909, "ion": 2, "solute": 596}


def test_static_metrics_rows_and_limits():
    sample, classes = ladder.toy_sample({("P32", "reciprocal"): (1.0, 0.0)})
    rows = ladder.evaluate_rows(ladder.STATIC_ROWS, sample, classes)
    assert rows["E_total_P_O"]["status"] == "fail"
    assert rows["E_total_P_O"]["margin_used"] == pytest.approx(1.0 / 0.596)
    assert rows["Frel_P_O"]["status"] == "pass"
    assert rows["Fmax_all_P_O"]["status"] == "report"


def test_static_metrics_volume_scaling_keeps_molecules_rigid():
    inputs = adapters.inputs_from_record(_gold32(), 64)
    scaled = adapters.scale_volume(inputs, 1.001)
    i, j = inputs["exceptions"][:, :2].astype(int).T

    def lengths(x):
        return np.linalg.norm(adapters.ref.min_image(x["positions"][i] - x["positions"][j],
                                                     x["box"]), axis=1)  # fmt: skip

    np.testing.assert_allclose(lengths(scaled), lengths(inputs), atol=1e-9)
    assert np.prod(scaled["box"]) / np.prod(inputs["box"]) == pytest.approx(1.001)


def test_frame_distributions_upper_bound_and_worst_frame():
    clean, classes = ladder.toy_sample()
    shifted, _ = ladder.toy_sample({("P32", "reciprocal"): (0.5, 0.1)})
    rows, report, worst = ladder.frame_metrics([clean, shifted, clean], classes)
    assert worst["frame_Frel_worst_P_O"] == 1
    assert rows["frame_Frel_worst_P_O"]["status"] == "fail"
    assert rows[ladder.SD_ROW]["status"] == "report"
    assert rows[ladder.SD_ROW]["value"] > report["dE_sd_kcal"]
    assert ladder.chi2_quantile(0.05, 19) == pytest.approx(10.117, abs=1e-3)


def test_not_measured_frames_make_the_outcome_fail():
    sample, classes = ladder.toy_sample()
    rows = ladder.evaluate_rows(ladder.STATIC_ROWS, sample, classes)
    rows.update(ladder.frame_metrics(None, classes)[0])
    assert rows["frame_Frel_worst_P_O"]["status"] == "not_measured"
    assert ladder.run_outcome(
        rows, {}, controls_ok=True, measurement_ok=True, reference_ok=True, protocol_ok=True,
        n_frames=0,
    ) == "fail"  # fmt: skip


def test_not_measured_engine_is_never_a_pass():
    sample, classes = ladder.toy_sample()
    del sample["X"]
    rows = ladder.evaluate_rows(ladder.STATIC_ROWS, sample, classes)
    assert rows["E_total_P_X"]["status"] == "not_measured"


def test_two_gates_engine_agreement_does_not_name_a_wrong_engine():
    """Both engines equal M but M is far from X: accuracy fails, implementation passes."""
    sample, classes = ladder.toy_sample({("X", "reciprocal"): (5.0, 0.1)})
    rows = ladder.evaluate_rows(ladder.STATIC_ROWS, sample, classes)
    assert rows["E_total_P_O"]["status"] == "pass"
    assert rows["E_total_P64_M4"]["status"] == "pass"
    assert rows["E_total_P_X"]["status"] == "fail"
    assert ladder.judge("E_total_P_X", sample, classes) == "discretisation"


def test_verdict_injected_faults():
    assert ladder.self_test() == []


def test_static_metrics_exception_guard_counts_the_mask_not_the_table():
    adapters.check_exception_table(0, np.array([False]))  # empty table padded to one row
    adapters.check_exception_table(0, None)
    adapters.check_exception_table(2, np.array([True, True]))
    with pytest.raises(RuntimeError):
        adapters.check_exception_table(1, np.array([False]))


def test_static_metrics_float32_guard_rejects_float64():
    assert adapters.require_float32({"a": np.zeros(1, np.float32)}) == "float32"
    with pytest.raises(RuntimeError, match="charges"):
        adapters.require_float32({"charges": np.zeros(1, np.float64)})


def test_static_metrics_prolix_unit_with_no_live_exceptions(tmp_path):
    """The solute-zeroed units have none. Needs JAX; runs the real adapter in its own process."""
    toy = adapters.ref.toy_system()
    exceptions = toy.exceptions.copy()
    exceptions[:, 2] = 0.0
    exceptions[:, 4] = 0.0
    inputs = {
        "positions": toy.positions, "box": toy.box, "charges": toy.charges, "sigmas": toy.sigmas,
        "epsilons": toy.epsilons, "exceptions": exceptions, "alpha": toy.alpha,
        "cutoff": toy.cutoff, "switch": toy.switch, "grid": 24,
    }  # fmt: skip
    inp, out = tmp_path / "in.npz", tmp_path / "out.npz"
    adapters.save_npz(inp, inputs)
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "PROLIX_USE_PALLAS": "0"}
    env.pop("PROLIX_PME_GRID_POINTS", None)
    subprocess.run(  # noqa: S603
        [sys.executable, adapters.__file__, "--engine", "prolix", "--in", str(inp),
         "--out", str(out)],
        check=True, env=env, timeout=1800,
    )  # fmt: skip
    result = adapters.load_npz(out)
    assert float(result["E64_exceptions"]) == 0.0
    assert float(result["E32_exceptions"]) == 0.0
    assert str(result["production_dtype"]) == "float32"


def test_frame_artifact_contents():
    frames = adapters.load_npz(_artifact("nl_1vii_frames.npz", "emit_nl_1vii_frames.slurm"))
    assert frames["positions"].shape[0] == 20
    assert frames["positions"].shape[1:] == (len(frames["charges"]), 3)
    classes = adapters.atom_classes(frames["charges"], frames["exceptions"])
    assert classes["solute"].sum() == 596
    assert json.loads(str(frames["meta"]))["rebuild_max_abs_kcal"] <= 0.01


def test_gold_g64_differs_only_in_grid_energy_forces():
    path = _artifact("nl_1vii_g64.json", "emit_nl_1vii_grid.slurm")
    old, new = _gold32(), json.loads(path.read_text())
    changed = {"energy_kcal", "forces_kcal_mol_A", "pme_grid_points"}
    assert set(new) - set(old) == {"source_gold_sha256", "context_pme_grid"}
    assert {k for k in old if old[k] != new[k]} <= changed
    assert new["pme_grid_points"] == 64
    assert new["context_pme_grid"] == [64, 64, 64]
