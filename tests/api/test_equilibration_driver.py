"""Focused CPU unit tests for the staged equilibration driver (backlog:7386, D-11)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import openmm
import openmm.unit as omm_unit
import pytest
from openmm import app

from prolix.api.equilibration import (
    EquilibrationProtocol,
    UNIT_ARTIFACTS,
    build_bathos_sidecar_metadata,
    run_equilibration_build,
    run_equilibration_ensemble,
    stamp_build_completion,
    validate_barostat_mode,
    verify_build_completion,
)


class _FakeQuantity:
    def __init__(self, arr: Any) -> None:
        self._arr = arr

    def value_in_unit(self, _unit: Any) -> Any:
        return self._arr


class _FakeState:
    def __init__(
        self,
        positions_nm: np.ndarray,
        velocities_nm_ps: np.ndarray,
        box_nm: np.ndarray,
        pe_kj: float,
        ke_kj: float,
    ) -> None:
        self._pos = np.array(positions_nm, dtype=np.float64, copy=True)
        self._vel = np.array(velocities_nm_ps, dtype=np.float64, copy=True)
        self._box = np.array(box_nm, dtype=np.float64, copy=True)
        self._pe = float(pe_kj)
        self._ke = float(ke_kj)

    def getPositions(self, asNumpy: bool = False) -> Any:  # noqa: N803
        return _FakeQuantity(self._pos.copy())

    def getVelocities(self, asNumpy: bool = False) -> Any:  # noqa: N803
        return _FakeQuantity(self._vel.copy())

    def getPeriodicBoxVectors(self, asNumpy: bool = False) -> Any:  # noqa: N803
        return _FakeQuantity(self._box.copy())

    def getPotentialEnergy(self) -> Any:  # noqa: N802
        return _FakeQuantity(self._pe)

    def getKineticEnergy(self) -> Any:  # noqa: N802
        return _FakeQuantity(self._ke)


class _FakeContext:
    def __init__(
        self,
        system: openmm.System,
        box_nm: np.ndarray,
        *,
        is_npt: bool,
        volume_drift_nm: float,
    ) -> None:
        self.system = system
        self._pos = np.zeros((system.getNumParticles(), 3), dtype=np.float64)
        self._vel = np.zeros((system.getNumParticles(), 3), dtype=np.float64)
        self._box = np.array(box_nm, dtype=np.float64, copy=True)
        self._is_npt = is_npt
        self._volume_drift_nm = volume_drift_nm
        self._step = 0

    def setPeriodicBoxVectors(self, a: Any, b: Any, c: Any) -> None:  # noqa: N802
        def _vec(v: Any) -> np.ndarray:
            if hasattr(v, "value_in_unit"):
                return np.asarray(v.value_in_unit(omm_unit.nanometer), dtype=np.float64)
            return np.asarray(v, dtype=np.float64)

        self._box = np.stack([_vec(a), _vec(b), _vec(c)], axis=0)

    def setPositions(self, positions: Any) -> None:  # noqa: N802
        arr = positions.value_in_unit(omm_unit.nanometer) if hasattr(positions, "value_in_unit") else positions
        self._pos = np.array(arr, dtype=np.float64, copy=True)

    def setVelocities(self, velocities: Any) -> None:  # noqa: N802
        arr = (
            velocities.value_in_unit(omm_unit.nanometer / omm_unit.picosecond)
            if hasattr(velocities, "value_in_unit")
            else velocities
        )
        self._vel = np.array(arr, dtype=np.float64, copy=True)

    def setVelocitiesToTemperature(self, temp: Any, seed: int = 0) -> None:  # noqa: N802
        rng = np.random.default_rng(int(seed))
        self._vel = rng.normal(0.0, 0.1, size=self._pos.shape)

    def getState(  # noqa: N802
        self,
        getPositions: bool = False,  # noqa: N803
        getVelocities: bool = False,  # noqa: N803
        getEnergy: bool = False,  # noqa: N803
        enforcePeriodicBox: bool = False,  # noqa: N803
    ) -> _FakeState:
        return _FakeState(
            self._pos,
            self._vel,
            self._box,
            pe_kj=-100.0 + 0.01 * self._step,
            ke_kj=12.5,
        )


class _FakeSimulation:
    def __init__(
        self,
        topology: Any,
        system: openmm.System,
        integrator: Any,
        config: Any = None,
        *,
        stage_log: list[str],
        configs_seen: list[Any],
        volume_drift_nm: float = 0.01,
    ) -> None:
        self.topology = topology
        self.system = system
        self.integrator = integrator
        self.config = config
        self._stage_log = stage_log
        self._configs_seen = configs_seen
        configs_seen.append(config)

        has_barostat = any(
            isinstance(system.getForce(i), openmm.MonteCarloBarostat)
            for i in range(system.getNumForces())
        )
        stage_log.append("npt_init" if has_barostat else "nvt_init")
        bv = system.getDefaultPeriodicBoxVectors()
        box_nm = np.array(
            [
                bv[0].value_in_unit(omm_unit.nanometer),
                bv[1].value_in_unit(omm_unit.nanometer),
                bv[2].value_in_unit(omm_unit.nanometer),
            ],
            dtype=np.float64,
        )
        self.context = _FakeContext(
            system,
            box_nm,
            is_npt=has_barostat,
            volume_drift_nm=volume_drift_nm,
        )

    def minimizeEnergy(self, tolerance: Any = None, maxIterations: int = 0) -> None:  # noqa: N802, N803
        self._stage_log.append("minimize")
        self.context._pos = self.context._pos + 1e-3

    def step(self, steps: int) -> None:
        self.context._step += int(steps)
        if self.context._is_npt:
            self._stage_log.append(f"npt_step:{steps}")
            # Scale box slightly so per-build volume trace moves deterministically
            self.context._box = self.context._box + np.eye(3) * self.context._volume_drift_nm
        else:
            self._stage_log.append(f"nvt_step:{steps}")


def _make_dummy_system(box_edge_nm: float = 2.0, n_atoms: int = 4) -> tuple[app.Topology, openmm.System, np.ndarray]:
    top = app.Topology()
    chain = top.addChain()
    res = top.addResidue("ARG", chain)
    system = openmm.System()
    for i in range(n_atoms):
        top.addAtom(f"A{i}", app.Element.getBySymbol("C"), res)
        system.addParticle(12.0 * omm_unit.amu)
    box = np.eye(3, dtype=np.float64) * box_edge_nm
    system.setDefaultPeriodicBoxVectors(
        box[0] * omm_unit.nanometer,
        box[1] * omm_unit.nanometer,
        box[2] * omm_unit.nanometer,
    )
    pos = np.arange(n_atoms * 3, dtype=np.float64).reshape(n_atoms, 3) * 0.1
    return top, system, pos


@pytest.mark.parametrize("mode", ["scr", "SCR", "Scr"])
def test_scr_barostat_mode_rejected(mode: str) -> None:
    """D-11: scr barostat mode must be explicitly rejected pending debt:4360."""
    with pytest.raises(ValueError, match="scr"):
        validate_barostat_mode(mode)
    with pytest.raises(ValueError, match="scr"):
        EquilibrationProtocol(barostat_mode=mode)


@pytest.mark.parametrize("mode", ["mc", "auto", "MC", "AUTO"])
def test_allowed_barostat_modes_accepted(mode: str) -> None:
    assert validate_barostat_mode(mode) == mode.lower()
    proto = EquilibrationProtocol(barostat_mode=mode)
    assert proto.barostat_mode == mode.lower()


def test_unknown_barostat_mode_rejected() -> None:
    with pytest.raises(ValueError, match="barostat_mode"):
        EquilibrationProtocol(barostat_mode="berendsen")


def test_staged_minimise_nvt_npt_and_resume_stamp(tmp_path: Path) -> None:
    """Runs minimise -> NVT -> NPT, writes atomic done.json stamp, and resumes cleanly."""
    top, system, pos = _make_dummy_system(box_edge_nm=2.2, n_atoms=6)
    proto = EquilibrationProtocol(
        barostat_mode="mc",
        nvt_steps=40,
        npt_steps=50,
        sample_interval=25,
        barostat_interval=25,
        dt_fs=2.0,
    )
    stage_log: list[str] = []
    configs_seen: list[Any] = []

    def factory(topology: Any, sys_obj: Any, integrator: Any, config: Any = None, **_: Any) -> _FakeSimulation:
        return _FakeSimulation(
            topology,
            sys_obj,
            integrator,
            config=config,
            stage_log=stage_log,
            configs_seen=configs_seen,
            volume_drift_nm=0.05,
        )

    res1 = run_equilibration_build(
        top,
        system,
        pos,
        proto,
        out_dir=tmp_path,
        build_id="build_00",
        seed=42,
        simulation_factory=factory,
    )
    assert not res1.resumed
    assert stage_log == [
        "nvt_init",
        "minimize",
        "nvt_step:40",
        "npt_init",
        "npt_step:25",
        "npt_step:25",
    ]
    assert res1.volume_trace_nm3.shape == (3,)  # initial + 2 NPT samples
    assert res1.density_trace_g_cm3.shape == (3,)
    assert np.all(np.diff(res1.volume_trace_nm3) > 0.0)
    assert res1.metadata["barostat_mode"] == "mc"
    assert res1.metadata["schema_version"] == 1
    assert (res1.unit_dir / "done.json").is_file()
    assert configs_seen[-1].barostat_mode == "mc"

    # Re-running with identical inputs resumes from atomic stamp without calling factory
    stage_log.clear()
    res2 = run_equilibration_build(
        top,
        system,
        pos,
        proto,
        out_dir=tmp_path,
        build_id="build_00",
        seed=42,
        simulation_factory=factory,
    )
    assert res2.resumed
    assert stage_log == []
    np.testing.assert_allclose(res2.box_vectors_nm, res1.box_vectors_nm)
    np.testing.assert_allclose(res2.volume_trace_nm3, res1.volume_trace_nm3)

    # Corrupting an artifact invalidates the completion stamp and triggers a rerun
    (res1.unit_dir / "meta.json").write_text("{}")
    assert verify_build_completion(res1.unit_dir, res1.stamp["input_sha256"], UNIT_ARTIFACTS) is None
    res3 = run_equilibration_build(
        top,
        system,
        pos,
        proto,
        out_dir=tmp_path,
        build_id="build_00",
        seed=42,
        simulation_factory=factory,
    )
    assert not res3.resumed
    assert "minimize" in stage_log


def test_per_build_independent_boxes(tmp_path: Path) -> None:
    """Each build retains and evolves its own independent periodic box."""
    top, system, pos = _make_dummy_system(box_edge_nm=2.0, n_atoms=4)
    proto = EquilibrationProtocol(
        barostat_mode="auto",
        nvt_steps=10,
        npt_steps=25,
        sample_interval=25,
        barostat_interval=25,
    )
    boxes = [np.eye(3) * 2.0, np.eye(3) * 2.8]
    drifts = [0.02, -0.04]
    call_idx = 0

    def factory(topology: Any, sys_obj: Any, integrator: Any, config: Any = None, **_: Any) -> _FakeSimulation:
        nonlocal call_idx
        b_idx = call_idx // 2  # 2 simulations per build (NVT + NPT)
        call_idx += 1
        return _FakeSimulation(
            topology,
            sys_obj,
            integrator,
            config=config,
            stage_log=[],
            configs_seen=[],
            volume_drift_nm=drifts[b_idx],
        )

    results = run_equilibration_ensemble(
        top,
        system,
        [pos, pos + 0.05],
        proto,
        out_dir=tmp_path,
        boxes_nm=boxes,
        seed=7,
        simulation_factory=factory,
    )
    assert len(results) == 2
    assert results[0].build_id == "build_00"
    assert results[1].build_id == "build_01"
    # Build 0 started at 2.0 and grew to 2.02; Build 1 started at 2.8 and shrank to 2.76
    np.testing.assert_allclose(np.diag(results[0].box_vectors_nm), [2.02, 2.02, 2.02])
    np.testing.assert_allclose(np.diag(results[1].box_vectors_nm), [2.76, 2.76, 2.76])
    assert results[0].volume_trace_nm3[0] != pytest.approx(results[1].volume_trace_nm3[0])


def test_bathos_sidecar_metadata_and_stamp_roundtrip(tmp_path: Path) -> None:
    meta = build_bathos_sidecar_metadata(
        build_id="build_03",
        barostat_mode="mc",
        protocol=EquilibrationProtocol(nvt_steps=10, npt_steps=25, sample_interval=25, barostat_interval=25),
        seeds={"nvt": 11, "npt": 22},
        volume_trace_nm3=np.array([8.0, 8.2]),
        density_trace_g_cm3=np.array([0.95, 0.93]),
        final_box_nm=np.eye(3) * 2.02,
        timing={"nvt_s": 0.1, "npt_s": 0.2},
        resumed=False,
    )
    encoded = json.dumps(meta)
    assert '"barostat_mode": "mc"' in encoded
    assert meta["volume_summary"]["n_samples"] == 2
    assert meta["volume_summary"]["initial_nm3"] == pytest.approx(8.0)
    assert meta["volume_summary"]["final_nm3"] == pytest.approx(8.2)

    unit_dir = tmp_path / "stamp_test"
    unit_dir.mkdir()
    (unit_dir / "a.txt").write_text("ok")
    stamp = stamp_build_completion(unit_dir, "abc123", ("a.txt",))
    assert verify_build_completion(unit_dir, "abc123", ("a.txt",)) == stamp
    assert verify_build_completion(unit_dir, "different", ("a.txt",)) is None
