"""Staged minimise -> NVT -> NPT equilibration driver on ``ProlixSimulation`` (backlog:7386).

Implements the CPU-testable equilibration pipeline mandated by Sprint 233 decision ``D-11``:

- Uses ``openmm.MonteCarloBarostat`` with ``barostat_mode`` restricted to ``"mc"`` or ``"auto"``.
  ``"scr"`` is explicitly rejected pending GPU validation of ``debt:4360``.
- Keeps periodic box vectors strictly independent per build (NPT boxes evolve independently).
- Records per-build volume, density, box, and energy traces (``trace.npz``) plus final state
  (``final.npz``) and ``bathos``-compatible metadata (``meta.json``).
- Writes atomic completion stamps (``done.json``) keyed by input SHA-256 and per-artifact SHA-256
  so interrupted ensembles resume cleanly without re-running completed builds.
- Uses top-level imports respecting ``prolix.openmm``'s PEP 562 lazy ``__getattr__`` boundary
  (zero unallowlisted function-level lazy imports).
"""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import json
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import openmm
import openmm.unit as _omm_unit

from prolix.openmm import ProlixOpenMMConfig, ProlixSimulation

unit = cast("Any", _omm_unit)

AMU_PER_NM3_TO_G_CM3: float = 1.66053906660e-3
MOLAR_GAS_KJ: float = 0.00831446261815324  # kJ/(mol K)
ALLOWED_BAROSTAT_MODES: frozenset[str] = frozenset({"mc", "auto"})
UNIT_ARTIFACTS: tuple[str, ...] = ("final.npz", "trace.npz", "meta.json")
BATHOS_SIDECAR_SCHEMA_VERSION: int = 1


def validate_barostat_mode(mode: str) -> str:
    """Validate and normalize ``barostat_mode`` for equilibration (``D-11``).

    Explicitly rejects ``"scr"`` pending GPU validation of ``debt:4360``.
    """
    normalized = str(mode).strip().lower()
    if normalized == "scr":
        raise ValueError(
            "barostat_mode='scr' is explicitly rejected in prolix.api.equilibration "
            "pending GPU validation of debt:4360; use 'mc' or 'auto'."
        )
    if normalized not in ALLOWED_BAROSTAT_MODES:
        allowed = ", ".join(sorted(ALLOWED_BAROSTAT_MODES))
        raise ValueError(
            f"Unsupported barostat_mode={mode!r}; expected one of: {allowed}."
        )
    return normalized


@dataclasses.dataclass(frozen=True)
class EquilibrationProtocol:
    """Physics, sampling, and barostat settings shared across equilibration builds."""

    temperature_k: float = 300.0
    pressure_bar: float = 1.0
    dt_fs: float = 2.0
    friction_ps: float = 1.0
    barostat_interval: int = 25
    barostat_mode: str = "mc"
    precision: str = "mixed"
    nvt_steps: int = 100
    npt_steps: int = 200
    sample_interval: int = 25
    minimize_max_iterations: int = 100
    minimize_tolerance_kj_mol_nm: float = 10.0
    total_mass_amu: float | None = None
    n_dof: int | None = None

    def __post_init__(self) -> None:
        normalized_mode = validate_barostat_mode(self.barostat_mode)
        object.__setattr__(self, "barostat_mode", normalized_mode)
        if self.temperature_k <= 0.0:
            raise ValueError(f"temperature_k must be > 0, got {self.temperature_k}")
        if self.pressure_bar < 0.0:
            raise ValueError(f"pressure_bar must be >= 0, got {self.pressure_bar}")
        if self.dt_fs <= 0.0:
            raise ValueError(f"dt_fs must be > 0, got {self.dt_fs}")
        if self.friction_ps <= 0.0:
            raise ValueError(f"friction_ps must be > 0, got {self.friction_ps}")
        if self.barostat_interval <= 0:
            raise ValueError(
                f"barostat_interval must be > 0, got {self.barostat_interval}"
            )
        if self.nvt_steps < 0:
            raise ValueError(f"nvt_steps must be >= 0, got {self.nvt_steps}")
        if self.npt_steps < 0:
            raise ValueError(f"npt_steps must be >= 0, got {self.npt_steps}")
        if self.minimize_max_iterations < 0:
            raise ValueError(
                f"minimize_max_iterations must be >= 0, got {self.minimize_max_iterations}"
            )
        if self.sample_interval <= 0:
            raise ValueError(f"sample_interval must be > 0, got {self.sample_interval}")
        if self.npt_steps > 0 and self.sample_interval % self.barostat_interval != 0:
            raise ValueError(
                f"sample_interval ({self.sample_interval}) must be a positive multiple of "
                f"barostat_interval ({self.barostat_interval}) for NPT equilibration."
            )


@dataclasses.dataclass
class EquilibrationResult:
    """Outputs and completion metadata returned by one equilibration build."""

    build_id: str
    unit_dir: Path
    resumed: bool
    positions_nm: np.ndarray
    velocities_nm_ps: np.ndarray
    box_vectors_nm: np.ndarray
    volume_trace_nm3: np.ndarray
    density_trace_g_cm3: np.ndarray
    time_ps: np.ndarray
    potential_kj_mol: np.ndarray
    kinetic_kj_mol: np.ndarray
    temperature_k: np.ndarray
    metadata: dict[str, Any]
    stamp: dict[str, Any]


def derive_seed(*parts: Any) -> int:
    """Derive a deterministic positive 31-bit integer seed from labelled parts."""
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:4], "big") % (2**31 - 1) + 1


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    """Compute SHA-256 hex digest of a canonically sorted JSON object."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def sha256_arrays(*arrays: np.ndarray) -> str:
    """Compute SHA-256 hex digest over a sequence of NumPy arrays (dtype, shape, bytes)."""
    h = hashlib.sha256()
    for a in arrays:
        arr = np.ascontiguousarray(a)
        h.update(f"{arr.dtype}{arr.shape}".encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically via a same-directory temp file and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(tmp_path, path)


def _save_npz_atomic(path: Path, **arrays: np.ndarray) -> None:
    """Write an ``.npz`` archive atomically via a same-directory temp file and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}.npz")
    with tmp_path.open("wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp_path, path)


def stamp_build_completion(
    unit_dir: Path,
    input_sha256: str,
    artifact_names: Sequence[str] = UNIT_ARTIFACTS,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write an atomic ``done.json`` completion stamp recording input and artifact SHA-256s."""
    artifacts: dict[str, str] = {}
    for name in artifact_names:
        artifact_path = unit_dir / name
        if not artifact_path.is_file():
            raise FileNotFoundError(
                f"Cannot stamp build completion: missing artifact {artifact_path}"
            )
        artifacts[name] = sha256_file(artifact_path)

    stamp: dict[str, Any] = {
        "schema_version": BATHOS_SIDECAR_SCHEMA_VERSION,
        "input_sha256": str(input_sha256),
        "artifacts": artifacts,
        "completed_at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
    }
    if extra:
        stamp["extra"] = dict(extra)
    write_json_atomic(unit_dir / "done.json", stamp)
    return stamp


def verify_build_completion(
    unit_dir: Path,
    expected_input_sha256: str,
    artifact_names: Sequence[str] = UNIT_ARTIFACTS,
) -> dict[str, Any] | None:
    """Return the parsed stamp dict if ``done.json``, input hash, and all artifacts match."""
    stamp_path = unit_dir / "done.json"
    if not stamp_path.is_file():
        return None
    try:
        stamp = json.loads(stamp_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    recorded = stamp.get("artifacts")
    if stamp.get("input_sha256") != expected_input_sha256 or not isinstance(recorded, dict):
        return None
    for name in artifact_names:
        artifact_path = unit_dir / name
        if not artifact_path.is_file() or recorded.get(name) != sha256_file(artifact_path):
            return None
    return stamp


def box_volume_nm3(box_vectors_nm: np.ndarray) -> float:
    """Compute periodic cell volume in ``nm^3`` from ``(3, 3)`` box vectors."""
    mat = np.asarray(box_vectors_nm, dtype=np.float64)
    return float(abs(np.linalg.det(mat)))


def density_g_cm3(mass_amu: float, volume_nm3: float) -> float:
    """Compute mass density in ``g/cm^3`` from total mass (amu) and volume (``nm^3``)."""
    if volume_nm3 <= 0.0:
        return float("nan")
    return float((mass_amu / volume_nm3) * AMU_PER_NM3_TO_G_CM3)


def system_total_mass_amu(system: openmm.System) -> float:
    """Sum particle masses of an ``openmm.System`` in amu."""
    return float(
        sum(
            system.getParticleMass(i).value_in_unit(unit.amu)
            for i in range(system.getNumParticles())
        )
    )


def _extract_box_vectors_nm(box_obj: Any) -> np.ndarray:
    """Convert OpenMM or NumPy box vectors into a ``(3, 3)`` float64 array in nm."""
    if hasattr(box_obj, "value_in_unit"):
        return np.asarray(box_obj.value_in_unit(unit.nanometer), dtype=np.float64).reshape(3, 3)
    rows = []
    for row in box_obj:
        if hasattr(row, "value_in_unit"):
            rows.append(np.asarray(row.value_in_unit(unit.nanometer), dtype=np.float64))
        else:
            rows.append(np.asarray(row, dtype=np.float64))
    return np.stack(rows, axis=0).reshape(3, 3)


def _clone_system_with_box(
    system: openmm.System,
    box_nm: np.ndarray,
    *,
    ensure_mc_barostat: bool,
    protocol: EquilibrationProtocol,
) -> openmm.System:
    """Deep-copy an ``openmm.System`` with independent box vectors and optional MC barostat."""
    xml = openmm.XmlSerializer.serialize(system)
    cloned = openmm.XmlSerializer.deserialize(xml)
    cloned.setDefaultPeriodicBoxVectors(
        box_nm[0] * unit.nanometer,
        box_nm[1] * unit.nanometer,
        box_nm[2] * unit.nanometer,
    )
    if ensure_mc_barostat:
        has_barostat = any(
            isinstance(cloned.getForce(i), openmm.MonteCarloBarostat)
            for i in range(cloned.getNumForces())
        )
        if not has_barostat:
            cloned.addForce(
                openmm.MonteCarloBarostat(
                    protocol.pressure_bar * unit.bar,
                    protocol.temperature_k * unit.kelvin,
                    int(protocol.barostat_interval),
                )
            )
    return cloned


def build_bathos_sidecar_metadata(
    *,
    build_id: str,
    barostat_mode: str,
    protocol: EquilibrationProtocol,
    seeds: dict[str, int],
    volume_trace_nm3: np.ndarray,
    density_trace_g_cm3: np.ndarray,
    final_box_nm: np.ndarray,
    timing: dict[str, float],
    resumed: bool,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a ``bathos``-compatible JSON metadata dictionary for one equilibration build."""
    vol = np.asarray(volume_trace_nm3, dtype=np.float64)
    dens = np.asarray(density_trace_g_cm3, dtype=np.float64)
    vol_summary = {
        "n_samples": int(vol.size),
        "initial_nm3": float(vol[0]) if vol.size else float("nan"),
        "final_nm3": float(vol[-1]) if vol.size else float("nan"),
        "mean_nm3": float(np.mean(vol)) if vol.size else float("nan"),
        "std_nm3": float(np.std(vol)) if vol.size else float("nan"),
        "min_nm3": float(np.min(vol)) if vol.size else float("nan"),
        "max_nm3": float(np.max(vol)) if vol.size else float("nan"),
        "initial_density_g_cm3": float(dens[0]) if dens.size else float("nan"),
        "final_density_g_cm3": float(dens[-1]) if dens.size else float("nan"),
        "mean_density_g_cm3": float(np.mean(dens)) if dens.size else float("nan"),
    }
    payload: dict[str, Any] = {
        "schema_version": BATHOS_SIDECAR_SCHEMA_VERSION,
        "driver": "prolix.api.equilibration",
        "build_id": str(build_id),
        "barostat_mode": validate_barostat_mode(barostat_mode),
        "protocol": dataclasses.asdict(protocol),
        "seeds": dict(seeds),
        "volume_summary": vol_summary,
        "final_box_nm": np.asarray(final_box_nm, dtype=np.float64).tolist(),
        "timing": dict(timing),
        "resumed": bool(resumed),
    }
    if extra:
        payload["extra"] = dict(extra)
    return payload


def _compute_input_sha256(
    system: openmm.System,
    positions_nm: np.ndarray,
    box_nm: np.ndarray,
    protocol: EquilibrationProtocol,
    build_id: str,
    seed: int,
) -> str:
    """Compute a deterministic input hash invalidating stale completion stamps on any change."""
    system_xml = openmm.XmlSerializer.serialize(system)
    meta_hash = sha256_json(
        {
            "build_id": str(build_id),
            "seed": int(seed),
            "protocol": dataclasses.asdict(protocol),
            "system_xml_sha256": hashlib.sha256(system_xml.encode()).hexdigest(),
        }
    )
    arr_hash = sha256_arrays(
        np.asarray(positions_nm, dtype=np.float64),
        np.asarray(box_nm, dtype=np.float64),
    )
    return sha256_json({"meta_hash": meta_hash, "arr_hash": arr_hash})


def _make_integrator(protocol: EquilibrationProtocol, seed: int) -> openmm.LangevinMiddleIntegrator:
    integrator = openmm.LangevinMiddleIntegrator(
        protocol.temperature_k * unit.kelvin,
        protocol.friction_ps / unit.picosecond,
        protocol.dt_fs * unit.femtoseconds,
    )
    integrator.setRandomNumberSeed(int(seed))
    return integrator


def _build_simulation(
    topology: Any,
    system: openmm.System,
    integrator: openmm.Integrator,
    config: ProlixOpenMMConfig,
    platform_properties: dict[str, str] | None,
    simulation_factory: Callable[..., Any] | None,
) -> Any:
    if simulation_factory is not None:
        return simulation_factory(
            topology,
            system,
            integrator,
            config=config,
            platformProperties=platform_properties,
        )
    return ProlixSimulation(
        topology,
        system,
        integrator,
        platformProperties=platform_properties,
        config=config,
    )


def _snapshot_state(sim: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    state = sim.context.getState(
        getPositions=True,
        getVelocities=True,
        getEnergy=True,
    )
    pos_nm = np.asarray(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer), dtype=np.float64)
    vel_nm_ps = np.asarray(
        state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond),
        dtype=np.float64,
    )
    box_nm = _extract_box_vectors_nm(state.getPeriodicBoxVectors(asNumpy=True))
    pe_kj = float(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
    ke_kj = float(state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole))
    return pos_nm, vel_nm_ps, box_nm, pe_kj, ke_kj


def run_equilibration_build(
    topology: Any,
    system: openmm.System,
    positions_nm: np.ndarray,
    protocol: EquilibrationProtocol,
    out_dir: Path,
    *,
    build_id: str = "build_00",
    seed: int = 0,
    box_vectors_nm: np.ndarray | None = None,
    platform_properties: dict[str, str] | None = None,
    simulation_factory: Callable[..., Any] | None = None,
    force_rerun: bool = False,
) -> EquilibrationResult:
    """Run one independent ``minimise -> NVT -> NPT`` build with atomic completion stamp.

    If ``done.json`` exists in ``out_dir / build_id`` and matches both the computed input
    SHA-256 and all artifact SHA-256 digests, loads and returns the saved result with
    ``resumed=True``.
    """
    barostat_mode = validate_barostat_mode(protocol.barostat_mode)
    out_path = Path(out_dir)
    unit_dir = out_path / build_id

    pos_in = np.array(positions_nm, dtype=np.float64, copy=True)
    if box_vectors_nm is not None:
        box_in = np.array(box_vectors_nm, dtype=np.float64, copy=True).reshape(3, 3)
    else:
        box_in = _extract_box_vectors_nm(system.getDefaultPeriodicBoxVectors())

    input_sha = _compute_input_sha256(system, pos_in, box_in, protocol, build_id, seed)
    if not force_rerun:
        existing_stamp = verify_build_completion(unit_dir, input_sha, UNIT_ARTIFACTS)
        if existing_stamp is not None:
            with np.load(unit_dir / "final.npz") as zf:
                final_pos = np.asarray(zf["positions_nm"], dtype=np.float64)
                final_vel = np.asarray(zf["velocities_nm_ps"], dtype=np.float64)
                final_box = np.asarray(zf["box_nm"], dtype=np.float64)
            with np.load(unit_dir / "trace.npz") as zt:
                time_ps = np.asarray(zt["time_ps"], dtype=np.float64)
                vol_nm3 = np.asarray(zt["volume_nm3"], dtype=np.float64)
                dens = np.asarray(zt["density_g_cm3"], dtype=np.float64)
                pe_arr = np.asarray(zt["potential_kj_mol"], dtype=np.float64)
                ke_arr = np.asarray(zt["kinetic_kj_mol"], dtype=np.float64)
                temp_arr = np.asarray(zt["temperature_k"], dtype=np.float64)
            meta = json.loads((unit_dir / "meta.json").read_text())
            meta["resumed"] = True
            return EquilibrationResult(
                build_id=build_id,
                unit_dir=unit_dir,
                resumed=True,
                positions_nm=final_pos,
                velocities_nm_ps=final_vel,
                box_vectors_nm=final_box,
                volume_trace_nm3=vol_nm3,
                density_trace_g_cm3=dens,
                time_ps=time_ps,
                potential_kj_mol=pe_arr,
                kinetic_kj_mol=ke_arr,
                temperature_k=temp_arr,
                metadata=meta,
                stamp=existing_stamp,
            )

    seeds = {
        "velocities": derive_seed(seed, build_id, "velocities"),
        "nvt": derive_seed(seed, build_id, "nvt"),
        "npt": derive_seed(seed, build_id, "npt"),
    }
    total_mass = (
        float(protocol.total_mass_amu)
        if protocol.total_mass_amu is not None
        else system_total_mass_amu(system)
    )
    n_dof = (
        int(protocol.n_dof)
        if protocol.n_dof is not None
        else max(1, 3 * system.getNumParticles() - system.getNumConstraints() - 3)
    )

    cfg = ProlixOpenMMConfig(
        precision=cast("Literal['single', 'mixed', 'double']", protocol.precision),
        barostat_mode=cast("Literal['auto', 'mc', 'scr']", barostat_mode),
    )

    # Stage 1 + 2: Minimise -> NVT on an independent copy of the system & box
    nvt_system = _clone_system_with_box(
        system, box_in, ensure_mc_barostat=False, protocol=protocol
    )
    nvt_sim = _build_simulation(
        topology,
        nvt_system,
        _make_integrator(protocol, seeds["nvt"]),
        cfg,
        platform_properties,
        simulation_factory,
    )
    nvt_sim.context.setPeriodicBoxVectors(
        box_in[0] * unit.nanometer,
        box_in[1] * unit.nanometer,
        box_in[2] * unit.nanometer,
    )
    nvt_sim.context.setPositions(pos_in * unit.nanometer)

    t0 = time.perf_counter()
    if protocol.minimize_max_iterations > 0:
        nvt_sim.minimizeEnergy(
            tolerance=protocol.minimize_tolerance_kj_mol_nm
            * unit.kilojoule_per_mole
            / unit.nanometer,
            maxIterations=int(protocol.minimize_max_iterations),
        )
    t_min = time.perf_counter() - t0

    nvt_sim.context.setVelocitiesToTemperature(
        protocol.temperature_k * unit.kelvin,
        seeds["velocities"],
    )
    t1 = time.perf_counter()
    if protocol.nvt_steps > 0:
        nvt_sim.step(int(protocol.nvt_steps))
    t_nvt = time.perf_counter() - t1

    nvt_pos, nvt_vel, nvt_box, nvt_pe, nvt_ke = _snapshot_state(nvt_sim)

    # Stage 3: NPT with openmm.MonteCarloBarostat (mc/auto only) and per-build volume trace
    times_ps: list[float] = [0.0]
    vols_nm3: list[float] = []
    densities: list[float] = []
    boxes_trace: list[np.ndarray] = []
    pes_kj: list[float] = []
    kes_kj: list[float] = []
    temps_k: list[float] = []

    def _record(step_idx: int, box_mat: np.ndarray, pe_val: float, ke_val: float) -> None:
        v = box_volume_nm3(box_mat)
        times_ps.append(step_idx * protocol.dt_fs * 1e-3)
        vols_nm3.append(v)
        densities.append(density_g_cm3(total_mass, v))
        boxes_trace.append(np.array(box_mat, dtype=np.float64, copy=True))
        pes_kj.append(pe_val)
        kes_kj.append(ke_val)
        temps_k.append(2.0 * ke_val / (n_dof * MOLAR_GAS_KJ))

    # Drop duplicate t=0 placeholder before recording initial snapshot
    times_ps.clear()
    _record(0, nvt_box, nvt_pe, nvt_ke)

    t2 = time.perf_counter()
    final_pos, final_vel, final_box = nvt_pos, nvt_vel, nvt_box
    if protocol.npt_steps > 0:
        npt_system = _clone_system_with_box(
            system, nvt_box, ensure_mc_barostat=True, protocol=protocol
        )
        npt_sim = _build_simulation(
            topology,
            npt_system,
            _make_integrator(protocol, seeds["npt"]),
            cfg,
            platform_properties,
            simulation_factory,
        )
        npt_sim.context.setPeriodicBoxVectors(
            nvt_box[0] * unit.nanometer,
            nvt_box[1] * unit.nanometer,
            nvt_box[2] * unit.nanometer,
        )
        npt_sim.context.setPositions(nvt_pos * unit.nanometer)
        npt_sim.context.setVelocities(
            nvt_vel * (unit.nanometer / unit.picosecond)
        )

        steps_done = 0
        while steps_done < protocol.npt_steps:
            chunk = min(protocol.sample_interval, protocol.npt_steps - steps_done)
            npt_sim.step(int(chunk))
            steps_done += chunk
            final_pos, final_vel, final_box, pe_cur, ke_cur = _snapshot_state(npt_sim)
            _record(steps_done, final_box, pe_cur, ke_cur)
    t_npt = time.perf_counter() - t2

    time_arr = np.asarray(times_ps, dtype=np.float64)
    vol_arr = np.asarray(vols_nm3, dtype=np.float64)
    dens_arr = np.asarray(densities, dtype=np.float64)
    box_trace_arr = np.stack(boxes_trace, axis=0)
    pe_arr = np.asarray(pes_kj, dtype=np.float64)
    ke_arr = np.asarray(kes_kj, dtype=np.float64)
    temp_arr = np.asarray(temps_k, dtype=np.float64)

    timing = {
        "minimize_s": float(t_min),
        "nvt_s": float(t_nvt),
        "npt_s": float(t_npt),
    }
    metadata = build_bathos_sidecar_metadata(
        build_id=build_id,
        barostat_mode=barostat_mode,
        protocol=protocol,
        seeds=seeds,
        volume_trace_nm3=vol_arr,
        density_trace_g_cm3=dens_arr,
        final_box_nm=final_box,
        timing=timing,
        resumed=False,
    )

    unit_dir.mkdir(parents=True, exist_ok=True)
    _save_npz_atomic(
        unit_dir / "final.npz",
        positions_nm=final_pos,
        velocities_nm_ps=final_vel,
        box_nm=final_box,
    )
    _save_npz_atomic(
        unit_dir / "trace.npz",
        time_ps=time_arr,
        volume_nm3=vol_arr,
        density_g_cm3=dens_arr,
        box_nm=box_trace_arr,
        potential_kj_mol=pe_arr,
        kinetic_kj_mol=ke_arr,
        temperature_k=temp_arr,
    )
    write_json_atomic(unit_dir / "meta.json", metadata)
    stamp = stamp_build_completion(unit_dir, input_sha, UNIT_ARTIFACTS)

    return EquilibrationResult(
        build_id=build_id,
        unit_dir=unit_dir,
        resumed=False,
        positions_nm=final_pos,
        velocities_nm_ps=final_vel,
        box_vectors_nm=final_box,
        volume_trace_nm3=vol_arr,
        density_trace_g_cm3=dens_arr,
        time_ps=time_arr,
        potential_kj_mol=pe_arr,
        kinetic_kj_mol=ke_arr,
        temperature_k=temp_arr,
        metadata=metadata,
        stamp=stamp,
    )


def run_equilibration_ensemble(
    topology: Any,
    system: openmm.System,
    positions_list_nm: Sequence[np.ndarray],
    protocol: EquilibrationProtocol,
    out_dir: Path,
    *,
    boxes_nm: Sequence[np.ndarray] | None = None,
    seed: int = 0,
    platform_properties: dict[str, str] | None = None,
    simulation_factory: Callable[..., Any] | None = None,
    force_rerun: bool = False,
) -> list[EquilibrationResult]:
    """Run multiple independent equilibration builds, each retaining its own periodic box."""
    if boxes_nm is not None and len(boxes_nm) != len(positions_list_nm):
        raise ValueError(
            f"boxes_nm length ({len(boxes_nm)}) must match positions_list_nm length "
            f"({len(positions_list_nm)})."
        )
    results: list[EquilibrationResult] = []
    for idx, pos_nm in enumerate(positions_list_nm):
        build_id = f"build_{idx:02d}"
        box_i = boxes_nm[idx] if boxes_nm is not None else None
        results.append(
            run_equilibration_build(
                topology,
                system,
                pos_nm,
                protocol,
                out_dir,
                build_id=build_id,
                seed=seed,
                box_vectors_nm=box_i,
                platform_properties=platform_properties,
                simulation_factory=simulation_factory,
                force_rerun=force_rerun,
            )
        )
    return results


__all__ = [
    "ALLOWED_BAROSTAT_MODES",
    "AMU_PER_NM3_TO_G_CM3",
    "BATHOS_SIDECAR_SCHEMA_VERSION",
    "EquilibrationProtocol",
    "EquilibrationResult",
    "MOLAR_GAS_KJ",
    "UNIT_ARTIFACTS",
    "box_volume_nm3",
    "build_bathos_sidecar_metadata",
    "density_g_cm3",
    "derive_seed",
    "run_equilibration_build",
    "run_equilibration_ensemble",
    "sha256_arrays",
    "sha256_file",
    "sha256_json",
    "stamp_build_completion",
    "system_total_mass_amu",
    "validate_barostat_mode",
    "verify_build_completion",
    "write_json_atomic",
]
