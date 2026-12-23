#!/usr/bin/env python3
"""Seeded minimise -> NVT -> NPT equilibration of rigid TIP3P boxes on ``ProlixSimulation``.

One *build* is one independent starting configuration (random lattice sites and random molecular
orientations). Each build writes, under ``--out-dir``:

    inputs/build_KK/system.xml, start.npz     the OpenMM System and start coordinates
    prolix/build_KK/final.npz                 positions (nm), velocities (nm/ps), box vectors (nm)
    prolix/build_KK/trace.npz                 time, volume, density, box, PE, KE, temperature
    prolix/build_KK/meta.json                 seeds, settings read back from the engine, timing
    prolix/build_KK/done.json                 completion stamp: input sha256 + artifact sha256s

Boxes are kept per build (NPT boxes differ between builds).

Resume: a build is reused only when its input sha256 (protocol, seeds, System, start coordinates,
``src/prolix`` sources, this script, package versions) and every artifact sha256 match the stamp.
Each build runs in its own process with its own timeout. There is no mid-build resume: the Monte
Carlo barostat step-size state is not in ``ProlixContext.createCheckpoint``, so an interrupted
build restarts from its start coordinates.

Module-level imports are stdlib + NumPy only; JAX, OpenMM and prolix are imported inside the
functions that need them (``bench_tip3p_npt_density.py`` imports this file from an OpenMM-only
interpreter).

Usage (GPU node; never a login node or the local box):
    python scripts/validation/equilibrate_prolix.py --out-dir outputs/equil --n-builds 8
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.metadata
import json
import logging
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger("equilibrate_prolix")

ROOT = Path(__file__).resolve().parents[2]

AMU_PER_NM3_TO_G_CM3 = 1.66053906660e-3
MOLAR_GAS_KJ = 0.00831446261815324  # kJ/(mol K)
M_O = 15.99943
M_H = 1.007947
R_OH_NM = 0.09572
HOH_DEG = 104.52


@dataclasses.dataclass(frozen=True)
class Protocol:
    """Physics and sampling settings shared by every engine."""

    n_waters: int = 895
    temperature_k: float = 300.0
    pressure_bar: float = 1.0
    dt_fs: float = 2.0
    friction_ps: float = 1.0
    barostat_interval: int = 25
    cutoff_nm: float = 0.9
    nl_skin_nm: float = 0.2
    pme_alpha_nm: float = 3.4
    pme_grid: int = 64
    # Deliberately below the answer, so a barostat that does not move the volume is visible.
    start_density_g_cm3: float = 0.95
    precision: str = "mixed"
    nvt_ps: float = 100.0
    npt_ps: float = 1200.0
    sample_ps: float = 0.5

    def steps(self, ps: float) -> int:
        return round(ps * 1000.0 / self.dt_fs)

    @property
    def sample_steps(self) -> int:
        n = self.steps(self.sample_ps)
        if n <= 0 or n % self.barostat_interval:
            raise ValueError(
                f"sample interval ({n} steps) must be a positive multiple of "
                f"barostat_interval={self.barostat_interval}"
            )
        return n

    @property
    def n_dof(self) -> int:
        return 6 * self.n_waters - 3  # rigid water, centre of mass removed

    @property
    def min_box_edge_nm(self) -> float:
        return 2.0 * (self.cutoff_nm + self.nl_skin_nm)


# ----------------------------------------------------------------------------
# Small IO, hashing and seed helpers (NumPy + stdlib)
# ----------------------------------------------------------------------------
def derive_seed(*parts: Any) -> int:
    """Stable positive 31-bit seed from labelled parts."""
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:4], "big") % (2**31 - 1) + 1


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def sha256_arrays(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for a in arrays:
        arr = np.ascontiguousarray(a)
        h.update(f"{arr.dtype}{arr.shape}".encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def source_tree_sha256(root: Path = ROOT / "src" / "prolix") -> str:
    """Hash of every Python source under ``src/prolix`` (a physics fix invalidates units)."""
    h = hashlib.sha256()
    for p in sorted(root.rglob("*.py")):
        h.update(str(p.relative_to(root)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def package_versions(names: tuple[str, ...]) -> dict[str, str]:
    out = {}
    for name in names:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = "absent"
    return out


def git_sha() -> str:
    try:
        head = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True))
    os.replace(tmp, path)


def write_npz_atomic(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp, path)


def unit_is_complete(unit_dir: Path, input_sha: str) -> bool:
    """True only if the stamp matches the inputs and every listed artifact matches its sha256."""
    stamp = unit_dir / "done.json"
    if not stamp.is_file():
        return False
    try:
        rec = json.loads(stamp.read_text())
        if rec["input_sha256"] != input_sha or not rec["artifacts"]:
            return False
        return all(
            (unit_dir / name).is_file() and sha256_file(unit_dir / name) == sha
            for name, sha in rec["artifacts"].items()
        )
    except (ValueError, KeyError, TypeError, OSError):
        return False


def stamp_unit(unit_dir: Path, input_sha: str, artifacts: tuple[str, ...]) -> None:
    """Write the completion stamp. Call last."""
    write_json_atomic(
        unit_dir / "done.json",
        {
            "input_sha256": input_sha,
            "artifacts": {name: sha256_file(unit_dir / name) for name in artifacts},
        },
    )


# ----------------------------------------------------------------------------
# Starting configurations
# ----------------------------------------------------------------------------
def water_template_nm() -> np.ndarray:
    """(3, 3) O, H1, H2 coordinates of one rigid TIP3P molecule with O at the origin."""
    theta = math.radians(HOH_DEG)
    return np.array(
        [
            [0.0, 0.0, 0.0],
            [R_OH_NM, 0.0, 0.0],
            [R_OH_NM * math.cos(theta), R_OH_NM * math.sin(theta), 0.0],
        ]
    )


def random_rotations(rng: np.random.Generator, n: int) -> np.ndarray:
    """(n, 3, 3) uniformly distributed rotation matrices from unit quaternions."""
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        axis=1,
    )


def water_box(n_waters: int, density_g_cm3: float, seed: int) -> tuple[np.ndarray, float]:
    """Randomly oriented waters on randomly chosen lattice sites. Returns (positions nm, edge nm)."""
    mass = n_waters * (M_O + 2 * M_H)
    edge = float((mass * AMU_PER_NM3_TO_G_CM3 / density_g_cm3) ** (1.0 / 3.0))
    n_side = math.ceil(round(n_waters ** (1.0 / 3.0), 9))
    rng = np.random.default_rng(seed)
    sites = rng.choice(n_side**3, size=n_waters, replace=False)
    idx = np.stack(np.unravel_index(sites, (n_side,) * 3), axis=1)
    centres = (idx + 0.5) * (edge / n_side)
    mols = np.einsum("nij,aj->nai", random_rotations(rng, n_waters), water_template_nm())
    return (mols + centres[:, None, :]).reshape(-1, 3), edge


def water_topology(n_waters: int, edge_nm: float) -> Any:
    from openmm import Vec3, app, unit

    top = app.Topology()
    chain = top.addChain()
    oxygen = app.Element.getBySymbol("O")
    hydrogen = app.Element.getBySymbol("H")
    for _ in range(n_waters):
        res = top.addResidue("HOH", chain)
        o = top.addAtom("O", oxygen, res)
        h1 = top.addAtom("H1", hydrogen, res)
        h2 = top.addAtom("H2", hydrogen, res)
        top.addBond(o, h1)
        top.addBond(o, h2)
    top.setPeriodicBoxVectors(
        (Vec3(edge_nm, 0, 0), Vec3(0, edge_nm, 0), Vec3(0, 0, edge_nm)) * unit.nanometer
    )
    return top


def build_system_xml(protocol: Protocol, edge_nm: float) -> str:
    """amber14 TIP3P System (no barostat) with every nonbonded setting set explicitly."""
    import openmm as mm
    from openmm import app, unit

    ff = app.ForceField("amber14/tip3p.xml")
    system = ff.createSystem(
        water_topology(protocol.n_waters, edge_nm),
        nonbondedMethod=app.PME,
        nonbondedCutoff=protocol.cutoff_nm * unit.nanometer,
        constraints=app.HBonds,
        rigidWater=True,
        removeCMMotion=True,
    )
    system.setDefaultPeriodicBoxVectors(
        mm.Vec3(edge_nm, 0, 0), mm.Vec3(0, edge_nm, 0), mm.Vec3(0, 0, edge_nm)
    )
    for force in system.getForces():
        if isinstance(force, mm.NonbondedForce):
            g = protocol.pme_grid
            force.setPMEParameters(protocol.pme_alpha_nm, g, g, g)
            force.setUseDispersionCorrection(True)
            force.setUseSwitchingFunction(False)
    return mm.XmlSerializer.serialize(system)


def prepare_inputs(out_dir: Path, protocol: Protocol, build: int, base_seed: int) -> Path:
    """Write ``inputs/build_KK/{system.xml,start.npz}`` (deterministic in the arguments)."""
    in_dir = out_dir / "inputs" / f"build_{build:02d}"
    pos, edge = water_box(
        protocol.n_waters, protocol.start_density_g_cm3, derive_seed(base_seed, "coords", build)
    )
    xml = build_system_xml(protocol, edge)
    in_dir.mkdir(parents=True, exist_ok=True)
    tmp = in_dir / f".system.xml.{os.getpid()}.tmp"
    tmp.write_text(xml)
    os.replace(tmp, in_dir / "system.xml")
    write_npz_atomic(in_dir / "start.npz", positions_nm=pos, box_edge_nm=np.float64(edge))
    return in_dir


def load_inputs(in_dir: Path) -> tuple[str, np.ndarray, float]:
    xml = (in_dir / "system.xml").read_text()
    with np.load(in_dir / "start.npz") as z:
        return xml, z["positions_nm"], float(z["box_edge_nm"])


def unit_input_sha(
    engine: str, protocol: Protocol, build: int, base_seed: int, in_dir: Path, extra: dict[str, Any]
) -> str:
    xml, pos, edge = load_inputs(in_dir)
    return sha256_json(
        {
            "engine": engine,
            "protocol": dataclasses.asdict(protocol),
            "build": build,
            "base_seed": base_seed,
            "system_xml": hashlib.sha256(xml.encode()).hexdigest(),
            "start": sha256_arrays(pos, np.float64(edge)),
            "driver": sha256_file(Path(__file__).resolve()),
            "extra": extra,
        }
    )


# ----------------------------------------------------------------------------
# Engine-agnostic staged run (ProlixSimulation and openmm.app.Simulation share this API)
# ----------------------------------------------------------------------------
def system_for_stage(xml: str, protocol: Protocol, with_barostat: bool, seed: int) -> Any:
    import openmm as mm
    from openmm import unit

    system = mm.XmlSerializer.deserialize(xml)
    if with_barostat:
        baro = mm.MonteCarloBarostat(
            protocol.pressure_bar * unit.bar,
            protocol.temperature_k * unit.kelvin,
            protocol.barostat_interval,
        )
        baro.setRandomNumberSeed(seed)
        system.addForce(baro)
    return system


def make_integrator(protocol: Protocol, seed: int) -> Any:
    import openmm as mm
    from openmm import unit

    integ = mm.LangevinMiddleIntegrator(
        protocol.temperature_k * unit.kelvin,
        protocol.friction_ps / unit.picosecond,
        protocol.dt_fs * unit.femtoseconds,
    )
    integ.setRandomNumberSeed(seed)
    return integ


def read_state(context: Any, protocol: Protocol, *, full: bool = False) -> dict[str, Any]:
    from openmm import unit

    kwargs: dict[str, Any] = {"getEnergy": True}
    if full:
        kwargs.update(getPositions=True, getVelocities=True, enforcePeriodicBox=True)
    state = context.getState(**kwargs)
    box = np.asarray(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer))
    ke = float(state.getKineticEnergy().value_in_unit(unit.kilojoules_per_mole))
    vol = float(abs(np.linalg.det(box)))
    out: dict[str, Any] = {
        "box_nm": box,
        "volume_nm3": vol,
        "density_g_cm3": protocol.n_waters * (M_O + 2 * M_H) * AMU_PER_NM3_TO_G_CM3 / vol,
        "pe_kj": float(state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)),
        "ke_kj": ke,
        "temperature_k": 2.0 * ke / (protocol.n_dof * MOLAR_GAS_KJ),
    }
    if full:
        out["positions_nm"] = np.asarray(
            state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        )
        out["velocities_nm_ps"] = np.asarray(
            state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond)
        )
    return out


def check_state(state: dict[str, Any], protocol: Protocol, where: str) -> None:
    scalars = [state["pe_kj"], state["ke_kj"], state["volume_nm3"]]
    if not all(math.isfinite(v) for v in scalars):
        raise FloatingPointError(f"non-finite energy or volume at {where}: {scalars}")
    edge = float(np.min(np.diag(state["box_nm"])))
    if edge < protocol.min_box_edge_nm:
        raise RuntimeError(
            f"box edge {edge:.3f} nm below {protocol.min_box_edge_nm:.3f} nm at {where}"
        )


def set_configuration(context: Any, positions_nm: np.ndarray, box_nm: np.ndarray | None) -> None:
    from openmm import Vec3, unit

    context.setPositions(positions_nm * unit.nanometer)
    if box_nm is not None:
        vectors = [Vec3(*map(float, row)) * unit.nanometer for row in box_nm]
        context.setPeriodicBoxVectors(*vectors)


def run_stages(
    make_sim: Any,
    protocol: Protocol,
    positions_nm: np.ndarray,
    seeds: dict[str, int],
    on_stage_sim: Any = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any]]:
    """Minimise, NVT, NPT. ``make_sim(with_barostat, seed)`` returns a Simulation.

    Returns (NPT trace, final full state, timing).
    """
    from openmm import unit

    timing: dict[str, Any] = {}
    chunk = protocol.sample_steps

    t0 = time.perf_counter()
    sim = make_sim(False, seeds["nvt"])
    set_configuration(sim.context, positions_nm, None)
    sim.minimizeEnergy()
    timing["minimise_s"] = time.perf_counter() - t0
    sim.context.setVelocitiesToTemperature(
        protocol.temperature_k * unit.kelvin, seeds["velocities"]
    )
    check_state(read_state(sim.context, protocol), protocol, "after minimisation")

    t0 = time.perf_counter()
    for i in range(max(1, protocol.steps(protocol.nvt_ps) // chunk)):
        sim.step(chunk)
        check_state(read_state(sim.context, protocol), protocol, f"NVT chunk {i}")
    timing["nvt_s"] = time.perf_counter() - t0
    nvt_end = read_state(sim.context, protocol, full=True)
    del sim

    sim = make_sim(True, seeds["npt"])
    set_configuration(sim.context, nvt_end["positions_nm"], None)
    sim.context.setVelocities(
        nvt_end["velocities_nm_ps"] * (unit.nanometer / unit.picosecond)
    )
    keys = ("volume_nm3", "density_g_cm3", "box_nm", "pe_kj", "ke_kj", "temperature_k")
    trace: dict[str, list[Any]] = {k: [] for k in ("time_ps", *keys)}
    n_chunks = max(1, protocol.steps(protocol.npt_ps) // chunk)
    chunk_s: list[float] = []
    for i in range(n_chunks):
        t0 = time.perf_counter()
        sim.step(chunk)
        state = read_state(sim.context, protocol)  # forces device sync
        chunk_s.append(time.perf_counter() - t0)
        check_state(state, protocol, f"NPT chunk {i}")
        trace["time_ps"].append((i + 1) * chunk * protocol.dt_fs / 1000.0)
        for k in keys:
            trace[k].append(state[k])
        if on_stage_sim is not None:
            on_stage_sim(sim, i)
    timing["npt_s"] = sum(chunk_s)
    timing["npt_first_chunk_s"] = chunk_s[0]
    timing["npt_ms_per_step"] = 1000.0 * float(np.median(chunk_s[1:] or chunk_s)) / chunk
    final = read_state(sim.context, protocol, full=True)
    return {k: np.asarray(v) for k, v in trace.items()}, final, timing


def save_unit_outputs(
    unit_dir: Path, trace: dict[str, np.ndarray], final: dict[str, Any], meta: dict[str, Any]
) -> None:
    write_npz_atomic(
        unit_dir / "final.npz",
        positions_nm=final["positions_nm"],
        velocities_nm_ps=final["velocities_nm_ps"],
        box_nm=final["box_nm"],
        pe_kj=np.float64(final["pe_kj"]),
    )
    write_npz_atomic(unit_dir / "trace.npz", **trace)
    write_json_atomic(unit_dir / "meta.json", meta)


UNIT_ARTIFACTS = ("final.npz", "trace.npz", "meta.json")


# ----------------------------------------------------------------------------
# Prolix unit
# ----------------------------------------------------------------------------
def prolix_unit_extra() -> dict[str, Any]:
    return {
        "src_prolix": source_tree_sha256(),
        "versions": package_versions(("jax", "jaxlib", "openmm", "numpy", "jaxopt")),
    }


def prolix_settings(sim: Any, protocol: Protocol) -> dict[str, Any]:
    """Settings the Prolix context actually resolved (private attributes, read-only)."""
    from openmm import unit

    ctx = sim.context
    cs = ctx._converted_system
    baro = cs.barostat or {}
    return {
        "n_particles": int(ctx._n_particles),
        "n_waters": int(ctx._bundle.n_waters),
        "cutoff_nm": round(float(cs.nonbonded_cutoff) / 10.0, 6),
        "pme_alpha_nm": round(float(ctx._effective_pme_alpha()) * 10.0, 6),
        "pme_grid": [int(v) for v in cs.pme_grid_dims],
        "dispersion_correction": bool(
            ctx._config.use_dispersion_correction and cs.use_dispersion_correction
        ),
        "switching_width_nm": round(float(cs.lj_switch_width) / 10.0, 6),
        "cmm_frequency": int(ctx._effective_cmm_frequency()),
        "n_dof": int(ctx._active_ndof()),
        "temperature_k": float(
            ctx._integrator.getTemperature().value_in_unit(unit.kelvin)
        ),
        "dt_fs": float(ctx._integrator.getStepSize().value_in_unit(unit.femtoseconds)),
        "friction_ps": float(
            ctx._integrator.getFriction().value_in_unit(unit.picosecond**-1)
        ),
        "barostat_pressure_bar": baro.get("pressure_bar"),
        "barostat_temperature_k": baro.get("temperature_k"),
        "barostat_frequency": baro.get("frequency"),
        "precision": str(ctx._precision),
    }


def make_prolix_factory(xml: str, protocol: Protocol, edge_nm: float, settings: dict[str, Any]) -> Any:
    from prolix.openmm import ProlixOpenMMConfig, ProlixSimulation

    topology = water_topology(protocol.n_waters, edge_nm)

    def make_sim(with_barostat: bool, seed: int) -> Any:
        config = ProlixOpenMMConfig(
            precision=protocol.precision,
            # Pinned so step() raises instead of silently taking the host path.
            nonbonded_engine="morton_tile_pairs",
            barostat_mode="mc",
            # The context PRNG key comes from this field, not from the integrator seed.
            deterministic_seed=seed,
            nl_skin=protocol.nl_skin_nm * 10.0,
        )
        sim = ProlixSimulation(
            topology,
            system_for_stage(xml, protocol, with_barostat, seed),
            make_integrator(protocol, seed),
            config=config,
        )
        if int(sim.context._bundle.n_waters) != protocol.n_waters:
            raise RuntimeError(
                f"Prolix bundle has {sim.context._bundle.n_waters} waters, "
                f"expected {protocol.n_waters}"
            )
        if with_barostat:
            settings.update(prolix_settings(sim, protocol))
        return sim

    return make_sim


class _CompileCounter(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.count = 0

    def emit(self, record: logging.LogRecord) -> None:
        if record.getMessage().startswith("Compiling "):
            self.count += 1


def run_prolix_unit(out_dir: Path, protocol: Protocol, build: int, base_seed: int) -> None:
    """Equilibrate one build in this process and stamp it."""
    in_dir = prepare_inputs(out_dir, protocol, build, base_seed)
    unit_dir = out_dir / "prolix" / f"build_{build:02d}"
    input_sha = unit_input_sha(
        "prolix", protocol, build, base_seed, in_dir, prolix_unit_extra()
    )
    if unit_is_complete(unit_dir, input_sha):
        logger.info("prolix build %d: complete, reusing %s", build, unit_dir)
        return

    import jax

    if jax.default_backend() != "gpu":
        raise RuntimeError(f"Prolix equilibration needs a GPU backend, got {jax.default_backend()}")

    xml, pos, edge = load_inputs(in_dir)
    seeds = {
        stage: derive_seed(base_seed, "prolix", build, stage)
        for stage in ("nvt", "npt", "velocities")
    }
    settings: dict[str, Any] = {}
    make_sim = make_prolix_factory(xml, protocol, edge, settings)

    counter = _CompileCounter()
    steady: dict[str, int] = {}

    def on_chunk(sim: Any, i: int) -> None:
        if i == 1:  # chunks 0 and 1 may compile; anything later is a steady-state recompile
            jax.config.update("jax_log_compiles", True)
            logging.getLogger("jax").addHandler(counter)
        steady["compiles"] = counter.count

    trace, final, timing = run_stages(make_sim, protocol, pos, seeds, on_chunk)
    device = jax.devices()[0]
    meta = {
        "engine": "prolix",
        "build": build,
        "seeds": seeds,
        "settings": settings,
        "timing": timing,
        "steady_state_compiles": steady.get("compiles", 0),
        "platform": {"backend": jax.default_backend(), "device": str(device.device_kind)},
        "git_sha": git_sha(),
    }
    save_unit_outputs(unit_dir, trace, final, meta)
    stamp_unit(unit_dir, input_sha, UNIT_ARTIFACTS)
    logger.info("prolix build %d: done (%.3f ms/step NPT)", build, timing["npt_ms_per_step"])


def run_subprocess_unit(cmd: list[str], timeout_s: float, label: str) -> bool:
    """One unit, one process, one timeout. Returns success."""
    logger.info("starting %s", label)
    try:
        rc = subprocess.run(cmd, timeout=timeout_s, check=False).returncode
    except subprocess.TimeoutExpired:
        logger.error("%s: timed out after %.0f s", label, timeout_s)
        return False
    if rc:
        logger.error("%s: exit code %d", label, rc)
    return rc == 0


def protocol_from_args(args: argparse.Namespace) -> Protocol:
    return Protocol(
        n_waters=args.n_waters,
        nvt_ps=args.nvt_ps,
        npt_ps=args.npt_ps,
        sample_ps=args.sample_ps,
    )


def add_protocol_args(parser: argparse.ArgumentParser, npt_ps: float) -> None:
    parser.add_argument("--n-waters", type=int, default=Protocol.n_waters)
    parser.add_argument("--nvt-ps", type=float, default=Protocol.nvt_ps)
    parser.add_argument("--npt-ps", type=float, default=npt_ps)
    parser.add_argument("--sample-ps", type=float, default=Protocol.sample_ps)
    parser.add_argument("--n-builds", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261222)
    parser.add_argument("--unit-timeout-s", type=float, default=7200.0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--build", type=int, help="run only this build, in this process")
    add_protocol_args(parser, npt_ps=200.0)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    protocol = protocol_from_args(args)
    protocol.sample_steps  # noqa: B018 - validate before launching anything

    if args.build is not None:
        run_prolix_unit(args.out_dir, protocol, args.build, args.seed)
        return 0

    failed = []
    for build in range(args.n_builds):
        cmd = [sys.executable, str(Path(__file__).resolve()), "--out-dir", str(args.out_dir)]
        cmd += ["--build", str(build), "--seed", str(args.seed)]
        cmd += ["--n-waters", str(args.n_waters), "--nvt-ps", str(args.nvt_ps)]
        cmd += ["--npt-ps", str(args.npt_ps), "--sample-ps", str(args.sample_ps)]
        if not run_subprocess_unit(cmd, args.unit_timeout_s, f"prolix build {build}"):
            failed.append(build)

    builds = []
    for build in range(args.n_builds):
        unit_dir = args.out_dir / "prolix" / f"build_{build:02d}"
        if build in failed or not (unit_dir / "done.json").is_file():
            continue
        with np.load(unit_dir / "trace.npz") as z:
            density = z["density_g_cm3"]
        with np.load(unit_dir / "final.npz") as z:
            box = z["box_nm"]
        builds.append(
            {
                "build": build,
                "final": str(unit_dir / "final.npz"),
                "final_box_nm": box.tolist(),
                "mean_density_second_half_g_cm3": float(np.mean(density[len(density) // 2 :])),
            }
        )
    write_json_atomic(
        args.out_dir / "summary.json",
        {
            "git_sha": git_sha(),
            "protocol": dataclasses.asdict(protocol),
            "builds": builds,
            "failed_builds": failed,
        },
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
