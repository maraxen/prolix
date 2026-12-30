"""JAX/Prolix side of the Tier D harness: system builders, activation probe, the 8 regimes.

Imported only inside a regime worker process (``validate_tier_d_ood.py --worker``). Every regime uses
``ProlixContext`` with ``precision="mixed"`` and engine selection left on ``auto``.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import traceback
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT / "src"), str(HERE), str(ROOT / "scripts" / "benchmarks")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import equilibrate_prolix as eq  # noqa: E402
import jax  # noqa: E402
from validate_tier_d_ood import (  # noqa: E402
    CUSTOM_VJP_REL_LIMIT,
    DEFECT_ANCHOR_SHIFT_NM,
    DEFECT_CHARGE_SCALE,
    RESTRAINT_FLAT_BOTTOM_ENERGY_REL_LIMIT,
    RESTRAINT_FLAT_BOTTOM_FORCE_REL_LIMIT,
    RESTRAINT_HARMONIC_ENERGY_REL_LIMIT,
    RESTRAINT_HARMONIC_FORCE_REL_LIMIT,
    RESUME_ENERGY_ABS_LIMIT_KJ,
    RESUME_NOISE_REPEATS,
    RESUME_TEMPERATURE_ABS_LIMIT_K,
    RESUME_VOLUME_ABS_LIMIT_NM3,
    STEP0_EF_REL_LIMIT,
    VIRIAL_PRESSURE_ABS_LIMIT_BAR,
    VJP_CUTOFF_MARGIN_NM,
    VJP_FD_STEP_CHECK_NM,
    VJP_FD_STEP_NM,
    VJP_N_WATERS,
    central_difference_forces,
    drop_vsite_share,
    pick_molecules,
    rel_l2,
    resume_force_limit,
    vjp_check_value,
)

jax.config.update("jax_enable_x64", True)

import openmm as mm  # noqa: E402
from openmm import app, unit  # noqa: E402

from prolix.openmm import ProlixContext, ProlixOpenMMConfig  # noqa: E402
from prolix.physics import pallas_tile_pairs  # noqa: E402
from prolix.physics.pallas_bonded import _triton_gpu_available  # noqa: E402

logger = logging.getLogger("tier_d_ood.regimes")

KJ = unit.kilojoules_per_mole
FORCE = unit.kilojoules_per_mole / unit.nanometer
KCAL_TO_KJ = 4.184
R_KJ = 0.0083144626  # kJ/(mol K)
TEMPERATURE_K = 300.0
BAR_PER_KJ_MOL_NM3 = 16.6054


def check(
    name: str,
    value: Any,
    kind: str,
    op: str = "<",
    threshold: float | None = None,
    path: str | None = None,
    scope: str | None = None,
) -> dict[str, Any]:
    """One measured quantity. ``threshold=None`` means none is registered (pass stays null).

    ``scope`` labels a check that says less than its name suggests: ``blowup_only`` (finite or not)
    and ``sanity_guard`` (restored verbatim unless restore is broken). Both still gate.
    """
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        value = value.item()
    non_finite = isinstance(value, float) and not np.isfinite(value)
    return {
        "name": name, "kind": kind, "value": value, "op": op, "threshold": threshold,
        "path": path, "non_finite": non_finite, "scope": scope,
    }  # fmt: skip


# ----------------------------------------------------------------------------
# Activation probe
# ----------------------------------------------------------------------------
class Probe:
    """Counts what actually runs. Configuration is recorded but never taken as evidence."""

    def __init__(self) -> None:
        self.calls = {"jit_step": 0, "jit_energy_and_forces": 0, "jit_unpermute_forces": 0}
        self.ffi_calls = 0
        self.messages: list[str] = []
        self._ctx: Any = None

    def attach(self, ctx: Any, patch_ffi: bool = True) -> Any:
        self._ctx = ctx
        original = ctx._ensure_morton_runner

        def counted(key: str, fn: Any) -> Any:
            def inner(*args: Any, **kwargs: Any) -> Any:
                out = fn(*args, **kwargs)
                self.calls[key] += 1  # after the call: a raise is not an execution
                return out

            return inner

        def ensure(*args: Any, **kwargs: Any) -> dict[str, Any]:
            runner = original(*args, **kwargs)
            return {**runner, **{k: counted(k, runner[k]) for k in self.calls}}

        ctx._ensure_morton_runner = ensure
        if not patch_ffi:  # this probe installs no FFI counter of its own
            return ctx
        ffi = pallas_tile_pairs.ffi_nonbonded_tile_pairs_fwd

        def ffi_counted(*args: Any, **kwargs: Any) -> Any:
            self.ffi_calls += 1  # trace-time count: the FFI kernel is in the compiled program
            return ffi(*args, **kwargs)

        pallas_tile_pairs.ffi_nonbonded_tile_pairs_fwd = ffi_counted
        return ctx

    def observations(self) -> dict[str, Any]:
        ctx = self._ctx
        interpret = bool(
            ctx._pallas_interpret
            or not _triton_gpu_available()
            or jax.default_backend() == "cpu"
        )
        ran_fast = self.calls["jit_step"] > 0
        if ran_fast:
            engine = "morton_tile_pairs"
            backend = "pallas_interpret" if interpret else ("cuda_ffi" if self.ffi_calls else "pallas")
        else:
            engine = f"host:{ctx._nonbonded_engine}"
            backend = "host_pallas" if ctx._use_pallas else "host_jax"
        declared = next(
            (m for m in self.messages if "fallback" in m.lower() or "falling back" in m.lower()),
            None,
        )
        return {
            "n_jit_step_calls": self.calls["jit_step"],
            "n_jit_eval_calls": self.calls["jit_energy_and_forces"],
            "jax_backend": jax.default_backend(),
            "interpret": interpret,
            "configured_engine": ctx._nonbonded_engine,
            "engine_selected": engine,
            "backend_selected": backend,
            "declared_reason": declared,
            "front_end": "ProlixContext",
            "n_atoms": ctx._n_particles,
        }


class _Collect(logging.Handler):
    def __init__(self, sink: list[str]) -> None:
        super().__init__(logging.WARNING)
        self.sink = sink

    def emit(self, record: logging.LogRecord) -> None:
        self.sink.append(record.getMessage())


class _CompileCounter(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.n = 0

    def emit(self, record: logging.LogRecord) -> None:
        if record.getMessage().startswith("Compiling "):
            self.n += 1


# ----------------------------------------------------------------------------
# Contexts and the OpenMM reference
# ----------------------------------------------------------------------------
def integrator() -> mm.LangevinMiddleIntegrator:
    integ = mm.LangevinMiddleIntegrator(
        TEMPERATURE_K * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picoseconds
    )
    integ.setRandomNumberSeed(20261222)
    return integ


def make_context(system: mm.System, pos_nm: np.ndarray, **config: Any) -> Any:
    # pme_order 5 is the order of the OpenMM reference (decision D-31); Prolix defaults to 4.
    cfg = ProlixOpenMMConfig(
        **{"precision": "mixed", "virtual_site_mode": "auto", "pme_order": 5, **config}
    )
    ctx = ProlixContext(system, integrator(), config=cfg)
    ctx.setPositions(pos_nm * unit.nanometer)
    return ctx


def state_arrays(ctx: Any, groups: set[int] | None = None) -> tuple[float, np.ndarray]:
    kwargs: dict[str, Any] = {} if groups is None else {"groups": groups}
    st = ctx.getState(getEnergy=True, getForces=True, **kwargs)
    energy = float(st.getPotentialEnergy().value_in_unit(KJ))
    return energy, np.asarray(st.getForces(asNumpy=True).value_in_unit(FORCE), dtype=np.float64)


class Reference:
    """OpenMM in its own interpreter (CUDA double; Reference platform under --cpu-smoke)."""

    def __init__(self, work: Path, args: Any, system: mm.System) -> None:
        self.work, self.args, self.n = work, args, 0
        work.mkdir(parents=True, exist_ok=True)
        self.xml = work / f"system_{id(system)}.xml"
        self.xml.write_text(mm.XmlSerializer.serialize(system))
        self.provenance: dict[str, Any] = {}
        # Reference output of each parity_checks label, reused by the order-4 report (D-33).
        self.step0: dict[str, dict[str, np.ndarray]] = {}
        # Force parity is over particles with mass: the engines report virtual-site forces differently.
        self.massive = np.array(
            [system.getParticleMass(i).value_in_unit(unit.dalton) > 0.0
             for i in range(system.getNumParticles())]
        )  # fmt: skip

    def run(self, op: str, states: list[dict[str, Any]], **extra: Any) -> dict[str, np.ndarray]:
        self.n += 1
        stem = self.work / f"ref_{id(self)}_{self.n}"
        arrays: dict[str, Any] = {}
        params: dict[str, dict[str, float]] = {}
        groups: dict[str, list[int]] = {}
        for i, s in enumerate(states):
            arrays[f"pos_{i}"] = s["pos"]
            if s.get("box") is not None:
                arrays[f"box_{i}"] = s["box"]
            if s.get("params"):
                params[str(i)] = s["params"]
            if s.get("groups") is not None:
                groups[str(i)] = sorted(s["groups"])
        eq.write_npz_atomic(stem.with_suffix(".in.npz"), **arrays)
        request = {
            "op": op, "system_xml": str(self.xml), "states": str(stem.with_suffix(".in.npz")),
            "n_states": len(states), "params": params, "groups": groups,
            "out": str(stem.with_suffix(".out.npz")), "cpu_smoke": self.args.cpu_smoke, **extra,
        }  # fmt: skip
        req_path = stem.with_suffix(".json")
        req_path.write_text(json.dumps(request))
        script = HERE / "validate_tier_d_ood.py"
        subprocess.run(
            [self.args.openmm_python, str(script), "--openmm-worker", str(req_path)], check=True
        )
        self.provenance = json.loads(Path(request["out"] + ".prov.json").read_text())
        with np.load(request["out"]) as z:
            return {k: z[k] for k in z.files}


def parity_checks(
    ctx: Any,
    ref: Reference,
    pos_nm: np.ndarray,
    probe: Probe,
    *,
    label: str = "",
    params: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Step-0 relative energy and relative-L2 force error against the reference."""
    ref.step0[label] = out = ref.run("eval", [{"pos": pos_nm, "params": params}])
    de, df, path = _step0_errors(ctx, ref, out, probe)
    return [
        check(f"{label}energy_rel_err", de, "step0", threshold=STEP0_EF_REL_LIMIT, path=path),
        check(f"{label}force_rel_l2", df, "step0", threshold=STEP0_EF_REL_LIMIT, path=path),
    ]


def _step0_errors(
    ctx: Any, ref: Reference, out: dict[str, np.ndarray], probe: Probe
) -> tuple[float, float, str]:
    """Energy and force error of ``ctx`` against one reference output, and the path they ran on."""
    before = probe.calls["jit_energy_and_forces"]
    e, f = state_arrays(ctx)
    path = "fast" if probe.calls["jit_energy_and_forces"] > before else "host"
    de = abs(e - float(out["e_0"])) / max(abs(float(out["e_0"])), 1.0)
    m = ref.massive
    df = float(np.linalg.norm(f[m] - out["f_0"][m]) / max(np.linalg.norm(out["f_0"][m]), 1e-12))
    return de, df, path


@contextmanager
def _unheard() -> Iterator[None]:
    """Keep a report-only context's warnings out of the regime's declared-fallback evidence."""
    prolix_logger = logging.getLogger("prolix")
    muted = [h for h in prolix_logger.handlers if isinstance(h, _Collect)]
    for handler in muted:
        prolix_logger.removeHandler(handler)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield
    finally:
        for handler in muted:
            prolix_logger.addHandler(handler)


def _pme_order4(
    system: mm.System,
    pos: np.ndarray,
    ref: Reference,
    probe: Probe,
    windows: tuple[tuple[str, dict[str, float] | None], ...] = (("", None),),
) -> dict[str, Any]:
    """Report-only (D-33): the main parity errors at Prolix's default PME order 4.

    Same frame and the same OpenMM outputs as the gated order-5 checks, so it costs one more context
    (and its compile) plus one evaluation per window. Values are strings so that a non-finite one
    cannot reach ``all_finite``; an exception is recorded and changes no verdict.
    """
    ffi_calls = probe.ffi_calls  # the main wrapper also sees the side context's traces
    try:
        with _unheard():
            side = Probe()
            ctx = side.attach(make_context(system, pos, pme_order=4), patch_ffi=False)
            result: dict[str, Any] = {"informational": True, "pme_order": 4}
            for label, params in windows:
                for name, value in (params or {}).items():
                    ctx.setParameter(name, value)
                de, df, path = _step0_errors(ctx, ref, ref.step0[label], side)
                result |= {
                    f"{label}energy_rel_err": repr(de),
                    f"{label}force_rel_l2": repr(df),
                    f"{label}path": path,
                }
            return result
    except Exception as exc:
        logger.exception("PME order 4 measurement failed")
        return {"informational": True, "pme_order": 4, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        probe.ffi_calls = ffi_calls


def finite_after_stepping(ctx: Any, name: str) -> dict[str, Any]:
    st = ctx.getState(getPositions=True, getVelocities=True)
    pos = np.asarray(st.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
    vel = np.asarray(st.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond))
    ok = bool(np.all(np.isfinite(pos)) and np.all(np.isfinite(vel)))
    return check(name, ok, "continuity", op="==", threshold=True, scope="blowup_only")


# ----------------------------------------------------------------------------
# System builders
# ----------------------------------------------------------------------------
def _nonbonded(system: mm.System) -> mm.NonbondedForce:
    return next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))


def _smooth(n: int) -> int:
    """Smallest 5-smooth integer >= n."""
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


def _pin_pme(system: mm.System, box_nm: np.ndarray) -> None:
    """Same explicit PME parameters on both engines (5-smooth, spacing <= 0.1 nm on the diagonals).

    For a skewed box the spacing along a box vector is larger than 0.1 nm (see the triclinic regime).
    """
    dims = [_smooth(int(np.ceil(box_nm[i, i] / 0.1))) for i in range(3)]
    _nonbonded(system).setPMEParameters(3.4, *dims)
    _nonbonded(system).setUseDispersionCorrection(True)


def _finish(
    modeller: app.Modeller, ff: app.ForceField, cutoff_nm: float = 0.9
) -> tuple[mm.System, app.Topology, np.ndarray]:
    system = ff.createSystem(
        modeller.topology,
        nonbondedMethod=app.PME,
        nonbondedCutoff=cutoff_nm * unit.nanometer,
        constraints=app.HBonds,
        rigidWater=True,
        removeCMMotion=True,
    )
    box = np.array(
        [v.value_in_unit(unit.nanometer) for v in modeller.topology.getPeriodicBoxVectors()]
    )
    system.setDefaultPeriodicBoxVectors(*[mm.Vec3(*row) for row in box])
    _pin_pme(system, box)
    pos = np.array(modeller.positions.value_in_unit(unit.nanometer), dtype=np.float64)
    return system, modeller.topology, pos


def water_system(
    edge_nm: float, model: str = "tip3p", shape: str = "cubic", cutoff_nm: float = 0.9
) -> tuple[mm.System, app.Topology, np.ndarray]:
    xml = {"tip3p": "amber14/tip3p.xml", "tip4pew": "amber14/tip4pew.xml"}[model]
    ff = app.ForceField(xml)
    modeller = app.Modeller(app.Topology(), unit.Quantity([], unit.nanometer))
    if shape == "cubic":
        modeller.addSolvent(ff, model=model, boxSize=mm.Vec3(edge_nm, edge_nm, edge_nm) * unit.nanometer)
    else:  # rhombic dodecahedron, OpenMM reduced lower-triangular form
        d = edge_nm
        vectors = (
            mm.Vec3(d, 0, 0),
            mm.Vec3(0, d, 0),
            mm.Vec3(d / 2, d / 2, d * np.sqrt(2) / 2),
        )
        modeller.addSolvent(ff, model=model, boxVectors=tuple(v * unit.nanometer for v in vectors))
    return _finish(modeller, ff, cutoff_nm)


def cmap_system() -> tuple[mm.System, np.ndarray]:
    """Solvated chignolin (1UAO) in ff19SB, which carries CMAP backbone terms.

    Not CHARMM36: its NBFIX LennardJonesForce becomes a CustomNonbondedForce, which would test
    custom-force handling instead of CMAP.
    """
    ff = app.ForceField("amber19/protein.ff19SB.xml", "amber14/tip3p.xml")
    pdb = app.PDBFile(str(ROOT / "data" / "pdb" / "1UAO_solvated_tip3p.pdb"))
    system, _, pos = _finish(app.Modeller(pdb.topology, pdb.positions), ff)
    return system, pos


def minimized(work: Path, args: Any, system: mm.System, pos: np.ndarray) -> np.ndarray:
    iterations = 20 if args.cpu_smoke else 200
    return Reference(work, args, system).run("minimize", [{"pos": pos}], iterations=iterations)["pos_0"]


# ----------------------------------------------------------------------------
# Regimes. Each returns (probe, checks, extra observations).
# ----------------------------------------------------------------------------
def _pressure_fd(
    ctx: Any, ref: Reference, system: mm.System, topology_molecules: list[list[int]]
) -> dict[str, float]:
    """Virial pressure term -dE/dV by central difference, scaling molecular centres, in bar."""
    st = ctx.getState(getPositions=True)
    pos = np.asarray(st.getPositions(asNumpy=True).value_in_unit(unit.nanometer), dtype=np.float64)
    box = np.asarray(st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer))
    volume = float(np.linalg.det(box))
    delta = 1e-3
    states = []
    for sign in (+1.0, -1.0):
        s = (1.0 + sign * delta) ** (1.0 / 3.0)
        new = pos.copy()
        for mol in topology_molecules:
            com = pos[mol].mean(axis=0)
            new[mol] += (s - 1.0) * com
        states.append({"pos": new, "box": box * s})
    energies = []
    for state in states:
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*row) * unit.nanometer for row in state["box"]])
        ctx.setPositions(state["pos"] * unit.nanometer)
        energies.append(state_arrays(ctx)[0])
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*row) * unit.nanometer for row in box])
    ctx.setPositions(pos * unit.nanometer)
    out = ref.run("eval", states)
    dv = 2.0 * delta * volume
    kinetic = len(topology_molecules) * R_KJ * TEMPERATURE_K / volume
    virial_p = -(energies[0] - energies[1]) / dv
    virial_o = -(float(out["e_0"]) - float(out["e_1"])) / dv
    return {
        "prolix_bar": (kinetic + virial_p) * BAR_PER_KJ_MOL_NM3,
        "openmm_bar": (kinetic + virial_o) * BAR_PER_KJ_MOL_NM3,
    }


def regime_npt(work: Path, args: Any) -> tuple[Probe, list, dict]:
    stand_in = args.cpu_smoke
    if stand_in:
        system, _, pos = water_system(2.2)
    else:  # DHFR 23,558 atoms, tracked system XML and coordinates
        system = mm.XmlSerializer.deserialize(
            (ROOT / "data" / "pdb" / "dhfr_jac_benchmark_system.xml").read_text()
        )
        pdb = app.PDBFile(str(ROOT / "data" / "pdb" / "dhfr_jac_benchmark.pdb"))
        pos = np.array(pdb.positions.value_in_unit(unit.nanometer), dtype=np.float64)
        box = np.array([v.value_in_unit(unit.nanometer) for v in system.getDefaultPeriodicBoxVectors()])
        _pin_pme(system, box)
    pos = minimized(work, args, system, pos)
    barostat = mm.MonteCarloBarostat(1.0 * unit.atmosphere, TEMPERATURE_K * unit.kelvin, 25)
    barostat.setRandomNumberSeed(7)
    system.addForce(barostat)
    ref = Reference(work, args, system)
    probe = Probe()
    ctx = probe.attach(make_context(system, pos))
    ctx.setVelocitiesToTemperature(TEMPERATURE_K * unit.kelvin, 42)
    checks = parity_checks(ctx, ref, pos, probe)
    molecules = [list(m) for m in mm.Context(system, mm.VerletIntegrator(0.001),
                 mm.Platform.getPlatformByName("Reference")).getMolecules()]  # fmt: skip
    p0 = _pressure_fd(ctx, ref, system, molecules)
    dp = abs(p0["prolix_bar"] - p0["openmm_bar"])
    checks.append(check("virial_pressure_abs_diff_bar", dp, "step0",
                        threshold=VIRIAL_PRESSURE_ABS_LIMIT_BAR))  # fmt: skip
    total_mass = sum(
        system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(system.getNumParticles())
    )
    n_steps, n_blocks = (20, 2) if args.cpu_smoke else (500, 5)
    pressures, densities = [], []
    for _ in range(n_blocks):
        ctx.step(n_steps // n_blocks)
        pressures.append(_pressure_fd(ctx, ref, system, molecules)["prolix_bar"])
        box = np.asarray(ctx.getState().getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer))
        densities.append(total_mass * 1.66053906660e-3 / float(np.linalg.det(box)))  # g/cm3
    for name, series in (("mean_pressure_bar", pressures), ("mean_density_g_cm3", densities)):
        mean = float(np.mean(series))
        checks.append(check(f"{name}_finite", bool(np.isfinite(mean)), "continuity", "==", True,
                            scope="blowup_only"))  # fmt: skip
    checks.append(finite_after_stepping(ctx, "finite_state_after_steps"))
    metrics = {
        "step0_pressure": p0, "mean_pressure_bar": float(np.mean(pressures)),
        "pressure_samples_bar": pressures, "density_samples_g_cm3": densities, "n_steps": n_steps,
    }  # fmt: skip
    metrics["report_only_pme_order4"] = _pme_order4(system, pos, ref, probe)
    system_name = "water_2.2nm_stand_in_for_DHFR" if stand_in else "DHFR_23558"
    return probe, checks, {"metrics": metrics, "system": system_name, "system_is_stand_in": stand_in}


def _fine_c_grid(
    work: Path, args: Any, system: mm.System, pos: np.ndarray
) -> dict[str, Any]:
    """Report-only (D-18): step-0 parity with PME spacing <= 0.1 nm along the third box vector.

    Same frame, both engines, only the third grid dimension changes. A failure here is recorded and
    never changes the regime's verdict.
    """
    try:
        _, nx, ny, nz = _nonbonded(system).getPMEParameters()
        c = system.getDefaultPeriodicBoxVectors()[2].value_in_unit(unit.nanometer)
        c_len = float(np.linalg.norm([c[0], c[1], c[2]]))
        nz_fine = _smooth(int(np.ceil(c_len / 0.1)))
        fine = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
        _nonbonded(fine).setPMEParameters(3.4, nx, ny, nz_fine)
        ref = Reference(work, args, fine)
        probe = Probe()
        ctx = probe.attach(make_context(fine, pos), patch_ffi=False)
        energy, force = parity_checks(ctx, ref, pos, probe)
        return {
            "grid_base": [nx, ny, nz], "grid_fine": [nx, ny, nz_fine], "c_length_nm": c_len,
            "energy_rel_err": repr(energy["value"]), "force_rel_l2": repr(force["value"]),
            "path": force["path"],
        }  # fmt: skip
    except Exception as exc:
        logger.exception("fine c-grid measurement failed")
        return {"error": f"{type(exc).__name__}: {exc}"}


def regime_triclinic(work: Path, args: Any) -> tuple[Probe, list, dict]:
    edge = 2.8 if args.cpu_smoke else 4.0
    system, _, pos = water_system(edge, shape="dodecahedron")
    pos = minimized(work, args, system, pos)
    ref = Reference(work, args, system)
    probe = Probe()
    ctx = probe.attach(make_context(system, pos))
    ctx.setVelocitiesToTemperature(TEMPERATURE_K * unit.kelvin, 42)
    checks = parity_checks(ctx, ref, pos, probe)
    ctx.step(5 if args.cpu_smoke else 100)
    checks.append(finite_after_stepping(ctx, "finite_state_after_steps"))
    ffi_calls = probe.ffi_calls  # the main wrapper also sees the side context's traces
    metrics = {"report_only_fine_c_grid": _fine_c_grid(work, args, system, pos)}
    probe.ffi_calls = ffi_calls
    metrics["report_only_pme_order4"] = _pme_order4(system, pos, ref, probe)
    return probe, checks, {"system": f"tip3p_rhombic_dodecahedron_{edge}nm", "metrics": metrics}


def _vjp_gradient(
    system: mm.System, pos: np.ndarray
) -> tuple[float | None, str, dict[str, Any]]:
    """Reverse-mode forces of a mixed context against an f64 central difference of energies.

    A group query leaves the Morton runner (which returns explicit kernel forces) and differentiates
    the energy, so the direct-space tile-pair ``custom_vjp`` is on the path when a tile list exists.
    The measured context sets ``use_pallas_pme=False``: the Pallas PME spread aliases its mesh buffer,
    which JAX cannot differentiate, so reciprocal space is plain autodiff of the JAX spread. TIP4P-Ew
    sites are linear averages. Neither the SPME nor the local-coordinates-site ``custom_vjp`` is
    exercised.

    Returns:
        Check value (None if unmeasured), measurement path, metrics.
    """
    path = "host"
    info: dict[str, Any] = {}
    try:
        if {f.getForceGroup() for f in system.getForces()} != {0}:
            raise RuntimeError("expected every force in group 0")
        probe = Probe()
        ctx = probe.attach(make_context(system, pos, use_pallas_pme=False), patch_ffi=False)
        before = probe.calls["jit_energy_and_forces"]
        _, forces = state_arrays(ctx, {0})
        path = "fast" if probe.calls["jit_energy_and_forces"] > before else "host"
        on_path = bool(ctx._use_pallas and ctx._tile_pair_nl is not None)

        fd_ctx = make_context(system, pos, precision="double")

        def energy(x: np.ndarray) -> float:
            fd_ctx.setPositions(x * unit.nanometer)  # also places the M sites
            st = fd_ctx.getState(getEnergy=True, groups={0})
            return float(st.getPotentialEnergy().value_in_unit(KJ))

        molecules = [list(m) for m in mm.Context(system, mm.VerletIntegrator(0.001),
                     mm.Platform.getPlatformByName("Reference")).getMolecules()]  # fmt: skip
        box = system.getDefaultPeriodicBoxVectors()
        box_diag = np.array([box[i][i].value_in_unit(unit.nanometer) for i in range(3)])
        cutoff = _nonbonded(system).getCutoffDistance().value_in_unit(unit.nanometer)
        picked = pick_molecules(pos, box_diag, molecules, cutoff, VJP_CUTOFF_MARGIN_NM, VJP_N_WATERS)
        massive = [
            i for m in picked for i in molecules[m]
            if system.getParticleMass(i).value_in_unit(unit.dalton) > 0.0
        ]  # fmt: skip
        sites = []
        for m in picked:
            for i in molecules[m]:
                if system.isVirtualSite(i):
                    site = system.getVirtualSite(i)
                    n = site.getNumParticles()
                    sites.append((i, [site.getParticle(j) for j in range(n)],
                                  [site.getWeight(j) for j in range(n)]))  # fmt: skip
        fd = central_difference_forces(energy, pos, massive, VJP_FD_STEP_NM)
        fd_check = central_difference_forces(energy, pos, massive, VJP_FD_STEP_CHECK_NM)
        err = rel_l2(forces[massive], fd)
        control_err = rel_l2(drop_vsite_share(forces, sites)[massive], fd)
        fd_ctx.setPositions(pos * unit.nanometer)
        f64 = state_arrays(fd_ctx, {0})[1]
        info = {
            "rel_err": err, "control_no_redistribution_rel_err": control_err,
            "f64_autodiff_rel_err": rel_l2(f64[massive], fd),  # report-only
            "fd_step_convergence_rel": rel_l2(fd_check, fd),  # report-only
            "atoms": massive, "custom_vjp_on_path": on_path, "use_pallas": bool(ctx._use_pallas),
            "use_pallas_pme": bool(ctx._use_pallas_pme),
        }  # fmt: skip
        return (vjp_check_value(err, control_err) if on_path else None), path, info
    except Exception as exc:  # unmeasured, and recorded; the regime's other checks still stand
        logger.exception("custom_vjp gradient measurement failed")
        return None, path, {**info, "error": f"{type(exc).__name__}: {exc}"}


def regime_tip4pew(work: Path, args: Any) -> tuple[Probe, list, dict]:
    edge = 2.0 if args.cpu_smoke else 3.0
    system, _, pos = water_system(edge, model="tip4pew")
    pos = minimized(work, args, system, pos)
    n_massless = sum(
        system.getParticleMass(i).value_in_unit(unit.dalton) == 0.0
        for i in range(system.getNumParticles())
    )
    if n_massless == 0:
        raise RuntimeError("TIP4P-Ew system has no massless M sites")
    ref = Reference(work, args, system)
    probe = Probe()
    ctx = probe.attach(make_context(system, pos))
    ctx.setVelocitiesToTemperature(TEMPERATURE_K * unit.kelvin, 42)
    checks = parity_checks(ctx, ref, pos, probe)
    vjp_value, vjp_path, vjp_metrics = _vjp_gradient(system, pos)
    n_steps = 20 if args.cpu_smoke else 1000
    ctx.step(n_steps)
    st = ctx.getState(getEnergy=True, getVelocities=True)
    vel = np.asarray(st.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond))
    n_nan = int(np.sum(~np.isfinite(vel)))
    checks.append(check("nan_velocity_components_with_com_removal", n_nan, "regime", "==", 0))
    checks.append(finite_after_stepping(ctx, "finite_state_after_steps"))
    md = ref.run("md", [{"pos": pos}], steps=n_steps)
    pe = float(st.getPotentialEnergy().value_in_unit(KJ))
    checks.append(check("final_pe_rel_diff_vs_openmm", abs(pe - float(md["pe"])) / abs(float(md["pe"])),
                        "continuity"))  # no limit: single frames of two stochastic runs  # fmt: skip
    checks.append(check("custom_vjp_grad_rel_err", vjp_value, "regime",
                        threshold=CUSTOM_VJP_REL_LIMIT, path=vjp_path))  # fmt: skip
    metrics = {"n_massless": n_massless, "n_steps": n_steps, "pe_kj": pe,
               "openmm_pe_kj": float(md["pe"]), "openmm_ke_kj": float(md["ke"]),
               "custom_vjp": vjp_metrics}  # fmt: skip
    metrics["report_only_pme_order4"] = _pme_order4(system, pos, ref, probe)
    return probe, checks, {"system": f"tip4pew_{edge}nm", "metrics": metrics}


def regime_cmap(work: Path, args: Any) -> tuple[Probe, list, dict]:
    system, pos = cmap_system()
    cmaps = [f for f in system.getForces() if isinstance(f, mm.CMAPTorsionForce)]
    if not cmaps or cmaps[0].getNumTorsions() == 0:
        raise RuntimeError("ff19SB system has no CMAP torsions")
    pos = minimized(work, args, system, pos)
    for f in cmaps:
        f.setForceGroup(1)
    ref = Reference(work, args, system)
    probe = Probe()
    ctx = probe.attach(make_context(system, pos))
    ctx.setVelocitiesToTemperature(TEMPERATURE_K * unit.kelvin, 42)
    checks = parity_checks(ctx, ref, pos, probe)
    e_cmap = state_arrays(ctx, {1})[0]
    e_ref = float(ref.run("eval", [{"pos": pos, "groups": {1}}])["e_0"])
    # A per-group query leaves the fused runner, so this does not exercise pallas_cmap_torsions.
    checks.append(check("delta_e_cmap_kcal_mol_group_query", abs(e_cmap - e_ref) / KCAL_TO_KJ,
                        "step0", threshold=1e-4, path="host"))  # fmt: skip
    ctx.step(5 if args.cpu_smoke else 100)
    checks.append(finite_after_stepping(ctx, "finite_state_after_steps"))
    metrics = {"n_cmap_torsions": cmaps[0].getNumTorsions(), "e_cmap_prolix_kj": e_cmap,
               "e_cmap_openmm_kj": e_ref}  # fmt: skip
    metrics["report_only_pme_order4"] = _pme_order4(system, pos, ref, probe)
    return probe, checks, {"system": "1UAO_ff19SB_tip3p_solvated", "metrics": metrics}


def restrained_water(work: Path, args: Any) -> tuple[mm.System, np.ndarray]:
    """Minimized water box with harmonic (group 1) and flat-bottom (group 2) position restraints."""
    edge = 2.0 if args.cpu_smoke else 3.0
    system, _, pos = water_system(edge)
    pos = minimized(work, args, system, pos)
    k = 10.0 * KCAL_TO_KJ * 100.0  # 10 kcal/(mol A^2) in kJ/(mol nm^2)
    harmonic = mm.CustomExternalForce("0.5*k*periodicdistance(x, y, z, x0, y0, z0)^2")
    flat = mm.CustomExternalForce("0.5*k*max(0, periodicdistance(x, y, z, x0, y0, z0) - r0)^2")
    for force, group, atoms in ((harmonic, 1, range(0, 30, 3)), (flat, 2, range(30, 60, 3))):
        force.addGlobalParameter("k", k)
        for name in ("x0", "y0", "z0"):
            force.addPerParticleParameter(name)
        if force is flat:
            force.addGlobalParameter("r0", 0.02)
        for i in atoms:
            force.addParticle(i, list(pos[i] + np.array([0.05, 0.0, 0.0])))
        force.setForceGroup(group)
        system.addForce(force)
    return system, pos


def restraint_checks(ctx: Any, ref: Reference, pos: np.ndarray) -> list[dict[str, Any]]:
    """Energy and force of each restraint group against the reference."""
    errors = {}
    for label, group in (("harmonic", 1), ("flat_bottom", 2)):
        e, f = state_arrays(ctx, {group})
        out = ref.run("eval", [{"pos": pos, "groups": {group}}])
        de = abs(e - float(out["e_0"])) / abs(float(out["e_0"]))
        df = float(np.linalg.norm(f - out["f_0"]) / np.linalg.norm(out["f_0"]))
        errors[label] = (de, df)
    # One literal check() per limit, so that the wiring self-test can pin each.
    return [
        check("harmonic_energy_rel_err_group_query", errors["harmonic"][0], "step0",
              threshold=RESTRAINT_HARMONIC_ENERGY_REL_LIMIT, path="host"),
        check("harmonic_force_rel_l2_group_query", errors["harmonic"][1], "step0",
              threshold=RESTRAINT_HARMONIC_FORCE_REL_LIMIT, path="host"),
        check("flat_bottom_energy_rel_err_group_query", errors["flat_bottom"][0], "step0",
              threshold=RESTRAINT_FLAT_BOTTOM_ENERGY_REL_LIMIT, path="host"),
        check("flat_bottom_force_rel_l2_group_query", errors["flat_bottom"][1], "step0",
              threshold=RESTRAINT_FLAT_BOTTOM_FORCE_REL_LIMIT, path="host"),  # D-32
    ]  # fmt: skip


def regime_restraints(work: Path, args: Any) -> tuple[Probe, list, dict]:
    edge = 2.0 if args.cpu_smoke else 3.0
    system, pos = restrained_water(work, args)
    ref = Reference(work, args, system)
    probe = Probe()
    ctx = probe.attach(make_context(system, pos))
    ctx.setVelocitiesToTemperature(TEMPERATURE_K * unit.kelvin, 42)
    checks = parity_checks(ctx, ref, pos, probe)
    checks += restraint_checks(ctx, ref, pos)
    ctx.step(5 if args.cpu_smoke else 100)
    checks.append(finite_after_stepping(ctx, "finite_state_after_steps"))
    metrics = {"report_only_pme_order4": _pme_order4(system, pos, ref, probe)}
    return probe, checks, {"system": f"tip3p_{edge}nm_restrained", "metrics": metrics}


def regime_large_box(work: Path, args: Any) -> tuple[Probe | None, list, dict]:
    if args.cpu_smoke:
        return None, [], {"skipped": "a > 113 A box (~180k atoms) is not run under --cpu-smoke"}
    system, _, pos = water_system(12.2)
    pos = minimized(work, args, system, pos)
    ref = Reference(work, args, system)
    probe = Probe()
    ctx = probe.attach(make_context(system, pos))
    ctx.setVelocitiesToTemperature(TEMPERATURE_K * unit.kelvin, 42)
    checks = parity_checks(ctx, ref, pos, probe)
    ctx.step(100)
    checks.append(finite_after_stepping(ctx, "finite_state_after_steps"))
    state = ctx._morton_tp_state
    n_pairs = max_pairs = None
    if probe.calls["jit_step"] and state is not None:
        n_pairs, max_pairs = int(np.max(np.asarray(state.n_valid_pairs))), int(state.max_pairs)
    headroom = None if n_pairs is None else n_pairs < max_pairs
    checks.append(check("tile_pair_capacity_not_reached", headroom, "regime", "==", True))
    metrics = {"n_valid_tile_pairs": n_pairs, "max_tile_pairs": max_pairs, "edge_nm": 12.2}
    metrics["report_only_pme_order4"] = _pme_order4(system, pos, ref, probe)
    return probe, checks, {"system": "tip3p_12.2nm", "metrics": metrics}


def regime_softcore(work: Path, args: Any) -> tuple[Probe, list, dict]:
    edge = 2.0 if args.cpu_smoke else 3.0
    system, _, pos = water_system(edge)
    pos = minimized(work, args, system, pos)
    nb = _nonbonded(system)
    nb.addGlobalParameter("lambda_q", 0.5)
    nb.addGlobalParameter("lambda_lj", 0.5)
    for i in range(3):  # one water molecule is alchemical
        q, sig, eps = nb.getParticleParameters(i)
        q_e = q.value_in_unit(unit.elementary_charge)
        eps_kj = eps.value_in_unit(KJ)
        nb.setParticleParameters(i, 0.0, sig, 0.0)
        nb.addParticleParameterOffset("lambda_q", i, q_e, 0.0, 0.0)
        if eps_kj > 0.0:
            nb.addParticleParameterOffset("lambda_lj", i, 0.0, 0.0, eps_kj)
    ref = Reference(work, args, system)
    probe = Probe()
    ctx = probe.attach(make_context(system, pos))
    fd_ctx = make_context(system, pos, precision="double")
    ctx.setVelocitiesToTemperature(TEMPERATURE_K * unit.kelvin, 42)
    checks: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {"windows": []}
    h = 1e-4
    # No lambda = 0: eps_ij ~ sqrt(lambda), so dU/dlambda_lj diverges there.
    lambdas = (0.25, 0.5, 0.75)
    for lam in lambdas:
        params = {"lambda_q": lam, "lambda_lj": lam}
        for name, value in params.items():
            ctx.setParameter(name, value)
        checks += parity_checks(ctx, ref, pos, probe, label=f"lam{lam}_", params=params)
        analytic = ctx.getState(getParameterDerivatives=True).getEnergyParameterDerivatives()
        for name in params:
            energies = []
            for sign in (+1.0, -1.0):
                for other, value in params.items():
                    fd_ctx.setParameter(other, value)
                fd_ctx.setParameter(name, lam + sign * h)
                energies.append(state_arrays(fd_ctx)[0])
            fd = (energies[0] - energies[1]) / (2.0 * h)
            err = abs(analytic[name] - fd) / max(abs(fd), 1.0)
            # Prolix computes parameter derivatives with Pallas off, so this is a host-path result.
            checks.append(check(f"lam{lam}_dudl_{name}_rel_err_vs_f64_fd", err, "regime",
                                threshold=1e-5, path="host"))  # fmt: skip
            metrics["windows"].append({"lambda": lam, "param": name, "analytic": analytic[name], "fd": fd})
    ctx.step(5 if args.cpu_smoke else 100)
    checks.append(finite_after_stepping(ctx, "finite_state_after_steps"))
    windows = tuple((f"lam{lam}_", {"lambda_q": lam, "lambda_lj": lam}) for lam in lambdas)
    metrics["report_only_pme_order4"] = _pme_order4(system, pos, ref, probe, windows)
    return probe, checks, {"system": f"tip3p_{edge}nm_one_alchemical_water", "metrics": metrics}


def _snapshot(ctx: Any, system: mm.System, n_dof: int) -> dict[str, Any]:
    st = ctx.getState(getPositions=True, getVelocities=True, getForces=True, getEnergy=True)
    box = np.asarray(st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer))
    ke = float(st.getKineticEnergy().value_in_unit(KJ))
    return {
        "pos": np.asarray(st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)),
        "vel": np.asarray(st.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond)),
        "f": np.asarray(st.getForces(asNumpy=True).value_in_unit(FORCE)),
        "e": float(st.getPotentialEnergy().value_in_unit(KJ)),
        "t": 2.0 * ke / (n_dof * R_KJ),
        "v": float(np.linalg.det(box)),
    }


def regime_resume(work: Path, args: Any) -> tuple[Probe, list, dict]:
    edge = 2.0 if args.cpu_smoke else 3.0
    system, _, pos = water_system(edge)
    pos = minimized(work, args, system, pos)
    n_real = system.getNumParticles()
    n_dof = 3 * n_real - system.getNumConstraints() - 3
    probe = Probe()
    ctx = probe.attach(make_context(system, pos))
    ctx.setVelocitiesToTemperature(TEMPERATURE_K * unit.kelvin, 42)
    n_steps = 10 if args.cpu_smoke else 100
    ctx.step(n_steps)
    checkpoint = ctx.createCheckpoint()
    snap = _snapshot(ctx, system, n_dof)
    ctx.step(n_steps)
    uninterrupted = _snapshot(ctx, system, n_dof)

    def rmse(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.sqrt(np.mean((a - b) ** 2)))

    # D-16 noise floor: re-evaluate the same state with no restore. Done after the uninterrupted run
    # so it cannot disturb it. Both restore routes rebuild the tile list, so the floor includes
    # repeats that rebuild it (same positions); ProlixContext has no public call for that.
    def reevaluate(rebuild: bool) -> float:
        if rebuild:
            ctx._morton_nl_dirty = True
            ctx._morton_forces_dirty = True
        return rmse(_snapshot(ctx, system, n_dof)["f"], uninterrupted["f"])

    same_list = [reevaluate(False) for _ in range(RESUME_NOISE_REPEATS)]
    rebuilt = [reevaluate(True) for _ in range(RESUME_NOISE_REPEATS)]
    rms_force = float(np.sqrt(np.mean(snap["f"] ** 2)))  # per component, like rmse()
    resume_limit = resume_force_limit(same_list + rebuilt, rms_force)

    # Route 1, as spec 3.4 words it: setPositions / setVelocities / getState.
    ctx.setPositions(snap["pos"] * unit.nanometer)
    ctx.setVelocities(snap["vel"] * unit.nanometer / unit.picosecond)
    rmse_set = rmse(_snapshot(ctx, system, n_dof)["f"], snap["f"])
    # Route 2: checkpoint, which also restores the random key and step count.
    ctx.loadCheckpoint(checkpoint)
    rmse_chk = rmse(_snapshot(ctx, system, n_dof)["f"], snap["f"])
    counter = _CompileCounter()
    jax_logger = logging.getLogger("jax")
    jax.config.update("jax_log_compiles", True)
    jax_logger.addHandler(counter)
    ctx.step(n_steps)
    resumed = _snapshot(ctx, system, n_dof)
    n_compiles = counter.n
    jax.jit(lambda x: x * 3 + 1)(np.arange(7))  # must be seen, or a zero count means nothing
    counter_works = counter.n > n_compiles
    jax_logger.removeHandler(counter)
    jax.config.update("jax_log_compiles", False)
    checks = [
        check("state_resume_force_rmse", rmse_set, "step0", "<=", resume_limit),
        check("checkpoint_resume_force_rmse", rmse_chk, "step0", "<=", resume_limit),
        check("post_warmup_compiles", n_compiles if counter_works else None, "regime", "==", 0),
        check("post_resume_energy_abs_diff_kj", abs(resumed["e"] - uninterrupted["e"]), "continuity",
              threshold=RESUME_ENERGY_ABS_LIMIT_KJ),
        check("post_resume_temperature_abs_diff_k", abs(resumed["t"] - uninterrupted["t"]), "continuity",
              threshold=RESUME_TEMPERATURE_ABS_LIMIT_K),
        check("post_resume_volume_abs_diff_nm3", abs(resumed["v"] - uninterrupted["v"]), "continuity",
              op="==", threshold=RESUME_VOLUME_ABS_LIMIT_NM3, scope="sanity_guard"),
        finite_after_stepping(ctx, "finite_state_after_steps"),
    ]
    metrics = {
        "n_steps_each_side": n_steps,
        "position_rmse_vs_uninterrupted_nm": rmse(resumed["pos"], uninterrupted["pos"]),
        "repeat_eval_force_rmse_same_list": same_list,
        "repeat_eval_force_rmse_rebuilt_list": rebuilt,
        "resume_force_rmse_limit": resume_limit,
        "rms_force_kj_mol_nm": rms_force,
        "report_only_pme_order4": "not applicable: this regime has no OpenMM comparison",
    }
    return probe, checks, {"system": f"tip3p_{edge}nm", "metrics": metrics}


def control_run(work: Path, args: Any, **config: Any) -> tuple[Probe, list, dict]:
    """Negative control: a context that must not be reported as activated."""
    system, _, pos = water_system(1.4, cutoff_nm=0.6)
    probe = Probe()
    ctx = probe.attach(make_context(system, pos, **config))
    ctx.setVelocitiesToTemperature(TEMPERATURE_K * unit.kelvin, 42)
    ctx.step(2)
    return probe, [], {"system": "tip3p_1.4nm_cutoff_0.6nm"}


def _copy_system(system: mm.System) -> mm.System:
    return mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))


def _as_text(checks: list[dict[str, Any]]) -> dict[str, str]:
    return {c["name"]: repr(c["value"]) for c in checks}


def control_defect_main_force(work: Path, args: Any) -> tuple[Probe, list, dict]:
    """D-34: Prolix gets every charge scaled; the main force comparison must fail.

    The clean System is measured too, so a failure that is not due to the defect can be seen.
    """
    system, _, pos = water_system(2.0)
    pos = minimized(work, args, system, pos)
    bad = _copy_system(system)
    nb = _nonbonded(bad)
    for i in range(nb.getNumParticles()):
        q, sig, eps = nb.getParticleParameters(i)
        nb.setParticleParameters(i, q * DEFECT_CHARGE_SCALE, sig, eps)
    ref = Reference(work, args, system)
    probe = Probe()
    checks = parity_checks(probe.attach(make_context(bad, pos)), ref, pos, probe)
    clean_probe = Probe()
    clean_ctx = clean_probe.attach(make_context(system, pos), patch_ffi=False)
    clean = parity_checks(clean_ctx, ref, pos, clean_probe)
    metrics = {"charge_scale": DEFECT_CHARGE_SCALE, "clean": _as_text(clean)}
    return probe, checks, {"system": "tip3p_2.0nm_scaled_charges", "metrics": metrics}


def control_defect_restraint_force(work: Path, args: Any) -> tuple[Probe, list, dict]:
    """D-34: Prolix gets every restraint anchor shifted in x; both force comparisons must fail."""
    system, pos = restrained_water(work, args)
    bad = _copy_system(system)
    for force in bad.getForces():
        if isinstance(force, mm.CustomExternalForce):
            for i in range(force.getNumParticles()):
                atom, (x0, y0, z0) = force.getParticleParameters(i)
                force.setParticleParameters(i, atom, [x0 + DEFECT_ANCHOR_SHIFT_NM, y0, z0])
    ref = Reference(work, args, system)
    probe = Probe()
    checks = restraint_checks(probe.attach(make_context(bad, pos)), ref, pos)
    clean = restraint_checks(make_context(system, pos), ref, pos)
    metrics = {"anchor_shift_nm": DEFECT_ANCHOR_SHIFT_NM, "clean": _as_text(clean)}
    return probe, checks, {"system": "tip3p_restrained_shifted_anchors", "metrics": metrics}


RUNNERS = {
    "npt_barostat": regime_npt,
    "triclinic_box": regime_triclinic,
    "tip4pew_vsite": regime_tip4pew,
    "cmap": regime_cmap,
    "restraints": regime_restraints,
    "large_box": regime_large_box,
    "softcore_lambda": regime_softcore,
    "checkpoint_resume": regime_resume,
    "control_forced_jax": lambda w, a: control_run(w, a, backend="jax"),
    # Morton runner with interpreted kernels: jit_step runs, but it is not the fast path.
    "control_pallas_interpret": lambda w, a: control_run(
        w, a, use_pallas=True, pallas_interpret=True, nonbonded_engine="morton_tile_pairs"
    ),
    "control_defect_main_force": control_defect_main_force,
    "control_defect_restraint_force": control_defect_restraint_force,
}


def run_regime(name: str, args: Any) -> dict[str, Any]:
    """Run one regime and return its raw observations; an exception becomes an ``error``."""
    work = args.out_dir / "units" / name / "reference"
    messages: list[str] = []
    handler = _Collect(messages)
    logging.getLogger("prolix").addHandler(handler)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            probe, checks, extra = RUNNERS[name](work, args)
        messages += [str(w.message) for w in caught if "src/prolix" in str(w.filename)]
        obs: dict[str, Any] = {"checks": checks, **extra}
        if probe is not None:
            probe.messages = messages
            obs.update(probe.observations())
        else:
            obs["jax_backend"] = jax.default_backend()
        return obs
    except Exception as exc:  # recorded in the row, never swallowed into a pass
        logger.exception("regime %s failed", name)
        return {
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-4000:],
            "jax_backend": jax.default_backend(),
            "system_is_stand_in": False,
        }
    finally:
        logging.getLogger("prolix").removeHandler(handler)
