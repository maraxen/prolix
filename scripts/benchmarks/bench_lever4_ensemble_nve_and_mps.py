# ruff: noqa: E402
"""Track 1+2 Benchmark & NVE Gate: Lever 1+2+4 EnsemblePlan, NVE Drift, fltflt A/B, & OpenMM MPS.

Runs clean equilibrated DHFR_24k (23,558 real atoms) across:
  1. `mps`: Guarded OpenMM CUDA (`B=1` single/mixed) + `CUDA MPS` (`B=4,8,16,32,64` single),
     executed BEFORE JAX initializes CUDA so `nvidia-cuda-mps-control` sees 100% free VRAM.
  2. `ensemble`: Clean `EnsemblePlan.from_bundles` multi-step throughput & marginal VRAM across
     `7a_ord4_64`, `7a_ord3_64`, `7a_ord3_54`, `9a_ord3_60`, `9a_ewald_60` (`single`), plus
     mixed-precision `PROLIX_BAOAB_ACCUMULATOR=f64` vs `fltflt` A/B on `7a_ord3_54` and `9a_ord3_60`.
  3. `nve`: Single-point force parity vs OpenMM CUDA `double` PME (`60^3`) and 5,000-step
     (`dt=1.0 fs`, `gamma=0`) NVE energy conservation for `7a_ord4_64`, `7a_ord3_64`, `7a_ord3_54`,
     and `9a_ord3_60` vs OpenMM CUDA `mixed` VerletIntegrator.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, cast

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from scripts.benchmarks.openmm_cuda_guard import (
    all_floats_finite,
    get_openmm_platform_inventory,
    query_gpu_compute_apps_memory_mb,
    require_openmm_cuda_context,
    resolve_git_provenance,
    resolve_openmm_platform_name,
    run_openmm_cuda_mps_replicas,
)

OPERATING_POINTS: tuple[dict[str, Any], ...] = (
    {"name": "7a_ord4_64", "method": "prolate_pme", "cutoff": 7.0, "grid": (64, 64, 64), "order": 4},
    {"name": "7a_ord3_64", "method": "prolate_pme", "cutoff": 7.0, "grid": (64, 64, 64), "order": 3},
    {"name": "7a_ord3_54", "method": "prolate_pme", "cutoff": 7.0, "grid": (54, 54, 54), "order": 3},
    {"name": "9a_ord3_60", "method": "prolate_pme", "cutoff": 9.0, "grid": (60, 60, 60), "order": 3},
    {"name": "9a_ewald_60", "method": "pme", "cutoff": 9.0, "grid": (60, 60, 60), "order": 4},
)


def _ns_per_day(ms_per_step: float, *, dt_fs: float = 2.0) -> float:
    if ms_per_step <= 0.0:
        return 0.0
    return (86400.0 * dt_fs * 1.0e-6) / (ms_per_step * 1.0e-3)


def _median_iqr(values: list[float]) -> tuple[float, float]:
    """Return `(median, iqr)` across timing trials."""
    arr = np.asarray(values, dtype=np.float64)
    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return float(med), float(q75 - q25)


def _as_traj_list(res: Any) -> list[Any]:
    """Normalize `EnsemblePlan.run` return value (`Trajectory` when B=1, `list[Trajectory]` when B>1)."""
    return list(res) if isinstance(res, (list, tuple)) else [res]


def _require(cond: bool, msg: str) -> None:
    """Raise RuntimeError if an invariant fails (safe under `python -O`)."""
    if not cond:
        raise RuntimeError(msg)


def _open_openmm_context(
    system: Any,
    integrator: Any,
    *,
    precision: str,
    cpu_smoke: bool,
) -> tuple[Any, dict[str, Any]]:
    if not cpu_smoke:
        return require_openmm_cuda_context(
            system,
            integrator,
            expected_precision=precision,
            allow_opencl_fallback=False,
            allow_cpu_fallback=False,
        )
    import openmm as mm

    from scripts.benchmarks.openmm_cuda_guard import extract_openmm_context_provenance

    inv = get_openmm_platform_inventory()
    plat_name = "CPU" if "CPU" in inv["platforms"] else "Reference"
    ctx = mm.Context(system, integrator, mm.Platform.getPlatformByName(plat_name))
    return ctx, extract_openmm_context_provenance(ctx)


def _load_openmm_dhfr_fixture() -> tuple[Any, np.ndarray, str]:
    """Load the 23,558-atom DHFR OpenMM System normalized to 9 A PME (tol=5e-4, no switch/LRC) + PDB positions."""
    import openmm as mm
    from openmm import app
    from openmm import unit as _omm_unit

    unit = cast("Any", _omm_unit)
    pdb = app.PDBFile(str(ROOT / "data" / "pdb" / "dhfr_jac_benchmark.pdb"))
    xml_path = ROOT / "data" / "pdb" / "dhfr_jac_benchmark_system.xml"
    sys_mm = mm.XmlSerializer.deserialize(xml_path.read_text(encoding="utf-8"))
    for f in sys_mm.getForces():
        if isinstance(f, mm.NonbondedForce):
            f.setCutoffDistance(0.9 * unit.nanometer)
            f.setUseSwitchingFunction(False)
            f.setUseDispersionCorrection(False)
            f.setEwaldErrorTolerance(5e-4)
            f.setPMEParameters(0.0, 0, 0, 0)
        elif isinstance(f, mm.CMMotionRemover):
            f.setFrequency(100)
    sys_xml = mm.XmlSerializer.serialize(sys_mm)
    pos_nm = np.asarray(pdb.positions.value_in_unit(unit.nanometer), dtype=np.float64)
    return sys_mm, pos_nm, sys_xml


def run_mps_benchmark(
    *,
    batch_sizes: tuple[int, ...],
    n_warmup: int,
    n_steps: int,
    n_trials: int,
    ready_timeout_s: float,
    cpu_smoke: bool,
) -> dict[str, Any]:
    """Run guarded OpenMM CUDA (B=1) and OpenMM CUDA + MPS replicas BEFORE JAX CUDA init."""
    sys_mm, pos_nm, sys_xml = _load_openmm_dhfr_fixture()
    import openmm as mm
    from openmm import unit as _omm_unit

    unit = cast("Any", _omm_unit)
    n_omm_constraints = int(sys_mm.getNumConstraints())
    n_omm_dof = 3 * int(sys_mm.getNumParticles()) - n_omm_constraints - 3
    eff_trials = max(1, int(n_trials))
    out: dict[str, Any] = {
        "n_constraints": n_omm_constraints,
        "n_dof": n_omm_dof,
        "n_steps": int(n_steps),
        "n_trials": eff_trials,
        "b1": {},
        "mps_replicas": [],
    }

    for prec in ("single", "mixed"):
        integ = mm.LangevinMiddleIntegrator(300.0 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picosecond)
        ctx, prov = _open_openmm_context(sys_mm, integ, precision=prec, cpu_smoke=cpu_smoke)
        ctx.setPositions(pos_nm * unit.nanometer)
        ctx.setVelocitiesToTemperature(300.0 * unit.kelvin, 42)
        integ.step(n_warmup)
        # Flush warmup GPU work before starting timed trials.
        _ = ctx.getState(getPositions=True)
        ms_trials: list[float] = []
        for _ in range(eff_trials):
            t0 = time.perf_counter()
            integ.step(n_steps)
            _ = ctx.getState(getPositions=True)
            ms_trials.append(((time.perf_counter() - t0) / n_steps) * 1000.0)
        ms_step, ms_step_iqr = _median_iqr(ms_trials)
        smi_vram_mb = float(query_gpu_compute_apps_memory_mb([os.getpid()]).get("total_used_memory_mb", 0.0))
        out["b1"][prec] = {
            "n_steps": int(n_steps),
            "n_trials": eff_trials,
            "ms_per_step": float(ms_step),
            "ms_per_step_iqr": float(ms_step_iqr),
            "ms_per_step_trials": [float(x) for x in ms_trials],
            "ns_per_day": float(_ns_per_day(ms_step, dt_fs=2.0)),
            "nvidia_smi_vram_mb": smi_vram_mb,
            "provenance": prov,
        }
        del ctx, integ

    if cpu_smoke:
        return out

    mps_hit_cliff = False
    for B in batch_sizes:
        if mps_hit_cliff:
            out["mps_replicas"].append(
                {
                    "B": B,
                    "ok": False,
                    "error": "Skipped above verified lower-B CUDA MPS OOM/barrier cliff",
                }
            )
            continue
        res = run_openmm_cuda_mps_replicas(
            [sys_xml for _ in range(B)],
            [pos_nm.astype(np.float32) for _ in range(B)],
            replicas_B=B,
            precision="single",
            dt_fs=2.0,
            gamma_ps=1.0,
            n_warmup=int(n_warmup),
            n_steps=int(n_steps),
            n_trials=eff_trials,
            ready_timeout_s=float(ready_timeout_s),
            use_mps_daemon=(B > 1),
            allow_opencl_fallback=False,
            allow_cpu_fallback=False,
        )
        ok = bool(res.get("ok", False))
        ms_batch = float(res.get("ms_per_step_batch") or 0.0) if ok else None
        ms_batch_iqr = float(res.get("ms_per_step_batch_iqr") or 0.0) if ok else None
        ms_rep = float(res.get("ms_per_step_per_replica") or 0.0) if ok else None
        ms_rep_iqr = float(res.get("ms_per_step_per_replica_iqr") or 0.0) if ok else None
        ns_agg = _ns_per_day(ms_rep, dt_fs=2.0) if ms_rep else None
        ns_per_rep = _ns_per_day(ms_batch, dt_fs=2.0) if ms_batch else None
        out["mps_replicas"].append(
            {
                "B": B,
                "ok": ok,
                "n_steps": int(n_steps),
                "n_trials": eff_trials,
                "ms_per_step_batch": ms_batch,
                "ms_per_step_batch_iqr": ms_batch_iqr,
                "ms_per_step_batch_trials": res.get("ms_per_step_batch_trials") if ok else None,
                "ms_per_step_per_replica": ms_rep,
                "ms_per_step_per_replica_iqr": ms_rep_iqr,
                "ns_per_day_per_rep": ns_per_rep,
                "ns_per_day_agg": ns_agg,
                "total_vram_mb": res.get("total_gpu_memory_mb") if ok else None,
                "vram_mb_per_replica": res.get("memory_mb_per_replica") if ok else None,
                "error": None if ok else res.get("error"),
            }
        )
        print(
            f"  [MPS] B={B:<3d} ok={ok} ms/rep={ms_rep or 0.0:.4f} (iqr={ms_rep_iqr or 0.0:.4f}) "
            f"vram={res.get('total_gpu_memory_mb')}",
            flush=True,
        )
        if not ok:
            mps_hit_cliff = True

    return out


def _init_jax_and_dhfr_bundle():
    """Import JAX (with x64 enabled) and construct DHFR_24k MolecularBundle with HBonds constraints."""
    from types import SimpleNamespace

    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    import scripts.experiments.bench_dhfr_parity as b_dhfr
    from prolix.api.ensemble_plan import (
        _SINGLE_INFERENCE_CACHE,
        _STACKED_INFERENCE_CACHE,
        _STACKED_JIT_FN_CACHE,
        EnsemblePlan,
    )
    from prolix.knob_surface import KnobSurface, NonbondedControls, ThermostatControls
    from prolix.physics.system import make_bundle_from_system

    ff_path = b_dhfr._resolve_ff_path()
    sys_data = b_dhfr._build_dhfr_system_dict(ff_path)
    sys_dict, positions, box_vec, water_indices, masses, exclusion_spec, _n_protein_atoms = sys_data

    # Split solute bonds into HBonds constraints (either atom mass < 2.0 Da) and heavy-heavy harmonic bonds,
    # matching dhfr_jac_benchmark_system.xml (1,221 solute HBonds constraints + 1,302 harmonic bonds).
    masses_np = np.asarray(masses, dtype=np.float64)
    bonds_np = np.asarray(sys_dict["bonds"], dtype=np.int32)
    bond_params_np = np.asarray(sys_dict["bond_params"], dtype=np.float64)
    is_hbond = (masses_np[bonds_np[:, 0]] < 2.0) | (masses_np[bonds_np[:, 1]] < 2.0)
    constraint_pairs_np = bonds_np[is_hbond]
    constraint_lengths_np = bond_params_np[is_hbond, 0]
    heavy_bonds_np = bonds_np[~is_hbond]
    heavy_bond_params_np = bond_params_np[~is_hbond]

    ns = SimpleNamespace(
        positions=jnp.asarray(positions, dtype=jnp.float64),
        box_size=jnp.asarray(box_vec, dtype=jnp.float64),
        masses=jnp.asarray(masses, dtype=jnp.float64),
        charges=jnp.asarray(sys_dict["charges"], dtype=jnp.float64),
        sigmas=jnp.asarray(sys_dict["sigmas"], dtype=jnp.float64),
        epsilons=jnp.asarray(sys_dict["epsilons"], dtype=jnp.float64),
        bonds=jnp.asarray(heavy_bonds_np, dtype=jnp.int32),
        bond_params=jnp.asarray(heavy_bond_params_np, dtype=jnp.float64),
        angles=sys_dict["angles"],
        angle_params=sys_dict["angle_params"],
        dihedrals=sys_dict["dihedrals"],
        dihedral_params=sys_dict["dihedral_params"],
        impropers=sys_dict["impropers"],
        improper_params=sys_dict["improper_params"],
        water_indices=water_indices,
        constraint_pairs=jnp.asarray(constraint_pairs_np, dtype=jnp.int32),
        constraint_lengths=jnp.asarray(constraint_lengths_np, dtype=jnp.float64),
        pme_alpha=b_dhfr.PME_ALPHA,
        nonbonded_cutoff=b_dhfr.NONBONDED_CUTOFF,
    )
    bun_base = make_bundle_from_system(
        ns,
        boundary_condition="periodic",
        exclusion_spec=exclusion_spec,
        use_size_buckets=False,
    )
    n_real = int(bun_base.n_atoms)
    # Preserve exact float64 coordinates, box, masses, nonbonded params, and constraint lengths on bun_f64.
    pos_f64 = jnp.asarray(bun_base.positions, dtype=jnp.float64).at[:n_real].set(
        jnp.asarray(positions, dtype=jnp.float64)
    )
    cl_f64 = jnp.asarray(bun_base.constraint_lengths, dtype=jnp.float64).at[: constraint_lengths_np.shape[0]].set(
        jnp.asarray(constraint_lengths_np, dtype=jnp.float64)
    )
    bun_f64 = dataclasses.replace(
        bun_base,
        positions=pos_f64,
        charges=jnp.asarray(bun_base.charges, dtype=jnp.float64).at[:n_real].set(
            jnp.asarray(sys_dict["charges"], dtype=jnp.float64)
        ),
        sigmas=jnp.asarray(bun_base.sigmas, dtype=jnp.float64).at[:n_real].set(
            jnp.asarray(sys_dict["sigmas"], dtype=jnp.float64)
        ),
        epsilons=jnp.asarray(bun_base.epsilons, dtype=jnp.float64).at[:n_real].set(
            jnp.asarray(sys_dict["epsilons"], dtype=jnp.float64)
        ),
        masses=jnp.asarray(bun_base.masses, dtype=jnp.float64).at[:n_real].set(
            jnp.asarray(masses, dtype=jnp.float64)
        ),
        box=jnp.diag(jnp.asarray(box_vec, dtype=jnp.float64)),
        constraint_lengths=cl_f64,
    )
    bun_f32 = dataclasses.replace(
        bun_f64,
        positions=jnp.asarray(bun_f64.positions, dtype=jnp.float32),
        charges=jnp.asarray(bun_f64.charges, dtype=jnp.float32),
        sigmas=jnp.asarray(bun_f64.sigmas, dtype=jnp.float32),
        epsilons=jnp.asarray(bun_f64.epsilons, dtype=jnp.float32),
        masses=jnp.asarray(bun_f64.masses, dtype=jnp.float32),
        box=jnp.asarray(bun_f64.box, dtype=jnp.float32),
        constraint_lengths=jnp.asarray(bun_f64.constraint_lengths, dtype=jnp.float32),
    )

    def _clear_caches(*, clear_jax: bool = False) -> None:
        _SINGLE_INFERENCE_CACHE.clear()
        _STACKED_INFERENCE_CACHE.clear()
        _STACKED_JIT_FN_CACHE.clear()
        if clear_jax:
            jax.clear_caches()
            try:
                from prolix.ffi import prolix_ffi_release_caches

                prolix_ffi_release_caches()
            except Exception:
                pass
        gc.collect()

    return (
        jax,
        jnp,
        EnsemblePlan,
        KnobSurface,
        NonbondedControls,
        ThermostatControls,
        bun_f32,
        bun_f64,
        _clear_caches,
    )


def _jax_mem_mb(jax_mod: Any) -> dict[str, float]:
    with contextlib.suppress(Exception):
        stats = jax_mod.devices()[0].memory_stats()
        if stats:
            return {
                "bytes_in_use_mb": float(stats.get("bytes_in_use", 0)) / (1024.0 * 1024.0),
                "peak_bytes_in_use_mb": float(stats.get("peak_bytes_in_use", 0)) / (1024.0 * 1024.0),
            }
    return {"bytes_in_use_mb": 0.0, "peak_bytes_in_use_mb": 0.0}


def _make_knob_surface(
    KnobSurface: Any,
    NonbondedControls: Any,
    ThermostatControls: Any,
    op: dict[str, Any],
    *,
    cmm_frequency: int = 100,
) -> Any:
    return KnobSurface(
        thermostat=ThermostatControls(cmm_frequency=int(cmm_frequency)),
        nonbonded=NonbondedControls(
            nonbonded_method=op["method"],
            cutoff_angstrom=float(op["cutoff"]),
            pme_grid_dims=tuple(int(x) for x in op["grid"]),
            pme_order=int(op["order"]),
            dispersion_correction=False,
        ),
    )


def _time_one_ensemble_cell(
    jax_mod: Any,
    jnp_mod: Any,
    EnsemblePlan: Any,
    bundle: Any,
    knob_surface: Any,
    *,
    B: int,
    precision: str,
    n_warmup: int,
    n_steps: int,
    n_trials: int,
    nl_update_every: int,
) -> dict[str, Any]:
    bundles = [bundle for _ in range(B)]
    t_c0 = time.perf_counter()
    plan = EnsemblePlan.from_bundles(
        bundles,
        use_pallas=True,
        use_pallas_pme=True,
        nonbonded_engine="morton_tile_pairs",
        precision=precision,
        knob_surface=knob_surface,
    )
    run_kw = {
        "dt": 2.0,
        "kT": 0.596,
        "gamma": 1.0,
        "run_mode": "inference",
        "use_pallas": True,
        "use_neighbor_list": True,
        "nl_update_every": nl_update_every,
        "use_pallas_pme": True,
        "nonbonded_engine": "morton_tile_pairs",
        "precision": precision,
    }
    w_trajs = _as_traj_list(plan.run(n_steps=n_warmup, seed=1, **run_kw))
    jax_mod.block_until_ready([t.positions for t in w_trajs])
    cold_compile_s = time.perf_counter() - t_c0

    eff_trials = max(1, int(n_trials))
    ms_batch_trials: list[float] = []
    trajs: list[Any] = w_trajs
    for trial_idx in range(eff_trials):
        t0 = time.perf_counter()
        trajs = _as_traj_list(plan.run(n_steps=n_steps, seed=2 + trial_idx, **run_kw))
        jax_mod.block_until_ready([t.positions for t in trajs])
        ms_batch_trials.append(((time.perf_counter() - t0) / n_steps) * 1000.0)

    ms_batch, ms_batch_iqr = _median_iqr(ms_batch_trials)
    ms_rep = ms_batch / float(B)
    ms_rep_iqr = ms_batch_iqr / float(B)
    mem = _jax_mem_mb(jax_mod)
    smi_vram_mb = float(query_gpu_compute_apps_memory_mb([os.getpid()]).get("total_used_memory_mb", 0.0))

    pos0_ref = np.asarray(bundle.positions[: int(bundle.n_atoms)], dtype=np.float32)
    all_finite = True
    disp_sq = 0.0
    for tr in trajs:
        p = np.asarray(tr.positions)
        if not np.all(np.isfinite(p)):
            all_finite = False
        p_end = (p[-1] if p.ndim == 3 else p)[: pos0_ref.shape[0]]
        disp_sq += float(np.sum((p_end - pos0_ref) ** 2))
    _require(all_finite, f"Non-finite EnsemblePlan trajectory for B={B}, precision={precision}")
    _require(disp_sq > 0.0, f"Zero position displacement for B={B}, precision={precision}")
    _ = jnp_mod.zeros((1,), dtype=jnp_mod.float32)

    return {
        "B": B,
        "precision": precision,
        "n_steps": int(n_steps),
        "n_trials": eff_trials,
        "ms_per_step_batch": float(ms_batch),
        "ms_per_step_batch_iqr": float(ms_batch_iqr),
        "ms_per_step_batch_trials": [float(x) for x in ms_batch_trials],
        "ms_per_step_per_replica": float(ms_rep),
        "ms_per_step_per_replica_iqr": float(ms_rep_iqr),
        "ns_per_day_per_rep": float(_ns_per_day(ms_batch, dt_fs=2.0)),
        "ns_per_day_agg": float(_ns_per_day(ms_rep, dt_fs=2.0)),
        "cold_compile_s": float(cold_compile_s),
        "live_vram_mb": float(mem["bytes_in_use_mb"]),
        "peak_vram_mb": float(mem["peak_bytes_in_use_mb"]),
        "nvidia_smi_vram_mb": smi_vram_mb,
        "finite": bool(all_finite),
        "disp_l2": float(np.sqrt(disp_sq)),
    }


def run_ensemble_benchmark(
    jax_mod: Any,
    jnp_mod: Any,
    EnsemblePlan: Any,
    KnobSurface: Any,
    NonbondedControls: Any,
    ThermostatControls: Any,
    bun_f32: Any,
    bun_f64: Any,
    clear_caches: Any,
    *,
    batch_sizes: tuple[int, ...],
    n_warmup: int,
    n_steps: int,
    n_trials: int,
    nl_update_every: int,
    include_fltflt: bool = False,
) -> dict[str, Any]:
    """Run clean EnsemblePlan benchmarks across single-precision points and mixed fltflt A/B."""
    single_results: dict[str, list[dict[str, Any]]] = {}
    for op in OPERATING_POINTS:
        name = op["name"]
        ks = _make_knob_surface(KnobSurface, NonbondedControls, ThermostatControls, op)
        rows: list[dict[str, Any]] = []
        b1_live: float | None = None
        b1_smi: float | None = None
        for B in batch_sizes:
            # Clear stacked/JIT caches per B so prior batch-size buffers do not inflate live_vram_mb.
            clear_caches(clear_jax=True)
            row = _time_one_ensemble_cell(
                jax_mod,
                jnp_mod,
                EnsemblePlan,
                bun_f32,
                ks,
                B=B,
                precision="single",
                n_warmup=n_warmup,
                n_steps=n_steps,
                n_trials=n_trials,
                nl_update_every=nl_update_every,
            )
            if B == 1:
                b1_live = row["live_vram_mb"]
                b1_smi = row["nvidia_smi_vram_mb"]
            row["marginal_vram_mb_per_rep"] = (
                float(max(0.0, (row["live_vram_mb"] - b1_live) / max(1, B - 1)))
                if (B > 1 and b1_live is not None)
                else float(row["live_vram_mb"])
            )
            row["marginal_nvidia_smi_vram_mb_per_rep"] = (
                float(max(0.0, (row["nvidia_smi_vram_mb"] - b1_smi) / max(1, B - 1)))
                if (B > 1 and b1_smi is not None)
                else float(row["nvidia_smi_vram_mb"])
            )
            rows.append(row)
            print(
                f"  [Ensemble {name:<11s} single] B={B:<3d} | {row['ms_per_step_batch']:.4f} ms/batch "
                f"({row['ms_per_step_per_replica']:.4f}±{row['ms_per_step_per_replica_iqr']:.4f} ms/rep, "
                f"{row['ns_per_day_per_rep']:.1f} ns/d/rep, {row['ns_per_day_agg']:.1f} ns/d agg) | "
                f"live={row['live_vram_mb']:.0f}MB smi={row['nvidia_smi_vram_mb']:.0f}MB "
                f"marg={row['marginal_vram_mb_per_rep']:.1f}MB/rep",
                flush=True,
            )
        single_results[name] = rows

    mixed_batches = tuple(b for b in (1, 16, 32) if b in batch_sizes) or (batch_sizes[0],)
    mixed_ab: dict[str, dict[str, list[dict[str, Any]]]] = {}
    prev_acc = os.environ.get("PROLIX_BAOAB_ACCUMULATOR")
    acc_modes = ("f64", "fltflt") if include_fltflt else ("f64",)
    try:
        for op_name in ("7a_ord3_54", "9a_ord3_60"):
            op = next(x for x in OPERATING_POINTS if x["name"] == op_name)
            mixed_ab[op_name] = {}
            for acc_mode in acc_modes:
                os.environ["PROLIX_BAOAB_ACCUMULATOR"] = acc_mode
                ks = _make_knob_surface(KnobSurface, NonbondedControls, ThermostatControls, op)
                acc_rows: list[dict[str, Any]] = []
                for B in mixed_batches:
                    clear_caches(clear_jax=True)
                    row = _time_one_ensemble_cell(
                        jax_mod,
                        jnp_mod,
                        EnsemblePlan,
                        bun_f64,
                        ks,
                        B=B,
                        precision="mixed",
                        n_warmup=n_warmup,
                        n_steps=n_steps,
                        n_trials=n_trials,
                        nl_update_every=nl_update_every,
                    )
                    row["accumulator_mode"] = acc_mode
                    acc_rows.append(row)
                    print(
                        f"  [Ensemble {op_name:<11s} mixed/{acc_mode:<6s}] B={B:<3d} | "
                        f"{row['ms_per_step_batch']:.4f} ms/batch "
                        f"({row['ms_per_step_per_replica']:.4f}±{row['ms_per_step_per_replica_iqr']:.4f} ms/rep)",
                        flush=True,
                    )
                mixed_ab[op_name][acc_mode] = acc_rows
    finally:
        if prev_acc is None:
            os.environ.pop("PROLIX_BAOAB_ACCUMULATOR", None)
        else:
            os.environ["PROLIX_BAOAB_ACCUMULATOR"] = prev_acc

    res_out: dict[str, Any] = {"single_operating_points": single_results, "mixed_accumulator_ab": mixed_ab}
    if not include_fltflt:
        res_out["fltflt_skipped"] = "Gated behind --include-fltflt (Triton/XLA compile >15m observed in job 32285329)"
    return res_out


def _eval_ensemble_forces_morton(
    jnp_mod: Any,
    EnsemblePlan: Any,
    KnobSurface: Any,
    NonbondedControls: Any,
    ThermostatControls: Any,
    bun: Any,
    op: dict[str, Any],
) -> tuple[float, np.ndarray]:
    """Evaluate single-point energy and original-order forces via EnsemblePlan Morton SoA runner."""
    ks = _make_knob_surface(KnobSurface, NonbondedControls, ThermostatControls, op)
    plan = EnsemblePlan.from_bundles(
        [bun],
        use_pallas=True,
        use_pallas_pme=True,
        nonbonded_engine="morton_tile_pairs",
        precision="mixed",
        knob_surface=ks,
    )
    entry = plan._build_morton_soa_runner(
        [bun], integration_prefix=None, gamma=0.0, nl_update_every=25, nb_cfg=None
    )
    tp0 = entry["tp0"]
    n_act = int(entry["n_act"])
    n_act_pad = int(entry["n_act_pad"])
    pos_act0 = jnp_mod.asarray(bun.positions[:n_act], dtype=jnp_mod.float32)[None, :, :]
    pad_tail = n_act_pad - n_act
    if pad_tail > 0:
        pos_act0 = jnp_mod.pad(pos_act0, ((0, 0), (0, pad_tail), (0, 0)))
    pos_m0 = jnp_mod.take_along_axis(pos_act0, tp0.perm[:, :, None], axis=1)
    e_tot, fx_m, fy_m, fz_m = entry["eval_morton_forces"](
        pos_m0[:, :, 0].reshape(n_act_pad),
        pos_m0[:, :, 1].reshape(n_act_pad),
        pos_m0[:, :, 2].reshape(n_act_pad),
        tp0,
        entry["box_init_b"],
        entry["G_init"],
        entry["G6_init"],
        compute_energy=True,
    )
    f_m = jnp_mod.stack([fx_m, fy_m, fz_m], axis=-1)[None, :, :]
    inv_n = tp0.inv_perm[:, :n_act]
    f_orig = jnp_mod.take_along_axis(f_m, inv_n[:, :, None], axis=1)[0]
    return float(e_tot[0]), np.asarray(f_orig, dtype=np.float64)


def _run_nve_drift_morton(
    jax_mod: Any,
    jnp_mod: Any,
    EnsemblePlan: Any,
    KnobSurface: Any,
    NonbondedControls: Any,
    ThermostatControls: Any,
    bun_f64: Any,
    op: dict[str, Any],
    *,
    init_mom_akma: np.ndarray,
    n_steps: int,
    sample_every: int,
    n_warmup: int,
) -> dict[str, Any]:
    """Run NVE integration (`dt=1.0 fs`, `gamma=0`, `kT=0`) using EnsemblePlan's exact FFI forces."""
    from prolix.physics.pallas_tile_pairs import (
        pallas_build_morton_tile_pairs_gpu,
        precompute_dedup_excl_edges,
    )
    from prolix.physics.settle import (
        _pallas_baoab_post_soa,
        _pallas_baoab_pre_force_batch,
        build_baoab_soa_static_plan,
    )
    from prolix.simulate import AKMA_TIME_UNIT_FS

    ks = _make_knob_surface(KnobSurface, NonbondedControls, ThermostatControls, op)
    plan = EnsemblePlan.from_bundles(
        [bun_f64],
        use_pallas=True,
        use_pallas_pme=True,
        nonbonded_engine="morton_tile_pairs",
        precision="mixed",
        knob_surface=ks,
    )
    entry = plan._build_morton_soa_runner(
        [bun_f64], integration_prefix=None, gamma=0.0, nl_update_every=min(20, sample_every), nb_cfg=None
    )
    eval_f = entry["eval_morton_forces"]
    N = int(entry["N"])
    n_real = int(entry["n_reals"][0])
    n_act = int(entry["n_act"])
    n_act_pad = int(entry["n_act_pad"])
    pad_tail = n_act_pad - n_act
    w_roh, w_rhh, w_mo, w_mh = entry["water_settle_params"]
    dt_akma = float(1.0 / AKMA_TIME_UNIT_FS)
    dt_b = jnp_mod.asarray([dt_akma], dtype=jnp_mod.float64)
    kT_b = jnp_mod.asarray([0.0], dtype=jnp_mod.float64)
    box_b = entry["box_init_b"]
    G_b = entry["G_init"]
    G6_b = entry["G6_init"]
    mass_b = entry["mass_b"]
    am_b = entry["am_b"]
    q_b = jnp_mod.asarray(bun_f64.charges[:N], dtype=jnp_mod.float32)[None, :]
    sig_b = jnp_mod.asarray(bun_f64.sigmas[:N], dtype=jnp_mod.float32)[None, :]
    eps_b = jnp_mod.asarray(bun_f64.epsilons[:N], dtype=jnp_mod.float32)[None, :]
    wi_b = jnp_mod.asarray(bun_f64.water_indices, dtype=jnp_mod.int32)[None, :, :]
    wm_b = jnp_mod.asarray(bun_f64.water_mask, dtype=jnp_mod.int32)[None, :]
    n_waters_real = int(jnp_mod.sum(wm_b))
    has_cons = (
        getattr(bun_f64, "constraint_pairs", None) is not None
        and int(bun_f64.constraint_pairs.shape[0]) > 0
    )
    cp_b = jnp_mod.asarray(bun_f64.constraint_pairs, dtype=jnp_mod.int32)[None, :, :] if has_cons else None
    cl_b = jnp_mod.asarray(bun_f64.constraint_lengths, dtype=jnp_mod.float64)[None, :] if has_cons else None
    cm_b = jnp_mod.asarray(bun_f64.constraint_mask, dtype=jnp_mod.int32)[None, :] if has_cons else None
    n_solute_cons = int(jnp_mod.sum(cm_b)) if has_cons else 0
    soa_plan = build_baoab_soa_static_plan(
        1,
        N,
        jnp_mod.float64,
        mass_b,
        wi_b,
        wm_b,
        atom_mask_b=am_b,
        constraint_pairs_b=cp_b,
        constraint_lengths_b=cl_b,
        constraint_mask_b=cm_b,
        n_active_atoms=n_act,
        n_active_waters=n_waters_real,
    )
    dedup_excl = precompute_dedup_excl_edges(
        getattr(bun_f64, "excl_dense_indices", None),
        getattr(bun_f64, "excl_dense_scales_vdw", None),
        getattr(bun_f64, "excl_dense_scales_elec", None),
        n_act,
    )
    box0_np = np.asarray(box_b[0], dtype=np.float64)
    host_min_box = float(np.min(box0_np))
    eff_skin = float(entry["eff_skin"])
    thresh_sq = float((0.5 * eff_skin) ** 2)
    interpret = jax_mod.default_backend() == "cpu"
    in_b_pre = (True,) * (12 + (3 if has_cons else 0))
    seeds0 = jnp_mod.asarray([jax_mod.random.PRNGKey(0)])
    pos0_b = jnp_mod.asarray(bun_f64.positions[:N], dtype=jnp_mod.float64)[None, :, :]
    mom0_np = np.zeros((N, 3), dtype=np.float64)
    mom0_np[:n_real] = init_mom_akma[:n_real]
    mom0_b = jnp_mod.asarray(mom0_np, dtype=jnp_mod.float64)[None, :, :]
    pos_dummy = jnp_mod.zeros((1, N, 3), dtype=jnp_mod.float64)

    def _inv_for_n(inv_perm: Any) -> Any:
        pw = int(inv_perm.shape[1])
        return inv_perm[:, :N] if pw >= N else jnp_mod.pad(inv_perm, ((0, 0), (0, N - pw)))

    def _to_morton_pos(pos_b_arr: Any, tp_st: Any) -> Any:
        p_ap = pos_b_arr[:, :n_act, :].astype(jnp_mod.float32)
        if pad_tail > 0:
            p_ap = jnp_mod.pad(p_ap, ((0, 0), (0, pad_tail), (0, 0)))
        return jnp_mod.take_along_axis(p_ap, tp_st.perm[:, :, None], axis=1)

    @jax_mod.jit
    def _step_sample_chunk(px, py, pz, mx, my, mz, fx_m, fy_m, fz_m, tp_c, n_reb):
        def _body(_i, carry):
            px_s, py_s, pz_s, mx_s, my_s, mz_s, fx_s, fy_s, fz_s, tp_s, reb_s = carry
            inv_n_old = _inv_for_n(tp_s.inv_perm)
            px_s, py_s, pz_s, mx_s, my_s, mz_s, px_ms, py_ms, pz_ms = _pallas_baoab_pre_force_batch(
                1,
                in_b_pre,
                pos_dummy,
                pos_dummy,
                pos_dummy,
                mass_b,
                seeds0,
                wi_b,
                wm_b,
                box_b,
                dt_b,
                kT_b,
                0.0,
                w_roh,
                w_rhh,
                w_mo,
                w_mh,
                True,
                True,
                interpret,
                atom_mask=am_b,
                constraint_pairs=cp_b,
                constraint_lengths=cl_b,
                constraint_mask=cm_b,
                n_active_atoms=n_act,
                n_active_waters=n_waters_real,
                f64_accumulators=True,
                fuse_prev_post=False,
                morton_inv_perm=inv_n_old,
                morton_pad=n_act_pad,
                prebuilt_soa=(px_s, py_s, pz_s, mx_s, my_s, mz_s, fx_s, fy_s, fz_s, soa_plan),
            )
            # Skin-displacement guard before force evaluation (zero missed pairs across sample_every steps).
            pos_cur_act = jnp_mod.stack(
                [px_s.reshape(1, N)[:, :n_act], py_s.reshape(1, N)[:, :n_act], pz_s.reshape(1, N)[:, :n_act]],
                axis=-1,
            ).astype(jnp_mod.float32)
            dr = pos_cur_act - tp_s.ref_positions[:, :n_act, :].astype(jnp_mod.float32)
            bx_f = box_b.astype(jnp_mod.float32)[:, None, :]
            dr = dr - bx_f * jnp_mod.round(dr / bx_f)
            dr_sq = jnp_mod.where(am_b[:, :n_act], jnp_mod.sum(dr * dr, axis=-1), 0.0)
            need_reb = jnp_mod.any(jnp_mod.max(dr_sq, axis=-1) > thresh_sq)

            def _do_rebuild(ops: Any) -> Any:
                px_r, py_r, pz_r, _pxm, _pym, _pzm, _tp_old, r_cnt = ops
                pos_full_r = jnp_mod.stack([px_r.reshape(1, N), py_r.reshape(1, N), pz_r.reshape(1, N)], axis=-1)
                tp_new = pallas_build_morton_tile_pairs_gpu(
                    pos_full_r,
                    q_b,
                    sig_b,
                    eps_b,
                    am_b,
                    box_b,
                    dedup_excl,
                    n_act=n_act,
                    max_pairs=int(entry["max_pairs"]),
                    cutoff=float(op["cutoff"]),
                    skin=eff_skin,
                    host_min_box=host_min_box,
                    is_triclinic=False,
                    interpret=interpret,
                )
                pos_m_new = _to_morton_pos(pos_full_r, tp_new)
                return (
                    pos_m_new[:, :, 0].reshape(n_act_pad),
                    pos_m_new[:, :, 1].reshape(n_act_pad),
                    pos_m_new[:, :, 2].reshape(n_act_pad),
                    tp_new,
                    r_cnt + jnp_mod.int32(1),
                )

            px_ms, py_ms, pz_ms, tp_s, reb_s = jax_mod.lax.cond(
                need_reb,
                _do_rebuild,
                lambda ops: (ops[3], ops[4], ops[5], ops[6], ops[7]),
                (px_s, py_s, pz_s, px_ms, py_ms, pz_ms, tp_s, reb_s),
            )
            _, fx_s, fy_s, fz_s = eval_f(px_ms, py_ms, pz_ms, tp_s, box_b, G_b, G6_b, compute_energy=False)
            inv_n_new = _inv_for_n(tp_s.inv_perm)
            mx_s, my_s, mz_s = _pallas_baoab_post_soa(
                px_s,
                py_s,
                pz_s,
                mx_s,
                my_s,
                mz_s,
                fx_s,
                fy_s,
                fz_s,
                inv_n_new,
                n_act_pad,
                dt_b,
                w_mo,
                w_mh,
                interpret,
                soa_plan,
                f64_accumulators=True,
                box=box_b,
                is_triclinic=False,
            )
            return (px_s, py_s, pz_s, mx_s, my_s, mz_s, fx_s, fy_s, fz_s, tp_s, reb_s)

        px, py, pz, mx, my, mz, fx_m, fy_m, fz_m, tp_c, n_reb = jax_mod.lax.fori_loop(
            0, sample_every, _body, (px, py, pz, mx, my, mz, fx_m, fy_m, fz_m, tp_c, n_reb)
        )
        pos_full = jnp_mod.stack([px.reshape(1, N), py.reshape(1, N), pz.reshape(1, N)], axis=-1)
        pos_m_cur = _to_morton_pos(pos_full, tp_c)
        pe_new, fx_m, fy_m, fz_m = eval_f(
            pos_m_cur[:, :, 0].reshape(n_act_pad),
            pos_m_cur[:, :, 1].reshape(n_act_pad),
            pos_m_cur[:, :, 2].reshape(n_act_pad),
            tp_c,
            box_b,
            G_b,
            G6_b,
            compute_energy=True,
        )
        return px, py, pz, mx, my, mz, fx_m, fy_m, fz_m, tp_c, pe_new, n_reb

    px = pos0_b[:, :, 0].reshape(N)
    py = pos0_b[:, :, 1].reshape(N)
    pz = pos0_b[:, :, 2].reshape(N)
    mx = mom0_b[:, :, 0].reshape(N)
    my = mom0_b[:, :, 1].reshape(N)
    mz = mom0_b[:, :, 2].reshape(N)
    tp_c = entry["tp0"]
    n_reb = jnp_mod.int32(0)
    pos_m0 = _to_morton_pos(pos0_b, tp_c)
    pe_c, fx_m, fy_m, fz_m = eval_f(
        pos_m0[:, :, 0].reshape(n_act_pad),
        pos_m0[:, :, 1].reshape(n_act_pad),
        pos_m0[:, :, 2].reshape(n_act_pad),
        tp_c,
        box_b,
        G_b,
        G6_b,
        compute_energy=True,
    )

    warmup_chunks = max(1, n_warmup // sample_every)
    for _ in range(warmup_chunks):
        px, py, pz, mx, my, mz, fx_m, fy_m, fz_m, tp_c, pe_c, n_reb = _step_sample_chunk(
            px, py, pz, mx, my, mz, fx_m, fy_m, fz_m, tp_c, n_reb
        )

    n_reb = jnp_mod.int32(0)
    masses_real = np.asarray(bun_f64.masses[:n_real], dtype=np.float64)
    n_samples = max(4, n_steps // sample_every)
    etot_list: list[float] = []
    pe_list: list[float] = []
    times_ns: list[float] = []
    for k in range(n_samples + 1):
        pe_val = float(pe_c[0])
        mom_np = np.stack([np.asarray(mx), np.asarray(my), np.asarray(mz)], axis=-1)[:n_real].astype(np.float64)
        ke_val = float(0.5 * np.sum((mom_np * mom_np) / masses_real[:, None]))
        pe_list.append(pe_val)
        etot_list.append(pe_val + ke_val)
        times_ns.append(k * sample_every * 1.0e-6)
        if k < n_samples:
            px, py, pz, mx, my, mz, fx_m, fy_m, fz_m, tp_c, pe_c, n_reb = _step_sample_chunk(
                px, py, pz, mx, my, mz, fx_m, fy_m, fz_m, tp_c, n_reb
            )

    etot_arr = np.asarray(etot_list, dtype=np.float64)
    pe_arr = np.asarray(pe_list, dtype=np.float64)
    t_arr = np.asarray(times_ns, dtype=np.float64)
    _require(bool(np.all(np.isfinite(etot_arr))), f"Non-finite NVE energy for {op['name']}")
    n_dof = 3 * n_real - 3 * n_waters_real - n_solute_cons - 3
    per_dof = (etot_arr - etot_arr[0]) / float(max(n_dof, 1))
    return {
        "n_steps": int(n_samples * sample_every),
        "n_dof": int(n_dof),
        "n_solute_constraints": int(n_solute_cons),
        "n_nl_rebuilds": int(n_reb),
        "dt_fs": 1.0,
        "etot_initial_kcal_mol": float(etot_arr[0]),
        "etot_final_kcal_mol": float(etot_arr[-1]),
        "drift_kcal_mol_ns_dof": float(np.polyfit(t_arr, per_dof, 1)[0]),
        "max_abs_dev_kcal_mol_dof": float(np.max(np.abs(per_dof))),
        "etot_to_pe_std_ratio": float(np.std(etot_arr) / max(float(np.std(pe_arr)), 1.0e-12)),
        "finite": True,
    }


def run_nve_and_force_gate(
    jax_mod: Any,
    jnp_mod: Any,
    EnsemblePlan: Any,
    KnobSurface: Any,
    NonbondedControls: Any,
    ThermostatControls: Any,
    bun_f64: Any,
    clear_caches: Any,
    *,
    nve_steps: int,
    nve_sample_every: int,
    nve_warmup: int,
    cpu_smoke: bool,
) -> dict[str, Any]:
    """Run single-point OpenMM double PME force comparison + 5k-step NVE drift check."""
    import openmm as mm
    from openmm import unit as _omm_unit

    from scripts.benchmarks.bench_v34_system_ladder import _build_openmm_explicit_system

    unit = cast("Any", _omm_unit)
    n_real = int(bun_f64.n_atoms)
    omm_sys, omm_pos, _ = _build_openmm_explicit_system(
        bun_f64, electrostatic_method="pme", pme_grid_dims=(60, 60, 60)
    )
    n_prolix_cons = 3 * int(bun_f64.n_waters) + int(bun_f64.n_constraints)
    _require(
        int(omm_sys.getNumConstraints()) == n_prolix_cons,
        f"Constraint parity mismatch: OpenMM={omm_sys.getNumConstraints()} vs Prolix={n_prolix_cons}",
    )
    integ_ref = mm.VerletIntegrator(0.001 * unit.picosecond)
    ctx_ref, prov_ref = _open_openmm_context(omm_sys, integ_ref, precision="double", cpu_smoke=cpu_smoke)
    ctx_ref.setPositions(omm_pos)
    f_ref = np.asarray(
        ctx_ref.getState(getForces=True).getForces(asNumpy=True).value_in_unit(
            unit.kilocalories_per_mole / unit.angstrom
        ),
        dtype=np.float64,
    )[:n_real]
    ctx_ref.setVelocitiesToTemperature(300.0 * unit.kelvin, 42)
    ctx_ref.applyVelocityConstraints(1.0e-6)
    v_init_nm_ps = np.asarray(
        ctx_ref.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(
            unit.nanometer / unit.picosecond
        ),
        dtype=np.float64,
    )[:n_real]
    masses_real = np.asarray(bun_f64.masses[:n_real], dtype=np.float64)
    # 1 nm/ps = 10 A / 1000 fs = 0.01 * 48.88821291839 A/AKMA
    from prolix.simulate import AKMA_TIME_UNIT_FS

    vel_akma = v_init_nm_ps * (0.01 * float(AKMA_TIME_UNIT_FS))
    init_mom_akma = vel_akma * masses_real[:, None]

    # OpenMM mixed VerletIntegrator NVE reference
    integ_nve = mm.VerletIntegrator(0.001 * unit.picosecond)
    ctx_nve, prov_nve = _open_openmm_context(omm_sys, integ_nve, precision="mixed", cpu_smoke=cpu_smoke)
    ctx_nve.setPositions(omm_pos)
    ctx_nve.setVelocitiesToTemperature(300.0 * unit.kelvin, 42)
    ctx_nve.applyVelocityConstraints(1.0e-6)
    warmup_chunks = max(1, nve_warmup // nve_sample_every)
    integ_nve.step(warmup_chunks * nve_sample_every)
    n_samples = max(4, nve_steps // nve_sample_every)
    omm_etot, omm_pe, t_ns = [], [], []
    for k in range(n_samples + 1):
        st = ctx_nve.getState(getEnergy=True)
        u_k = float(st.getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole))
        k_k = float(st.getKineticEnergy().value_in_unit(unit.kilocalories_per_mole))
        omm_pe.append(u_k)
        omm_etot.append(u_k + k_k)
        t_ns.append(k * nve_sample_every * 1.0e-6)
        if k < n_samples:
            integ_nve.step(nve_sample_every)
    del ctx_ref, integ_ref, ctx_nve, integ_nve

    omm_etot_arr = np.asarray(omm_etot, dtype=np.float64)
    omm_pe_arr = np.asarray(omm_pe, dtype=np.float64)
    n_dof = 3 * n_real - omm_sys.getNumConstraints() - 3
    omm_per_dof = (omm_etot_arr - omm_etot_arr[0]) / float(max(n_dof, 1))
    omm_nve = {
        "n_steps": int(n_samples * nve_sample_every),
        "n_dof": int(n_dof),
        "drift_kcal_mol_ns_dof": float(np.polyfit(np.asarray(t_ns), omm_per_dof, 1)[0]),
        "max_abs_dev_kcal_mol_dof": float(np.max(np.abs(omm_per_dof))),
        "etot_to_pe_std_ratio": float(np.std(omm_etot_arr) / max(float(np.std(omm_pe_arr)), 1.0e-12)),
        "provenance": prov_nve,
    }

    force_ref_norm = max(float(np.linalg.norm(f_ref)), 1.0e-12)
    force_parity: dict[str, Any] = {}
    nve_prolix: dict[str, Any] = {}
    for op in OPERATING_POINTS:
        name = op["name"]
        clear_caches(clear_jax=True)
        e_p, f_p = _eval_ensemble_forces_morton(
            jnp_mod, EnsemblePlan, KnobSurface, NonbondedControls, ThermostatControls, bun_f64, op
        )
        diff = f_p - f_ref
        rmse = float(np.sqrt(np.mean(diff * diff)))
        max_abs = float(np.max(np.abs(diff)))
        rel_l2 = float(np.linalg.norm(diff) / force_ref_norm)
        force_parity[name] = {
            "energy_kcal_mol": float(e_p),
            "force_rmse_kcal_mol_a": rmse,
            "force_max_abs_kcal_mol_a": max_abs,
            "force_rel_l2_vs_openmm_double_ewald_60": rel_l2,
        }
        print(
            f"  [Force Parity vs OpenMM double 60^3] {name:<11s} | RMSE={rmse:.5f} max={max_abs:.4f} rel={rel_l2:.4e}",
            flush=True,
        )
        nve_prolix[name] = _run_nve_drift_morton(
            jax_mod,
            jnp_mod,
            EnsemblePlan,
            KnobSurface,
            NonbondedControls,
            ThermostatControls,
            bun_f64,
            op,
            init_mom_akma=init_mom_akma,
            n_steps=nve_steps,
            sample_every=nve_sample_every,
            n_warmup=nve_warmup,
        )
        print(
            f"  [NVE 1fs] {name:<11s} | drift={nve_prolix[name]['drift_kcal_mol_ns_dof']:+.4e} kcal/(mol*ns*dof) "
            f"std(Etot)/std(PE)={nve_prolix[name]['etot_to_pe_std_ratio']:.4e} "
            f"nl_rebuilds={nve_prolix[name]['n_nl_rebuilds']}",
            flush=True,
        )

    return {
        "openmm_double_force_provenance": prov_ref,
        "force_parity_vs_openmm_double_60": force_parity,
        "openmm_mixed_nve": omm_nve,
        "prolix_nve": nve_prolix,
    }


def _run_cpu_smoke() -> dict[str, Any]:
    """Verify helper imports, OperatingPoint wiring, HBonds parity, and KnobSurface cleanly on CPU without GPU."""
    import openmm as mm
    from openmm import unit as _omm_unit

    from scripts.benchmarks.bench_v34_system_ladder import _build_openmm_explicit_system

    unit = cast("Any", _omm_unit)
    (
        jax_mod,
        jnp_mod,
        EnsemblePlan,
        KnobSurface,
        NonbondedControls,
        ThermostatControls,
        bun_f32,
        bun_f64,
        _clear_caches,
    ) = _init_jax_and_dhfr_bundle()
    sys_mm, pos_nm, _ = _load_openmm_dhfr_fixture()
    n_real = int(bun_f32.n_atoms)
    _require(sys_mm.getNumParticles() == n_real == int(pos_nm.shape[0]), "Particle count mismatch")
    n_solute_cons = int(bun_f32.n_constraints)
    n_water_cons = 3 * int(bun_f32.n_waters)
    n_total_cons = n_water_cons + n_solute_cons
    _require(n_solute_cons == 1221, f"Expected 1221 DHFR solute HBonds constraints, got {n_solute_cons}")
    _require(
        int(sys_mm.getNumConstraints()) == n_total_cons,
        f"Constraint count mismatch: OpenMM={sys_mm.getNumConstraints()} vs Prolix={n_total_cons}",
    )
    n_dof_omm = 3 * int(sys_mm.getNumParticles()) - int(sys_mm.getNumConstraints()) - 3
    n_dof_prolix = 3 * n_real - n_total_cons - 3
    _require(n_dof_omm == n_dof_prolix, f"DOF parity mismatch: OpenMM={n_dof_omm} vs Prolix={n_dof_prolix}")
    _require(bool(bun_f32.shape_spec.has_real_constraints), "Expected has_real_constraints=True on DHFR bundle")
    _require(int(bun_f32.n_bonds) == 1302, f"Expected 1302 heavy-heavy solute bonds, got {int(bun_f32.n_bonds)}")

    # Verify _build_openmm_explicit_system includes both solute constraints and impropers.
    omm_rebuilt, _, _ = _build_openmm_explicit_system(
        bun_f64, electrostatic_method="pme", pme_grid_dims=(60, 60, 60)
    )
    _require(
        int(omm_rebuilt.getNumConstraints()) == n_total_cons,
        f"Rebuilt OpenMM constraints mismatch: {omm_rebuilt.getNumConstraints()} vs {n_total_cons}",
    )
    pt_forces = [f for f in omm_rebuilt.getForces() if isinstance(f, mm.PeriodicTorsionForce)]
    _require(len(pt_forces) == 1, "Expected 1 PeriodicTorsionForce in rebuilt OpenMM system")
    expected_torsions = int(jnp_mod.sum(bun_f64.dihedral_mask)) + int(jnp_mod.sum(bun_f64.improper_mask))
    _require(
        pt_forces[0].getNumTorsions() == expected_torsions,
        f"Expected {expected_torsions} torsions (dihedrals+impropers), got {pt_forces[0].getNumTorsions()}",
    )

    nb_forces = [f for f in sys_mm.getForces() if isinstance(f, mm.NonbondedForce)]
    _require(len(nb_forces) == 1, "Expected 1 NonbondedForce")
    _require(abs(nb_forces[0].getCutoffDistance().value_in_unit(unit.nanometer) - 0.9) < 1e-6, "Cutoff != 0.9 nm")
    _require(not nb_forces[0].getUseSwitchingFunction(), "Switching function should be disabled")
    _require(not nb_forces[0].getUseDispersionCorrection(), "Dispersion correction should be disabled")
    _require(abs(nb_forces[0].getEwaldErrorTolerance() - 5e-4) < 1e-8, "Ewald tol != 5e-4")
    cmm_forces = [f for f in sys_mm.getForces() if isinstance(f, mm.CMMotionRemover)]
    _require(len(cmm_forces) == 1, "Expected 1 CMMotionRemover")
    _require(cmm_forces[0].getFrequency() == 100, "CMMotionRemover frequency != 100")
    _require(_as_traj_list("single_traj") == ["single_traj"], "Single traj normalization failed")
    _require(_as_traj_list(["t1", "t2"]) == ["t1", "t2"], "List traj normalization failed")
    ks = _make_knob_surface(KnobSurface, NonbondedControls, ThermostatControls, OPERATING_POINTS[2])
    _require(ks.nonbonded.pme_order == 3, "pme_order != 3")
    _require(tuple(ks.nonbonded.pme_grid_dims or ()) == (54, 54, 54), "pme_grid_dims != (54, 54, 54)")
    _require(abs(float(ks.nonbonded.cutoff_angstrom) - 7.0) < 1e-6, "cutoff_angstrom != 7.0")
    _require(ks.nonbonded.dispersion_correction is False, "dispersion_correction should be False")
    _require(ks.thermostat.cmm_frequency == 100, "cmm_frequency should be 100")
    med_chk, iqr_chk = _median_iqr([1.0, 2.0, 5.0])
    _require(abs(med_chk - 2.0) < 1e-9 and abs(iqr_chk - 2.0) < 1e-9, f"Bad median/iqr: {med_chk}, {iqr_chk}")
    _agg_chk = _ns_per_day(0.1, dt_fs=2.0)
    _rep_chk = _ns_per_day(0.1 * 64.0, dt_fs=2.0)
    _require(abs(_agg_chk - 1728.0) < 1e-6, f"Bad agg ns/day: {_agg_chk}")
    _require(abs(_rep_chk * 64.0 - _agg_chk) < 1e-6, f"Bad per-rep ns/day: {_rep_chk}")
    _ = (EnsemblePlan, jnp_mod.zeros((1,), dtype=jnp_mod.float32))
    git_sha, git_dirty = resolve_git_provenance(ROOT)
    return {
        "schema_version": "lever4_ensemble_nve_mps_v1",
        "cpu_smoke": True,
        "gpu_tag": "cpu_smoke",
        "device_kind": getattr(jax_mod.devices()[0], "device_kind", "cpu"),
        "parts_requested": "cpu_smoke",
        "n_real_atoms": n_real,
        "n_solute_constraints": n_solute_cons,
        "n_water_constraints": n_water_cons,
        "n_total_constraints": n_total_cons,
        "n_dof": n_dof_prolix,
        "operating_points": [op["name"] for op in OPERATING_POINTS],
        "prolix_ffi_nonbonded": os.environ.get("PROLIX_FFI_NONBONDED", "0"),
        "prolix_ffi_spme": os.environ.get("PROLIX_FFI_SPME", "0"),
        "tile_sort_order": os.environ.get("PROLIX_TILE_SORT_ORDER", "auto"),
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "openmm_platform": "CPU",
        "all_finite": True,
        "total_wall_s": 0.1,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-tag", required=True)
    parser.add_argument("--parts", default="ensemble,mps")
    parser.add_argument("--batch-sizes", default="1,4,8,16,32,64")
    parser.add_argument("--n-warmup", type=int, default=40)
    parser.add_argument("--n-steps", type=int, default=500)
    parser.add_argument("--n-trials", type=int, default=3)
    parser.add_argument("--ready-timeout-s", type=float, default=120.0)
    parser.add_argument("--nl-update-every", type=int, default=20)
    parser.add_argument("--nve-steps", type=int, default=5000)
    parser.add_argument("--nve-sample-every", type=int, default=50)
    parser.add_argument("--nve-warmup", type=int, default=200)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpu-smoke", action="store_true")
    parser.add_argument(
        "--include-fltflt",
        action="store_true",
        help="Include PROLIX_BAOAB_ACCUMULATOR=fltflt A/B (slow XLA/Triton compile).",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    if args.cpu_smoke:
        payload = _run_cpu_smoke()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"CPU smoke passed -> {args.out}")
        return

    parts = {p.strip().lower() for p in args.parts.split(",") if p.strip()}
    batch_sizes = tuple(int(x.strip()) for x in args.batch_sizes.split(",") if x.strip())

    # 1. Run OpenMM CUDA + MPS BEFORE JAX initializes CUDA so MPS sees 100% free GPU VRAM.
    mps_res = None
    if "mps" in parts:
        print("=== [Part MPS] OpenMM CUDA (B=1) + CUDA MPS Replicas ===")
        mps_res = run_mps_benchmark(
            batch_sizes=batch_sizes,
            n_warmup=args.n_warmup,
            n_steps=args.n_steps,
            n_trials=args.n_trials,
            ready_timeout_s=args.ready_timeout_s,
            cpu_smoke=False,
        )

    (
        jax_mod,
        jnp_mod,
        EnsemblePlan,
        KnobSurface,
        NonbondedControls,
        ThermostatControls,
        bun_f32,
        bun_f64,
        clear_caches,
    ) = _init_jax_and_dhfr_bundle()
    n_solute_cons = int(bun_f32.n_constraints)
    n_water_cons = 3 * int(bun_f32.n_waters)
    n_total_cons = n_water_cons + n_solute_cons
    n_dof = 3 * int(bun_f32.n_atoms) - n_total_cons - 3
    if mps_res is not None:
        _require(
            int(mps_res["n_constraints"]) == n_total_cons and int(mps_res["n_dof"]) == n_dof,
            f"OpenMM vs Prolix constraint/DOF mismatch: OpenMM=({mps_res['n_constraints']}, {mps_res['n_dof']}) "
            f"vs Prolix=({n_total_cons}, {n_dof})",
        )
    dev_kind = getattr(jax_mod.devices()[0], "device_kind", str(jax_mod.devices()[0]))

    ensemble_res = None
    if "ensemble" in parts:
        print(f"=== [Part Ensemble] Prolix EnsemblePlan FFI+C2OSpline<3> on {dev_kind} ===")
        ensemble_res = run_ensemble_benchmark(
            jax_mod,
            jnp_mod,
            EnsemblePlan,
            KnobSurface,
            NonbondedControls,
            ThermostatControls,
            bun_f32,
            bun_f64,
            clear_caches,
            batch_sizes=batch_sizes,
            n_warmup=args.n_warmup,
            n_steps=args.n_steps,
            n_trials=args.n_trials,
            nl_update_every=args.nl_update_every,
            include_fltflt=args.include_fltflt,
        )

    nve_res = None
    if "nve" in parts:
        print(f"=== [Part NVE] Force Parity + 5000-Step NVE Conservation on {dev_kind} ===")
        nve_res = run_nve_and_force_gate(
            jax_mod,
            jnp_mod,
            EnsemblePlan,
            KnobSurface,
            NonbondedControls,
            ThermostatControls,
            bun_f64,
            clear_caches,
            nve_steps=args.nve_steps,
            nve_sample_every=args.nve_sample_every,
            nve_warmup=args.nve_warmup,
            cpu_smoke=False,
        )

    total_wall_s = float(time.perf_counter() - t_start)
    git_sha, git_dirty = resolve_git_provenance(ROOT)
    payload: dict[str, Any] = {
        "schema_version": "lever4_ensemble_nve_mps_v1",
        "cpu_smoke": False,
        "gpu_tag": args.gpu_tag,
        "device_kind": dev_kind,
        "jax_version": jax_mod.__version__,
        "parts_requested": args.parts,
        "batch_sizes": list(batch_sizes),
        "n_steps": int(args.n_steps),
        "n_trials": int(args.n_trials),
        "n_real_atoms": int(bun_f32.n_atoms),
        "n_solute_constraints": n_solute_cons,
        "n_water_constraints": n_water_cons,
        "n_total_constraints": n_total_cons,
        "n_dof": n_dof,
        "prolix_ffi_nonbonded": os.environ.get("PROLIX_FFI_NONBONDED", "0"),
        "prolix_ffi_spme": os.environ.get("PROLIX_FFI_SPME", "0"),
        "tile_sort_order": os.environ.get("PROLIX_TILE_SORT_ORDER", "auto"),
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "total_wall_s": total_wall_s,
        "mps": mps_res,
        "ensemble": ensemble_res,
        "nve": nve_res,
    }
    payload["openmm_platform"] = resolve_openmm_platform_name(payload, cpu_smoke=False)
    payload["all_finite"] = all_floats_finite(
        {"mps": mps_res, "ensemble": ensemble_res, "nve": nve_res}
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"=== Saved {args.out} ({total_wall_s:.1f}s) ===")


if __name__ == "__main__":
    main()
