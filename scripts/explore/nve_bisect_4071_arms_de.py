# ruff: noqa: T201
"""Follow-up NVE bisection (Arms D & E) for debt #4071.

Job 33487383 (Arms A/B/C) ruled out both `PROLIX_BAOAB_F64_INTERNAL=0` and
FFI vs Pallas: all three arms drained -0.080 to -0.115 kcal/(mol*ns*dof)
across every operating point (including `9a_ewald_60`).

This script runs two orthogonal diagnostics on the same DHFR fixture once
Engaging reconnects:
  - Arm D (`--arm dt`): compares NVE drift at `dt=0.5 fs` (10,000 steps = 5 ps)
    vs `dt=1.0 fs` (5,000 steps = 5 ps) on `7a_ord4_64` and `9a_ewald_60`.
      * Drift shrinks ~4x (dt^2) or ~16x (dt^4) => integrator / SETTLE / RATTLE
        discretization error.
      * Drift is invariant to dt => float32 force/position quantization or a
        non-conservative force term in `_eval_morton_forces`.
  - Arm E (`--arm f64_grad`): compares `float32` Morton forces against pure-JAX
    `float64` `-grad(E)` on the identical initial configuration (`9a_ewald_60`).

Invoke via `bth run` on Engaging (never raw `uv run python`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


_OP_KEYS: dict[str, str] = {"7a_ord4_64": "7a", "9a_ewald_60": "9a"}

# Every flat result field the sidecar reads. Fields that do not apply to an arm stay null, so a
# single [result_schema] serves both `--arm dt` and `--arm f64_grad` invocations.
_ARM_KEYS: tuple[str, ...] = (
    "drift_dt1_7a",
    "drift_dt05_7a",
    "r_7a",
    "drift_dt1_9a",
    "drift_dt05_9a",
    "r_9a",
    "e_morton_kcal_mol",
    "e_f64_kcal_mol",
    "force_rmse_kcal_mol_a",
    "force_max_abs_kcal_mol_a",
    "force_rel_l2",
    "force_rel_rms_9a",
    "e_rel_diff",
    "nb_k",
    "sign_dt1_7a",
    "sign_dt05_7a",
    "sign_dt1_9a",
    "sign_dt05_9a",
)

# Capacity of the reference neighbor list (columns per atom). Exceeding it raises; it never truncates.
NB_MAX_K = 1024
# Arm E guard: |E_morton - E_f64| / |E_f64| above this means a term is missing or mismatched.
ENERGY_REL_GUARD = 1.0e-3


def _finite_or_none(x: float) -> float | None:
    v = float(x)
    return v if np.isfinite(v) else None


def _sign_str(x: float | None) -> str | None:
    if x is None or not np.isfinite(x):
        return None
    return "+" if x > 0.0 else ("-" if x < 0.0 else "0")


def _full_neighbor_list_pbc(bun: Any, pos: np.ndarray, *, cutoff: float, max_k: int) -> np.ndarray:
    """Full (N, K) neighbor list for an orthorhombic box, padding sentinel N.

    Row i holds every real atom j != i with minimum-image distance < cutoff, plus every atom
    excluded from i in the bundle's exclusion pair list. Exact K (no truncation). Raises if K > max_k.
    """
    N = int(pos.shape[0])
    box = np.diag(np.asarray(bun.box, dtype=np.float64))
    am = np.asarray(bun.atom_mask, dtype=bool)
    real = np.flatnonzero(am)
    excl = np.asarray(bun.excl_indices)[np.asarray(bun.excl_mask, dtype=bool)]
    excl_sets: list[set[int]] = [set() for _ in range(N)]
    for i_raw, j_raw in excl:
        i, j = int(i_raw), int(j_raw)
        if i != j and 0 <= i < N and 0 <= j < N and am[i] and am[j]:
            excl_sets[i].add(j)
            excl_sets[j].add(i)
    cutoff2 = float(cutoff) * float(cutoff)
    pos_real = pos[real]
    rows_out: list[list[int]] = [[] for _ in range(N)]
    chunk = 512
    for s in range(0, N, chunk):
        rows = np.arange(s, min(N, s + chunk))
        rows = rows[am[rows]]
        if rows.size == 0:
            continue
        dr = pos[rows][:, None, :] - pos_real[None, :, :]
        dr -= box * np.round(dr / box)
        hit = np.sum(dr * dr, axis=-1) < cutoff2
        for k, i in enumerate(rows):
            js = set(real[hit[k]].tolist()) | excl_sets[int(i)]
            js.discard(int(i))
            rows_out[int(i)] = sorted(js)
    k_max = max((len(r) for r in rows_out), default=0)
    if k_max > max_k:
        raise RuntimeError(f"neighbor list needs K={k_max} > capacity {max_k}; raise NB_MAX_K")
    nbr = np.full((N, max(k_max, 1)), N, dtype=np.int32)
    for i, js in enumerate(rows_out):
        if js:
            nbr[i, : len(js)] = np.asarray(js, dtype=np.int32)
    return nbr


def _git_sha() -> str:
    import subprocess

    try:
        proc = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        return proc.stdout.strip()
    except Exception:
        return "unknown"


def _run_morton_nve_with_dt(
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
    dt_fs: float,
    n_steps: int,
    sample_every: int,
    n_warmup: int,
) -> dict[str, Any]:
    """Run Morton SoA NVE loop parameterized by arbitrary `dt_fs`."""
    from scripts.benchmarks.bench_lever4_ensemble_nve_and_mps import _make_knob_surface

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
        [bun_f64],
        integration_prefix=None,
        gamma=0.0,
        nl_update_every=min(20, sample_every),
        nb_cfg=None,
    )
    eval_f = entry["eval_morton_forces"]
    N = int(entry["N"])
    n_real = int(entry["n_reals"][0])
    n_act = int(entry["n_act"])
    n_act_pad = int(entry["n_act_pad"])
    pad_tail = n_act_pad - n_act
    w_roh, w_rhh, w_mo, w_mh = entry["water_settle_params"]
    dt_akma = float(dt_fs / AKMA_TIME_UNIT_FS)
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
    host_min_box = float(np.min(np.asarray(box_b[0], dtype=np.float64)))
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
                    # Match the runner's rebuild (ensemble_plan.py ~2263-2267): cutoff_elec equals
                    # cutoff here, split/predictive are the PallasControls defaults (knob_surface.py:154-155),
                    # and atom_skin_class is always the SoA plan array, never None.
                    cutoff_elec=float(op["cutoff"]),
                    split_coulomb_only_tiles=False,
                    predictive_skin=False,
                    atom_skin_class=soa_plan.get("atom_skin_class"),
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

    for _ in range(max(1, n_warmup // sample_every)):
        px, py, pz, mx, my, mz, fx_m, fy_m, fz_m, tp_c, pe_c, n_reb = _step_sample_chunk(
            px, py, pz, mx, my, mz, fx_m, fy_m, fz_m, tp_c, n_reb
        )

    n_reb = jnp_mod.int32(0)
    masses_real = np.asarray(bun_f64.masses[:n_real], dtype=np.float64)
    n_samples = max(4, n_steps // sample_every)
    etot_list: list[float] = []
    pe_list: list[float] = []
    t_ns: list[float] = []
    for k in range(n_samples + 1):
        pe_val = float(pe_c[0])
        mom_np = np.stack([np.asarray(mx), np.asarray(my), np.asarray(mz)], axis=-1)[:n_real].astype(np.float64)
        ke_val = float(0.5 * np.sum((mom_np * mom_np) / masses_real[:, None]))
        pe_list.append(pe_val)
        etot_list.append(pe_val + ke_val)
        t_ns.append(k * sample_every * dt_fs * 1.0e-6)
        if k < n_samples:
            px, py, pz, mx, my, mz, fx_m, fy_m, fz_m, tp_c, pe_c, n_reb = _step_sample_chunk(
                px, py, pz, mx, my, mz, fx_m, fy_m, fz_m, tp_c, n_reb
            )

    etot_arr = np.asarray(etot_list, dtype=np.float64)
    pe_arr = np.asarray(pe_list, dtype=np.float64)
    n_dof = 3 * n_real - 3 * n_waters_real - n_solute_cons - 3
    per_dof = (etot_arr - etot_arr[0]) / float(max(n_dof, 1))
    return {
        "op": op["name"],
        "dt_fs": float(dt_fs),
        "n_steps": int(n_samples * sample_every),
        "n_dof": int(n_dof),
        "n_nl_rebuilds": int(n_reb),
        "drift_kcal_mol_ns_dof": float(np.polyfit(np.asarray(t_ns), per_dof, 1)[0]),
        "max_abs_dev_kcal_mol_dof": float(np.max(np.abs(per_dof))),
        "etot_to_pe_std_ratio": float(np.std(etot_arr) / max(float(np.std(pe_arr)), 1.0e-12)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("dt", "f64_grad"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ps", type=float, default=5.0)
    args = parser.parse_args()

    t0 = time.perf_counter()
    from scripts.benchmarks.bench_lever4_ensemble_nve_and_mps import (
        OPERATING_POINTS,
        _eval_ensemble_forces_morton,
        _init_jax_and_dhfr_bundle,
    )

    (
        jax_mod,
        jnp_mod,
        EnsemblePlan,
        KnobSurface,
        NonbondedControls,
        ThermostatControls,
        _bun_f32,
        bun_f64,
        clear_caches,
    ) = _init_jax_and_dhfr_bundle()

    ops_by_name = {op["name"]: op for op in OPERATING_POINTS}
    target_ops = [ops_by_name["7a_ord4_64"], ops_by_name["9a_ewald_60"]]
    out: dict[str, Any] = {
        "schema_version": "nve_bisect_4071_arms_de_v1",
        "git_sha": _git_sha(),
        "arm": args.arm,
        "ps": float(args.ps),
        "prolix_ffi_nonbonded": os.environ.get("PROLIX_FFI_NONBONDED", "0"),
        "prolix_ffi_spme": os.environ.get("PROLIX_FFI_SPME", "0"),
        "prolix_baoab_f64_internal": os.environ.get("PROLIX_BAOAB_F64_INTERNAL", "0"),
    }
    for key in _ARM_KEYS:
        out[key] = None
    out["rows"] = []

    if args.arm == "dt":
        n_real = int(bun_f64.n_atoms)
        rng = np.random.default_rng(42)
        masses = np.asarray(bun_f64.masses[:n_real], dtype=np.float64)
        # Approximate 300 K Maxwell-Boltzmann momenta (kT ~ 0.596 kcal/mol in AKMA).
        init_mom = rng.normal(0.0, 1.0, size=(n_real, 3)) * np.sqrt(0.596 * masses[:, None])
        rows = []
        for op in target_ops:
            for dt_fs in (1.0, 0.5):
                clear_caches(clear_jax=True)
                n_steps = round((args.ps * 1000.0) / dt_fs)
                sample_every = round(100.0 / dt_fs)
                row = _run_morton_nve_with_dt(
                    jax_mod,
                    jnp_mod,
                    EnsemblePlan,
                    KnobSurface,
                    NonbondedControls,
                    ThermostatControls,
                    bun_f64,
                    op,
                    init_mom_akma=init_mom,
                    dt_fs=dt_fs,
                    n_steps=n_steps,
                    sample_every=sample_every,
                    n_warmup=sample_every * 2,
                )
                print(
                    f"[Arm D {op['name']} dt={dt_fs}fs] "
                    f"drift={row['drift_kcal_mol_ns_dof']:.4e} "
                    f"std_ratio={row['etot_to_pe_std_ratio']:.4e} "
                    f"nl_rebuilds={row['n_nl_rebuilds']}",
                    flush=True,
                )
                rows.append(row)
        out["rows"] = rows
        for op_name, key in _OP_KEYS.items():
            by_dt = {round(float(r["dt_fs"]), 6): r for r in rows if r["op"] == op_name}
            d1 = float(by_dt[1.0]["drift_kcal_mol_ns_dof"])
            d05 = float(by_dt[0.5]["drift_kcal_mol_ns_dof"])
            out[f"drift_dt1_{key}"] = _finite_or_none(d1)
            out[f"drift_dt05_{key}"] = _finite_or_none(d05)
            out[f"r_{key}"] = _finite_or_none(abs(d05) / abs(d1)) if d1 != 0.0 else None
            # Signs sit beside r: r uses |drift|, so a sign flip between dt=1.0 and dt=0.5 is otherwise invisible.
            out[f"sign_dt1_{key}"] = _sign_str(d1)
            out[f"sign_dt05_{key}"] = _sign_str(d05)
    else:
        from prolix.api.bundle_md import energy_fn_from_bundle

        op = ops_by_name["9a_ewald_60"]
        clear_caches(clear_jax=True)
        e_morton, f_morton = _eval_ensemble_forces_morton(
            jnp_mod, EnsemblePlan, KnobSurface, NonbondedControls, ThermostatControls, bun_f64, op
        )
        n_real = int(bun_f64.n_atoms)
        # energy_fn_from_bundle takes its cutoff from the bundle and its PME order from the
        # physics-system default (4). Fail loudly if the bundle disagrees with the Morton operating point.
        cutoff_bundle = float(bun_f64.cutoff_distance)
        if abs(cutoff_bundle - float(op["cutoff"])) > 1.0e-6:
            raise RuntimeError(f"bundle cutoff {cutoff_bundle} != operating point cutoff {op['cutoff']}")
        if int(op["order"]) != 4:
            raise RuntimeError(f"energy_fn_from_bundle uses PME order 4; operating point has order {op['order']}")
        # Reference at the same float32-rounded positions the Morton path evaluates.
        pos_ref = jnp_mod.asarray(
            jnp_mod.asarray(bun_f64.positions, dtype=jnp_mod.float32), dtype=jnp_mod.float64
        )
        # Dense N^2 f64 evaluation does not fit (23,558 atoms, ~13 GB per (N,N,3) array), so the
        # reference runs on a full (N,K) neighbor list. The list keeps every pair inside the cutoff
        # and every excluded pair, because the NL kernel applies the -erf exclusion term per listed pair.
        nbr_np = _full_neighbor_list_pbc(
            bun_f64, np.asarray(pos_ref), cutoff=float(op["cutoff"]), max_k=NB_MAX_K
        )
        nbr = jnp_mod.asarray(nbr_np, dtype=jnp_mod.int32)
        out["nb_k"] = int(nbr_np.shape[1])
        # Cutoff comes from the bundle (checked above). PME order is 4. Dispersion is off to match the Morton path.
        e_fn_f64 = energy_fn_from_bundle(
            bun_f64,
            build_dense_exclusions=False,
            use_pallas=False,
            use_pallas_pme=False,
            use_dispersion_correction=False,
            pme_grid_points=int(op["grid"][0]),
        )

        def _energy_nl(p: Any) -> Any:
            return e_fn_f64(p, neighbor=nbr)

        e_f64_j, g_f64_j = jax_mod.value_and_grad(_energy_nl)(pos_ref)
        if g_f64_j.dtype != jnp_mod.float64:
            raise RuntimeError(f"reference gradient dtype is {g_f64_j.dtype}, expected float64")
        e_f64 = float(e_f64_j)
        e_rel = abs(float(e_morton) - e_f64) / max(abs(e_f64), 1.0e-12)
        out["e_rel_diff"] = _finite_or_none(e_rel)
        if not (e_rel <= ENERGY_REL_GUARD):
            # A dropped PME reciprocal term or a mismatched cutoff shows up here before any force number is read.
            raise RuntimeError(
                f"|E_morton - E_f64| / |E_f64| = {e_rel:.3e} exceeds {ENERGY_REL_GUARD:.0e} "
                f"(E_morton={float(e_morton):.6f}, E_f64={e_f64:.6f})"
            )
        f_f64 = -np.asarray(g_f64_j, dtype=np.float64)[:n_real]
        if f_morton.shape[0] < n_real:
            raise RuntimeError(f"Morton forces cover {f_morton.shape[0]} atoms, need {n_real}")
        diff = f_morton[:n_real] - f_f64
        rms_f64 = float(np.sqrt(np.mean(f_f64 * f_f64)))
        rms_diff = float(np.sqrt(np.mean(diff * diff)))
        out["e_morton_kcal_mol"] = float(e_morton)
        out["e_f64_kcal_mol"] = float(e_f64)
        out["force_rmse_kcal_mol_a"] = rms_diff
        out["force_max_abs_kcal_mol_a"] = float(np.max(np.abs(diff)))
        out["force_rel_l2"] = float(np.linalg.norm(diff) / max(float(np.linalg.norm(f_f64)), 1.0e-12))
        # Pre-registered metric: RMS(f32 Morton force - f64 -grad E) / RMS(f64 force).
        out["force_rel_rms_9a"] = _finite_or_none(rms_diff / max(rms_f64, 1.0e-12))
        print(
            f"[Arm E 9a_ewald_60] dE={e_morton - float(e_f64):.6f} "
            f"rmse={rms_diff:.4e} "
            f"max={out['force_max_abs_kcal_mol_a']:.4e} "
            f"rel_rms={out['force_rel_rms_9a']}",
            flush=True,
        )

    if args.arm == "dt":
        required = ("drift_dt1_7a", "drift_dt05_7a", "r_7a", "drift_dt1_9a", "drift_dt05_9a", "r_9a")
    else:
        required = ("e_morton_kcal_mol", "e_f64_kcal_mol", "force_rel_rms_9a")
    out["all_finite"] = bool(all(out.get(k) is not None and np.isfinite(out[k]) for k in required))
    out["wall_s"] = float(time.perf_counter() - t0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.out} ({out['wall_s']:.1f}s)")


if __name__ == "__main__":
    main()
