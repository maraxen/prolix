"""Focused Track C1 tests: compound PTX fltflt compile reduction, hybrid NVE drift fix, and compiler params."""

from __future__ import annotations

import ast
import inspect
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import prolix.export
from prolix.export import resolve_pallas_compiler_params
from prolix.physics import fltflt_pallas as ff_mod
from prolix.physics import settle
from prolix.physics.fltflt_pallas import (
    FltFlt,
    fast_two_sum,
    ff_add,
    ff_add_f32,
    ff_fma,
    ff_from_float64,
    ff_mul,
    ff_mul_f32,
    ff_sq,
    ff_sub,
    ff_sub_f32,
    ff_to_float64,
    fltflt_triton_asm_context,
    should_use_triton_asm,
    two_prod_fma,
    two_sum,
)


def _count_jaxpr_ops(jaxpr: jax.core.Jaxpr) -> tuple[int, int, list[str]]:
    """Recursively count total jaxpr equations and elementwise_inline_asm ops."""
    n_eqns = 0
    n_asm = 0
    asm_blocks: list[str] = []
    for eq in jaxpr.eqns:
        n_eqns += 1
        if "inline_asm" in eq.primitive.name:
            n_asm += 1
            asm_str = eq.params.get("asm")
            if isinstance(asm_str, str):
                asm_blocks.append(asm_str)
        for p in eq.params.values():
            if hasattr(p, "jaxpr"):
                dn, da, blocks = _count_jaxpr_ops(p.jaxpr)
                n_eqns += dn
                n_asm += da
                asm_blocks.extend(blocks)
            elif isinstance(p, tuple):
                for item in p:
                    if hasattr(item, "jaxpr"):
                        dn, da, blocks = _count_jaxpr_ops(item.jaxpr)
                        n_eqns += dn
                        n_asm += da
                        asm_blocks.extend(blocks)
    return n_eqns, n_asm, asm_blocks


def test_c1_fltflt_compound_ptx_inline_asm_count_and_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify compound multi-output PTX asm slashes inline_asm count by >30x with valid PTX."""
    def _always_asm(*_args: object, **_kwargs: object) -> bool:
        return True

    monkeypatch.setattr(ff_mod, "should_use_triton_asm", _always_asm)
    monkeypatch.setattr(settle, "should_use_triton_asm", _always_asm)

    z = jnp.zeros((32,), dtype=jnp.float32)
    ff = FltFlt(z, z)
    v3 = (ff, ff, ff)
    box = (jnp.float32(62.0), jnp.float32(62.0), jnp.float32(62.0))

    # Each primitive lowers to exactly 1 elementwise_inline_asm op
    for fn, args in (
        (two_sum, (z, z)),
        (fast_two_sum, (z, z)),
        (two_prod_fma, (z, z)),
        (ff_add_f32, (ff, z)),
        (ff_sub_f32, (ff, z)),
        (ff_add, (ff, ff)),
        (ff_sub, (ff, ff)),
        (ff_mul_f32, (ff, z)),
        (ff_mul, (ff, ff)),
        (ff_sq, (ff,)),
        (ff_fma, (ff, ff, ff)),
    ):
        cj = jax.make_jaxpr(fn)(*args)
        _, n_asm, blocks = _count_jaxpr_ops(cj.jaxpr)
        assert n_asm == 1, f"{fn.__name__} emitted {n_asm} inline_asm ops, expected 1"
        asm = blocks[0]
        assert ".ftz" not in asm
        assert asm.count("{") == asm.count("}")
        # Verify no input ($2+) is read after writing output $0 or $1 (early-clobber safety)
        stmts = [s.strip() for s in asm.split(";") if s.strip()]
        wrote_out = False
        for stmt in stmts:
            if wrote_out:
                # After writing $0/$1, only read local regs (not input operands $2..$9)
                rhs = stmt.split(",", 1)[1] if "," in stmt else ""
                assert not re.search(r"\$[2-9]", rhs), f"Early-clobber risk in {fn.__name__}: {stmt}"
            if re.search(r"\$[01]\b", stmt.split(",", 1)[0]):
                wrote_out = True

    # Full local-frame settle water pipeline (previously ~30,500 eqns / ~16,500 inline_asm)
    def _water_local_step(r0_O, r0_H1, r0_H2, p0_O, p0_H1, p0_H2, bx):
        q0_H1 = settle._min_image_ff(
            ff_sub(r0_H1[0], r0_O[0]), ff_sub(r0_H1[1], r0_O[1]), ff_sub(r0_H1[2], r0_O[2]), bx
        )
        q0_H2 = settle._min_image_ff(
            ff_sub(r0_H2[0], r0_O[0]), ff_sub(r0_H2[1], r0_O[1]), ff_sub(r0_H2[2], r0_O[2]), bx
        )
        q0_O = (ff, ff, ff)
        q1_O, q1_H1, q1_H2 = settle._settle_water_fltflt_vec3(
            q0_O, q0_H1, q0_H2, q0_O, q0_H1, q0_H2, 0.9572, 1.5139, 15.9994, 1.008, None, False
        )
        pm_O, pm_H1, pm_H2 = settle._r_step_and_am_fltflt_vec3(
            q0_O, q0_H1, q0_H2, q1_O, q1_H1, q1_H2, p0_O, p0_H1, p0_H2,
            z + 15.9994, z + 1.008, z + 1.008, jnp.float32(0.01), 15.9994, 1.008, None, False,
        )
        q2_O, q2_H1, q2_H2 = settle._settle_water_fltflt_vec3(
            q1_O, q1_H1, q1_H2, q1_O, q1_H1, q1_H2, 0.9572, 1.5139, 15.9994, 1.008, None, False
        )
        pf_O, pf_H1, pf_H2 = settle._r_step_and_am_fltflt_vec3(
            q1_O, q1_H1, q1_H2, q2_O, q2_H1, q2_H2, pm_O, pm_H1, pm_H2,
            z + 15.9994, z + 1.008, z + 1.008, jnp.float32(0.01), 15.9994, 1.008, None, False,
        )
        rw = settle._wrap_ff(ff_add(r0_O[0], q2_O[0]), ff_add(r0_O[1], q2_O[1]), ff_add(r0_O[2], q2_O[2]), bx)
        return rw, pf_O, pf_H1, pf_H2

    cj_step = jax.make_jaxpr(_water_local_step)(v3, v3, v3, v3, v3, v3, box)
    n_eqns, n_asm, _ = _count_jaxpr_ops(cj_step.jaxpr)
    assert n_asm < 450, f"Expected <450 compound inline_asm ops (was ~16,500), got {n_asm}"
    assert n_eqns < 2500, f"Expected <2500 eqns (was ~30,500), got {n_eqns}"


def test_c1_fltflt_sq_and_nearest_int_quot_accuracy() -> None:
    """Verify ff_sq and simplified _nearest_int_quot_ff match float64 to ~48 bits."""
    with jax.enable_x64(True):
        rng = np.random.default_rng(11)
        vals = rng.uniform(-100.0, 100.0, size=(64,))
        x_ff = ff_from_float64(jnp.asarray(vals, dtype=jnp.float64))
        sq_got = np.asarray(ff_to_float64(ff_sq(x_ff)))
        sq_ref = vals * vals
        np.testing.assert_allclose(sq_got, sq_ref, rtol=1e-13, atol=1e-13)

        # Boundary checks near +/- 0.5 * L for _nearest_int_quot_ff
        L = jnp.full((8,), 62.0, dtype=jnp.float32)
        d_f64 = jnp.asarray(
            [0.0, 30.999999, 31.000001, -30.999999, -31.000001, 61.9999, -62.0001, 93.1],
            dtype=jnp.float64,
        )
        d_ff = ff_from_float64(d_f64)
        got_n = np.asarray(settle._nearest_int_quot_ff(d_ff, L), dtype=np.float64)
        ref_n = np.rint(np.asarray(d_f64) / 62.0)
        np.testing.assert_array_equal(got_n, ref_n)


def test_c1_hybrid_settle_and_rattle_precision() -> None:
    """Verify rank-1 P2+N SETTLE projector, 3-pass SHAKE polish, and delta-form RATTLE velocity."""
    with jax.enable_x64(True):
        rng = np.random.default_rng(42)
        W = 32
        r_OH, r_HH = 0.9572, 1.5139
        mO, mH = 15.9994, 1.008

        # 1. Horn-SETTLE hybrid matches full float64 to < 1e-12 A (was ~1.25e-7 A)
        o0 = tuple(jnp.asarray(rng.normal(0.0, 1.0, W), dtype=jnp.float64) for _ in range(3))
        h10 = tuple(o0[a] + jnp.asarray(rng.normal(0.0, 1.0, W), dtype=jnp.float64) for a in range(3))
        h20 = tuple(o0[a] + jnp.asarray(rng.normal(0.0, 1.0, W), dtype=jnp.float64) for a in range(3))
        cO_ref, c1_ref, c2_ref = settle._settle_water_vec3(
            o0, h10, h20, o0, h10, h20, r_OH, r_HH, mO, mH, None, False, use_f32_math=False
        )
        cO_hyb, c1_hyb, c2_hyb = settle._settle_water_vec3(
            o0, h10, h20, o0, h10, h20, r_OH, r_HH, mO, mH, None, False, use_f32_math=True
        )
        max_settle_err = max(
            float(jnp.max(jnp.abs(a - b)))
            for x, y in ((cO_hyb, cO_ref), (c1_hyb, c1_ref), (c2_hyb, c2_ref))
            for a, b in zip(x, y, strict=True)
        )
        assert max_settle_err < 1e-12, f"SETTLE hybrid error too large: {max_settle_err:.3e}"

        # 2. Coupled tetrahedral CH3 SHAKE (n_f64_polish=3) + delta-form RATTLE velocity
        d0 = 1.09
        dirs = np.array([[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0]], dtype=np.float64)
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        rX = (jnp.array([10.123456789]), jnp.array([20.987654321]), jnp.array([30.555555555]))
        rH = [tuple(rX[a] + d0 * dirs[k, a] for a in range(3)) for k in range(3)] + [rX]
        ab0 = [tuple(rH[k][a] - rX[a] for a in range(3)) for k in range(4)]
        rXu = tuple(rX[a] + rng.normal(0.0, 0.01) for a in range(3))
        rHu = [tuple(rH[k][a] + rng.normal(0.0, 0.03) for a in range(3)) for k in range(4)]
        imX = jnp.array([1.0 / 12.011])
        imH = [jnp.array([1.0 / 1.008]) for _ in range(4)]
        dsq = [jnp.array([d0 * d0]) for _ in range(4)]
        vs = [jnp.array([True]), jnp.array([True]), jnp.array([True]), jnp.array([False])]

        cX, cH = settle._rattle_shake_cluster_vec3(
            rXu, rHu, ab0, imX, imH, dsq, vs, n_iters=8, use_f32_math=True, n_f64_polish=3
        )
        bond_errs = [
            abs(float(np.sqrt(sum((cH[k][a] - cX[a]) ** 2 for a in range(3))[0]) - d0))
            for k in range(3)
        ]
        assert max(bond_errs) < 1e-13, f"CH3 SHAKE polish=3 bond error too large: {max(bond_errs):.3e}"

        pX = (
            jnp.array([1.234567890123456]),
            jnp.array([-2.345678901234567]),
            jnp.array([0.987654321098765]),
        )
        pH = [
            (
                jnp.array([0.123456789012345 * (k + 1)]),
                jnp.array([0.234567890123456 * (k + 1)]),
                jnp.array([-0.345678901234567 * (k + 1)]),
            )
            for k in range(4)
        ]
        pX_ref, pH_ref = settle._rattle_vel_cluster_vec3(
            pX, pH, ab0, imX, imH, vs, n_iters=14, use_f32_math=False, n_f64_polish=0
        )
        pX_hyb, pH_hyb = settle._rattle_vel_cluster_vec3(
            pX, pH, ab0, imX, imH, vs, n_iters=8, use_f32_math=True, n_f64_polish=3
        )
        max_dp = max(abs(float(pX_hyb[a][0] - pX_ref[a][0])) for a in range(3))
        max_vres = max(
            abs(float(sum(((pH_hyb[k][a] * imH[k] - pX_hyb[a] * imX) * ab0[k][a])[0] for a in range(3))))
            for k in range(3)
        )
        assert max_dp < 1e-12, f"RATTLE vel delta-form lost tangential precision: max_dp={max_dp:.3e}"
        assert max_vres < 1e-12, f"RATTLE vel residual too large: {max_vres:.3e}"


def test_c1_nve_pbc_fltflt_and_f64_parity() -> None:
    """Verify fltflt local-frame unwrap matches f64 across PBC-straddling waters under NVE (gamma=0)."""
    with jax.enable_x64(True):
        r_OH, r_HH = 0.9572, 1.5139
        mO, mH = 15.9994, 1.008
        m_tot = mO + 2.0 * mH
        dist_oh_mid = float(np.sqrt(r_OH * r_OH - (0.5 * r_HH) ** 2))
        bO_y = 2.0 * mH * dist_oh_mid / m_tot
        bH_y = -mO * dist_oh_mid / m_tot
        bH_x = 0.5 * r_HH

        box = jnp.asarray([20.0, 20.0, 20.0], dtype=jnp.float64)
        # Water 0 straddles x=0/20 PBC boundary; Water 1 sits in box interior
        pos_np = np.array(
            [
                [19.85, 10.0, 10.0],
                [(19.85 + bH_x) % 20.0, 10.0 + (bH_y - bO_y), 10.0],
                [(19.85 - bH_x) % 20.0, 10.0 + (bH_y - bO_y), 10.0],
                [5.0, 5.0, 5.0],
                [5.0 + bH_x, 5.0 + (bH_y - bO_y), 5.0],
                [5.0 - bH_x, 5.0 + (bH_y - bO_y), 5.0],
            ],
            dtype=np.float64,
        )
        masses = jnp.asarray([mO, mH, mH, mO, mH, mH], dtype=jnp.float64)
        mom_np = np.array(
            [
                [0.4, -0.2, 0.1],
                [0.05, 0.02, -0.01],
                [0.05, -0.02, 0.01],
                [-0.3, 0.25, -0.15],
                [-0.02, 0.03, -0.01],
                [-0.02, -0.01, 0.02],
            ],
            dtype=np.float64,
        )
        frc_f32 = jnp.zeros((6, 3), dtype=jnp.float32)
        wi = jnp.asarray([[0, 1, 2], [3, 4, 5]], dtype=jnp.int32)
        wm = jnp.asarray([1, 1], dtype=jnp.int32)
        key = jax.random.key(0)
        dt_akma = jnp.float64(1.0 / 48.88821291839)

        pos_f64, mom_f64, _ = settle.pallas_baoab_pre_force(
            jnp.asarray(pos_np),
            jnp.asarray(mom_np),
            frc_f32,
            masses,
            key,
            wi,
            wm,
            box=box,
            dt=dt_akma,
            kT=jnp.float64(0.0),
            gamma=0.0,
            interpret=True,
            accumulator_mode="f64",
        )
        pos_ff, mom_ff, _ = settle.pallas_baoab_pre_force(
            jnp.asarray(pos_np),
            jnp.asarray(mom_np),
            frc_f32,
            masses,
            key,
            wi,
            wm,
            box=box,
            dt=dt_akma,
            kT=jnp.float64(0.0),
            gamma=0.0,
            interpret=True,
            accumulator_mode="fltflt",
        )
        # Compare minimum-image positions (tolerance accounts for ~48-bit FltFlt vs 53-bit f64)
        dp = np.asarray(pos_ff) - np.asarray(pos_f64)
        dp -= 20.0 * np.rint(dp / 20.0)
        assert float(np.max(np.abs(dp))) < 1e-6, f"PBC fltflt vs f64 pos mismatch: {np.max(np.abs(dp)):.3e}"
        dm = np.asarray(mom_ff) - np.asarray(mom_f64)
        assert float(np.max(np.abs(dm))) < 1e-5, f"PBC fltflt vs f64 mom mismatch: {np.max(np.abs(dm)):.3e}"


def test_c1_compiler_params_and_export_guardrails() -> None:
    """Verify settle_integrator uses num_warps=2, num_stages=1 and Blackwell/export guardrails hold."""
    for gpu_name, cc in (("NVIDIA L40S", 8.9), ("NVIDIA H100", 9.0), ("NVIDIA B200", 10.0), ("RTX 5090", 12.0)):
        cp_settle = resolve_pallas_compiler_params(
            "settle_integrator", grid_blocks=1024, device_kind=gpu_name, compute_capability=cc
        )
        assert cp_settle.num_warps == 2
        assert cp_settle.num_stages == 1
        cp_mk = resolve_pallas_compiler_params(
            "megakernel", grid_blocks=1024, device_kind=gpu_name, compute_capability=cc
        )
        assert cp_mk.num_warps == 4
        assert cp_mk.num_stages == 1

    # Export guardrail: zero Triton/inline_asm inside export_context()
    with prolix.export.export_context(), fltflt_triton_asm_context(True):
        assert not should_use_triton_asm()
        a = FltFlt(jnp.ones((8,), jnp.float32), jnp.zeros((8,), jnp.float32))
        b = FltFlt(jnp.full((8,), 2.0, jnp.float32), jnp.zeros((8,), jnp.float32))
        hlo_txt = jax.jit(lambda x, y: ff_add(ff_mul(x, y), ff_sq(x))).lower(a, b).as_text()
        for forbidden in ("triton", "inline_asm", "pallas"):
            assert forbidden not in hlo_txt.lower()

    # AST safety on fltflt_pallas: zero ast.Pow
    tree = ast.parse(inspect.getsource(ff_mod))
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.Pow)]
