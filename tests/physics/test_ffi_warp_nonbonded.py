"""Tests for Lever 2 CUDA XLA FFI 1-atom-per-lane warp-shuffle nonbonded kernel."""

from __future__ import annotations

import importlib.util
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from prolix.constants import COULOMB_CONSTANT
from prolix.export import export_context
from prolix.ffi import (
    ELEC_MODE_EWALD,
    FLAG_COMPUTE_ENERGY,
    FLAG_INCLUDE_EXCL_ERF,
    FLAG_UNIT_LAM,
    can_use_ffi_nonbonded,
    ffi_available,
    ffi_enabled,
    ffi_last_error,
    ffi_nonbonded_tile_pairs_fwd,
)
from prolix.ffi.nonbonded import CHUNK_MASK_HAS_EXCL, CHUNK_MASK_HAS_LJ, CHUNK_MASK_QUARTER_BITS
from prolix.physics.pallas_tile_pairs import (
    pallas_bonded_and_tile_pairs_fused,
    pallas_build_morton_tile_pairs_gpu,
    precompute_dedup_excl_edges,
    prepare_fused_bonded_buffers,
)

pytestmark = pytest.mark.fast

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CUSTOM_CALL_RE = re.compile(r"stablehlo\.custom_call\s+@([\w.$\-]+)")
_TARGET_NAME_RE = re.compile(r'call_target_name\s*=\s*"([^"]+)"')
_FORBIDDEN_SUBSTRINGS = (
    "triton",
    "mosaic",
    "pallas",
    "tpu_custom_call",
    "xla.gpu",
    "lapack",
    "cusolver",
    "cublas",
    "cudnn",
)


def _custom_call_targets(text: str) -> set[str]:
    return set(_CUSTOM_CALL_RE.findall(text)) | set(_TARGET_NAME_RE.findall(text))


def _make_tile_pair_fixture(
    *,
    n_atoms: int = 40,
    box_len: float = 30.0,
    seed: int = 42,
    self_tile_only: bool = False,
):
    rng = np.random.default_rng(seed)
    if self_tile_only:
        # Pack all atoms into tile 0 (<= 32 atoms) so all interactions occur on self-tile (0, 0).
        n_atoms = min(n_atoms, 24)
        n_grid = 3
        spacing = 2.9
        pts = []
        for ix in range(n_grid):
            for iy in range(n_grid):
                for iz in range(n_grid):
                    if len(pts) < n_atoms:
                        pts.append(
                            [
                                2.0 + ix * spacing + rng.uniform(-0.15, 0.15),
                                2.0 + iy * spacing + rng.uniform(-0.15, 0.15),
                                2.0 + iz * spacing + rng.uniform(-0.15, 0.15),
                            ]
                        )
    else:
        n_grid = math.ceil(n_atoms ** (1.0 / 3.0))
        spacing = (box_len * 0.72) / max(n_grid, 1)
        pts = []
        for ix in range(n_grid):
            for iy in range(n_grid):
                for iz in range(n_grid):
                    if len(pts) < n_atoms:
                        pts.append(
                            [
                                2.0 + ix * spacing + rng.uniform(-0.2, 0.2),
                                2.0 + iy * spacing + rng.uniform(-0.2, 0.2),
                                2.0 + iz * spacing + rng.uniform(-0.2, 0.2),
                            ]
                        )

    pos = jnp.asarray(np.asarray(pts, dtype=np.float32))
    q_np = rng.uniform(-0.5, 0.5, size=n_atoms).astype(np.float32)
    q_np -= np.mean(q_np)
    q = jnp.asarray(q_np)
    sig = jnp.asarray(rng.uniform(2.6, 3.5, size=n_atoms).astype(np.float32))
    eps = jnp.asarray(rng.uniform(0.05, 0.22, size=n_atoms).astype(np.float32))
    mask = jnp.ones((n_atoms,), dtype=jnp.bool_)
    box = jnp.asarray([box_len, box_len, box_len], dtype=jnp.float32)

    excl_idx = np.full((n_atoms, 4), -1, dtype=np.int32)
    excl_vdw = np.zeros((n_atoms, 4), dtype=np.float32)
    excl_elec = np.zeros((n_atoms, 4), dtype=np.float32)
    for i in range(0, n_atoms - 3, 4):
        excl_idx[i, 0] = i + 1
        excl_idx[i + 1, 0] = i
        excl_idx[i + 1, 1] = i + 2
        excl_idx[i + 2, 0] = i + 1
        excl_idx[i, 1] = i + 3
        excl_vdw[i, 1] = 0.5
        excl_elec[i, 1] = 1.0 / 1.2
        excl_idx[i + 3, 0] = i
        excl_vdw[i + 3, 0] = 0.5
        excl_elec[i + 3, 0] = 1.0 / 1.2

    dedup = precompute_dedup_excl_edges(excl_idx, excl_vdw, excl_elec, n_atoms)
    n_act_blocks = max(1, (n_atoms + 31) // 32)
    max_pairs = max(16, n_act_blocks * n_act_blocks)
    tp_state = pallas_build_morton_tile_pairs_gpu(
        pos,
        q,
        sig,
        eps,
        mask,
        box,
        dedup,
        n_act=n_atoms,
        max_pairs=max_pairs,
        cutoff=9.0,
        skin=2.0,
    )
    n_act_pad = n_act_blocks * 32
    pos_pad = np.pad(np.asarray(pos, dtype=np.float32), ((0, n_act_pad - n_atoms), (0, 0)))
    pos_m = jnp.take_along_axis(
        jnp.asarray(pos_pad[None, ...], dtype=jnp.float32),
        tp_state.perm[:, :, None],
        axis=1,
    )
    bonded = prepare_fused_bonded_buffers(1)
    return pos_m, tp_state, box, bonded


def test_ffi_leaf_has_zero_prolix_imports():
    """prolix.ffi must remain a strict zero-prolix-dependency leaf module."""
    script_path = _REPO_ROOT / "scripts" / "ci" / "import_graph.py"
    spec = importlib.util.spec_from_file_location("prolix_import_graph_test", script_path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    graph = mod.build(_REPO_ROOT / "src" / "prolix")
    assert graph.top.get("prolix.ffi", set()) <= {"prolix.ffi.nonbonded", "prolix.ffi.spme"}
    assert graph.lazy.get("prolix.ffi", []) == []
    assert graph.top.get("prolix.ffi.nonbonded", set()) == set()
    assert graph.lazy.get("prolix.ffi.nonbonded", []) == []
    assert graph.top.get("prolix.ffi.spme", set()) == set()
    assert graph.lazy.get("prolix.ffi.spme", []) == []


def test_ffi_env_and_fallback_gates(monkeypatch):
    """Verify ffi_enabled, ffi_available, and Phase 1 gate conditions."""
    monkeypatch.delenv("PROLIX_FFI_NONBONDED", raising=False)
    assert not ffi_enabled()
    monkeypatch.setenv("PROLIX_FFI_NONBONDED", "1")
    assert ffi_enabled()

    if jax.default_backend() != "gpu":
        assert not ffi_available()

    # Even if ffi_available is mocked True, unsupported modes must gracefully return False.
    monkeypatch.setattr("prolix.ffi.nonbonded.ffi_available", lambda: True)
    assert can_use_ffi_nonbonded(
        interpret=False,
        in_export=False,
        det_f=False,
        dtype=jnp.float32,
        is_triclinic=False,
        unit_lam=True,
        has_ljpme=False,
        lj_switch_width=0.0,
        elec_mode=ELEC_MODE_EWALD,
    )
    assert not can_use_ffi_nonbonded(interpret=True, unit_lam=True)
    assert not can_use_ffi_nonbonded(in_export=True, unit_lam=True)
    assert not can_use_ffi_nonbonded(det_f=True, unit_lam=True)
    assert not can_use_ffi_nonbonded(dtype=jnp.float64, unit_lam=True)
    assert not can_use_ffi_nonbonded(is_triclinic=True, unit_lam=True)
    assert not can_use_ffi_nonbonded(unit_lam=False)
    assert not can_use_ffi_nonbonded(has_ljpme=True, unit_lam=True)
    assert not can_use_ffi_nonbonded(lj_switch_width=1.0, unit_lam=True)
    assert not can_use_ffi_nonbonded(elec_mode=99, unit_lam=True)

    with export_context():
        assert not can_use_ffi_nonbonded(unit_lam=True)


def test_cpu_fallback_with_env_enabled(monkeypatch):
    """Enabling PROLIX_FFI_NONBONDED=1 on CPU / missing .so falls back cleanly."""
    monkeypatch.setenv("PROLIX_FFI_NONBONDED", "1")
    pos_m, tp_state, box, bonded = _make_tile_pair_fixture(n_atoms=24)

    e_ffi_env, f_ffi_env = pallas_bonded_and_tile_pairs_fused(
        pos_m,
        tp_state.q_m,
        tp_state.sig_m,
        tp_state.eps_m,
        tp_state.mask_m,
        tp_state.inv_perm,
        tp_state.pair_ti,
        tp_state.pair_tj,
        tp_state.excl_full_bits,
        tp_state.excl_14_bits,
        tp_state.n_valid_pairs,
        box,
        bonded,
        n_act=tp_state.n_act,
        pme_alpha=0.34,
        cutoff=9.0,
        coulomb_constant=COULOMB_CONSTANT,
        include_pme_excl_erf=True,
        return_forces=True,
    )
    monkeypatch.setenv("PROLIX_FFI_NONBONDED", "0")
    e_ref, f_ref = pallas_bonded_and_tile_pairs_fused(
        pos_m,
        tp_state.q_m,
        tp_state.sig_m,
        tp_state.eps_m,
        tp_state.mask_m,
        tp_state.inv_perm,
        tp_state.pair_ti,
        tp_state.pair_tj,
        tp_state.excl_full_bits,
        tp_state.excl_14_bits,
        tp_state.n_valid_pairs,
        box,
        bonded,
        n_act=tp_state.n_act,
        pme_alpha=0.34,
        cutoff=9.0,
        coulomb_constant=COULOMB_CONSTANT,
        include_pme_excl_erf=True,
        return_forces=True,
    )
    np.testing.assert_allclose(np.asarray(e_ffi_env), np.asarray(e_ref), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(f_ffi_env), np.asarray(f_ref), rtol=1e-6, atol=1e-6)

    if jax.default_backend() != "gpu":
        with pytest.raises(RuntimeError, match="CUDA FFI"):
            ffi_nonbonded_tile_pairs_fwd(
                pos_m[0, :, 0],
                pos_m[0, :, 1],
                pos_m[0, :, 2],
                tp_state.q_m.reshape(-1),
                tp_state.sig_m.reshape(-1),
                tp_state.eps_m.reshape(-1),
                tp_state.mask_m.reshape(-1),
                tp_state.pair_ti.reshape(-1),
                tp_state.pair_tj.reshape(-1),
                tp_state.excl_full_bits.reshape(-1),
                tp_state.excl_14_bits.reshape(-1),
                tp_state.n_valid_pairs.reshape(-1),
                box,
                jnp.ones((1,), dtype=jnp.float32),
                jnp.zeros((1,), dtype=jnp.int32),
                B=1,
                n_act_pad=pos_m.shape[1],
                n_act_blocks=tp_state.n_act_blocks,
                max_pairs=tp_state.max_pairs,
                tp_group=4,
                s_q=pos_m.shape[1],
                s_sig=pos_m.shape[1],
                s_eps=pos_m.shape[1],
                s_msk=pos_m.shape[1],
                s_box=3,
                s_lam=0,
                elec_mode=ELEC_MODE_EWALD,
                flags=0,
                pme_alpha=0.34,
                cutoff=9.0,
                coulomb_constant=COULOMB_CONSTANT,
                lj_switch_width=0.0,
                softcore_alpha=0.5,
                softcore_exponent=2,
                lj_pme_alpha=0.0,
                scale_14_vdw=0.5,
                scale_14_elec=1.0 / 1.2,
                k_rf=0.0,
                c_rf=0.0,
            )


def test_export_context_zero_custom_call_with_ffi_enabled(monkeypatch):
    """export_context() must lower to 0 custom_call targets even with PROLIX_FFI_NONBONDED=1."""
    monkeypatch.setenv("PROLIX_FFI_NONBONDED", "1")
    monkeypatch.setattr("prolix.ffi.nonbonded.ffi_available", lambda: True)
    pos_m, tp_state, box, bonded = _make_tile_pair_fixture(n_atoms=20)
    pos_2d = pos_m[0]

    def _forces_fn(p):
        e_out, f_out = pallas_bonded_and_tile_pairs_fused(
            p,
            tp_state.q_m[0],
            tp_state.sig_m[0],
            tp_state.eps_m[0],
            tp_state.mask_m[0],
            tp_state.inv_perm[0],
            tp_state.pair_ti[0],
            tp_state.pair_tj[0],
            tp_state.excl_full_bits[0],
            tp_state.excl_14_bits[0],
            tp_state.n_valid_pairs,
            box,
            bonded,
            n_act=tp_state.n_act,
            pme_alpha=0.34,
            cutoff=9.0,
            coulomb_constant=COULOMB_CONSTANT,
            include_pme_excl_erf=True,
            return_forces=True,
        )
        return e_out, f_out

    def _val_and_grad_fn(p, q, s, e):
        return jax.value_and_grad(
            lambda p_i, q_i, s_i, e_i: jnp.sum(
                pallas_bonded_and_tile_pairs_fused(
                    p_i,
                    q_i,
                    s_i,
                    e_i,
                    tp_state.mask_m[0],
                    tp_state.inv_perm[0],
                    tp_state.pair_ti[0],
                    tp_state.pair_tj[0],
                    tp_state.excl_full_bits[0],
                    tp_state.excl_14_bits[0],
                    tp_state.n_valid_pairs,
                    box,
                    n_act=tp_state.n_act,
                    pme_alpha=0.34,
                    cutoff=9.0,
                    coulomb_constant=COULOMB_CONSTANT,
                    include_pme_excl_erf=True,
                    return_forces=False,
                )
            ),
            argnums=(0, 1, 2, 3),
        )(p, q, s, e)

    with export_context():
        hlo_f = jax.jit(_forces_fn).lower(pos_2d).as_text()
        hlo_g = jax.jit(_val_and_grad_fn).lower(
            pos_2d, tp_state.q_m[0], tp_state.sig_m[0], tp_state.eps_m[0]
        ).as_text()

    for label, text in (("forces", hlo_f), ("value_and_grad", hlo_g)):
        assert _custom_call_targets(text) == set(), f"{label} leaked custom_call: {_custom_call_targets(text)}"
        low = text.lower()
        leaked = [s for s in _FORBIDDEN_SUBSTRINGS if s in low]
        assert not leaked, f"{label} leaked backend markers: {leaked}"


def test_pair_chunk_mask_bit4_has_excl_packing():
    """Bit 4 (0x10) of pair_chunk_mask is 1 iff any ef_bits/e14_bits is nonzero; bits 0..3 stay intact."""
    pos_m, tp_state, box, bonded = _make_tile_pair_fixture(n_atoms=100, box_len=36.0, seed=314)
    assert tp_state.pair_chunk_mask is not None
    cm = np.asarray(tp_state.pair_chunk_mask[0], dtype=np.int32)
    nv = int(tp_state.n_valid_pairs[0])
    assert nv > 0

    ef = np.asarray(tp_state.excl_full_bits[0], dtype=np.int32)
    e14 = np.asarray(tp_state.excl_14_bits[0], dtype=np.int32)
    expected_has_excl = np.any((ef | e14) != 0, axis=-1)

    valid_idx = np.arange(cm.shape[0]) < nv
    bit4_set = (cm & CHUNK_MASK_HAS_EXCL) != 0
    np.testing.assert_array_equal(bit4_set, valid_idx & expected_has_excl)
    # Invalid slots must remain 0 across all bits.
    np.testing.assert_array_equal(cm[~valid_idx], 0)
    # Multi-tile system should have BOTH exclusion-bearing (bit 4 = 1) and exclusion-free (bit 4 = 0) valid pairs.
    assert np.any(bit4_set[:nv]), "Expected at least one exclusion-bearing tile pair"
    assert np.any(~bit4_set[:nv]), "Expected at least one exclusion-free tile pair"
    # No unexpected bits above bit 5 (HAS_LJ).
    assert np.all((cm & ~(CHUNK_MASK_QUARTER_BITS | CHUNK_MASK_HAS_EXCL | CHUNK_MASK_HAS_LJ)) == 0)

    # Energy and forces with packed pair_chunk_mask must match pair_chunk_mask=None.
    kw: dict[str, Any] = {
        "n_act": tp_state.n_act,
        "pme_alpha": 0.34,
        "cutoff": 9.0,
        "coulomb_constant": COULOMB_CONSTANT,
        "include_pme_excl_erf": True,
        "return_forces": True,
    }
    e_cm, f_cm = pallas_bonded_and_tile_pairs_fused(
        pos_m,
        tp_state.q_m,
        tp_state.sig_m,
        tp_state.eps_m,
        tp_state.mask_m,
        tp_state.inv_perm,
        tp_state.pair_ti,
        tp_state.pair_tj,
        tp_state.excl_full_bits,
        tp_state.excl_14_bits,
        tp_state.n_valid_pairs,
        box,
        bonded,
        pair_chunk_mask=tp_state.pair_chunk_mask,
        **kw,
    )
    e_none, f_none = pallas_bonded_and_tile_pairs_fused(
        pos_m,
        tp_state.q_m,
        tp_state.sig_m,
        tp_state.eps_m,
        tp_state.mask_m,
        tp_state.inv_perm,
        tp_state.pair_ti,
        tp_state.pair_tj,
        tp_state.excl_full_bits,
        tp_state.excl_14_bits,
        tp_state.n_valid_pairs,
        box,
        bonded,
        pair_chunk_mask=None,
        **kw,
    )
    np.testing.assert_allclose(np.asarray(e_cm), np.asarray(e_none), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(f_cm), np.asarray(f_none), rtol=1e-6, atol=1e-6)


def test_setup_py_clean_skip_without_cuda(tmp_path, monkeypatch):
    """setup.py build_ext must skip cleanly when PROLIX_BUILD_CUDA=0 or nvcc is absent."""
    has_setuptools = importlib.util.find_spec("setuptools") is not None
    env = os.environ.copy()
    env["PROLIX_BUILD_CUDA"] = "0"

    if has_setuptools:
        res = subprocess.run(  # noqa: S603
            [
                sys.executable,
                str(_REPO_ROOT / "setup.py"),
                "build_ext",
                "--build-lib",
                str(tmp_path / "lib"),
                "--build-temp",
                str(tmp_path / "tmp"),
            ],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"setup.py failed: {res.stdout}\n{res.stderr}"
    else:
        # Runtime venv excludes build-system setuptools; provide a minimal setuptools package stub
        # so setup.py executes top-to-bottom and verifies ext_modules == [] when PROLIX_BUILD_CUDA=0.
        stub_dir = tmp_path / "stub_pkg"
        (stub_dir / "setuptools" / "command").mkdir(parents=True)
        (stub_dir / "setuptools" / "__init__.py").write_text(
            "class Extension:\n"
            "    def __init__(self, name, sources): self.name, self.sources = name, sources\n"
            "def setup(**kw):\n"
            "    assert kw.get('ext_modules') == [], kw\n"
        )
        (stub_dir / "setuptools" / "command" / "__init__.py").write_text("")
        (stub_dir / "setuptools" / "command" / "build_ext.py").write_text(
            "class build_ext:\n"
            "    def __init__(self, *a, **kw): self.extensions = []\n"
        )
        env["PYTHONPATH"] = str(stub_dir)
        res = subprocess.run(  # noqa: S603
            [sys.executable, str(_REPO_ROOT / "setup.py"), "build_ext"],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"setup.py failed: {res.stdout}\n{res.stderr}"

    # Verify architecture filtering and cuda_build_requested gating directly.
    import types

    if has_setuptools:
        import setuptools as _real_setuptools

        monkeypatch.setattr(_real_setuptools, "setup", lambda **_kw: None)
    else:
        fake_setuptools = types.ModuleType("setuptools")
        # setup.py passes ``sources=`` by keyword when it finds nvcc.
        fake_setuptools.__dict__["Extension"] = lambda name, sources: None
        fake_setuptools.__dict__["setup"] = lambda **_kw: None
        fake_cmd = types.ModuleType("setuptools.command")
        fake_build_ext = types.ModuleType("setuptools.command.build_ext")
        fake_build_ext.__dict__["build_ext"] = object
        monkeypatch.setitem(sys.modules, "setuptools", fake_setuptools)
        monkeypatch.setitem(sys.modules, "setuptools.command", fake_cmd)
        monkeypatch.setitem(sys.modules, "setuptools.command.build_ext", fake_build_ext)

    spec = importlib.util.spec_from_file_location("prolix_setup", _REPO_ROOT / "setup.py")
    assert spec is not None
    assert spec.loader is not None
    setup_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(setup_mod)

    monkeypatch.setenv("PROLIX_BUILD_CUDA", "0")
    assert not setup_mod.cuda_build_requested()
    monkeypatch.delenv("PROLIX_BUILD_CUDA", raising=False)
    monkeypatch.setattr(setup_mod, "find_nvcc", lambda: None)
    assert not setup_mod.cuda_build_requested()
    assert setup_mod.filter_cuda_archs((12, 0)) == ["80", "89", "90"]
    assert setup_mod.filter_cuda_archs((12, 8)) == ["80", "89", "90", "100", "120"]


@pytest.mark.skipif(
    jax.default_backend() != "gpu" or not ffi_available(),
    reason="Requires CUDA GPU and built _prolix_ffi_cuda extension",
)
@pytest.mark.parametrize("comb_rule", ["lorentz_berthelot", "geometric"])
@pytest.mark.parametrize("include_pme_excl_erf", [True, False])
@pytest.mark.parametrize(
    ("splitting", "pme_alpha"),
    [("ewald", 0.34), ("prolate_p1", 0.0)],
)
def test_gpu_ffi_parity_ewald_and_prolate_p1(
    monkeypatch,
    comb_rule: str,
    include_pme_excl_erf: bool,
    splitting: str,
    pme_alpha: float,
):
    """GPU < 1e-5 energy & force parity vs Pallas reference for Ewald and Prolate P=1."""
    pos_m, tp_state, box, bonded = _make_tile_pair_fixture(n_atoms=72, box_len=32.0, seed=123)
    kw: dict[str, Any] = {
        "n_act": tp_state.n_act,
        "pme_alpha": pme_alpha,
        "cutoff": 9.0,
        "coulomb_constant": COULOMB_CONSTANT,
        "include_pme_excl_erf": include_pme_excl_erf,
        "lj_combining_rule": comb_rule,
        "electrostatic_splitting": splitting,
        "return_forces": True,
    }

    monkeypatch.setenv("PROLIX_FFI_NONBONDED", "0")
    e_ref, f_ref = pallas_bonded_and_tile_pairs_fused(
        pos_m,
        tp_state.q_m,
        tp_state.sig_m,
        tp_state.eps_m,
        tp_state.mask_m,
        tp_state.inv_perm,
        tp_state.pair_ti,
        tp_state.pair_tj,
        tp_state.excl_full_bits,
        tp_state.excl_14_bits,
        tp_state.n_valid_pairs,
        box,
        bonded,
        **kw,
    )

    monkeypatch.setenv("PROLIX_FFI_NONBONDED", "1")
    e_ffi, f_ffi = pallas_bonded_and_tile_pairs_fused(
        pos_m,
        tp_state.q_m,
        tp_state.sig_m,
        tp_state.eps_m,
        tp_state.mask_m,
        tp_state.inv_perm,
        tp_state.pair_ti,
        tp_state.pair_tj,
        tp_state.excl_full_bits,
        tp_state.excl_14_bits,
        tp_state.n_valid_pairs,
        box,
        bonded,
        **kw,
    )

    np.testing.assert_allclose(np.asarray(e_ffi), np.asarray(e_ref), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(f_ffi), np.asarray(f_ref), rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(
    jax.default_backend() != "gpu" or not ffi_available(),
    reason="Requires CUDA GPU and built _prolix_ffi_cuda extension",
)
@pytest.mark.parametrize("include_pme_excl_erf", [True, False])
def test_gpu_self_tile_exclusion_invariance(monkeypatch, include_pme_excl_erf: bool):
    """Self-tile (sti == stj) upper-triangular exclusions & 1-4 scaling match Pallas to < 1e-5."""
    pos_m, tp_state, box, bonded = _make_tile_pair_fixture(
        n_atoms=24, box_len=28.0, seed=77, self_tile_only=True
    )
    kw: dict[str, Any] = {
        "n_act": tp_state.n_act,
        "pme_alpha": 0.34,
        "cutoff": 9.0,
        "coulomb_constant": COULOMB_CONSTANT,
        "include_pme_excl_erf": include_pme_excl_erf,
        "return_forces": True,
    }
    monkeypatch.setenv("PROLIX_FFI_NONBONDED", "0")
    e_ref, f_ref = pallas_bonded_and_tile_pairs_fused(
        pos_m,
        tp_state.q_m,
        tp_state.sig_m,
        tp_state.eps_m,
        tp_state.mask_m,
        tp_state.inv_perm,
        tp_state.pair_ti,
        tp_state.pair_tj,
        tp_state.excl_full_bits,
        tp_state.excl_14_bits,
        tp_state.n_valid_pairs,
        box,
        bonded,
        **kw,
    )
    monkeypatch.setenv("PROLIX_FFI_NONBONDED", "1")
    e_ffi, f_ffi = pallas_bonded_and_tile_pairs_fused(
        pos_m,
        tp_state.q_m,
        tp_state.sig_m,
        tp_state.eps_m,
        tp_state.mask_m,
        tp_state.inv_perm,
        tp_state.pair_ti,
        tp_state.pair_tj,
        tp_state.excl_full_bits,
        tp_state.excl_14_bits,
        tp_state.n_valid_pairs,
        box,
        bonded,
        **kw,
    )
    np.testing.assert_allclose(np.asarray(e_ffi), np.asarray(e_ref), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(f_ffi), np.asarray(f_ref), rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(
    jax.default_backend() != "gpu" or not ffi_available(),
    reason="Requires CUDA GPU and built _prolix_ffi_cuda extension",
)
@pytest.mark.parametrize(
    ("splitting", "pme_alpha"),
    [("ewald", 0.34), ("prolate_p1", 0.0)],
)
def test_gpu_ffi_vjp_grad_parity(monkeypatch, splitting: str, pme_alpha: float):
    """jax.grad VJP wrt (r, q, sig, eps) matches Pallas to < 1e-5."""
    pos_m, tp_state, box, bonded = _make_tile_pair_fixture(n_atoms=64, box_len=30.0, seed=99)

    def _loss(p, q, s, e):
        return jnp.sum(
            pallas_bonded_and_tile_pairs_fused(
                p,
                q,
                s,
                e,
                tp_state.mask_m,
                tp_state.inv_perm,
                tp_state.pair_ti,
                tp_state.pair_tj,
                tp_state.excl_full_bits,
                tp_state.excl_14_bits,
                tp_state.n_valid_pairs,
                box,
                bonded,
                n_act=tp_state.n_act,
                pme_alpha=pme_alpha,
                cutoff=9.0,
                coulomb_constant=COULOMB_CONSTANT,
                include_pme_excl_erf=True,
                electrostatic_splitting=splitting,
                return_forces=False,
            )
        )

    grad_fn = jax.jit(jax.grad(_loss, argnums=(0, 1, 2, 3)))

    monkeypatch.setenv("PROLIX_FFI_NONBONDED", "0")
    g_ref = grad_fn(pos_m, tp_state.q_m, tp_state.sig_m, tp_state.eps_m)

    monkeypatch.setenv("PROLIX_FFI_NONBONDED", "1")
    g_ffi = grad_fn(pos_m, tp_state.q_m, tp_state.sig_m, tp_state.eps_m)

    for arr_ffi, arr_ref in zip(g_ffi, g_ref, strict=True):
        np.testing.assert_allclose(np.asarray(arr_ffi), np.asarray(arr_ref), rtol=1e-5, atol=1e-5)


def test_gpu_ffi_loaded_when_env_enabled():
    """Fail loudly (never silently skip) if PROLIX_FFI_NONBONDED=1 on GPU and FFI fails to load."""
    if jax.default_backend() == "gpu" and ffi_enabled():
        assert ffi_available(), f"FFI enabled on GPU but failed to load: {ffi_last_error()}"


@pytest.mark.skipif(
    jax.default_backend() != "gpu" or not ffi_available(),
    reason="Requires CUDA GPU and built _prolix_ffi_cuda extension",
)
@pytest.mark.parametrize("cmask_bits", [0x1, 0x5, 0xA, 0xF, 0x0])
def test_gpu_ffi_chunk_mask_parity(monkeypatch, cmask_bits: int):
    """Partial pair_chunk_mask quarter masks (with packed bit-4 has_excl) match Pallas to < 1e-5."""
    pos_m, tp_state, box, bonded = _make_tile_pair_fixture(n_atoms=72, box_len=32.0, seed=105)
    assert tp_state.pair_chunk_mask is not None
    excl_flag = tp_state.pair_chunk_mask & jnp.int32(CHUNK_MASK_HAS_EXCL)
    cmask = jnp.full(tp_state.pair_ti.shape, cmask_bits, dtype=jnp.int32) | excl_flag

    monkeypatch.setenv("PROLIX_FFI_NONBONDED", "0")
    e_ref, f_ref = pallas_bonded_and_tile_pairs_fused(
        pos_m,
        tp_state.q_m,
        tp_state.sig_m,
        tp_state.eps_m,
        tp_state.mask_m,
        tp_state.inv_perm,
        tp_state.pair_ti,
        tp_state.pair_tj,
        tp_state.excl_full_bits,
        tp_state.excl_14_bits,
        tp_state.n_valid_pairs,
        box,
        bonded,
        n_act=tp_state.n_act,
        pme_alpha=0.34,
        cutoff=9.0,
        coulomb_constant=COULOMB_CONSTANT,
        include_pme_excl_erf=True,
        pair_chunk_mask=cmask,
        return_forces=True,
    )

    monkeypatch.setenv("PROLIX_FFI_NONBONDED", "1")
    e_ffi, f_ffi = pallas_bonded_and_tile_pairs_fused(
        pos_m,
        tp_state.q_m,
        tp_state.sig_m,
        tp_state.eps_m,
        tp_state.mask_m,
        tp_state.inv_perm,
        tp_state.pair_ti,
        tp_state.pair_tj,
        tp_state.excl_full_bits,
        tp_state.excl_14_bits,
        tp_state.n_valid_pairs,
        box,
        bonded,
        n_act=tp_state.n_act,
        pme_alpha=0.34,
        cutoff=9.0,
        coulomb_constant=COULOMB_CONSTANT,
        include_pme_excl_erf=True,
        pair_chunk_mask=cmask,
        return_forces=True,
    )

    np.testing.assert_allclose(np.asarray(e_ffi), np.asarray(e_ref), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(f_ffi), np.asarray(f_ref), rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(
    jax.default_backend() != "gpu" or not ffi_available(),
    reason="Requires CUDA GPU and built _prolix_ffi_cuda extension",
)
@pytest.mark.parametrize(
    ("splitting", "pme_alpha", "rf_dielectric"),
    [
        ("ewald", 0.34, None),
        ("prolate_p1", 0.0, None),
        ("ewald", 0.0, 78.3),
        ("ewald", 0.0, None),
    ],
)
@pytest.mark.parametrize("small_box", [False, True])
def test_gpu_ffi_built_cmask_mic_and_zero_lj_parity(
    monkeypatch,
    splitting: str,
    pme_alpha: float,
    rf_dielectric: float | None,
    small_box: bool,
):
    """Verify B1 bit-4 skipping, B2 MIC pre-shift & fallback, zero-eps H atoms, and all 4 elec modes."""
    box_len = 16.0 if small_box else 34.0
    cutoff = 6.5 if small_box else 9.0
    rng = np.random.default_rng(707 if small_box else 708)
    n_atoms = 96
    # Place atoms across full [0, box_len) including near periodic faces (0 and box_len)
    # and add multi-box unwrapped offsets to stress both integer MIC pre-shift and nearbyintf fallback.
    pts = rng.uniform(0.0, box_len, size=(n_atoms, 3)).astype(np.float32)
    pts[::7, 0] += box_len  # unwrapped +1 box
    pts[::11, 1] -= 2.0 * box_len  # unwrapped -2 boxes
    q_np = rng.uniform(-0.8, 0.8, size=n_atoms).astype(np.float32)
    q_np -= np.mean(q_np)
    sig_np = rng.uniform(2.5, 3.5, size=n_atoms).astype(np.float32)
    eps_np = rng.uniform(0.05, 0.20, size=n_atoms).astype(np.float32)
    # Two-thirds zero-eps atoms (water-H-like) to exercise warp-level has_lj skipping.
    eps_np[1::3] = 0.0
    eps_np[2::3] = 0.0

    pos = jnp.asarray(pts)
    q = jnp.asarray(q_np)
    sig = jnp.asarray(sig_np)
    eps = jnp.asarray(eps_np)
    mask = jnp.ones((n_atoms,), dtype=jnp.bool_)
    box = jnp.asarray([box_len, box_len * 1.05, box_len * 0.95], dtype=jnp.float32)

    excl_idx = np.full((n_atoms, 4), -1, dtype=np.int32)
    excl_vdw = np.zeros((n_atoms, 4), dtype=np.float32)
    excl_elec = np.zeros((n_atoms, 4), dtype=np.float32)
    for i in range(0, 24, 3):
        excl_idx[i, 0] = i + 1
        excl_idx[i + 1, 0] = i
        excl_idx[i, 1] = i + 2
        excl_idx[i + 2, 0] = i
        excl_idx[i + 1, 1] = i + 2
        excl_idx[i + 2, 1] = i + 1
        excl_vdw[i + 1, 1] = 0.5
        excl_elec[i + 1, 1] = 1.0 / 1.2
        excl_vdw[i + 2, 1] = 0.5
        excl_elec[i + 2, 1] = 1.0 / 1.2

    dedup = precompute_dedup_excl_edges(excl_idx, excl_vdw, excl_elec, n_atoms)
    tp_state = pallas_build_morton_tile_pairs_gpu(
        pos,
        q,
        sig,
        eps,
        mask,
        box,
        dedup,
        n_act=n_atoms,
        max_pairs=32,
        cutoff=cutoff,
        skin=1.5,
    )
    pos_m = jnp.take_along_axis(pos[None, ...], tp_state.perm[:, :, None], axis=1)
    bonded = prepare_fused_bonded_buffers(1)

    kw: dict[str, Any] = {
        "n_act": tp_state.n_act,
        "pme_alpha": pme_alpha,
        "cutoff": cutoff,
        "coulomb_constant": COULOMB_CONSTANT,
        "rf_dielectric": rf_dielectric,
        "include_pme_excl_erf": (splitting == "prolate_p1" or pme_alpha > 0.0),
        "electrostatic_splitting": splitting,
        "pair_chunk_mask": tp_state.pair_chunk_mask,
        "return_forces": True,
    }
    monkeypatch.setenv("PROLIX_FFI_NONBONDED", "0")
    e_ref, f_ref = pallas_bonded_and_tile_pairs_fused(
        pos_m,
        tp_state.q_m,
        tp_state.sig_m,
        tp_state.eps_m,
        tp_state.mask_m,
        tp_state.inv_perm,
        tp_state.pair_ti,
        tp_state.pair_tj,
        tp_state.excl_full_bits,
        tp_state.excl_14_bits,
        tp_state.n_valid_pairs,
        box,
        bonded,
        **kw,
    )
    monkeypatch.setenv("PROLIX_FFI_NONBONDED", "1")
    e_ffi, f_ffi = pallas_bonded_and_tile_pairs_fused(
        pos_m,
        tp_state.q_m,
        tp_state.sig_m,
        tp_state.eps_m,
        tp_state.mask_m,
        tp_state.inv_perm,
        tp_state.pair_ti,
        tp_state.pair_tj,
        tp_state.excl_full_bits,
        tp_state.excl_14_bits,
        tp_state.n_valid_pairs,
        box,
        bonded,
        **kw,
    )
    np.testing.assert_allclose(np.asarray(e_ffi), np.asarray(e_ref), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(f_ffi), np.asarray(f_ref), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(
    jax.default_backend() != "gpu" or not ffi_available(),
    reason="Requires CUDA GPU and built _prolix_ffi_cuda extension",
)
def test_gpu_ffi_compute_energy_false_force_parity(monkeypatch):
    """compute_energy=False zeros e_out and preserves force parity against Pallas and energy=True."""
    pos_m, tp_state, box, bonded = _make_tile_pair_fixture(n_atoms=72, box_len=32.0, seed=108)
    monkeypatch.setenv("PROLIX_FFI_NONBONDED", "0")
    _e_ref, f_ref = pallas_bonded_and_tile_pairs_fused(
        pos_m,
        tp_state.q_m,
        tp_state.sig_m,
        tp_state.eps_m,
        tp_state.mask_m,
        tp_state.inv_perm,
        tp_state.pair_ti,
        tp_state.pair_tj,
        tp_state.excl_full_bits,
        tp_state.excl_14_bits,
        tp_state.n_valid_pairs,
        box,
        bonded,
        n_act=tp_state.n_act,
        pme_alpha=0.34,
        cutoff=9.0,
        coulomb_constant=COULOMB_CONSTANT,
        include_pme_excl_erf=True,
        return_forces=True,
    )

    n_act_pad = pos_m.shape[1]
    sig_eff = 0.5 * tp_state.sig_m.reshape(-1)
    sq_eps = jnp.sqrt(jnp.maximum(tp_state.eps_m.reshape(-1), 0.0))
    base_flags = FLAG_UNIT_LAM | FLAG_INCLUDE_EXCL_ERF
    px_0 = pos_m[0, :, 0]
    py_0 = pos_m[0, :, 1]
    pz_0 = pos_m[0, :, 2]
    q_0 = tp_state.q_m.reshape(-1)
    msk_0 = tp_state.mask_m.reshape(-1)
    ti_0 = tp_state.pair_ti.reshape(-1)
    tj_0 = tp_state.pair_tj.reshape(-1)
    ef_0 = tp_state.excl_full_bits.reshape(-1)
    e14_0 = tp_state.excl_14_bits.reshape(-1)
    nv_0 = tp_state.n_valid_pairs.reshape(-1)
    lam_0 = jnp.ones((1,), dtype=jnp.float32)
    cm_0 = jnp.zeros((1,), dtype=jnp.int32)

    e_no_e, fx_no_e, fy_no_e, fz_no_e = ffi_nonbonded_tile_pairs_fwd(
        px_0,
        py_0,
        pz_0,
        q_0,
        sig_eff,
        sq_eps,
        msk_0,
        ti_0,
        tj_0,
        ef_0,
        e14_0,
        nv_0,
        box,
        lam_0,
        cm_0,
        B=1,
        n_act_pad=n_act_pad,
        n_act_blocks=tp_state.n_act_blocks,
        max_pairs=tp_state.max_pairs,
        tp_group=4,
        s_q=n_act_pad,
        s_sig=n_act_pad,
        s_eps=n_act_pad,
        s_msk=n_act_pad,
        s_box=3,
        s_lam=0,
        elec_mode=ELEC_MODE_EWALD,
        flags=base_flags,
        pme_alpha=0.34,
        cutoff=9.0,
        coulomb_constant=COULOMB_CONSTANT,
        lj_switch_width=0.0,
        softcore_alpha=0.5,
        softcore_exponent=2,
        lj_pme_alpha=0.0,
        scale_14_vdw=0.5,
        scale_14_elec=1.0 / 1.2,
        k_rf=0.0,
        c_rf=0.0,
    )
    _e_with_e, fx_with_e, fy_with_e, fz_with_e = ffi_nonbonded_tile_pairs_fwd(
        px_0,
        py_0,
        pz_0,
        q_0,
        sig_eff,
        sq_eps,
        msk_0,
        ti_0,
        tj_0,
        ef_0,
        e14_0,
        nv_0,
        box,
        lam_0,
        cm_0,
        B=1,
        n_act_pad=n_act_pad,
        n_act_blocks=tp_state.n_act_blocks,
        max_pairs=tp_state.max_pairs,
        tp_group=4,
        s_q=n_act_pad,
        s_sig=n_act_pad,
        s_eps=n_act_pad,
        s_msk=n_act_pad,
        s_box=3,
        s_lam=0,
        elec_mode=ELEC_MODE_EWALD,
        flags=base_flags | FLAG_COMPUTE_ENERGY,
        pme_alpha=0.34,
        cutoff=9.0,
        coulomb_constant=COULOMB_CONSTANT,
        lj_switch_width=0.0,
        softcore_alpha=0.5,
        softcore_exponent=2,
        lj_pme_alpha=0.0,
        scale_14_vdw=0.5,
        scale_14_elec=1.0 / 1.2,
        k_rf=0.0,
        c_rf=0.0,
    )

    f_no_e = jnp.stack([fx_no_e, fy_no_e, fz_no_e], axis=-1).reshape(1, n_act_pad, 3)
    f_with_e = jnp.stack([fx_with_e, fy_with_e, fz_with_e], axis=-1).reshape(1, n_act_pad, 3)
    np.testing.assert_array_equal(np.asarray(e_no_e), np.zeros((1,), dtype=np.float32))
    np.testing.assert_allclose(np.asarray(f_no_e), np.asarray(f_with_e), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(f_no_e), np.asarray(f_ref), rtol=1e-5, atol=1e-5)
