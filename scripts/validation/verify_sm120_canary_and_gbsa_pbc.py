# ruff: noqa: E402
"""Bathos-tracked GPU verification for debt #3784 (sm120 atomic_add canary + GB/SASA PBC box)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import jax
import jax.numpy as jnp

from prolix.pallas_kernels import _pallas_born_radii_single
from prolix.physics.generalized_born import compute_born_radii_neighbor_list
from prolix.physics.pallas_bonded import _triton_gpu_available
from prolix.physics.pallas_implicit import (
    gb_ace_nl_reference,
    pallas_gb_ace_nl,
    pallas_sasa_nl,
    sasa_nl_reference,
)
from prolix.physics.pallas_gbsa_tile import (
    build_gbsa_tile_pair_list,
    gbsa_tile_reference,
    pallas_gbsa_tile_energy_and_forces,
)


def _straddling_pbc_system() -> tuple[jax.Array, ...]:
    box = jnp.array([15.0, 16.0, 17.0], dtype=jnp.float32)
    box6 = jnp.array([15.0, 16.0, 17.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
    pos = jnp.array(
        [
            [0.5, 2.0, 3.0],
            [13.7, 2.2, 3.1],
            [1.9, 15.1, 3.4],
            [14.2, 0.8, 16.1],
        ],
        dtype=jnp.float32,
    )
    q = jnp.array([0.45, -0.55, 0.30, -0.20], dtype=jnp.float32)
    rad = jnp.array([1.7, 1.55, 1.6, 1.5], dtype=jnp.float32)
    sr = jnp.array([1.3, 1.2, 1.25, 1.15], dtype=jnp.float32)
    mask = jnp.ones((4,), dtype=jnp.bool_)
    nbr = jnp.array(
        [
            [1, 2, 3, -1],
            [0, 2, 3, -1],
            [0, 1, 3, -1],
            [0, 1, 2, -1],
        ],
        dtype=jnp.int32,
    )
    return pos, q, rad, sr, mask, nbr, box, box6


def _run_live_gpu_checks() -> dict[str, object]:
    devices = jax.devices()
    plat = str(getattr(devices[0], "platform", "cpu")) if devices else "none"
    device_kind = str(getattr(devices[0], "device_kind", "unknown")) if devices else "unknown"
    gpu_detected = plat == "gpu"
    triton_ok = bool(_triton_gpu_available())

    # 1. Live GPU PBC GB/ACE + SASA + flagged Born radii parity (interpret=False on GPU)
    interp = not triton_ok
    pos, q, rad, sr, mask, nbr, box, box6 = _straddling_pbc_system()
    e_gb_gpu = float(pallas_gb_ace_nl(pos, q, rad, nbr, mask, scaled_radii=sr, box=box, interpret=interp))
    e_gb_ref = float(gb_ace_nl_reference(pos, q, rad, sr, mask, nbr, box6, has_box=True))
    e_gb_nobox = float(gb_ace_nl_reference(pos, q, rad, sr, mask, nbr, box6, has_box=False))
    gb_grad_gpu = jax.grad(
        lambda p, r, s: pallas_gb_ace_nl(p, q, r, nbr, mask, scaled_radii=s, box=box, interpret=interp),
        argnums=(0, 1, 2),
    )(pos, rad, sr)
    gb_grad_ref = jax.grad(
        lambda p, r, s: gb_ace_nl_reference(p, q, r, s, mask, nbr, box6, has_box=True),
        argnums=(0, 1, 2),
    )(pos, rad, sr)
    gb_err = max(
        abs(e_gb_gpu - e_gb_ref) / max(abs(e_gb_ref), 1e-6),
        max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(gb_grad_gpu, gb_grad_ref, strict=True)),
    )

    e_sasa_gpu = float(pallas_sasa_nl(pos, rad, nbr, mask, box=box, interpret=interp))
    e_sasa_ref = float(sasa_nl_reference(pos, rad, mask, nbr, box6, has_box=True))
    sasa_err = abs(e_sasa_gpu - e_sasa_ref) / max(abs(e_sasa_ref), 1e-6)

    flagged_nbr = nbr.at[0, 0].set(nbr[0, 0] | (1 << 29)).at[0, 3].set(0)
    br_gpu = _pallas_born_radii_single(pos, rad, sr, flagged_nbr, 0.09, interpret=interp)
    br_ref = compute_born_radii_neighbor_list(pos, rad, flagged_nbr, 0.09, scaled_radii=sr)
    br_err = float(jnp.max(jnp.abs(br_gpu - br_ref)))

    # 2. Live GPU 2-pass GBSA tile PBC parity
    sig = jnp.full((4,), 3.0, dtype=jnp.float32)
    eps = jnp.full((4,), 0.1, dtype=jnp.float32)
    mask_i32 = jnp.ones((4,), dtype=jnp.int32)
    tl = build_gbsa_tile_pair_list(pos, atom_mask=mask_i32)
    e_tile_gpu, f_tile_gpu, _ = pallas_gbsa_tile_energy_and_forces(
        pos, q, rad, sr, sig, eps, tl, atom_mask=mask_i32, box=box, interpret=interp
    )
    e_tile_ref, g_tile_ref = jax.value_and_grad(
        lambda p: gbsa_tile_reference(p, q, rad, sr, sig, eps, tl, atom_mask=mask_i32, box=box)
    )(pos)
    f_tile_ref = -g_tile_ref
    tile_err = max(
        abs(float(e_tile_gpu) - float(e_tile_ref)) / max(abs(float(e_tile_ref)), 1e-6),
        float(jnp.max(jnp.abs(f_tile_gpu - f_tile_ref))),
    )

    gbsa_pbc_passed = (
        abs(e_gb_ref - e_gb_nobox) > 1.0
        and gb_err < 5e-3
        and sasa_err < 1e-3
        and br_err < 1e-4
        and tile_err < 5e-3
    )

    return {
        "gpu_detected": gpu_detected,
        "device_kind": device_kind,
        "triton_gpu_available": triton_ok,
        "gb_pbc_max_err": float(gb_err),
        "sasa_pbc_rel_err": float(sasa_err),
        "born_radii_max_err": float(br_err),
        "gbsa_tile_pbc_max_err": float(tile_err),
        "gbsa_pbc_passed": bool(gbsa_pbc_passed),
    }


def _run_pytest_targets() -> tuple[int, str]:
    targets = [
        "tests/physics/test_xtrax_pallas_boundary.py::test_triton_atomic_probe_captures_no_constants",
        "tests/physics/test_pallas_implicit_pbc.py",
        "tests/test_pallas_gbsa_tile.py",
        "tests/physics/test_gbsa_born_radii.py",
        "tests/physics/test_gbsa_parity.py",
    ]
    cmd = [sys.executable, "-m", "pytest", "-v", *targets]
    env = dict(os.environ)
    src_dir = str(ROOT / "src")
    env["PYTHONPATH"] = os.pathsep.join([src_dir, env.get("PYTHONPATH", "")]).strip(os.pathsep)
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, check=False)
    return int(proc.returncode), proc.stdout + "\n" + proc.stderr


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/validation/sm120_debt3784_verify.json"),
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    live = _run_live_gpu_checks()
    rc, pytest_log = _run_pytest_targets()
    dt_s = time.perf_counter() - t0

    atomic_canary_passed = bool(live["triton_gpu_available"]) and (rc == 0)
    all_passed = bool(
        live["gpu_detected"]
        and atomic_canary_passed
        and live["gbsa_pbc_passed"]
        and rc == 0
    )

    payload = {
        **live,
        "pytest_returncode": rc,
        "atomic_canary_passed": atomic_canary_passed,
        "all_passed": all_passed,
        "total_wall_s": float(dt_s),
        "pytest_tail": "\n".join(pytest_log.splitlines()[-60:]),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(pytest_log)
    print(json.dumps({k: v for k, v in payload.items() if k != "pytest_tail"}, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
