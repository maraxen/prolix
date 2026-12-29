"""Do the other unrolled ``reference_shake`` Newton loops stall on XLA:CPU?

Covers the paths the pure-JAX fix does not touch: ``_shake_water_fltflt_core``, the unrolled
``_shake_water_core`` (the form the Pallas ``vec3`` kernel traces), and the interpreted Pallas
pre-force call that runs both on CPU. Each case runs in its own process with its own timeout.
A time that hits the timeout is reported as the timeout, i.e. a lower bound.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

logger = logging.getLogger("shake_stall_other_paths")
CASES = [
    *[f"{core}:{k}" for core in ("fltflt", "vec3_f64", "vec3_f32jac") for k in (3, 4, 5)],
    "interp_default:5",
    "interp_fltflt:5",
]


def run_case(name: str) -> None:
    """Child: build one case, call it twice, print the second call's time."""
    kind, iters = name.split(":")
    import jax

    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_enable_compilation_cache", False)
    import jax.numpy as jnp
    import numpy as np

    from prolix.physics import settle
    from prolix.physics.fltflt_pallas import ff_from_float64
    from tests.physics import test_water_position_solver as w

    old, new = w._waters(n=32)
    if kind.startswith("interp"):
        x0 = old
        mass = jnp.asarray(np.tile(w.MASSES, 32)[:, None])
        mode = "fltflt" if kind == "interp_fltflt" else None

        def fn(x, p):
            return settle.pallas_baoab_pre_force(
                x, p, jnp.zeros((96, 3)), mass, jax.random.PRNGKey(0), w._indices(32), None, None,
                0.04, 0.0, 0.0, interpret=True, accumulator_mode=mode,
                water_position_solver=w.SHAKE,
            )[0]  # fmt: skip

        args: tuple[Any, ...] = (w._flat(x0), w._flat(w._rigid_body_momenta(x0)))
    else:
        s = [w._lanes(old)[i] for i in range(3)]
        ref = [tuple(s[a][c] - s[0][c] for c in range(3)) for a in (1, 2)]
        atoms = w._lanes(new)
        if kind == "fltflt":
            atoms = tuple(tuple(ff_from_float64(v) for v in atom) for atom in atoms)
            ref = [tuple(v.astype(jnp.float32) for v in bond) for bond in ref]

            def fn(a, r):
                return settle._shake_water_fltflt_core(
                    *a, *r, w.ROH, w.RHH, w.MO, w.MH, n_iters=int(iters)
                )
        else:
            jac = jnp.float32 if kind == "vec3_f32jac" else None

            def fn(a, r):
                return settle._shake_water_core(
                    *a, *r, w.ROH, w.RHH, w.MO, w.MH, jac_dtype=jac, n_iters=int(iters)
                )

        args = (atoms, ref)
    run = jax.jit(fn)
    jax.block_until_ready(run(*args))
    print("COMPILED_FIRST_CALL_DONE", flush=True)
    t0 = time.perf_counter()
    jax.block_until_ready(run(*args))
    print(json.dumps({"s": time.perf_counter() - t0}), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", help="result JSON")
    ap.add_argument("--timeout-s", type=float, default=120.0)
    ap.add_argument("--child", help=argparse.SUPPRESS)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.child:
        run_case(args.child)
        return 0
    if not args.out:
        ap.error("--out is required")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows: dict[str, dict[str, Any]] = {}
    env = dict(os.environ, JAX_PLATFORMS="cpu")
    for case in CASES:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--child", case]
        try:
            proc = subprocess.run(
                cmd, env=env, capture_output=True, text=True, timeout=args.timeout_s, check=False
            )
            hits = [line for line in proc.stdout.splitlines() if line.startswith("{")]
            if proc.returncode == 0 and hits:
                rows[case] = {"status": "ok", "s": json.loads(hits[-1])["s"]}
            else:
                rows[case] = {"status": "error", "s": -1.0, "stderr": proc.stderr[-2000:]}
        except subprocess.TimeoutExpired:
            rows[case] = {"status": "timeout", "s": args.timeout_s}
        logger.info("RESULT %s %s", case, json.dumps(rows[case]))

        def secs(key: str) -> float:
            return rows.get(key, {}).get("s", -1.0)

        payload = {
            "fltflt_it5_s": secs("fltflt:5"),
            "vec3_f64_it5_s": secs("vec3_f64:5"),
            "vec3_f32jac_it5_s": secs("vec3_f32jac:5"),
            "interp_default_s": secs("interp_default:5"),
            "interp_fltflt_s": secs("interp_fltflt:5"),
            "cases": rows,
        }
        out.write_text(json.dumps(payload, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
