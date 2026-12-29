"""Regression: jitted ``reference_shake`` must not stall on XLA:CPU.

With the Newton iterations unrolled, a jitted solve of 32 waters took about 41 s per call on
XLA:CPU (about 150x per added iteration); as a ``lax`` loop it takes about 0.1 ms. An output
match cannot see this, and neither can an eager call (the cost comes from fusing the chain), so
these tests check the traced program and bound the run time of the compiled one.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from prolix import export
from prolix.physics import settle
from tests.physics.test_water_position_solver import (
    MH,
    MO,
    RHH,
    ROH,
    SHAKE,
    _flat,
    _indices,
    _lanes,
    _unlanes,
    _waters,
)
from tests.test_stablehlo_export_guardrails import assert_portable

ROOT = Path(__file__).resolve().parents[2]
N = 32
# Far above the fixed cost (about 1e-4 s), far below the stalled one (tens of seconds).
MAX_CALL_S = 5.0

_CHILD = """
import json, time
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from prolix.physics import settle
from tests.physics.test_water_position_solver import SHAKE, _flat, _indices, _waters

old, new = _waters(n=32)
old, new, idx = _flat(old), _flat(new), _indices(32)

def solve(x):
    return settle.settle_positions(x, old, idx, water_position_solver=SHAKE)

def loss(x):
    return jnp.sum(solve(x) ** 2)

for name, fn in (("value", solve), ("grad", jax.grad(loss))):
    run = jax.jit(fn)
    jax.block_until_ready(run(new))
    t0 = time.perf_counter()
    out = jax.block_until_ready(run(new))
    print(json.dumps({"name": name, "s": time.perf_counter() - t0,
                      "finite": bool(jnp.isfinite(out).all())}), flush=True)
"""


def _solve(old):
    """``x_new -> constrained positions`` through the public pure-JAX entry point."""
    n = old.shape[0] // 3
    return lambda x: settle.settle_positions(x, old, _indices(n), water_position_solver=SHAKE)


def test_compiled_solve_and_gradient_run_in_bounded_time():
    """A subprocess, because a stalled XLA call cannot be interrupted from inside."""
    env = dict(os.environ, JAX_PLATFORMS="cpu")
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT), str(ROOT / "src"), *filter(None, [env.get("PYTHONPATH")])]
    )
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD], env=env, cwd=ROOT, capture_output=True, text=True,
        timeout=600, check=False,
    )  # fmt: skip
    assert proc.returncode == 0, proc.stderr[-4000:]
    rows = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")]
    assert [r["name"] for r in rows] == ["value", "grad"]
    for row in rows:
        assert row["finite"], row
        assert row["s"] < MAX_CALL_S, row


def test_newton_iterations_are_a_loop_in_the_pure_jax_path():
    """The traced program holds one loop of ``_SHAKE_WATER_ITERS`` steps, not an unrolled chain."""
    old, new = _waters(n=N)
    jaxpr = jax.make_jaxpr(_solve(_flat(old)))(_flat(new))
    scans = [e for e in jaxpr.eqns if e.primitive.name == "scan"]
    assert [e.params["length"] for e in scans] == [settle._SHAKE_WATER_ITERS]


def test_loop_matches_unrolled_value_and_gradient():
    """Eager calls, where the unrolled form does not stall."""
    old, new = _waters(n=N)
    s1, s2 = old[:, 1] - old[:, 0], old[:, 2] - old[:, 0]
    weights = jnp.asarray(np.random.default_rng(7).normal(size=(N, 3, 3)))

    def loss(x, loop_newton):
        atoms = [tuple(x[:, a, c] for c in range(3)) for a in range(3)]
        ref = [tuple(jnp.asarray(v[:, c]) for c in range(3)) for v in (s1, s2)]
        out = settle._shake_water_core(
            *atoms, *ref, ROH, RHH, MO, MH, loop_newton=loop_newton
        )
        stacked = jnp.stack([jnp.stack(atom, axis=-1) for atom in out], axis=1)
        return jnp.sum(weights * stacked), stacked

    x = jnp.asarray(new)
    (_, loop_x), loop_g = jax.value_and_grad(loss, has_aux=True)(x, True)
    (_, flat_x), flat_g = jax.value_and_grad(loss, has_aux=True)(x, False)
    np.testing.assert_allclose(loop_x, flat_x, rtol=0, atol=1e-13)
    np.testing.assert_allclose(loop_g, flat_g, rtol=0, atol=1e-11)
    np.testing.assert_allclose(
        loop_x, _unlanes(settle._settle_water_vec3(
            *_lanes(old), *_lanes(new), ROH, RHH, MO, MH, None, False,
            water_position_solver=SHAKE,
        )), rtol=0, atol=1e-13,
    )  # fmt: skip


@pytest.mark.parametrize("gradient", [False, True], ids=["value", "grad"])
def test_shake_solve_exports_to_portable_stablehlo(gradient):
    """The loop lowers to ``stablehlo.while`` with no custom calls and keeps its values."""
    old, new = _waters(n=N)
    solve = _solve(_flat(old))

    def energy(x):
        return jnp.sum(solve(x) ** 2)

    fn = jax.grad(energy) if gradient else energy
    with export.export_context():
        lowered = jax.jit(fn).lower(_flat(new))
    text = lowered.as_text()
    assert "stablehlo.while" in text
    assert_portable(text, "reference_shake")
    np.testing.assert_allclose(lowered.compile()(_flat(new)), fn(_flat(new)), rtol=1e-12, atol=1e-11)
