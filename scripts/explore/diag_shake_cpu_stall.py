"""Where does the pure-JAX CPU ``reference_shake`` droplet (bench unit ``s1p``) spend its time?

Each case runs in its own process group with its own timeout. A case writes one JSON line per
finished stage (trace, compile, run), so a killed case still shows which stage it was in.
``faulthandler`` dumps the Python stack every 30 s into ``<case>.fh.log``; it shows Python frames
only, so it separates compile from execution but does not name an XLA pass.

Variants (script-local monkeypatches; ``src/`` is not edited):
``barrier`` puts ``lax.optimization_barrier`` on every Newton step, ``loop`` rewrites the Newton
``for`` as ``lax.fori_loop``. Their outputs are compared with the unmodified solver run eagerly.
"""

from __future__ import annotations

import argparse
import faulthandler
import functools
import inspect
import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

logger = logging.getLogger("diag_shake_cpu_stall")

STEP_COUNTS = (1, 10, 100, 1000)
FLAG_VARIANTS = {
    "nofusion": "--xla_disable_hlo_passes=fusion,cpu-instruction-fusion",
    "o0": "--xla_backend_optimization_level=0",
}


def cases() -> list[dict[str, Any]]:
    """Cheapest and most discriminating first."""
    out: list[dict[str, Any]] = []

    def add(kind: str, arm: str, iters: int = 5, variant: str = "orig", timeout: int = 120) -> None:
        out.append({
            "name": f"{kind}_{arm}_it{iters}_{variant}", "kind": kind, "arm": arm,
            "iters": iters, "variant": variant, "timeout": timeout,
        })  # fmt: skip

    add("solver", "H")
    for k in (1, 2, 3, 4, 5):
        add("solver", "S", k)
    for v in ("barrier", "loop", *FLAG_VARIANTS):
        add("solver", "S", 5, v)
    add("apply", "H", timeout=150)
    for k in (1, 3, 5):
        add("apply", "S", k, timeout=150)
    for v in ("barrier", "loop"):
        add("apply", "S", 5, v, timeout=150)
    add("block", "H", timeout=150)
    add("block", "S", timeout=240)
    return out


# ---------------------------------------------------------------------------------- child process


def emit(path: Path, **rec: Any) -> None:
    with path.open("a") as fh:
        fh.write(json.dumps({**rec, "t": time.time()}) + "\n")
        fh.flush()


def loop_core(settle: Any) -> Any:
    """``_shake_water_core`` with its Python Newton loop rewritten as ``lax.fori_loop``."""
    src = inspect.getsource(settle._shake_water_core)
    edits = (
        ("  for _ in range(n_iters):\n", "  def _body(_i, g):\n"),
        (
            "    g = tuple(g[k] - delta[k].astype(dtype) for k in range(3))\n",
            "    return tuple(g[k] - delta[k].astype(dtype) for k in range(3))\n\n"
            "  g = jax.lax.fori_loop(0, n_iters, _body, g)\n",
        ),
    )
    for old, new in edits:
        if src.count(old) != 1:
            raise RuntimeError(f"solver source changed, cannot rewrite: {old!r}")
        src = src.replace(old, new)
    namespace = dict(settle.__dict__)
    exec(compile("from __future__ import annotations\n" + src, "<loop_core>", "exec"), namespace)  # noqa: S102
    return namespace["_shake_water_core"]


def patch_solver(jax: Any, settle: Any, iters: int, variant: str) -> None:
    core = settle._shake_water_core
    if variant == "loop":
        core = loop_core(settle)
    if variant == "barrier":
        delta = settle._shake_water_newton_delta
        settle._shake_water_newton_delta = lambda *a: jax.lax.optimization_barrier(delta(*a))
    # The default n_iters is bound at definition time, so patch the call, not the constant.
    settle._shake_water_core = functools.partial(core, n_iters=iters)


def timed_compile(jax: Any, rec: Path, fn: Any, *args: Any) -> Any:
    emit(rec, stage="trace", event="start")
    t0 = time.perf_counter()
    jitted = jax.jit(fn)
    lowered = jitted.lower(*args)
    emit(rec, stage="trace", event="end", s=time.perf_counter() - t0,
         stablehlo_chars=len(lowered.as_text()))  # fmt: skip
    emit(rec, stage="compile", event="start")
    t0 = time.perf_counter()
    compiled = lowered.compile()
    dt = time.perf_counter() - t0
    emit(rec, stage="compile", event="end", s=dt, optimized_hlo_chars=len(compiled.as_text()))
    return compiled


def timed_run(jax: Any, rec: Path, label: str, fn: Any, *args: Any) -> Any:
    emit(rec, stage=label, event="start")
    t0 = time.perf_counter()
    out = jax.block_until_ready(fn(*args))
    emit(rec, stage=label, event="end", s=time.perf_counter() - t0)
    return out


def run_case(case: dict[str, Any], out_dir: Path, ic_dir: str | None) -> None:
    rec = out_dir / f"{case['name']}.jsonl"
    fh_log = (out_dir / f"{case['name']}.fh.log").open("w")
    faulthandler.enable(file=fh_log)
    faulthandler.dump_traceback_later(30, repeat=True, file=fh_log)

    emit(rec, stage="import", event="start")
    t0 = time.perf_counter()
    import jax

    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_enable_compilation_cache", False)
    if jax.default_backend() != "cpu":
        raise RuntimeError(f"backend {jax.default_backend()!r}, need cpu")
    import jax.numpy as jnp
    import numpy as np

    import prolix
    from prolix.physics import settle
    from scripts.benchmarks import bench_water_solver_old_vs_new as bench

    eng = bench._droplet_engine(jax)
    emit(rec, stage="import", event="end", s=time.perf_counter() - t0, prolix=prolix.__file__,
         jax=jax.__version__, cpus=len(os.sched_getaffinity(0)),
         xla_flags=os.environ.get("XLA_FLAGS", ""))  # fmt: skip

    n_w, seeds = bench.N_DROPLET, list(range(bench.DROPLET_SEEDS))
    waters = np.arange(3 * n_w).reshape(-1, 3)
    masses = np.tile([bench.MASS_O, bench.MASS_H, bench.MASS_H], n_w)
    ic_source = "lattice"
    if ic_dir and (Path(ic_dir) / "ic_droplet.npz").is_file():
        x, p = bench.load_ic(Path(ic_dir), "ic_droplet")
        ic_source = ic_dir
    else:
        one = np.asarray(bench.w4071._initial_lattice(n_w, 1, bench.ROH, bench.RHH)[0]).reshape(-1, 3)
        x = np.stack([one] * len(seeds))
        rng = np.random.default_rng(0)
        p = rng.normal(size=x.shape) * np.sqrt(masses[None, :, None] * bench.KT)
    emit(rec, stage="ic", event="end", s=0.0, source=ic_source)

    solver = bench.SOLVER[case["arm"]]
    original_core = settle._shake_water_core
    original_delta = settle._shake_water_newton_delta
    patch_solver(jax, settle, case["iters"], case["variant"])

    if case["kind"] == "solver":
        old = jnp.asarray(x[0])
        new = old + 0.02 * jnp.asarray(np.random.default_rng(1).normal(size=old.shape))

        def fn(a: Any, b: Any) -> Any:
            return settle.settle_positions(a, b, jnp.asarray(waters), water_position_solver=solver)

        compiled = timed_compile(jax, rec, fn, new, old)
        timed_run(jax, rec, "run1", compiled, new, old)
        out = timed_run(jax, rec, "run2", compiled, new, old)
        if case["variant"] in ("barrier", "loop"):
            settle._shake_water_newton_delta = original_delta
            settle._shake_water_core = functools.partial(original_core, n_iters=case["iters"])
            with jax.disable_jit():
                ref = fn(new, old)
            emit(rec, stage="equiv", event="end", s=0.0,
                 max_abs_diff=float(jnp.max(jnp.abs(out - ref))),
                 finite=bool(jnp.all(jnp.isfinite(out))))  # fmt: skip
        return

    def energy(r: Any, **_: Any) -> Any:
        return eng["energy"](r.reshape(1, n_w, 3, 3))[0]

    dt_fs = 0.5
    init, apply = settle.settle_langevin(
        energy, lambda r, dr: r + dr, dt=bench.akma(dt_fs), kT=bench.KT, gamma=0.0,
        mass=jnp.asarray(masses), water_indices=jnp.asarray(waters, dtype=jnp.int32),
        use_pallas=False, water_position_solver=solver,
    )  # fmt: skip
    emit(rec, stage="init", event="start")
    t0 = time.perf_counter()
    states = [
        init(jax.random.PRNGKey(7000 + s), jnp.asarray(x[s])).set(momentum=jnp.asarray(p[s]))
        for s in seeds
    ]
    state = jax.tree_util.tree_map(lambda *a: jnp.stack(a), *states)
    emit(rec, stage="init", event="end", s=time.perf_counter() - t0)
    step = jax.vmap(apply)

    if case["kind"] == "block":  # the exact program of the failing unit
        every = round(bench.SAMPLE_FS / dt_fs)

        def block(st: Any) -> Any:
            return jax.lax.fori_loop(0, every, lambda _i, c: step(c), st)

        compiled = timed_compile(jax, rec, block, state)
        state = timed_run(jax, rec, "run1_200steps", compiled, state)
        state = timed_run(jax, rec, "run2_200steps", compiled, state)
    else:  # one program, traced step count

        def n_steps(st: Any, n: Any) -> Any:
            return jax.lax.fori_loop(0, n, lambda _i, c: step(c), st)

        compiled = timed_compile(jax, rec, n_steps, state, jnp.int32(1))
        timed_run(jax, rec, "warm", compiled, state, jnp.int32(1))
        for n in STEP_COUNTS:
            out = timed_run(jax, rec, f"run_{n}", compiled, state, jnp.int32(n))
        state = out
    emit(rec, stage="final", event="end", s=0.0,
         finite=bool(np.all(np.isfinite(np.asarray(state.positions)))))  # fmt: skip


# --------------------------------------------------------------------------------- parent process


def read_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summarize(case: dict[str, Any], records: list[dict[str, Any]], status: str,
              elapsed: float, killed_at: float) -> dict[str, Any]:  # fmt: skip
    ends = {r["stage"]: r for r in records if r["event"] == "end"}
    open_stage = None
    if records and records[-1]["event"] == "start":
        open_stage = records[-1]["stage"]
    row: dict[str, Any] = {**case, "status": status, "elapsed_s": round(elapsed, 2),
                           "open_stage": open_stage}  # fmt: skip
    for stage, r in ends.items():
        row[f"{stage}_s"] = round(r["s"], 4)
        for key in ("optimized_hlo_chars", "stablehlo_chars", "max_abs_diff", "finite",
                    "prolix", "jax", "cpus", "source"):  # fmt: skip
            if key in r:
                row[key] = r[key]
    if open_stage is not None:
        starts = [r for r in records if r["stage"] == open_stage and r["event"] == "start"]
        if starts and "t" in starts[-1]:
            row["open_stage_s"] = round(killed_at - starts[-1]["t"], 2)
    return row


def outcome_fields(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Fields the sidecar conditions read; -1 means not measured."""
    by = {r["name"]: r for r in rows}
    h, s = by.get("apply_H_it5_orig", {}), by.get("apply_S_it5_orig", {})
    timed_out = s.get("status") == "timeout" and s.get("open_stage") == "compile"
    s_compile = s.get("compile_s", -1.0)
    if timed_out:
        # Lower bound: the case's elapsed time minus everything that finished before compile.
        done = sum(s.get(f"{k}_s", 0.0) for k in ("import", "init", "trace"))
        s_compile = max(0.0, s["elapsed_s"] - done)

    def per_step(r: dict[str, Any]) -> float:
        return r["run_1000_s"] / 1000.0 if "run_1000_s" in r else -1.0

    return {
        "h_compile_s": h.get("compile_s", -1.0),
        "s_compile_lb_s": s_compile,
        "s_compile_timed_out": timed_out,
        "h_run_per_step_s": per_step(h),
        "s_run_per_step_s": per_step(s),
    }


def git_sha() -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True, timeout=30).stdout.strip()  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", help="result JSON")
    ap.add_argument("--work-dir", help="per-case logs (default: <out>.cases)")
    ap.add_argument("--ic-dir", help="directory holding ic_droplet.npz (read only)")
    ap.add_argument("--budget-s", type=float, default=2000.0)
    ap.add_argument("--only", help="comma-separated case names")
    ap.add_argument("--child", help=argparse.SUPPRESS)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.child:
        run_case(json.loads(args.child), Path(args.work_dir), args.ic_dir)
        return 0
    if not args.out:
        ap.error("--out is required")

    out = Path(args.out)
    work = Path(args.work_dir or f"{args.out}.cases")
    work.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    selected = [c for c in cases() if not args.only or c["name"] in args.only.split(",")]
    start, rows = time.monotonic(), []
    for case in selected:
        left = args.budget_s - (time.monotonic() - start)
        if left < 30:
            rows.append({**case, "status": "skipped_budget"})
        else:
            for suffix in (".jsonl", ".fh.log", ".log"):
                (work / f"{case['name']}{suffix}").unlink(missing_ok=True)
            env = dict(os.environ, JAX_PLATFORMS="cpu")
            if case["variant"] in FLAG_VARIANTS:
                env["XLA_FLAGS"] = FLAG_VARIANTS[case["variant"]]
            else:
                env.pop("XLA_FLAGS", None)
            cmd = [sys.executable, str(Path(__file__).resolve()), "--child", json.dumps(case),
                   "--work-dir", str(work)]  # fmt: skip
            if args.ic_dir:
                cmd += ["--ic-dir", args.ic_dir]
            t0 = time.monotonic()
            with (work / f"{case['name']}.log").open("w") as log:
                proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                        start_new_session=True)  # fmt: skip
                try:
                    code = proc.wait(timeout=min(case["timeout"], left))
                    status = "ok" if code == 0 else f"exit_{code}"
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                    status = "timeout"
            rows.append(summarize(case, read_records(work / f"{case['name']}.jsonl"), status,
                                  time.monotonic() - t0, time.time()))  # fmt: skip
        logger.info("RESULT %s", json.dumps(rows[-1]))
        # Rewrite after every case so a killed job keeps what finished.
        payload = {"git_sha": git_sha(), **outcome_fields(rows), "cases": rows}
        out.write_text(json.dumps(payload, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
