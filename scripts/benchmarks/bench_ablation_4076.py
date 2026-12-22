"""Debt #4076: ablation of the Pure-Pallas +0.026 ms/rep regression (L40S, 7a_ord3_54).

One driver measures two source trees (064ba54d, 3538cb0), so each commit is timed with the
same system builder, knobs, environment and timing loop. 2x2x2 factorial:
source tree x solute HBonds constraints {0, 1221} x tile order {serpentine_grid2d, hilbert3d},
plus one anchor cell with the historical 064ba54d benchmark knobs.

Why not {auto, serpentine_grid2d}: at both commits "auto" resolves to serpentine_grid2d for an
orthorhombic box with x, y >= 12 A, so that contrast is degenerate.

Usage (repository root):
  python scripts/benchmarks/bench_ablation_4076.py --self-test              # no JAX
  python scripts/benchmarks/bench_ablation_4076.py --prepare --trees-dir D  # needs git
  python scripts/benchmarks/bench_ablation_4076.py --smoke --trees-dir D --cells-dir C --out S.json
  python scripts/benchmarks/bench_ablation_4076.py --trees-dir D --cells-dir C --out R.json
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

logger = logging.getLogger("ablation_4076")

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_VERSION = "ablation_4076_v1"
SHAS = {"old": "064ba54d", "new": "3538cb0"}
ORDERS = ("serpentine_grid2d", "hilbert3d")
N_CONSTRAINTS = 1221
BATCH_SIZES = (32, 16, 1)
DECISION_B = 32
# Historical pair this ablation explains: 0.1639 -> 0.1902 ms/rep at B=32.
HISTORICAL_DELTA_MS = 0.0263
BUDGET_MS = 0.160
N_BOOT = 20000
TREE_PATHS = (
    "src",
    "scripts",
    "pyproject.toml",
    "data/pdb/dhfr_jac_benchmark.pdb",
    "data/pdb/dhfr_jac_benchmark_system.xml",
)
MANIFEST = ".tree_manifest.json"


def _cells() -> list[dict[str, Any]]:
    """Return the 8 factorial cells plus the historical anchor cell."""
    cells = [
        {
            "name": f"{tree}_c{n}_{order}",
            "tree": tree,
            "n_constraints": n,
            "order": order,
            # Pinned across the factorial at the 3538cb0 benchmark values.
            "cmm_frequency": 100,
            "dispersion_correction": False,
        }
        for tree in SHAS
        for n in (0, N_CONSTRAINTS)
        for order in ORDERS
    ]
    cells.append(
        {
            "name": "anchor_old_historical",
            "tree": "old",
            "n_constraints": 0,
            "order": "auto",
            "cmm_frequency": 1,
            "dispersion_correction": True,
        }
    )
    return cells


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree_digest(tree: Path) -> str:
    """Digest of every file in an extracted tree, excluding bytecode and the manifest."""
    digest = hashlib.sha256()
    for path in sorted(tree.rglob("*")):
        if path.is_file() and path.name != MANIFEST and "__pycache__" not in path.parts:
            digest.update(f"{path.relative_to(tree).as_posix()}\0{_sha256(path)}\n".encode())
    return digest.hexdigest()


def prepare_trees(trees_dir: Path) -> None:
    """Extract both commits with `git archive` and stamp each with its content digest."""
    for tree, sha in SHAS.items():
        dest = trees_dir / tree
        if (dest / MANIFEST).exists():
            verify_tree(trees_dir, tree)
            continue
        dest.mkdir(parents=True, exist_ok=False)
        with tempfile.NamedTemporaryFile(suffix=".tar", dir=trees_dir) as tar:
            subprocess.run(
                ["git", "-C", str(ROOT), "archive", "--format=tar", "-o", tar.name, sha, "--", *TREE_PATHS],
                check=True,
            )
            subprocess.run(["tar", "-xf", tar.name, "-C", str(dest)], check=True)
        full = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", sha], check=True, capture_output=True, text=True
        ).stdout.strip()
        (dest / MANIFEST).write_text(json.dumps({"sha": full, "digest": _tree_digest(dest)}))
        logger.info("prepared %s = %s", tree, full)


def verify_tree(trees_dir: Path, tree: str) -> dict[str, str]:
    """Return the manifest of an extracted tree, raising if the files no longer match it."""
    dest = trees_dir / tree
    manifest = json.loads((dest / MANIFEST).read_text())
    if not manifest["sha"].startswith(SHAS[tree]):
        raise RuntimeError(f"{dest}: manifest sha {manifest['sha']} is not {SHAS[tree]}")
    if _tree_digest(dest) != manifest["digest"]:
        raise RuntimeError(f"{dest}: files differ from manifest; delete it and --prepare again")
    return manifest


# --------------------------------------------------------------------------- child process


def _build_bundle(b_dhfr: Any, n_constraints: int) -> Any:
    """DHFR_24k float32 bundle, following the 3538cb0 lever4 benchmark builder.

    With ``n_constraints == 0`` all solute bonds stay harmonic (the 064ba54d system).
    """
    import jax.numpy as jnp

    from prolix.physics.system import make_bundle_from_system

    sys_data = b_dhfr._build_dhfr_system_dict(b_dhfr._resolve_ff_path())
    sys_dict, positions, box_vec, water_indices, masses, exclusion_spec, _ = sys_data
    masses_np = np.asarray(masses, dtype=np.float64)
    bonds = np.asarray(sys_dict["bonds"], dtype=np.int32)
    bond_params = np.asarray(sys_dict["bond_params"], dtype=np.float64)

    ns = SimpleNamespace(
        positions=jnp.asarray(positions, dtype=jnp.float64),
        box_size=jnp.asarray(box_vec, dtype=jnp.float64),
        masses=jnp.asarray(masses, dtype=jnp.float64),
        charges=jnp.asarray(sys_dict["charges"], dtype=jnp.float64),
        sigmas=jnp.asarray(sys_dict["sigmas"], dtype=jnp.float64),
        epsilons=jnp.asarray(sys_dict["epsilons"], dtype=jnp.float64),
        bonds=jnp.asarray(bonds, dtype=jnp.int32),
        bond_params=jnp.asarray(bond_params, dtype=jnp.float64),
        angles=sys_dict["angles"],
        angle_params=sys_dict["angle_params"],
        dihedrals=sys_dict["dihedrals"],
        dihedral_params=sys_dict["dihedral_params"],
        impropers=sys_dict["impropers"],
        improper_params=sys_dict["improper_params"],
        water_indices=water_indices,
        pme_alpha=b_dhfr.PME_ALPHA,
        nonbonded_cutoff=b_dhfr.NONBONDED_CUTOFF,
    )
    if n_constraints:
        is_h = (masses_np[bonds[:, 0]] < 2.0) | (masses_np[bonds[:, 1]] < 2.0)
        if int(is_h.sum()) != n_constraints:
            raise RuntimeError(f"expected {n_constraints} H bonds, found {int(is_h.sum())}")
        ns.bonds = jnp.asarray(bonds[~is_h], dtype=jnp.int32)
        ns.bond_params = jnp.asarray(bond_params[~is_h], dtype=jnp.float64)
        ns.constraint_pairs = jnp.asarray(bonds[is_h], dtype=jnp.int32)
        ns.constraint_lengths = jnp.asarray(bond_params[is_h, 0], dtype=jnp.float64)

    bundle = make_bundle_from_system(
        ns, boundary_condition="periodic", exclusion_spec=exclusion_spec, use_size_buckets=False
    )
    n_real = int(bundle.n_atoms)
    f32 = {
        name: jnp.asarray(getattr(bundle, name), dtype=jnp.float32)
        for name in ("positions", "charges", "sigmas", "epsilons", "masses")
    }
    f32["positions"] = f32["positions"].at[:n_real].set(jnp.asarray(positions, dtype=jnp.float32))
    f32["box"] = jnp.diag(jnp.asarray(box_vec, dtype=jnp.float32))
    if n_constraints:
        f32["constraint_lengths"] = jnp.asarray(bundle.constraint_lengths, dtype=jnp.float32)
    return dataclasses.replace(bundle, **f32)


def run_child(spec: dict[str, Any]) -> dict[str, Any]:
    """Time one (cell, B) in this process. The parent sets PYTHONPATH and PROLIX_* env."""
    import jax

    jax.config.update("jax_enable_x64", True)

    import prolix
    import scripts.experiments.bench_dhfr_parity as b_dhfr
    from prolix.api.ensemble_plan import EnsemblePlan
    from prolix.knob_surface import KnobSurface, NonbondedControls, ThermostatControls

    tree = Path(spec["tree_path"]).resolve()
    for module in (prolix, b_dhfr):
        if not Path(module.__file__).resolve().is_relative_to(tree):
            raise RuntimeError(f"{module.__name__} imported from {module.__file__}, not {tree}")
    if jax.default_backend() != "gpu" and not spec["allow_cpu"]:
        raise RuntimeError(f"backend is {jax.default_backend()}, expected gpu")

    cell = spec["cell"]
    bundle = _build_bundle(b_dhfr, cell["n_constraints"])
    mask = getattr(bundle, "constraint_mask", None)
    found = 0 if mask is None else int(np.asarray(mask).sum())
    if found != cell["n_constraints"]:
        raise RuntimeError(f"bundle carries {found} constraints, expected {cell['n_constraints']}")

    knobs = KnobSurface(
        thermostat=ThermostatControls(cmm_frequency=cell["cmm_frequency"]),
        nonbonded=NonbondedControls(
            nonbonded_method="prolate_pme",
            cutoff_angstrom=7.0,
            pme_grid_dims=(54, 54, 54),
            pme_order=3,
            dispersion_correction=cell["dispersion_correction"],
        ),
    )
    batch = spec["B"]
    t_compile = time.perf_counter()
    plan = EnsemblePlan.from_bundles(
        [bundle] * batch,
        use_pallas=True,
        use_pallas_pme=True,
        nonbonded_engine="morton_tile_pairs",
        precision="single",
        knob_surface=knobs,
    )
    run_kw = dict(
        dt=2.0,
        kT=0.596,
        gamma=1.0,
        run_mode="inference",
        use_pallas=True,
        use_neighbor_list=True,
        nl_update_every=20,
        use_pallas_pme=True,
        nonbonded_engine="morton_tile_pairs",
        precision="single",
    )

    def _run(seed: int) -> list[Any]:
        result = plan.run(n_steps=spec["n_steps"], seed=seed, **run_kw)
        trajs = list(result) if isinstance(result, (list, tuple)) else [result]
        jax.block_until_ready([t.positions for t in trajs])
        return trajs

    # Warm up with the timed n_steps so no shape-dependent compile lands in trial 1.
    _run(1)
    compile_s = time.perf_counter() - t_compile

    ms_rep: list[float] = []
    for trial in range(spec["n_trials"]):
        t0 = time.perf_counter()
        trajs = _run(2 + trial)
        ms_rep.append((time.perf_counter() - t0) / spec["n_steps"] * 1000.0 / batch)
    if not all(np.all(np.isfinite(np.asarray(t.positions))) for t in trajs):
        raise RuntimeError("non-finite trajectory")

    return {
        "ms_per_step_per_replica": ms_rep,
        "warmup_plus_compile_s": compile_s,
        "n_constraints": found,
        "device": jax.devices()[0].device_kind,
        "prolix_file": str(prolix.__file__),
        "tile_sort_order": os.environ.get("PROLIX_TILE_SORT_ORDER", ""),
        "ffi_nonbonded": os.environ.get("PROLIX_FFI_NONBONDED", ""),
        "ffi_spme": os.environ.get("PROLIX_FFI_SPME", ""),
    }


# --------------------------------------------------------------------------- parent


def _child_env(tree: Path, order: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("PROLIX_")}
    env.pop("BTH_RESULTS_PATH", None)
    env["PYTHONPATH"] = f"{tree / 'src'}:{tree}"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PROLIX_TILE_SORT_ORDER"] = order
    env["PROLIX_FFI_NONBONDED"] = "0"
    env["PROLIX_FFI_SPME"] = "0"
    return env


def _atomic_write(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def _payload_sha(result: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()


def run_unit(spec: dict[str, Any], out: Path, timeout_s: float) -> dict[str, Any] | None:
    """Run one unit in its own process, or reuse a stamped result with identical inputs."""
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    if out.exists():
        try:
            old = json.loads(out.read_text())
            if old["input_sha256"] == key and old["payload_sha256"] == _payload_sha(old["result"]):
                logger.info("reuse %s", out.name)
                return old["result"]
        except (ValueError, KeyError) as exc:
            logger.warning("discarding unreadable %s: %s", out, exc)
    result_path = out.with_suffix(".result")
    result_path.unlink(missing_ok=True)
    cmd = [sys.executable, str(Path(__file__).resolve()), "--child", json.dumps(spec), "--out", str(result_path)]
    log_path = out.with_suffix(".log")
    with log_path.open("w") as log:
        try:
            proc = subprocess.run(
                cmd,
                env=_child_env(Path(spec["tree_path"]), spec["cell"]["order"]),
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            logger.error("timeout %s (see %s)", out.name, log_path)
            return None
    if proc.returncode != 0 or not result_path.exists():
        logger.error("unit %s failed rc=%d (see %s)", out.name, proc.returncode, log_path)
        return None
    result = json.loads(result_path.read_text())
    _atomic_write(out, {"input_sha256": key, "payload_sha256": _payload_sha(result), "spec": spec, "result": result})
    result_path.unlink()
    return result


def bootstrap_medians(procs: list[list[float]], rng: np.random.Generator, n_boot: int = N_BOOT) -> np.ndarray:
    """Hierarchical bootstrap (processes, then trials) of the mean per-process median."""
    data = np.asarray(procs, dtype=np.float64)  # (n_proc, n_trial)
    n_proc, n_trial = data.shape
    p_idx = rng.integers(0, n_proc, size=(n_boot, n_proc))
    t_idx = rng.integers(0, n_trial, size=(n_boot, n_proc, n_trial))
    return np.median(data[p_idx[..., None], t_idx], axis=2).mean(axis=1)


def analyse(times: dict[str, list[list[float]]], seed: int = 4076) -> dict[str, Any]:
    """Decompose the historical delta at the decision batch size.

    ``times[cell_name]`` is (n_proc, n_trial) ms/step/replica. With serpentine order:
    total = new,1221 - anchor = knobs + constraints + source range, exactly (Shapley over the
    2x2 of constraints x source tree; the interaction is split evenly and also reported).
    """
    rng = np.random.default_rng(seed)
    point = {k: float(np.median(np.asarray(v), axis=1).mean()) for k, v in times.items()}
    boot = {k: bootstrap_medians(v, rng) for k, v in times.items()}

    def _components(x: dict[str, Any]) -> dict[str, Any]:
        s = "serpentine_grid2d"
        o0, o1 = x[f"old_c0_{s}"], x[f"old_c{N_CONSTRAINTS}_{s}"]
        n0, n1 = x[f"new_c0_{s}"], x[f"new_c{N_CONSTRAINTS}_{s}"]
        anchor = x["anchor_old_historical"]
        return {
            "total": n1 - anchor,
            "knobs": o0 - anchor,
            "constraints": 0.5 * ((o1 - o0) + (n1 - n0)),
            "source": 0.5 * ((n0 - o0) + (n1 - o1)),
            "interaction": (n1 - n0) - (o1 - o0),
            "order_hilbert": x[f"new_c{N_CONSTRAINTS}_hilbert3d"] - n1,
        }

    est = _components(point)
    draws = _components(boot)
    out: dict[str, Any] = {}
    for name, value in est.items():
        lo, hi = np.percentile(draws[name], [2.5, 97.5])
        out[f"delta_{name}_ms"] = float(value)
        out[f"delta_{name}_ci_lo"] = float(lo)
        out[f"delta_{name}_ci_hi"] = float(hi)

    total = out["delta_total_ms"]
    out["reproduced"] = bool(out["delta_total_ci_lo"] > 0 and total >= 0.5 * HISTORICAL_DELTA_MS)
    shares = {
        name: out[f"delta_{name}_ms"] / total
        for name in ("knobs", "constraints", "source")
        if out["reproduced"] and out[f"delta_{name}_ci_lo"] > 0
    }
    out["max_sig_share"] = float(max(shares.values(), default=0.0))
    out["sum_sig_share"] = float(sum(shares.values()))
    out["top_component"] = max(shares, key=shares.__getitem__) if shares else "none"

    head = [f"new_c{N_CONSTRAINTS}_{order}" for order in ORDERS]
    best = min(head, key=point.__getitem__)
    out["head_best_cell"] = best
    out["head_best_ms"] = point[best]
    out["head_best_ci_hi"] = float(np.percentile(boot[best], 97.5))
    out["head_within_budget"] = bool(out["head_best_ci_hi"] <= BUDGET_MS)
    out["anchor_old_ms"] = point["anchor_old_historical"]
    out["cell_ms"] = point
    out["cell_ci95"] = {k: [float(q) for q in np.percentile(v, [2.5, 97.5])] for k, v in boot.items()}
    return out


def self_test() -> None:
    """Synthetic controls for the decision statistics: one positive, one negative, one split."""
    rng = np.random.default_rng(0)
    names = [c["name"] for c in _cells()]

    def _synth(effect_cons: float, effect_src: float) -> dict[str, list[list[float]]]:
        out = {}
        for name in names:
            base = 0.164
            if f"_c{N_CONSTRAINTS}_" in name:
                base += effect_cons
            if name.startswith("new_"):
                base += effect_src
            out[name] = (base + rng.normal(0.0, 0.0005, size=(3, 5))).tolist()
        return out

    one = analyse(_synth(0.026, 0.0))
    assert one["reproduced"] and one["top_component"] == "constraints" and one["max_sig_share"] >= 0.7, one
    null = analyse(_synth(0.0, 0.0))
    assert not null["reproduced"] and null["top_component"] == "none", null
    split = analyse(_synth(0.013, 0.013))
    assert split["reproduced"] and split["max_sig_share"] < 0.7 <= split["sum_sig_share"], split
    logger.info("self-test passed")


def _emit(out: Path, payload: dict[str, Any]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(out, payload)
    results_path = os.environ.get("BTH_RESULTS_PATH")
    if results_path:
        Path(results_path).write_text(json.dumps(payload))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trees-dir", type=Path, help="directory holding the extracted source trees")
    parser.add_argument("--cells-dir", type=Path, help="per-unit results and logs (resume state)")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--n-procs", type=int, default=3)
    parser.add_argument("--n-trials", type=int, default=5)
    parser.add_argument("--n-steps", type=int, default=500)
    parser.add_argument("--unit-timeout-s", type=float, default=900.0)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="every cell once at B=1, 40 steps")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--child", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)

    if args.child:
        _atomic_write(args.out, run_child(json.loads(args.child)))
        return 0
    if args.self_test:
        self_test()
        return 0
    if args.trees_dir is None:
        parser.error("--trees-dir is required")
    trees_dir = args.trees_dir.resolve()
    if args.prepare:
        trees_dir.mkdir(parents=True, exist_ok=True)
        prepare_trees(trees_dir)
        return 0
    if args.cells_dir is None or args.out is None:
        parser.error("--cells-dir and --out are required")
    if args.n_trials < 5 and not args.smoke:
        parser.error("--n-trials must be >= 5 (sprint gate)")

    manifests = {tree: verify_tree(trees_dir, tree) for tree in SHAS}
    n_procs, n_trials, n_steps = (1, 1, 40) if args.smoke else (args.n_procs, args.n_trials, args.n_steps)
    batches = (1,) if args.smoke else BATCH_SIZES
    cells_dir = args.cells_dir.resolve()
    cells_dir.mkdir(parents=True, exist_ok=True)
    driver_sha = _sha256(Path(__file__))

    # Random order within each process round, so drift in the node does not align with a factor.
    shuffler = random.Random(4076)
    units = []
    for rep in range(n_procs):
        block = [(cell, batch, rep) for cell in _cells() for batch in batches]
        shuffler.shuffle(block)
        units.extend(block)

    results: dict[tuple[str, int], list[list[float]]] = {}
    failed: list[str] = []
    compile_s: list[float] = []
    devices: set[str] = set()
    for cell, batch, rep in units:
        name = f"{cell['name']}_B{batch}_p{rep}"
        spec = {
            "cell": cell,
            "B": batch,
            "proc": rep,
            "n_trials": n_trials,
            "n_steps": n_steps,
            "allow_cpu": args.allow_cpu,
            "tree_path": str(trees_dir / cell["tree"]),
            "tree_digest": manifests[cell["tree"]]["digest"],
            "driver_sha256": driver_sha,
        }
        result = run_unit(spec, cells_dir / f"{name}.json", args.unit_timeout_s)
        if result is None:
            failed.append(name)
            continue
        results.setdefault((cell["name"], batch), []).append(result["ms_per_step_per_replica"])
        compile_s.append(result["warmup_plus_compile_s"])
        devices.add(result["device"])

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "smoke": args.smoke,
        "valid": not failed and len(devices) == 1,
        "n_failed_units": len(failed),
        "failed_units": failed,
        "devices": sorted(devices),
        "sha_old": manifests["old"]["sha"],
        "sha_new": manifests["new"]["sha"],
        "n_procs": n_procs,
        "n_trials": n_trials,
        "n_steps": n_steps,
        "median_warmup_plus_compile_s": float(np.median(compile_s)) if compile_s else 0.0,
    }
    if payload["valid"] and not args.smoke:
        payload |= analyse({name: v for (name, b), v in results.items() if b == DECISION_B})
        payload["ms_by_batch"] = {
            f"{name}_B{b}": float(np.median(np.asarray(v), axis=1).mean()) for (name, b), v in results.items()
        }
    _emit(args.out, payload)
    logger.info("valid=%s failed=%d out=%s", payload["valid"], len(failed), args.out)
    return 0 if payload["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
