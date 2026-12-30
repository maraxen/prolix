"""Are the order-3 and order-4 PME programs the same before and after adding order 5?

Runs one workload under two source trees (``--base-tree`` and this one), each in its own process with
``JAX_DUMP_IR_TO`` so that every module JAX lowers is written out, and compares the module texts per
interpolation order. Debug locations and the tree path are removed before hashing. Controls: a second
copy of the base tree must hash identically (A/A), and the order-5 modules of this tree must differ
from its order-4 modules.

One short GPU unit, so there is no resume path; a preempted job is run again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger("pme_programs")


def workload(order: int, cpu: bool = False) -> None:
    """Compile the PME paths at ``order``: context fast path, EnsemblePlan fused step, direct calls."""
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import numpy as np
    import openmm as mm
    from jax._src.interpreters import mlir
    from openmm import app, unit
    from prolix.openmm import ProlixContext, ProlixOpenMMConfig
    from prolix.physics.pme import spme_energy_with_forces, spme_reciprocal_energy
    from prolix.physics.pme_pallas import gather_pallas, spread_charges_pallas
    from test_ensemble_plan_skin_rebuild import _make_test_bundle

    # Triton modules are embedded as bytecode carrying file and line, which text stripping cannot
    # reach; lower every tree without source locations.
    mlir.source_info_to_location = lambda *a, **k: mlir.ir.Location.unknown()

    ff = app.ForceField("amber14/tip3p.xml")
    for shape in ("cubic", "dodecahedron"):
        modeller = app.Modeller(app.Topology(), unit.Quantity([], unit.nanometer))
        if shape == "cubic":
            modeller.addSolvent(ff, boxSize=mm.Vec3(2.5, 2.5, 2.5) * unit.nanometer)
        else:
            d = 2.8
            vectors = (mm.Vec3(d, 0, 0), mm.Vec3(0, d, 0), mm.Vec3(d / 2, d / 2, d * 2**0.5 / 2))
            modeller.addSolvent(ff, boxVectors=tuple(v * unit.nanometer for v in vectors))
        system = ff.createSystem(
            modeller.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * unit.nanometer,
            constraints=app.HBonds, rigidWater=True,
        )  # fmt: skip
        system.setDefaultPeriodicBoxVectors(*modeller.topology.getPeriodicBoxVectors())
        integrator = mm.LangevinMiddleIntegrator(
            300 * unit.kelvin, 1 / unit.picosecond, 0.002 * unit.picoseconds
        )
        ctx = ProlixContext(
            system, integrator, config=ProlixOpenMMConfig(precision="mixed", pme_order=order)
        )
        ctx.setPositions(modeller.positions)
        ctx.getState(getEnergy=True, getForces=True)
        ctx.setVelocitiesToTemperature(300 * unit.kelvin, 1)
        ctx.step(3)

    from prolix.api.ensemble_plan import EnsemblePlan
    from prolix.knob_surface import KnobSurface, NonbondedControls

    ks = KnobSurface(
        nonbonded=NonbondedControls(
            pme_order=order, cutoff_angstrom=9.0, pme_grid_dims=(24, 24, 24)
        )
    )
    if not cpu:  # the Morton runner is a GPU path
        plan = EnsemblePlan.from_bundle(
            _make_test_bundle(cutoff=9.0, seed=1), knob_surface=ks,
            nonbonded_engine="morton_tile_pairs", precision="single",
        )  # fmt: skip
        plan.run(3, 0.5, 0.6, seed=0, run_mode="inference", use_neighbor_list=True)

    rng = np.random.default_rng(0)
    n = 64
    dims = (16, 18, 16)
    for box in (np.diag([12.0, 13.0, 11.0]), np.array([[12, 0, 0], [1.8, 12.5, 0], [5, 4, 10.5]])):
        tri = bool(np.any(np.tril(box, -1)))
        cell = jnp.asarray(box if tri else np.diag(box))
        pos = jnp.asarray(rng.random((n, 3)) @ box)
        q = jnp.asarray(rng.standard_normal(n))
        mask = jnp.ones(n, dtype=bool)
        for use_pallas in (False, True):
            jax.jit(
                jax.value_and_grad(
                    lambda p, c, b, u=use_pallas: spme_energy_with_forces(
                        p, c, mask, b, dims, 0.34, order, u
                    ),
                    argnums=(0, 1, 2),
                )
            )(pos, q, cell)
        jax.jit(
            jax.value_and_grad(
                lambda p, b: spme_reciprocal_energy(p, q, mask, b, dims, 0.34, order)
            )
        )(pos, cell)
        p32, q32, c32 = (a.astype(jnp.float32) for a in (pos, q, cell))
        for interpret in (True,) if cpu else (False, True):
            mesh = jax.jit(
                lambda p, c, b, i=interpret: spread_charges_pallas(
                    p, c, mask, b, dims, order, interpret=i, is_triclinic=tri
                )
            )(p32, q32, c32)
            jax.jit(
                lambda p, c, b, t, i=interpret: gather_pallas(
                    p, c, mask, b, t, dims, order, interpret=i, is_triclinic=tri
                )
            )(p32, q32, c32, mesh)


def normalise(text: str, tree: Path) -> str:
    text = text.replace(str(tree), "<tree>")
    text = re.sub(r"^#loc.*$\n?", "", text, flags=re.MULTILINE)
    return re.sub(r" loc\((?:[^()]|\((?:[^()]|\([^()]*\))*\))*\)", "", text)


def module_hashes(dump: Path, tree: Path) -> Counter:
    """Multiset of ``name:sha256`` over every dumped module (compile counter dropped from names)."""
    out: Counter = Counter()
    for path in sorted(dump.glob("*.mlir")):
        name = re.sub(r"^jax_ir\d+_", "", path.name)
        digest = hashlib.sha256(normalise(path.read_text(), tree).encode()).hexdigest()
        out[f"{name}:{digest}"] += 1
    return out


def run_tree(tree: Path, order: int, dump: Path, cpu: bool) -> Counter:
    dump.mkdir(parents=True, exist_ok=True)
    for old in dump.glob("*.mlir"):
        old.unlink()
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(tree / "src"), str(tree / "tests")])
    env["JAX_DUMP_IR_TO"] = str(dump)
    env.pop("JAX_COMPILATION_CACHE_DIR", None)
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--workload", str(order)]
        + (["--cpu"] if cpu else []),
        check=True, env=env, cwd=tree,
    )  # fmt: skip
    hashes = module_hashes(dump, tree)
    if not hashes:
        raise SystemExit(f"no modules dumped to {dump} for tree {tree}")
    return hashes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workload", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--base-tree", type=Path)
    ap.add_argument("--base-tree-copy", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--cpu", action="store_true", help="narrower CPU comparison (own sidecar)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.workload is not None:
        import jax
        import prolix

        logger.info("prolix from %s", prolix.__file__)
        if jax.default_backend() != ("cpu" if args.cpu else "gpu"):
            raise SystemExit(f"wrong backend {jax.default_backend()}")
        workload(args.workload, args.cpu)
        return 0

    work = args.out.resolve().parent / "ir"  # children run in their own tree
    result: dict = {"orders": {}}
    pallas_modules = 0
    head4: Counter = Counter()
    for order in (3, 4):
        base = run_tree(args.base_tree.resolve(), order, work / f"base_{order}", args.cpu)
        copy = run_tree(args.base_tree_copy.resolve(), order, work / f"copy_{order}", args.cpu)
        head = run_tree(ROOT, order, work / f"head_{order}", args.cpu)
        if order == 4:
            head4 = head
        texts = (p.read_text() for p in (work / f"head_{order}").glob("*.mlir"))
        pallas_modules += sum(1 for t in texts if "xla.gpu.triton" in t and '"pme_' in t)
        result["orders"][str(order)] = {
            "n_modules": sum(head.values()),
            "only_in_base": sorted((base - head).elements()),
            "only_in_head": sorted((head - base).elements()),
            "aa_differences": sum(((base - copy) + (copy - base)).values()),
        }
    head5 = run_tree(ROOT, 5, work / "head_5", args.cpu)
    rows = result["orders"].values()
    result.update(
        n_modules=sum(r["n_modules"] for r in rows),
        n_differing=sum(len(r["only_in_base"]) + len(r["only_in_head"]) for r in rows),
        aa_differences=sum(r["aa_differences"] for r in rows),
        n_order5_vs_order4_differing=sum((head5 - head4).values()),
        n_pallas_pme_modules=pallas_modules,
    )
    args.out.write_text(json.dumps(result, indent=1))
    flat = {k: v for k, v in result.items() if k != "orders"}
    logger.info("%s", flat)
    if os.environ.get("BTH_RESULTS_PATH"):
        Path(os.environ["BTH_RESULTS_PATH"]).write_text(json.dumps(flat))
    return 0


if __name__ == "__main__":
    sys.exit(main())
