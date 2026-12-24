"""Per-term energy and force adapters for the parity ladder (spec 261223 FR-1).

Module imports are stdlib and NumPy only, so this file runs in either interpreter: the uv
environment (engines ``reference4``, ``reference5``, ``exact``, ``prolix``) or the OpenMM venv
(engine ``openmm``; ``scripts/slurm/openmm_cuda_python.sh``). JAX, prolix and OpenMM are imported
inside the functions that need them.

One unit is one engine on one input file::

    python scripts/validation/_parity_adapters.py --engine openmm --in in.npz --out out.npz

An input is the array dict of :data:`INPUT_KEYS`. Outputs hold ``E_<term>`` / ``F_<term>`` in
kcal/mol and kcal/(mol A); the Prolix unit holds the float32 production total (``E32_total``,
``F32_total``) and per-term ``E32_*`` / ``E64_*``. ``make_bundle_from_system`` keeps float64
arrays when x64 is on, so every ``32`` number is computed in a child process with x64 off and its
dtypes are asserted (``production_dtype``).
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

_DIR = Path(__file__).resolve().parent
_REPO = _DIR.parents[1]
for _p in (_DIR, _REPO / "scripts" / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _ewald_reference as ref  # noqa: E402

log = logging.getLogger("_parity_adapters")

TERMS = ref.TERMS
# "prolix32" is the float32 half of "prolix"; it needs its own process with x64 off.
ENGINES = ("reference4", "reference5", "exact", "openmm", "prolix", "prolix32")
FLOAT32_TIMEOUT_S = 3000
INPUT_KEYS = (
    "positions", "box", "charges", "sigmas", "epsilons", "exceptions",
    "alpha", "cutoff", "switch", "grid",
)  # fmt: skip
KJ_PER_KCAL = 4.184
WATER_CHARGES = (-0.834, 0.417, 0.417)
BAR_PER_KCAL_MOL_A3 = 69476.95
FD_ATOMS = 30
FD_STEP_A = 1e-5
# Direct Coulomb is truncated, so the energy jumps when a pair crosses the cutoff.
FD_CUTOFF_MARGIN_A = 10 * FD_STEP_A


# --------------------------------------------------------------------------- inputs
def inputs_from_record(rec: dict, grid: int, positions: np.ndarray | None = None) -> dict:
    """Array dict from a gold JSON record; ``positions`` overrides for stored frames."""
    return {
        "positions": np.asarray(rec["positions_A"] if positions is None else positions, float),
        "box": np.asarray(rec["box_A"], float),
        "charges": np.asarray(rec["charges"], float),
        "sigmas": np.asarray(rec["sigmas_A"], float),
        "epsilons": np.asarray(rec["epsilons_kcal"], float),
        "exceptions": np.asarray(rec["omm_exceptions"], float),
        "alpha": float(rec["pme_alpha_per_angstrom"]),
        "cutoff": float(rec["cutoff_angstrom"]),
        "switch": float(rec["switch_distance_angstrom"]),
        "grid": int(grid),
    }


def molecules(n_atoms: int, exceptions: np.ndarray) -> list[np.ndarray]:
    """Connected components of the exception graph, each a sorted index array."""
    parent = list(range(n_atoms))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in np.asarray(exceptions)[:, :2].astype(np.int64):
        a, b = find(int(i)), find(int(j))
        if a != b:
            parent[a] = b
    groups: dict[int, list[int]] = {}
    for i in range(n_atoms):
        groups.setdefault(find(i), []).append(i)
    return [np.array(g) for g in groups.values()]


def atom_classes(charges: np.ndarray, exceptions: np.ndarray) -> dict[str, np.ndarray]:
    """Boolean masks ``water`` / ``ion`` / ``solute``; counts must add up to the atom count."""
    n = len(charges)
    masks = {name: np.zeros(n, dtype=bool) for name in ("water", "ion", "solute")}
    for mol in molecules(n, exceptions):
        if len(mol) == 1:
            name = "ion"
        elif len(mol) == 3 and np.allclose(np.sort(charges[mol]), WATER_CHARGES, atol=1e-4):
            name = "water"
        else:
            name = "solute"
        masks[name][mol] = True
    if sum(int(m.sum()) for m in masks.values()) != n:
        raise RuntimeError("atom classes do not cover every atom exactly once")
    return masks


def keep_only(inputs: dict, keep: np.ndarray) -> dict:
    """Zero charges and epsilons outside ``keep`` (interaction energies by difference)."""
    exc = inputs["exceptions"].copy()
    both = keep[exc[:, 0].astype(np.int64)] & keep[exc[:, 1].astype(np.int64)]
    exc[~both, 2] = 0.0
    exc[~both, 4] = 0.0
    return {
        **inputs,
        "charges": np.where(keep, inputs["charges"], 0.0),
        "epsilons": np.where(keep, inputs["epsilons"], 0.0),
        "exceptions": exc,
    }


def unwrap(positions: np.ndarray, box: np.ndarray, exceptions: np.ndarray) -> np.ndarray:
    """Make each molecule whole by walking exception pairs (bonded neighbours are close).

    A minimum image against one anchor atom would tear a solute wider than half the box.
    """
    pos = np.array(positions, dtype=np.float64)
    pairs = np.asarray(exceptions)[:, :2].astype(np.int64)
    adjacent: list[list[int]] = [[] for _ in range(len(pos))]
    for i, j in pairs:
        adjacent[i].append(int(j))
        adjacent[j].append(int(i))
    seen = np.zeros(len(pos), dtype=bool)
    for root in range(len(pos)):
        if seen[root]:
            continue
        seen[root] = True
        stack = [root]
        while stack:
            a = stack.pop()
            for b in adjacent[a]:
                if not seen[b]:
                    pos[b] = pos[a] + ref.min_image(pos[b] - pos[a], box)
                    seen[b] = True
                    stack.append(b)
    return pos


def scale_volume(inputs: dict, factor: float) -> dict:
    """Box volume times ``factor``; molecules move rigidly with their centroid, grid fixed."""
    s = factor ** (1.0 / 3.0)
    pos = unwrap(inputs["positions"], inputs["box"], inputs["exceptions"])
    for mol in molecules(len(pos), inputs["exceptions"]):
        pos[mol] += (s - 1.0) * pos[mol].mean(axis=0)
    return {**inputs, "positions": pos, "box": inputs["box"] * s}


def reference_system(inputs: dict) -> ref.System:
    return ref.System(
        inputs["positions"], inputs["box"], inputs["charges"], inputs["sigmas"],
        inputs["epsilons"], inputs["exceptions"], alpha=float(inputs["alpha"]),
        cutoff=float(inputs["cutoff"]), switch=float(inputs["switch"]),
    )  # fmt: skip


def fd_sample(positions: np.ndarray, box: np.ndarray, cutoff: float, seed: int = 261223):
    """``FD_ATOMS`` atoms, in seeded random order, with no pair near the cutoff."""
    chosen: list[int] = []
    for a in np.random.default_rng(seed).permutation(len(positions)):
        r = np.linalg.norm(ref.min_image(positions - positions[a], box), axis=1)
        if np.abs(r - cutoff).min() > FD_CUTOFF_MARGIN_A:
            chosen.append(int(a))
        if len(chosen) == FD_ATOMS:
            return chosen
    raise RuntimeError("too few atoms away from the cutoff for the finite-difference check")


def _pack(terms: dict, tag: str = "") -> dict:
    out = {}
    for name, (energy, forces) in terms.items():
        out[f"E{tag}_{name}"] = float(energy)
        out[f"F{tag}_{name}"] = np.asarray(forces, dtype=np.float64)
    return out


def run_reference(inputs: dict, engine: str) -> dict:
    system = reference_system(inputs)
    if engine == "exact":
        return _pack(ref.exact(system))
    order = int(engine.removeprefix("reference"))
    return _pack(ref.evaluate(system, grid=int(inputs["grid"]), order=order))


# --------------------------------------------------------------------------- OpenMM
def run_openmm(inputs: dict) -> dict:
    """Four Reference systems built from arrays; exceptions are written, never read back."""
    import openmm as mm
    from openmm import unit

    kcal = unit.kilocalories_per_mole
    box = inputs["box"] / 10.0
    grid = int(inputs["grid"])
    positions = inputs["positions"] / 10.0
    info: dict = {"openmm_version": mm.version.version}

    def evaluate(*, charges: bool, lj: bool, exceptions: bool, record: bool = False):
        system = mm.System()
        system.setDefaultPeriodicBoxVectors(
            mm.Vec3(box[0], 0, 0), mm.Vec3(0, box[1], 0), mm.Vec3(0, 0, box[2])
        )
        nb = mm.NonbondedForce()
        nb.setNonbondedMethod(mm.NonbondedForce.PME)
        nb.setCutoffDistance(float(inputs["cutoff"]) / 10.0)
        nb.setUseSwitchingFunction(True)
        nb.setSwitchingDistance(float(inputs["switch"]) / 10.0)
        nb.setUseDispersionCorrection(False)
        nb.setPMEParameters(float(inputs["alpha"]) * 10.0, grid, grid, grid)
        nb.setForceGroup(0)
        nb.setReciprocalSpaceForceGroup(1)
        for q, sig, eps in zip(inputs["charges"], inputs["sigmas"], inputs["epsilons"], strict=True):
            system.addParticle(1.0)
            nb.addParticle(
                float(q) if charges else 0.0, float(sig) / 10.0,
                float(eps) * KJ_PER_KCAL if lj else 0.0,
            )  # fmt: skip
        for i, j, qq, sig, eps in inputs["exceptions"]:
            nb.addException(
                int(i), int(j), float(qq) if exceptions else 0.0, float(sig) / 10.0,
                float(eps) * KJ_PER_KCAL if exceptions else 0.0,
            )  # fmt: skip
        system.addForce(nb)
        context = mm.Context(
            system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference")
        )
        context.setPositions(positions * unit.nanometer)
        if record:
            alpha_nm, nx, ny, nz = nb.getPMEParametersInContext(context)
            alpha_nm = getattr(alpha_nm, "value_in_unit", lambda u: alpha_nm)(unit.nanometer**-1)
            info["ctx_alpha"] = float(alpha_nm) / 10.0
            info["ctx_grid"] = np.array([nx, ny, nz])
            info["platform"] = context.getPlatform().getName()
        out = []
        for group in (0, 1):
            state = context.getState(getEnergy=True, getForces=True, groups={group})
            force = state.getForces(asNumpy=True).value_in_unit(kcal / unit.angstrom)
            out.append((state.getPotentialEnergy().value_in_unit(kcal), np.array(force)))
        return out

    full = evaluate(charges=True, lj=True, exceptions=True, record=True)
    lj_only = evaluate(charges=False, lj=True, exceptions=False)
    coulomb = evaluate(charges=True, lj=False, exceptions=False)
    one_four = evaluate(charges=False, lj=False, exceptions=True)

    def both(groups):
        return groups[0][0] + groups[1][0], groups[0][1] + groups[1][1]

    terms = {
        "lj_direct": both(lj_only),
        "coulomb_direct": coulomb[0],
        "reciprocal": coulomb[1],
        "exceptions": both(one_four),
    }
    e_total, f_total = both(full)
    return {**_pack(terms), "E_total": float(e_total), "F_total": f_total, **info}


# --------------------------------------------------------------------------- Prolix
def check_exception_table(live_count: int, mask) -> None:
    """The bundle's active 1-4 entries must be the input's nonzero exceptions.

    Count the mask, not the table length: an empty table is padded to one masked row.
    """
    active = 0 if mask is None else int(np.sum(np.asarray(mask) != 0))
    if active != live_count:
        raise RuntimeError(f"exception table has {active} active rows, input has {live_count}")


def require_float32(arrays: dict) -> str:
    """``"float32"`` when every named array is; otherwise raise naming the offenders."""
    wrong = {name: str(a.dtype) for name, a in arrays.items() if str(a.dtype) != "float32"}
    if wrong:
        raise RuntimeError(f"float32 production path is not float32: {wrong}")
    return "float32"


def _prolix_setup(inputs: dict):
    """Bundle, neighbor list and PhysicsSystem at whatever x64 setting is active."""
    if os.environ.get("PROLIX_PME_GRID_POINTS", "").strip():
        raise RuntimeError("PROLIX_PME_GRID_POINTS overrides the PME grid; unset it")
    import jax.numpy as jnp
    from nl_omm_parity import _bundle_from_1vii_gold

    from prolix.api.bundle_md import physics_system_from_bundle
    from prolix.pallas_kernels import resolve_pallas_mode
    from prolix.physics import neighbor_list as nl
    from prolix.physics.pbc import create_periodic_space

    if resolve_pallas_mode(use_pallas=None)[0]:
        raise RuntimeError("Pallas is enabled; this ladder judges the non-Pallas NL path")

    exc_rows = [[int(e[0]), int(e[1]), *map(float, e[2:])] for e in inputs["exceptions"]]
    bundle = _bundle_from_1vii_gold(
        {
            "n_atoms": len(inputs["positions"]),
            "positions_A": inputs["positions"],
            "box_A": inputs["box"],
            "charges": inputs["charges"],
            "sigmas_A": inputs["sigmas"],
            "epsilons_kcal": inputs["epsilons"],
            "omm_exceptions": exc_rows,
            "pme_alpha_per_angstrom": float(inputs["alpha"]),
            "cutoff_angstrom": float(inputs["cutoff"]),
        }
    )
    r = bundle.positions
    n = len(inputs["positions"])

    displacement_nl, _ = create_periodic_space(jnp.diag(bundle.box))
    neighbor_fn = nl.make_neighbor_list_fn(
        displacement_nl, jnp.diag(bundle.box), float(bundle.cutoff_distance)
    )
    nbr = neighbor_fn.update(r, neighbor_fn.allocate(r))
    if bool(nbr.did_buffer_overflow):
        raise RuntimeError("neighbor list overflow")

    s = physics_system_from_bundle(
        bundle, r, pme_grid_points=int(inputs["grid"]), build_dense_exclusions=False
    )
    if len(s.atom_mask) != n:
        raise RuntimeError("bundle is padded or reordered")
    raw = nbr.idx
    clean = jnp.where(raw == -1, n, raw & ((1 << 29) - 1))
    valid = (raw != -1) & (clean < n) & s.atom_mask[:, None]
    valid = valid & s.atom_mask[jnp.minimum(clean, n - 1)]
    clean = jnp.where(valid, clean, n)
    live = [e for e in exc_rows if e[2] != 0.0 or e[4] != 0.0]
    check_exception_table(len(live), s.exception_mask)
    return bundle, s, nbr, clean, live


def nl_missing_pairs(positions, box, neighbors, cutoff: float) -> int:
    """Pairs within the cutoff (brute force, same positions) that the neighbor list lacks."""
    x = np.asarray(positions, dtype=np.float64)
    box = np.asarray(box, dtype=np.float64)
    box = np.diag(box) if box.ndim == 2 else box
    n = len(x)
    idx = np.asarray(neighbors)
    rows = np.repeat(np.arange(n), idx.shape[1])
    cols = idx.ravel()
    keep = cols < n
    listed = np.unique(
        np.minimum(rows[keep], cols[keep]) * n + np.maximum(rows[keep], cols[keep])
    )
    brute = np.concatenate(
        [i * n + j for i, j, _, _ in ref.neighbor_pairs(x, box, cutoff - 1e-4)]
    )
    return int(np.setdiff1d(brute, listed).size)


def _term_functions(sys_, displacement, neighbors, grid: int, switch_width: float) -> dict:
    """The four Prolix term energies as functions of position."""
    import jax.numpy as jnp

    from prolix.batched_energy import _exception_energy_masked
    from prolix.constants import COULOMB_CONSTANT
    from prolix.physics.optimization import chunked_coulomb_energy_nl, chunked_lj_energy_nl
    from prolix.physics.pme import make_spme_energy_fn, spme_background_energy

    n = len(sys_.atom_mask)
    cutoff = float(sys_.nonbonded_cutoff)
    box_np = np.asarray(sys_.box_size, dtype=np.float64)
    diag = np.diag(box_np) if box_np.ndim == 2 else box_np
    # Pin the grid: the spacing round trip can ceil past `grid` for a float64 box.
    spme = make_spme_energy_fn(
        box_size=sys_.box_size,
        alpha=float(sys_.pme_alpha),
        grid_spacing=float(np.mean(diag)) / grid,
        grid_dims=(grid, grid, grid),
        n_atoms=n,
    )

    def reciprocal(x):
        background = spme_background_energy(
            sys_.charges, sys_.atom_mask, sys_.pme_alpha, sys_.box_size
        )
        return spme(x, sys_.charges, sys_.atom_mask) + background

    return {
        "lj_direct": lambda x: chunked_lj_energy_nl(
            x, sys_.sigmas, sys_.epsilons, sys_.excl_indices, sys_.excl_scales_vdw,
            neighbors, displacement, cutoff, 128, switch_width,
        ),
        "coulomb_direct": lambda x: chunked_coulomb_energy_nl(
            x, sys_.charges, sys_.excl_indices, sys_.excl_scales_elec,
            neighbors, displacement, float(sys_.pme_alpha), COULOMB_CONSTANT, cutoff, 128,
        ),
        "reciprocal": reciprocal,
        "exceptions": lambda x: _exception_energy_masked(
            x, sys_.exception_pairs, sys_.exception_sigmas, sys_.exception_epsilons,
            sys_.exception_chargeprods, sys_.exception_mask, displacement,
            soft_core_lambda=jnp.array(1.0),
            softcore_alpha=float(getattr(sys_, "softcore_alpha", 0.5)),
            softcore_exponent=int(getattr(sys_, "softcore_exponent", 2)),
        ),
    }  # fmt: skip


def _term_values(functions: dict, x) -> dict:
    import jax

    out = {}
    for name, fn in functions.items():
        energy, grad = jax.value_and_grad(fn)(x)
        out[name] = (float(energy), -np.asarray(grad, dtype=np.float64))
    return out


def run_prolix32(inputs: dict) -> dict:
    """float32 production total and term kernels. Turns x64 off: run in its own process."""
    import jax

    jax.config.update("jax_enable_x64", False)
    import jax.numpy as jnp

    from prolix.api.bundle_md import displacement_fn_for_bundle, energy_fn_from_bundle

    bundle, s, nbr, clean, _ = _prolix_setup(inputs)
    r = bundle.positions
    switch_width = float(inputs["cutoff"]) - float(inputs["switch"])
    energy_fn = energy_fn_from_bundle(
        bundle,
        include_nonbonded=True,
        lj_switch_width=switch_width,
        pme_grid_points=int(inputs["grid"]),
        use_dispersion_correction=False,
    )
    e32, g32 = jax.value_and_grad(energy_fn)(r, neighbor=nbr)
    dtype = require_float32(
        {
            "positions": s.positions,
            "charges": s.charges,
            "sigmas": s.sigmas,
            "epsilons": s.epsilons,
            "energy": jnp.asarray(e32),
            "gradient": g32,
        }
    )
    disp, _ = displacement_fn_for_bundle(bundle)
    functions = _term_functions(s, disp, clean, int(inputs["grid"]), switch_width)
    terms = _term_values(functions, s.positions)

    missing = nl_missing_pairs(r, bundle.box, clean, float(inputs["cutoff"]))
    return {
        "E32_total": float(e32),
        "F32_total": -np.asarray(g32, dtype=np.float64),
        **_pack(terms, "32"),
        "nl_missing_pairs": missing,
        "production_dtype": dtype,
    }


def run_prolix32_subprocess(inputs: dict) -> dict:
    """:func:`run_prolix32` in a child process with x64 off, on the CPU neighbor-list path."""
    env = {**os.environ, "JAX_ENABLE_X64": "0", "JAX_PLATFORMS": "cpu", "PROLIX_USE_PALLAS": "0"}
    with tempfile.TemporaryDirectory() as tmp:
        inp, out = Path(tmp) / "in.npz", Path(tmp) / "out.npz"
        save_npz(inp, inputs)
        cmd = [sys.executable, str(Path(__file__).resolve()), "--engine", "prolix32",
               "--in", str(inp), "--out", str(out)]  # fmt: skip
        subprocess.run(cmd, check=True, env=env, timeout=FLOAT32_TIMEOUT_S)  # noqa: S603
        return load_npz(out)


def run_prolix(inputs: dict, *, finite_difference: bool = False) -> dict:
    """float32 results from a child process plus float64 term kernels in this one."""
    float32 = run_prolix32_subprocess(inputs)

    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from prolix.physics.pbc import create_periodic_space

    bundle, s, _, clean, live = _prolix_setup(inputs)
    scales_vdw, scales_elec = s.excl_scales_vdw, s.excl_scales_elec
    if scales_vdw is None or scales_elec is None:
        raise RuntimeError("bundle carries no exclusion tables")

    def a64(value):
        return jnp.asarray(value, dtype=jnp.float64)

    # With no live exceptions the padded, fully masked table stays as it is.
    exception_fields = {}
    if live:
        exception_fields = {
            "exception_sigmas": a64([e[3] for e in live]),
            "exception_epsilons": a64([e[4] for e in live]),
            "exception_chargeprods": a64([e[2] for e in live]),
            "exception_mask": jnp.ones(len(live), dtype=bool),
            "exception_pairs": jnp.asarray([[e[0], e[1]] for e in live], dtype=jnp.int32),
        }
    box64 = np.asarray(inputs["box"], dtype=np.float64)
    s64 = s.replace(
        **exception_fields,
        positions=a64(inputs["positions"]),
        charges=a64(inputs["charges"]),
        sigmas=a64(inputs["sigmas"]),
        epsilons=a64(inputs["epsilons"]),
        box_size=box64,
        pme_alpha=float(inputs["alpha"]),
        excl_scales_vdw=scales_vdw.astype(jnp.float64),
        excl_scales_elec=scales_elec.astype(jnp.float64),
    )
    disp64, _ = create_periodic_space(jnp.asarray(box64))
    switch_width = float(inputs["cutoff"]) - float(inputs["switch"])
    f64 = _term_functions(s64, disp64, clean, int(inputs["grid"]), switch_width)
    terms64 = _term_values(f64, s64.positions)

    out = {**float32, **_pack(terms64, "64")}
    # The float64 terms use their own list (built under x64), so it is checked as well.
    out["nl_missing_pairs"] = int(float32["nl_missing_pairs"]) + nl_missing_pairs(
        bundle.positions, bundle.box, clean, float(inputs["cutoff"])
    )
    if finite_difference:

        @jax.jit
        def total64(x):
            return sum(fn(x) for fn in f64.values())

        forces = sum(terms64[t][1] for t in TERMS)
        x0 = np.asarray(s64.positions)
        atoms = fd_sample(x0, box64, float(inputs["cutoff"]))
        worst = 0.0
        for a in atoms:
            for d in range(3):
                step = np.zeros_like(x0)
                step[a, d] = FD_STEP_A
                diff = float(total64(jnp.asarray(x0 + step))) - float(
                    total64(jnp.asarray(x0 - step))
                )
                worst = max(worst, abs(-diff / (2 * FD_STEP_A) - forces[a, d]))
        out["fd_relative_error"] = worst / float(np.sqrt(np.mean(forces**2)))
    return out


def run_unit(inputs: dict, engine: str, *, finite_difference: bool = False) -> dict:
    if engine == "openmm":
        return run_openmm(inputs)
    if engine == "prolix":
        return run_prolix(inputs, finite_difference=finite_difference)
    if engine == "prolix32":
        return run_prolix32(inputs)
    return run_reference(inputs, engine)


def save_npz(path: Path, data: dict) -> None:
    """Atomic per-writer npz write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
    np.savez(tmp, **data)
    os.replace(tmp, path)


def load_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as handle:
        return {k: handle[k] for k in handle.files}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine", choices=ENGINES, required=True)
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--finite-difference", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    save_npz(args.out, run_unit(load_npz(args.inp), args.engine,
                                finite_difference=args.finite_difference))  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
