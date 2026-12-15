"""Regression guard for backlog #4699: jax_md cell list silently drops in-cutoff pairs.

Why a set-equality test and not an energy comparison
----------------------------------------------------
#4699 is a *silent* pair-dropping bug. An energy or force comparison can pass
while pairs are missing -- the dropped contributions are individually small and
partially cancel, so a loose tolerance hides them. The only honest check is to
enumerate the true in-cutoff pair set by brute force and assert the neighbor
list is a **superset** of it (a neighbor list is allowed to carry extra
candidate pairs beyond the cutoff -- that is what the Verlet skin is for -- but
it may never be missing one).

Root cause (confirmed by reading jax_md/partition.py)
-----------------------------------------------------
``cell_list_fn`` bins particles with::

    indices = jnp.array(position / cell_size, dtype=i32)   # partition.py:391
    hashes  = jnp.sum(indices * hash_multipliers, axis=1)  # partition.py:392

``jnp.array(..., dtype=i32)`` truncates *toward zero*. There is no wrapping and
no bounds check, so jax_md's cell list requires positions already inside
``[0, box)``. prolix passes raw frame coordinates, which for a solvated protein
are routinely negative or past ``L``:

* a negative coordinate truncates toward zero and aliases onto a wrong cell
  (``int32(-0.4) == 0 == int32(0.4)``), so the particle is compared against the
  wrong neighbourhood;
* a coordinate past ``L`` produces an index >= ``cells_per_side``, hashing
  outside ``cell_count``.

Either way the particle's true neighbours are never enumerated, and the pairs
vanish with no error. The brute-force path (``disable_cell_list=True``) is
immune because it uses the periodic ``displacement_fn`` (minimum image) rather
than absolute position bins -- which is why disabling the cell list "fixed" the
symptom, at the cost of O(N^2) list construction.

The fix is therefore in prolix, not jax_md: wrap positions into ``[0, box)``
before handing them to the cell list. For a periodic system that is physically a
no-op (it selects a different periodic image of the same configuration).
"""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax_md import partition

@pytest.fixture(scope="module", autouse=True)
def _enable_x64():
    """Enable float64 for this test module without leaking global JAX state."""
    prev = bool(jax.config.read("jax_enable_x64"))
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)

_SCRIPTS_EXP = Path(__file__).resolve().parents[2] / "scripts" / "experiments"
if str(_SCRIPTS_EXP) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_EXP))

from nl_omm_parity import _bundle_from_1vii_gold  # noqa: E402

from prolix.physics.neighbor_list import make_neighbor_list_fn  # noqa: E402
from prolix.api.bundle_md import displacement_fn_for_bundle  # noqa: E402


@pytest.fixture(scope="module")
def solvated_bundle():
    """Real solvated protein (1vii + TIP3P water) from the vendored OpenMM gold."""
    gold_path = (
        Path(__file__).resolve().parents[2]
        / "data" / "oracles" / "openmm_8.3.1" / "nl_1vii.json"
    )
    if not gold_path.is_file():
        pytest.skip(f"Gold file not found: {gold_path}")
    return _bundle_from_1vii_gold(json.loads(gold_path.read_text()))


def _brute_force_pairs(positions, box_vec, cutoff, n_real):
    """Ground-truth in-cutoff pair set via explicit minimum-image distances.

    Returns a set of ``(i, j)`` tuples with ``i < j``, restricted to real
    (non-padding) atoms. Uses row-chunked numpy rather than the kernel under test
    so a bug in the kernel cannot mask itself and peak RSS stays small.
    """
    pos = np.asarray(positions[:n_real], dtype=np.float64)
    box = np.asarray(box_vec, dtype=np.float64)
    cutoff_sq = float(cutoff) * float(cutoff)
    pairs: set[tuple[int, int]] = set()
    chunk = 256
    for i0 in range(0, n_real, chunk):
        i1 = min(i0 + chunk, n_real)
        dr = pos[i0:i1, None, :] - pos[None, i0:n_real, :]
        dr -= box * np.round(dr / box)
        dist_sq = (dr * dr).sum(axis=-1)
        rows = np.arange(i0, i1)[:, None]
        cols = np.arange(i0, n_real)[None, :]
        mask = (cols > rows) & (dist_sq < cutoff_sq)
        r_idx, c_idx = np.nonzero(mask)
        for ri, ci in zip(r_idx.tolist(), c_idx.tolist()):
            pairs.add((i0 + ri, i0 + ci))
    return pairs


def _neighbor_list_pairs(nbr, n_real):
    """Extract the ``(i, j)`` pair set (i < j) from a dense jax_md NeighborList.

    jax_md encodes padding as ``idx == n_padded``; since ``n_padded >= n_real``,
    the single ``j >= n_real`` test drops both padding sentinels and entries
    pointing at padding atoms, neither of which is a real pair.
    """
    idx = np.asarray(nbr.idx)
    pairs = set()
    for i in range(min(idx.shape[0], n_real)):
        for j in idx[i]:
            j = int(j)
            if j >= n_real or j == i:
                continue
            pairs.add((i, j) if i < j else (j, i))
    return pairs


def _build(bundle, positions, *, disable_cell_list):
    disp_fn, _ = displacement_fn_for_bundle(bundle)
    box_vec = jnp.diag(bundle.box)
    cutoff = float(bundle.cutoff_distance)
    neighbor_fn = make_neighbor_list_fn(
        disp_fn, box_vec, cutoff, disable_cell_list=disable_cell_list
    )
    nbr = neighbor_fn.allocate(positions)
    assert not bool(nbr.did_buffer_overflow), (
        "neighbor list overflowed during allocate -- capacity, not completeness, "
        "is the problem; raise capacity_multiplier before reading this test's result"
    )
    return nbr


@pytest.fixture(scope="module")
def truth_pairs(solvated_bundle):
    """Cached ground-truth in-cutoff pair set for ``solvated_bundle``."""
    n_real = int(solvated_bundle.n_atoms)
    box_vec = jnp.diag(solvated_bundle.box)
    pairs = _brute_force_pairs(
        solvated_bundle.positions, box_vec, float(solvated_bundle.cutoff_distance), n_real
    )
    gc.collect()
    return pairs


@pytest.fixture(scope="module")
def brute_force_pairs(solvated_bundle):
    """Cached O(N^2) neighbor-list pair set for ``solvated_bundle``."""
    n_real = int(solvated_bundle.n_atoms)
    nbr = _build(solvated_bundle, solvated_bundle.positions, disable_cell_list=True)
    pairs = _neighbor_list_pairs(nbr, n_real)
    del nbr
    jax.clear_caches()
    gc.collect()
    return pairs


@pytest.fixture(scope="module")
def cell_list_pairs(solvated_bundle):
    """Cached wrapped cell-list neighbor-list pair set for ``solvated_bundle``."""
    n_real = int(solvated_bundle.n_atoms)
    nbr = _build(solvated_bundle, solvated_bundle.positions, disable_cell_list=False)
    pairs = _neighbor_list_pairs(nbr, n_real)
    del nbr
    jax.clear_caches()
    gc.collect()
    return pairs


def test_documents_positions_are_outside_the_primary_cell(solvated_bundle):
    """The precondition jax_md's cell list requires is violated by our inputs.

    Not an assertion about correctness -- this pins the *input* condition that
    makes the cell list unsafe, so that if bundles ever start arriving
    pre-wrapped, this test tells us the hazard is gone.
    """
    pos = np.asarray(solvated_bundle.positions[: int(solvated_bundle.n_atoms)])
    box = np.asarray(jnp.diag(solvated_bundle.box))
    lo, hi = pos.min(axis=0), pos.max(axis=0)
    outside = bool((lo < 0).any() or (hi >= box).any())
    print(f"\n[#4699] box={box}\n[#4699] coord min={lo}\n[#4699] coord max={hi}")
    print(f"[#4699] positions outside [0, box): {outside}")
    assert outside, (
        "positions already lie inside [0, box); the #4699 hazard would not "
        "reproduce on this fixture, so it is the wrong fixture for this guard"
    )


def test_brute_force_path_is_complete(truth_pairs, brute_force_pairs):
    """Baseline: the O(N^2) path we currently ship must itself be complete."""
    missing = truth_pairs - brute_force_pairs
    print(
        f"\n[#4699] brute-force: truth={len(truth_pairs)} "
        f"got={len(brute_force_pairs)} missing={len(missing)}"
    )
    assert not missing, f"brute-force NL dropped {len(missing)} in-cutoff pairs"


def test_raw_jax_md_cell_list_drops_pairs_without_wrapping(solvated_bundle):
    """Why the wrap in ``make_neighbor_list_fn`` exists -- demonstrated directly.

    Bypasses prolix's wrapper and drives ``jax_md.partition.neighbor_list``
    directly on a deterministic unwrapped prefix of raw origin-centred
    coordinates: what prolix did before #4699 was fixed.
    """
    n_real = int(solvated_bundle.n_atoms)
    n_sub = min(1024, n_real)
    pos_sub = solvated_bundle.positions[:n_sub]
    assert (np.asarray(pos_sub) < 0).any(), (
        "sub-slice lacks negative unwrapped coordinates; #4699 hazard would not reproduce"
    )
    box_vec = jnp.diag(solvated_bundle.box)
    cutoff = float(solvated_bundle.cutoff_distance)
    truth_sub = _brute_force_pairs(pos_sub, box_vec, cutoff, n_sub)
    disp_fn, _ = displacement_fn_for_bundle(solvated_bundle)
    raw_fns = partition.neighbor_list(
        disp_fn,
        box_vec,
        r_cutoff=cutoff,
        dr_threshold=0.5,
        capacity_multiplier=1.25,
        disable_cell_list=False,
        mask_self=True,
        fractional_coordinates=False,
    )
    nbr = raw_fns.allocate(pos_sub)
    got = _neighbor_list_pairs(nbr, n_sub)
    del nbr, raw_fns
    jax.clear_caches()
    gc.collect()
    missing = truth_sub - got
    frac = len(missing) / max(len(truth_sub), 1)
    print(
        f"\n[#4699] raw jax_md cell list, UNWRAPPED (n={n_sub}): truth={len(truth_sub)} "
        f"got={len(got)} missing={len(missing)} ({frac:.2%})"
    )
    assert missing, (
        "raw jax_md cell list lost no pairs on unwrapped input -- upstream "
        "binning may have changed; re-check whether the wrap is still needed"
    )


def test_prolix_neighbor_list_is_complete_on_raw_coordinates(truth_pairs, cell_list_pairs):
    """THE regression guard: the shipped default must never drop an in-cutoff pair.

    Exercises ``make_neighbor_list_fn`` exactly as production calls it -- cell
    list enabled, raw unwrapped bundle coordinates -- and requires a superset
    of brute force. A neighbor list may carry extra candidates (that is what
    the skin is for); it may never be missing one.
    """
    missing = truth_pairs - cell_list_pairs
    print(
        f"\n[#4699] prolix NL (cell list on, raw coords): truth={len(truth_pairs)} "
        f"got={len(cell_list_pairs)} missing={len(missing)}"
    )
    assert not missing, (
        f"prolix's neighbor list dropped {len(missing)} in-cutoff pairs on raw "
        f"coordinates -- the [0, box) wrap in make_neighbor_list_fn is not "
        f"holding. First few: {sorted(missing)[:10]}"
    )


def test_cell_list_and_brute_force_agree(cell_list_pairs, brute_force_pairs):
    """The two construction strategies must be interchangeable, not merely both valid.

    Stronger than the superset guard above: a divergence means one of them is
    wrong even if both happen to cover every true pair.
    """
    only_brute = brute_force_pairs - cell_list_pairs
    print(
        f"\n[#4699] cell={len(cell_list_pairs)} brute={len(brute_force_pairs)} "
        f"only_cell={len(cell_list_pairs - brute_force_pairs)} only_brute={len(only_brute)}"
    )
    assert not only_brute, (
        f"brute force found {len(only_brute)} pairs the cell list missed: "
        f"{sorted(only_brute)[:10]}"
    )
