"""Make molecules whole under PBC by walking their bond graph.

Imaging every atom against one anchor atom is only valid while the whole molecule
is within half a box of that anchor. Here each atom is imaged against its parent in
a spanning tree of the bond graph, so only single edges have to be shorter than half
a box.

The host builds the tree once (:func:`build_unwrap_tree`). Traced code
(:func:`unwrap_along_tree`) accumulates *integer* lattice-image counts from each atom
to its root by pointer doubling, so an already-whole input is returned bit for bit.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


class UnwrapTree(NamedTuple):
    """Host-side spanning forest over the bond graph."""

    parent: np.ndarray
    """``(N,)`` int32 tree parent per atom; roots (and padding atoms) point to themselves."""
    root: np.ndarray
    """``(N,)`` int32 root (anchor) atom of each atom's molecule."""
    molecule: np.ndarray
    """``(N,)`` int32 molecule index, numbered in order of each molecule's lowest atom."""
    n_molecules: int
    n_doublings: int
    """Pointer-doubling steps needed to reach the root from the deepest atom."""


def bundle_edges(bundle: Any, n_atoms: int) -> list[tuple[int, int]]:
    """Return the bond, constraint and rigid-water edges of a ``MolecularBundle``."""
    edges: list[tuple[int, int]] = []
    for idx_name, mask_name in (
        ("bond_idx", "bond_mask"),
        ("constraint_pairs", "constraint_mask"),
        ("water_indices", "water_mask"),
    ):
        idx = getattr(bundle, idx_name, None)
        mask = getattr(bundle, mask_name, None)
        if idx is None or mask is None:
            continue
        rows = np.asarray(idx)[np.asarray(mask).astype(bool)]
        for row in rows.tolist():
            # Water rows are (O, H1, H2): both hydrogens hang off the first atom.
            for other in row[1:]:
                i, j = int(row[0]), int(other)
                if 0 <= i < n_atoms and 0 <= j < n_atoms and i != j:
                    edges.append((i, j))
    return edges


def build_unwrap_tree(
    n_atoms: int,
    edges: Sequence[tuple[int, int]],
    virtual_sites: Mapping[int, Sequence[int]] | None = None,
) -> UnwrapTree:
    """Build a breadth-first spanning forest (host only).

    Args:
        n_atoms: Number of atoms, including any padding atoms.
        edges: Bonded or constrained atom pairs.
        virtual_sites: Virtual-site atom index to its parent atom indices. Virtual
            sites are always leaves of the tree, because their input coordinates may
            be stale until they are reconstructed.

    Returns:
        The forest. Each molecule's root is its lowest-index non-virtual-site atom.
    """
    vs = {int(k): [int(p) for p in v] for k, v in (virtual_sites or {}).items()}

    def _real_parents(site: int, seen: set[int]) -> list[int]:
        out: list[int] = []
        for p in vs[site]:
            if not 0 <= p < n_atoms or p == site:
                continue
            if p not in vs:
                out.append(p)
            elif p not in seen:
                seen.add(p)
                out.extend(_real_parents(p, seen))
        return out

    adj: list[list[int]] = [[] for _ in range(n_atoms)]
    vs_links: dict[int, list[int]] = {v: _real_parents(v, {v}) for v in vs}
    for first, second in edges:
        i, j = int(first), int(second)
        if i == j or not (0 <= i < n_atoms and 0 <= j < n_atoms):
            continue
        if i in vs and j not in vs:
            vs_links[i].append(j)
        elif j in vs and i not in vs:
            vs_links[j].append(i)
        elif i not in vs:
            adj[i].append(j)
            adj[j].append(i)

    # Molecules are the components over real edges plus virtual-site links.
    group = list(range(n_atoms))

    def _find(x: int) -> int:
        while group[x] != x:
            group[x] = group[group[x]]
            x = group[x]
        return x

    for i in range(n_atoms):
        for j in adj[i]:
            group[_find(i)] = _find(j)
    for v, links in vs_links.items():
        for p in links:
            group[_find(v)] = _find(p)

    molecule = np.zeros(n_atoms, dtype=np.int32)
    members: list[list[int]] = []
    index_of: dict[int, int] = {}
    for i in range(n_atoms):
        m = index_of.setdefault(_find(i), len(members))
        if m == len(members):
            members.append([])
        members[m].append(i)
        molecule[i] = m

    # Real atoms joined only through a shared virtual site.
    bridges: list[list[list[int]]] = [[] for _ in members]
    for links in vs_links.values():
        if len(links) > 1:
            bridges[molecule[links[0]]].append(links)

    parent = np.arange(n_atoms, dtype=np.int32)
    root = np.arange(n_atoms, dtype=np.int32)
    depth = np.zeros(n_atoms, dtype=np.int64)
    visited = np.zeros(n_atoms, dtype=bool)
    queue: deque[int] = deque()

    def _attach(child: int, to: int) -> None:
        visited[child] = True
        parent[child] = to
        root[child] = root[to]
        depth[child] = depth[to] + 1

    def _grow() -> None:
        while queue:
            curr = queue.popleft()
            for nbr in adj[curr]:
                if not visited[nbr]:
                    _attach(nbr, curr)
                    queue.append(nbr)

    for m, atoms in enumerate(members):
        anchor = next((a for a in atoms if a not in vs), atoms[0])
        visited[anchor] = True
        root[anchor] = anchor
        queue.append(anchor)
        _grow()
        bridged = True
        while bridged:
            bridged = False
            for links in bridges[m]:
                done = [p for p in links if visited[p]]
                todo = [p for p in links if not visited[p]]
                if done and todo:
                    _attach(todo[0], done[0])
                    queue.append(todo[0])
                    _grow()
                    bridged = True
        for a in atoms:
            if not visited[a]:
                links = vs_links.get(a)
                _attach(a, links[0] if links else anchor)

    max_depth = int(depth.max()) if n_atoms else 0
    n_doublings = (max_depth - 1).bit_length() if max_depth > 1 else 0
    return UnwrapTree(parent, root, molecule, len(members), n_doublings)


def lattice_image_counts(dr: jax.Array, box: jax.Array) -> jax.Array:
    """Integer lattice vectors to subtract from ``dr`` ``(..., 3)`` for its minimum image.

    ``box`` is ``(3,)`` edge lengths or a ``(3, 3)`` lower-triangular row-vector matrix,
    reduced ``z -> y -> x`` as in OpenMM.
    """
    if box.ndim == 1:
        return jnp.round(dr / box).astype(jnp.int32)
    nz = jnp.round(dr[..., 2] / box[2, 2])
    dr = dr - nz[..., None] * box[2]
    ny = jnp.round(dr[..., 1] / box[1, 1])
    dr = dr - ny[..., None] * box[1]
    nx = jnp.round(dr[..., 0] / box[0, 0])
    return jnp.stack([nx, ny, nz], axis=-1).astype(jnp.int32)


def unwrap_along_tree(
    pos: jax.Array,
    box: jax.Array,
    parent: jax.Array,
    n_doublings: int,
) -> jax.Array:
    """Return ``pos`` ``(N, 3)`` with every molecule made whole around its root atom.

    Args:
        pos: Positions, wrapped per atom, per molecule or not at all.
        box: ``(3,)`` or ``(3, 3)`` box.
        parent: ``UnwrapTree.parent``.
        n_doublings: ``UnwrapTree.n_doublings`` (a static Python int).

    Returns:
        ``pos`` minus a whole number of lattice vectors per atom, so the gradient with
        respect to ``pos`` is the identity.
    """
    box = jnp.asarray(box, dtype=pos.dtype)
    counts = lattice_image_counts(pos - pos[parent], box)
    ancestor = parent
    for _ in range(n_doublings):
        counts = counts + counts[ancestor]
        ancestor = ancestor[ancestor]
    n = counts.astype(pos.dtype)
    if box.ndim == 1:
        return pos - n * box
    return pos - (n[..., 0:1] * box[0] + n[..., 1:2] * box[1] + n[..., 2:3] * box[2])
