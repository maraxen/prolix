from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from prolix.physics import explicit_corrections, pbc
from prolix.physics.step_base import Step
from prolix.physics.units import AKMA_PRESSURE_PER_BAR, BAR_PER_AKMA_PRESSURE
from prolix.typing import Array, IntegratorParams, IntegratorState


def build_molecule_spanning_forest(
    n_atoms: int,
    bonds: np.ndarray | Sequence[tuple[int, int]] | None = None,
    molecule_indices: np.ndarray | Sequence[int] | None = None,
    *,
    roots: Sequence[int] | None = None,
    check_components: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a host-side BFS spanning forest for PBC-safe molecular unwrapping.

    Runs strictly on the host (never inside ``jax.jit``) and returns
    depth-ordered tree edges ``(parent_idx, child_idx)`` grouped by BFS level
    via ``level_offsets``, along with connected-component IDs.

    When ``check_components=True`` and ``molecule_indices`` is provided, raises
    ``ValueError`` if bond-graph connected components disagree with
    ``molecule_indices`` (either splitting a component across labels or merging
    disconnected components under the same label).

    Args:
        n_atoms: Total number of atoms in the system.
        bonds: Optional ``(M, 2)`` sequence/array of undirected bond edges.
        molecule_indices: Optional ``(N,)`` integer molecule label per atom.
        roots: Optional preferred BFS root atom indices (tried before remaining atoms).
        check_components: Whether to verify component <-> ``molecule_indices`` bijection.

    Returns:
        ``(parent_idx, child_idx, level_offsets, component_ids)`` as ``int32`` NumPy arrays.
        For unbonded systems (0 edges), returns empty ``parent_idx`` / ``child_idx``
        and ``level_offsets = array([0], dtype=int32)``.
    """
    n = int(n_atoms)
    if n < 0:
        raise ValueError(f"n_atoms must be non-negative, got {n}")

    adj: list[list[int]] = [[] for _ in range(n)]
    if bonds is not None:
        bonds_arr = np.asarray(bonds, dtype=np.int64)
        if bonds_arr.size > 0:
            if bonds_arr.ndim != 2 or bonds_arr.shape[1] != 2:
                raise ValueError(f"bonds must have shape (M, 2), got {bonds_arr.shape}")
            for u_raw, v_raw in bonds_arr:
                u = int(u_raw)
                v = int(v_raw)
                if 0 <= u < n and 0 <= v < n and u != v:
                    adj[u].append(v)
                    adj[v].append(u)

    visit_order: list[int] = []
    if roots is not None:
        seen_roots: set[int] = set()
        for r in roots:
            ri = int(r)
            if 0 <= ri < n and ri not in seen_roots:
                seen_roots.add(ri)
                visit_order.append(ri)
    visit_order.extend(range(n))

    component_ids = np.full((n,), -1, dtype=np.int32)
    edges_by_level: list[list[tuple[int, int]]] = []
    comp_id = 0

    for start in visit_order:
        if component_ids[start] != -1:
            continue
        component_ids[start] = comp_id
        queue: deque[tuple[int, int]] = deque([(start, 0)])
        while queue:
            curr, depth = queue.popleft()
            for nbr in adj[curr]:
                if component_ids[nbr] == -1:
                    component_ids[nbr] = comp_id
                    while len(edges_by_level) <= depth:
                        edges_by_level.append([])
                    edges_by_level[depth].append((curr, nbr))
                    queue.append((nbr, depth + 1))
        comp_id += 1

    if check_components and molecule_indices is not None:
        mol_arr = np.asarray(molecule_indices, dtype=np.int64).reshape(-1)
        if mol_arr.shape[0] != n:
            raise ValueError(
                f"molecule_indices length ({mol_arr.shape[0]}) does not match n_atoms ({n})."
            )
        comp_to_mol: dict[int, int] = {}
        mol_to_comp: dict[int, int] = {}
        for atom_i in range(n):
            c_id = int(component_ids[atom_i])
            m_id = int(mol_arr[atom_i])
            prev_m = comp_to_mol.get(c_id)
            if prev_m is not None and prev_m != m_id:
                raise ValueError(
                    f"Connected bond-graph component {c_id} is split across "
                    f"molecule_indices labels {prev_m} and {m_id} (atom {atom_i})."
                )
            prev_c = mol_to_comp.get(m_id)
            if prev_c is not None and prev_c != c_id:
                raise ValueError(
                    f"molecule_indices label {m_id} spans multiple disconnected "
                    f"bond-graph components ({prev_c} and {c_id}, atom {atom_i})."
                )
            comp_to_mol[c_id] = m_id
            mol_to_comp[m_id] = c_id

    parents: list[int] = []
    children: list[int] = []
    offsets: list[int] = [0]
    for level_edges in edges_by_level:
        for p_i, c_i in level_edges:
            parents.append(p_i)
            children.append(c_i)
        offsets.append(len(parents))

    parent_idx = np.asarray(parents, dtype=np.int32)
    child_idx = np.asarray(children, dtype=np.int32)
    level_offsets = np.asarray(offsets, dtype=np.int32)
    return parent_idx, child_idx, level_offsets, component_ids


def unwrap_positions_by_forest(
    pos: Array,
    box: Array | None,
    parent_idx: Array,
    child_idx: Array,
    level_offsets: Array | None = None,
    has_pbc: bool = True,
) -> Array:
    """Unwrap positions along a precomputed BFS spanning forest using ``jax.lax.fori_loop``.

    Every edge ``(parent_idx[e], child_idx[e])`` is in BFS depth order so each
    parent's unwrapped coordinate is finalized before any of its children are
    displaced by minimum image. Uses a static-bound ``jax.lax.fori_loop`` so
    it supports ``jax.jit``, ``jax.vmap``, reverse-mode ``jax.grad``, and
    StableHLO export.

    Args:
        pos: Atomic coordinates of shape ``(N, 3)`` or ``(B, N, 3)``.
        box: ``(3,)`` orthorhombic lengths or ``(3, 3)`` lower-triangular triclinic matrix.
        parent_idx: ``(E,)`` int32 parent atom indices in BFS depth order.
        child_idx: ``(E,)`` int32 child atom indices in BFS depth order.
        level_offsets: Optional ``(D + 1,)`` int32 BFS level boundary offsets (accepted
            for API symmetry with :func:`build_molecule_spanning_forest`).
        has_pbc: If False or ``box is None``, returns ``pos`` unchanged.

    Returns:
        Unwrapped positions with the same shape and dtype as ``pos``.
    """
    del level_offsets  # BFS-ordered flat edges execute identically in one AD-safe fori_loop.
    pos_arr = jnp.asarray(pos)
    if box is None:
        return pos_arr
    box_arr = jnp.asarray(box, dtype=pos_arr.dtype)
    p_idx = jnp.asarray(parent_idx, dtype=jnp.int32)
    c_idx = jnp.asarray(child_idx, dtype=jnp.int32)
    n_edges = int(p_idx.shape[0])
    if n_edges == 0:
        return pos_arr

    def _run_unwrap(p_in: Array) -> Array:
        def _edge_body(e_i: jax.Array, cur_pos: Array) -> Array:
            parent = p_idx[e_i]
            child = c_idx[e_i]
            p_pos = cur_pos[..., parent, :]
            c_pos = cur_pos[..., child, :]
            dr = pbc.minimum_image_displacement(c_pos, p_pos, box_arr)
            return cur_pos.at[..., child, :].set(p_pos + dr)

        return jax.lax.fori_loop(0, n_edges, _edge_body, p_in)

    if isinstance(has_pbc, (bool, np.bool_)):
        return _run_unwrap(pos_arr) if bool(has_pbc) else pos_arr
    return jax.lax.cond(
        jnp.asarray(has_pbc, dtype=jnp.bool_),
        _run_unwrap,
        lambda p: p,
        pos_arr,
    )


def _mask_converter(x: object) -> tuple[bool, ...] | None:
    if x is None:
        return None
    if isinstance(x, tuple):
        return tuple(bool(v) for v in x)
    return tuple(bool(v) for v in jnp.asarray(x).reshape(-1).tolist())


class MC_Barostat_Step(Step):
    """Monte Carlo Barostat step for NPT ensemble.

    Performs volume scaling moves periodically to maintain constant pressure.

    Attributes:
        barostat_interval: Number of steps between barostat attempts.
        pressure: Target pressure.
        volume_scale_factor: Magnitude of volume move (e.g. 0.05).
        energy_fn: Function to compute system energy (U(r, L)).
    """
    barostat_interval: int = eqx.field(static=True)
    pressure: float = eqx.field(static=True)
    volume_scale_factor: float = eqx.field(static=True)
    energy_fn: Callable = eqx.field(static=True)

    n_molecules: int = eqx.field(static=True, default=0)
    atom_mask: tuple[bool, ...] | None = eqx.field(default=None, static=True, converter=_mask_converter)
    anisotropic: bool = eqx.field(static=True, default=False)
    barostat_mode: str = eqx.field(static=True, default="isotropic")

    def __init__(
        self,
        barostat_interval: int,
        pressure: float,
        energy_fn: Callable,
        n_molecules: int,
        volume_scale_factor: float = 0.05,
        atom_mask: jnp.ndarray | tuple[bool, ...] | None = None,
        anisotropic: bool = False,
        barostat_mode: str = "isotropic",
    ):
        if anisotropic or str(barostat_mode).lower() != "isotropic":
            raise NotImplementedError(
                "Anisotropic / semi-isotropic barostat scaling is not supported; use barostat_mode='isotropic'."
            )
        self.barostat_interval = barostat_interval
        self.pressure = pressure
        self.energy_fn = energy_fn
        self.n_molecules = n_molecules
        self.volume_scale_factor = volume_scale_factor
        self.atom_mask = _mask_converter(atom_mask)
        self.anisotropic = False
        self.barostat_mode = "isotropic"

    def apply(
        self,
        state: IntegratorState,
        params: IntegratorParams,
    ) -> IntegratorState:
        new_step_count = state.step_count + 1
        
        should_attempt = (new_step_count % self.barostat_interval == 0)
        
        current_pos = state.positions
        current_box = state.box
        if current_box is None:
            raise ValueError("MC Barostat requires a box dimension in state.")
        
        if params.molecule_indices is None:
            raise ValueError("MC Barostat requires molecule_indices in IntegratorParams.")
            
        molecule_indices = params.molecule_indices
        n_atoms = int(current_pos.shape[0])
        num_segments = max(int(self.n_molecules), n_atoms)

        def attempt_barostat(state_tuple):
            current_pos, current_box, key = state_tuple
            
            current_energy = self.energy_fn(current_pos, current_box)
            
            key, subkey = jax.random.split(key)
            scale = 1.0 + self.volume_scale_factor * jax.random.uniform(subkey, minval=-1.0, maxval=1.0)
            
            # Box scale
            cbrt_scale = scale**(1.0 / 3.0)
            new_box = pbc.isotropic_box_scale(current_box, cbrt_scale)
            
            # Pad-safe & PBC-unwrapped molecular COM scaling (CA-7 / CB-5)
            molecule_indices_flat = jnp.clip(molecule_indices, 0, num_segments - 1)
            if self.atom_mask is not None:
                mask_bool = jnp.asarray(self.atom_mask, dtype=jnp.bool_)
            else:
                mask_bool = jnp.ones((n_atoms,), dtype=jnp.bool_)
            mask_col = mask_bool[:, None].astype(current_pos.dtype)

            # Unwrap molecules: prefer precomputed BFS spanning forest (debt:4433),
            # falling back to anchor-atom MIC only when forest arrays are absent.
            if (
                params.forest_parent_idx is not None
                and params.forest_child_idx is not None
            ):
                unwrapped_pos = unwrap_positions_by_forest(
                    current_pos,
                    current_box,
                    params.forest_parent_idx,
                    params.forest_child_idx,
                    params.forest_level_offsets,
                    has_pbc=True,
                )
            else:
                # Anchor atom index per molecule (smallest real atom index in each molecule)
                atom_ids = jnp.where(mask_bool, jnp.arange(n_atoms, dtype=jnp.int32), n_atoms - 1)
                anchor_per_mol = jax.ops.segment_min(
                    atom_ids, molecule_indices_flat, num_segments=num_segments
                )
                anchor_per_mol = jnp.clip(anchor_per_mol, 0, max(n_atoms - 1, 0))
                anchor_pos = current_pos[anchor_per_mol[molecule_indices_flat]]

                # Unwrap each atom relative to its molecule's anchor atom via minimum image
                rel_disp = pbc.minimum_image_displacement(current_pos, anchor_pos, current_box)
                unwrapped_pos = anchor_pos + rel_disp

            # Sum unwrapped positions and count real atoms for each molecule
            molecule_sums = jax.ops.segment_sum(
                unwrapped_pos * mask_col, molecule_indices_flat, num_segments=num_segments
            )
            molecule_counts = jax.ops.segment_sum(
                mask_col, molecule_indices_flat, num_segments=num_segments
            )
            safe_counts = jnp.maximum(molecule_counts, 1.0)
            molecule_coms = molecule_sums / safe_counts
            
            # Rigid-body translation of each molecule by (cbrt_scale - 1) * R_COM
            com_shift = (cbrt_scale - 1.0) * molecule_coms[molecule_indices_flat]
            new_pos = jnp.where(mask_bool[:, None], unwrapped_pos + com_shift, current_pos)
            
            new_energy = self.energy_fn(new_pos, new_box)
            
            # Metropolis
            delta_U = new_energy - current_energy
            delta_V = pbc.box_volume(new_box) - pbc.box_volume(current_box)
            
            kT = params.kT
            beta = 1.0 / kT
            
            # NPT: ideal gas term uses dynamic real molecule count when padded
            n_real_molecules = jnp.where(
                jnp.sum(molecule_counts > 0.5) > 0,
                jnp.sum(molecule_counts > 0.5).astype(current_pos.dtype),
                jnp.asarray(float(self.n_molecules), dtype=current_pos.dtype),
            )
            exponent = -beta * (
                delta_U + self.pressure * delta_V - n_real_molecules * kT * jnp.log(scale)
            )
            
            key, subkey = jax.random.split(key)
            accept = jax.random.uniform(subkey) < jnp.exp(exponent)
            
            final_pos = jnp.where(accept, new_pos, current_pos).astype(current_pos.dtype)
            final_box = jnp.where(accept, new_box, current_box).astype(current_box.dtype)
            return final_pos, final_box, key
            
        def skip_barostat(state_tuple):
            return state_tuple[0], state_tuple[1], state_tuple[2]
            
        final_pos, final_box, final_rng = jax.lax.cond(
            should_attempt,
            attempt_barostat,
            skip_barostat,
            (current_pos, current_box, state.rng)
        )
        
        return state.__replace__(
            positions=final_pos,
            box=final_box,
            rng=final_rng,
            step_count=new_step_count
        )

class SCR_Barostat_Step(Step):
    """Stochastic Cell Rescaling barostat step (Bernetti & Bussi 2020).

    Modular implementation of the SCR barostat for NPT ensemble.
    Scales box and positions to maintain constant pressure via a
    Langevin-like update on the log-volume.

    Attributes:
        mu_min: Safety clamp for the scaling factor mu (default 0.99).
        atom_mask: Optional mask for real atoms (for tail corrections).
        cutoff: Cutoff distance for tail corrections.
    """
    mu_min: float = eqx.field(static=True, default=0.99)
    atom_mask: tuple[bool, ...] | None = eqx.field(default=None, static=True, converter=_mask_converter)
    cutoff: float = eqx.field(static=True, default=9.0)
    anisotropic: bool = eqx.field(static=True, default=False)
    barostat_mode: str = eqx.field(static=True, default="isotropic")

    def __post_init__(self):
        if self.anisotropic or str(self.barostat_mode).lower() != "isotropic":
            raise NotImplementedError(
                "Anisotropic / semi-isotropic barostat scaling is not supported; use barostat_mode='isotropic'."
            )

    def apply(
        self,
        state: IntegratorState,
        params: IntegratorParams,
    ) -> IntegratorState:
        """Apply stochastic cell rescaling."""
        current_box = state.box
        if current_box is None:
            raise ValueError("SCR Barostat requires a box dimension in state.")

        # 1. Physical Parameters
        dt = params.dt
        kT = params.kT
        tau = params.tau_barostat
        compressibility = params.compressibility
        target_pressure_bar = params.target_pressure_bar
        
        # AKMA pressure unit: kcal/mol/Å³
        target_pressure_akma = target_pressure_bar * AKMA_PRESSURE_PER_BAR
        
        n_atoms = state.positions.shape[0]
        if self.atom_mask is not None:
            mask_bool = jnp.asarray(self.atom_mask, dtype=jnp.bool_)
        else:
            mask_bool = jnp.ones((n_atoms,), dtype=jnp.bool_)
        mask_col = mask_bool[:, None].astype(state.positions.dtype)

        # 2. Kinetic Energy (kcal/mol) — masked for real atoms
        safe_mass = jnp.where(mask_col > 0, jnp.maximum(state.mass, 1e-12), 1.0)
        velocity = (state.momentum * mask_col) / safe_mass
        ke_total = 0.5 * jnp.sum(safe_mass * (velocity**2) * mask_col)
        
        # 3. Virial Trace (kcal/mol)
        if params.positions_old is not None and params.positions_old.shape == state.positions.shape:
            r_for_virial = params.positions_old
        else:
            r_for_virial = state.positions
        virial = jnp.sum(r_for_virial * state.force * mask_col)
        
        # 4. Instantaneous Pressure (AKMA)
        volume = pbc.box_volume(current_box)
        
        # Optional tail corrections
        sigmas = jnp.maximum(params.energy_params.sigmas, 1e-6)
        epsilons = params.energy_params.epsilons
        
        if self.atom_mask is not None:
            p_tail = explicit_corrections.lj_dispersion_tail_pressure(
                current_box, sigmas, epsilons, self.cutoff, mask_bool
            )
            p_imp = explicit_corrections.lj_dispersion_tail_impulsive_pressure(
                current_box, sigmas, epsilons, self.cutoff, mask_bool
            )
        else:
            p_tail = 0.0
            p_imp = 0.0
            
        total_virial = virial + (p_tail + p_imp) * volume * 3.0
        pressure = (2.0 * ke_total + total_virial) / (3.0 * volume)
        
        # SCR Stochastic Dynamics
        # dε = (dt/τ) * β * (P - P_0) + sqrt(2*kT*β*dt / (τ*V)) * noise
        pressure_deviation = pressure - target_pressure_akma
        
        # Convert compressibility from bar^-1 to AKMA^-1
        compressibility_akma = compressibility * BAR_PER_AKMA_PRESSURE
        
        key, split = jax.random.split(state.rng)
        random_noise = jax.random.normal(split, dtype=current_box.dtype)
        
        depsilon_det = (dt / tau) * compressibility_akma * pressure_deviation
        depsilon_stoch = jnp.sqrt(2.0 * kT * compressibility_akma * dt / (tau * volume)) * random_noise
        depsilon = depsilon_det + depsilon_stoch
        
        # mu = exp(dε/3)
        mu = jnp.exp(depsilon / 3.0)
        
        # Safety clamp: μ ∈ [μ_min, 1/μ_min]
        mu_max = 1.0 / self.mu_min
        mu = jnp.clip(mu, self.mu_min, mu_max)
        
        # 6. Apply scaling (box, positions, momenta — match monolithic settle_csvr_npt)
        new_box = pbc.isotropic_box_scale(current_box, mu)
        new_position = jnp.where(mask_bool[:, None], state.positions * mu, state.positions)
        new_momentum = jnp.where(mask_bool[:, None], state.momentum / mu, jnp.zeros_like(state.momentum))

        return state.__replace__(
            positions=new_position,
            momentum=new_momentum,
            box=new_box,
            rng=key,
        )
