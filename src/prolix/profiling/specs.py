"""Prolix kernel probe specifications and offline synthetic system builders.

Defines the frozen 7-kernel probe registry for ``xtrax.profiling`` closed-loop
kernel optimization (``morton_tile_pairs``, ``spme_spread_gather``,
``bonded_all_fused``, ``gbsa_tile``, ``ragged_tile_pairs``, ``baoab_interstep``,
and ``e2e_explicit_step``) alongside deterministic, 100% offline system presets.

Every ``inputs_<name>(scale)`` enables ``jax_enable_x64=True`` only for
``precision="mixed"`` (leaving ``jax_enable_x64=False`` untouched for
``precision="single"``) and returns ``(args_tuple, {})`` containing ONLY plain
``jax.Array`` objects so ``xtrax.profiling._diag_worker``, ``probe_unit``,
``jax.vjp``, and ``jax.export`` operate directly without custom PyTree or
tracer issues.
"""

from __future__ import annotations

import functools
import math
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Callable

import jax
import jax.core
import jax.numpy as jnp
import numpy as np
from xtrax.intent import Context

from prolix.constants import COULOMB_CONSTANT
from prolix.export import in_export_context
from prolix.ffi.spme import can_use_ffi_spme, ffi_spme_fused_f32
from prolix.physics.pallas_bonded import (
    _triton_gpu_available,
    bonded_all_fused_reference,
    make_bonded_all_fused_op,
    pallas_bonded_all_fused,
    precompute_cmap_coefficients,
)
from prolix.physics.pallas_gbsa_tile import (
    GBSATilePairList,
    build_gbsa_tile_pair_list,
    gbsa_tile_reference,
    pallas_gbsa_tile_energy_and_forces,
)
from prolix.physics.pallas_ragged_queue import (
    RaggedWorkQueue,
    _nonbonded_tile_pairs_ragged_reference,
    build_ragged_morton_tile_pairs,
    pallas_nonbonded_tile_pairs_ragged,
)
from prolix.physics.pallas_tile_pairs import (
    FusedBondedBuffers,
    MortonTilePairState,
    _pallas_bonded_and_tile_pairs_soa,
    build_tile_pair_neighbor_list,
    pallas_morton_tile_pairs_forces,
    prepare_fused_bonded_buffers,
)
from prolix.physics.pbc import triclinic_box_from_lengths_angles
from prolix.physics.pme import influence_function
from prolix.physics.pme_op import (
    gather_reference,
    make_gather_op,
    make_spread_op,
    spread_reference,
)
from prolix.physics.pme_pallas import (
    _gather_pallas_soa,
    _spread_charges_pallas_soa,
    gather_pallas,
    spread_charges_pallas,
)
from prolix.physics.prolate_splitting import (
    compute_prolate_p1_grid_dims,
    prolate_p1_influence_function,
    prolate_p1_long_range_value_and_d_dr2,
)
from prolix.physics.settle import (
    TIP3P_RHH,
    TIP3P_ROH,
    _langevin_settle_vel,
    _langevin_step_a,
    _langevin_step_b,
    _min_image_vec3_std,
    _pallas_baoab_post_force_batch,
    _pallas_baoab_pre_force_batch,
    _r_step_conserve_angular_momentum,
    _wrap_vec3_std,
    build_baoab_soa_static_plan,
    pallas_baoab_interstep,
    pallas_baoab_post_force,
    pallas_baoab_pre_force,
    project_tip3p_waters_momentum_rigid,
    settle_positions,
)

# ---------------------------------------------------------------------------
# Scale encoding / presets
# ---------------------------------------------------------------------------

SYSTEM_PRESETS: dict[int, str] = {
    0: "smoke_small",
    1: "1uao_2k",
    2: "dhfr_24k",
    3: "1ake_45k",
    4: "triclinic_water",
    5: "gbsa_5dfr",
}

SYSTEM_NAME_TO_IDX: dict[str, int] = {name: idx for idx, name in SYSTEM_PRESETS.items()}


@dataclass(frozen=True, slots=True)
class ScaleConfig:
    """Decoded integer scale specification for kernel probes."""

    system_idx: int
    num_replicas: int
    precision: str


def encode_scale(
    system_idx: int = 0,
    num_replicas: int = 1,
    precision: str = "single",
) -> int:
    """Pack ``(system_idx, num_replicas, precision)`` into a base-10000 integer."""
    if isinstance(system_idx, bool) or not isinstance(system_idx, int) or system_idx not in SYSTEM_PRESETS:
        raise ValueError(
            f"system_idx must be in {sorted(SYSTEM_PRESETS)}, got {system_idx!r}"
        )
    if (
        isinstance(num_replicas, bool)
        or not isinstance(num_replicas, int)
        or not (1 <= num_replicas < 1000)
    ):
        raise ValueError(f"num_replicas must be in [1, 999], got {num_replicas!r}")
    if precision not in ("single", "mixed"):
        raise ValueError(f"precision must be 'single' or 'mixed', got {precision!r}")
    prec_offset = 1000 if precision == "mixed" else 0
    return system_idx * 10000 + prec_offset + num_replicas


def decode_scale(scale: int) -> ScaleConfig:
    """Inverse of :func:`encode_scale` with strict validation."""
    if isinstance(scale, bool) or not isinstance(scale, int) or scale < 0:
        raise ValueError(f"scale must be a non-negative integer, got {scale!r}")
    system_idx, rem = divmod(scale, 10000)
    if system_idx not in SYSTEM_PRESETS:
        raise ValueError(
            f"Invalid system_idx {system_idx} in scale={scale}; expected one of {sorted(SYSTEM_PRESETS)}"
        )
    prec_digit, num_replicas = divmod(rem, 1000)
    if prec_digit not in (0, 1):
        raise ValueError(
            f"Invalid precision digit {prec_digit} in scale={scale}; expected 0 ('single') or 1 ('mixed')"
        )
    if not (1 <= num_replicas < 1000):
        raise ValueError(f"num_replicas must be in [1, 999], got {num_replicas} from scale={scale}")
    precision = "mixed" if prec_digit == 1 else "single"
    return ScaleConfig(system_idx=system_idx, num_replicas=num_replicas, precision=precision)


def _jit_unless_export(impl: Callable[..., Any]) -> Callable[..., Any]:
    """JIT-compile a kernel entrypoint while keeping ``export_context()`` lowerings direct."""
    jitted = jax.jit(impl)

    @functools.wraps(impl)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        if in_export_context():
            return impl(*args, **kwargs)
        return jitted(*args, **kwargs)

    return _wrapped


# ---------------------------------------------------------------------------
# Frozen KernelProbeSpec dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class KernelProbeSpec:
    """Frozen specification for a single Prolix kernel probe."""

    name: str
    fn_spec: str
    inputs_spec: str
    reference_fn: Callable[..., Any]
    corrupt_fn: Callable[[Callable[..., Any]], Callable[..., Any]]
    work_metrics_fn: Callable[[tuple[Any, ...], dict[str, Any], Any], dict[str, float]]
    default_scale: int
    gpu_default_scale: int
    extent_axis: str | None
    known_labels: frozenset[str]
    supports_mixed: bool
    supports_batch_scaling: bool
    n_atoms_fn: Callable[[tuple[Any, ...], dict[str, Any]], int]
    bucket_capacity_fn: Callable[[tuple[Any, ...], dict[str, Any]], int]
    vjp_kernel_builder: Callable[[tuple[Any, ...], dict[str, Any]], Any] | None = None
    export_check_fn: Callable[[tuple[Any, ...], dict[str, Any]], tuple[Callable[..., Any], tuple[Any, ...]]] | None = None
    default_max_rel_err: float = 1e-4
    mixed_max_rel_err: float | None = None

    def max_rel_err_for_scale(self, scale: int) -> float:
        """Return precision-appropriate forward parity tolerance for ``scale``."""
        if self.mixed_max_rel_err is not None and decode_scale(scale).precision == "mixed":
            return float(self.mixed_max_rel_err)
        return float(self.default_max_rel_err)


# ---------------------------------------------------------------------------
# Offline synthetic system builders
# ---------------------------------------------------------------------------

_CUTOFF_A = 9.0
_SKIN_A = 1.5


def _probe_cutoff_a() -> float:
    """Resolve optional probe cutoff override from ``PROLIX_PROBE_CUTOFF_A``."""
    raw = os.environ.get("PROLIX_PROBE_CUTOFF_A", "").strip()
    if not raw:
        return _CUTOFF_A
    val = float(raw)
    if val <= 0.0:
        raise ValueError(f"PROLIX_PROBE_CUTOFF_A must be positive, got {raw!r}")
    return val


def _probe_use_pair_chunk_mask() -> bool:
    """Resolve optional fixed-quarter ``pair_chunk_mask`` override from ``PROLIX_PROBE_PAIR_CHUNK_MASK``."""
    raw = os.environ.get("PROLIX_PROBE_PAIR_CHUNK_MASK", "").strip().lower()
    if not raw or raw in ("auto", "default", "0", "false", "off", "no"):
        return False
    if raw in ("1", "true", "on", "yes"):
        return True
    raise ValueError(f"Unsupported PROLIX_PROBE_PAIR_CHUNK_MASK={raw!r}")


def _probe_prolate_grid_dims(
    preset_dims: tuple[int, int, int],
    box: Any,
    cutoff_a: float,
) -> tuple[int, int, int]:
    """Resolve optional Prolate SPME grid dims from ``PROLIX_PROBE_PROLATE_GRID``."""
    raw = os.environ.get("PROLIX_PROBE_PROLATE_GRID", "").strip().lower()
    if not raw or raw == "preset":
        return preset_dims
    if raw in ("prolate_c1", "auto"):
        return compute_prolate_p1_grid_dims(box, cutoff_a, oversample=2.0)
    parts = [tok.strip() for tok in raw.split(",") if tok.strip()]
    if len(parts) != 3:
        raise ValueError(
            f"PROLIX_PROBE_PROLATE_GRID must be 'preset', 'prolate_c1', or 'Kx,Ky,Kz', got {raw!r}"
        )
    dims = tuple(int(p) for p in parts)
    if any(d <= 0 for d in dims):
        raise ValueError(f"PROLATE grid dims must be positive, got {dims!r}")
    return (dims[0], dims[1], dims[2])


def _probe_pme_order() -> int:
    """Resolve optional SPME B-spline order override from ``PROLIX_PROBE_PME_ORDER``."""
    raw = os.environ.get("PROLIX_PROBE_PME_ORDER", "").strip()
    if not raw:
        return 4
    val = int(raw)
    if val not in (3, 4):
        raise ValueError(f"PROLIX_PROBE_PME_ORDER must be 3 or 4, got {raw!r}")
    return val
_PME_ALPHA = 0.34
_DT_AKMA = 0.04  # ~1.956 fs
_GAMMA_AKMA = 0.2
_MASS_O = 15.999
_MASS_H = 1.008
_MASS_C = 12.011
_TIP3P_Q_O = -0.834
_TIP3P_Q_H = 0.417
_TIP3P_SIG_O = 3.150752406575124
_TIP3P_EPS_O = 0.1520
_TIP3P_SIG_H = 1.0
_TIP3P_EPS_H = 0.0
_SCALE_14_VDW = 0.5
_SCALE_14_ELEC = 1.0 / 1.2


@dataclass(frozen=True, slots=True)
class _PresetDims:
    n_solute: int
    n_waters: int
    n_bucket: int
    box_edge: float
    grid_dims: tuple[int, int, int]
    is_triclinic: bool = False
    is_implicit: bool = False


_PRESET_TABLE: dict[int, _PresetDims] = {
    # 0: smoke_small (24 solute + 24*3=72 water = 96 real in 128 capacity)
    0: _PresetDims(n_solute=24, n_waters=24, n_bucket=128, box_edge=22.0, grid_dims=(16, 16, 16)),
    # 1: 1uao_2k (138 solute + 630*3=1890 water = 2028 real in 2048 capacity)
    1: _PresetDims(n_solute=138, n_waters=630, n_bucket=2048, box_edge=30.0, grid_dims=(32, 32, 32)),
    # 2: dhfr_24k (2489 solute + 7023*3=21069 water = 23558 real in 24576 capacity)
    2: _PresetDims(n_solute=2489, n_waters=7023, n_bucket=24576, box_edge=62.23, grid_dims=(64, 64, 64)),
    # 3: 1ake_45k (3341 solute + 13886*3=41658 water = 44999 real in 45056 capacity)
    3: _PresetDims(n_solute=3341, n_waters=13886, n_bucket=45056, box_edge=76.5, grid_dims=(80, 80, 80)),
    # 4: triclinic_water (24 solute + 992*3=2976 water = 3000 real in 3072 capacity)
    4: _PresetDims(
        n_solute=24,
        n_waters=992,
        n_bucket=3072,
        box_edge=35.0,
        grid_dims=(32, 32, 32),
        is_triclinic=True,
    ),
    # 5: gbsa_5dfr (2489 real solute atoms in 2496 capacity)
    5: _PresetDims(
        n_solute=2489,
        n_waters=0,
        n_bucket=2496,
        box_edge=80.0,
        grid_dims=(32, 32, 32),
        is_implicit=True,
    ),
}


def _enable_x64() -> None:
    jax.config.update("jax_enable_x64", True)


def _preset_for(system_idx: int) -> _PresetDims:
    if system_idx not in _PRESET_TABLE:
        raise ValueError(
            f"Unknown system_idx={system_idx}; expected one of {sorted(_PRESET_TABLE)}"
        )
    return _PRESET_TABLE[system_idx]


def _make_rhombic_dodecahedron_box(edge_a: float) -> np.ndarray:
    tri_dtype = jnp.float64 if bool(jax.config.read("jax_enable_x64")) else jnp.float32
    return np.asarray(
        triclinic_box_from_lengths_angles(
            edge_a, edge_a, edge_a, 60.0, 60.0, 60.0, reduce=True, dtype=tri_dtype
        ),
        dtype=np.float64,
    )


def _solute_positions_and_topology(
    n_solute: int,
    center: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Generate a well-separated solute chain with bonded + RATTLE + exclusion tables."""
    # Place solute atoms in a compact 3D helical/grid lattice centered inside the box
    # with spacing ~3.2 A along grid axes and a short X-H bond pair every 4 atoms.
    coords = np.zeros((n_solute, 3), dtype=np.float64)
    side = max(2, math.ceil((n_solute / 2) ** (1.0 / 3.0)))
    spacing = 3.2
    half_span = 0.5 * spacing * (side - 1)
    masses = np.full((n_solute,), _MASS_C, dtype=np.float64)
    charges = rng.uniform(-0.45, 0.45, size=(n_solute,)).astype(np.float64)
    sigmas = rng.uniform(2.9, 3.5, size=(n_solute,)).astype(np.float64)
    epsilons = rng.uniform(0.05, 0.16, size=(n_solute,)).astype(np.float64)
    radii = rng.uniform(1.35, 1.90, size=(n_solute,)).astype(np.float64)
    scaled_radii = radii * rng.uniform(0.78, 0.86, size=(n_solute,))

    r_xh_target = 1.09
    c_pairs: list[list[int]] = []
    c_lengths: list[float] = []
    # Pair heavy atom 2k with hydrogen 2k+1 at exact distance 1.09 A
    n_sites = (n_solute + 1) // 2
    for s_idx in range(n_sites):
        ix = s_idx % side
        iy = (s_idx // side) % side
        iz = s_idx // (side * side)
        base_pos = center + np.array(
            [ix * spacing - half_span, iy * spacing - half_span, iz * spacing - half_span],
            dtype=np.float64,
        )
        heavy_i = 2 * s_idx
        coords[heavy_i] = base_pos + rng.uniform(-0.15, 0.15, size=(3,))
        h_i = heavy_i + 1
        if h_i < n_solute:
            # Deterministic unit vector for X-H bond
            v = np.array([1.0, 0.35 * ((s_idx % 3) - 1), 0.25 * (((s_idx // 3) % 3) - 1)])
            v /= np.linalg.norm(v)
            coords[h_i] = coords[heavy_i] + r_xh_target * v
            masses[h_i] = _MASS_H
            charges[h_i] = 0.12
            sigmas[h_i] = 1.2
            epsilons[h_i] = 0.015
            radii[h_i] = 1.2
            scaled_radii[h_i] = 1.02
            c_pairs.append([heavy_i, h_i])
            c_lengths.append(r_xh_target)

    # Neutralize solute charges
    if n_solute > 0:
        charges -= np.mean(charges)

    # Build bonded terms along consecutive solute atoms
    b_idx, b_prm = [], []
    for i in range(max(0, n_solute - 1)):
        r0 = float(np.linalg.norm(coords[i + 1] - coords[i]))
        b_idx.append([i, i + 1])
        b_prm.append([max(r0, 1.0), 300.0])
    a_idx, a_prm = [], []
    for i in range(max(0, n_solute - 2)):
        a_idx.append([i, i + 1, i + 2])
        a_prm.append([1.92, 65.0])
    d_idx, d_prm = [], []
    for i in range(max(0, n_solute - 3)):
        d_idx.append([i, i + 1, i + 2, i + 3])
        d_prm.append([2.0, 0.0, 1.2])
    h_idx, h_prm = [], []
    for i in range(0, max(0, n_solute - 3), 4):
        h_idx.append([i + 1, i, i + 2, i + 3])
        h_prm.append([40.0, 0.0])
    e14_pairs, e14_sig, e14_eps, e14_qp = [], [], [], []
    for i in range(max(0, n_solute - 3)):
        e14_pairs.append([i, i + 3])
        e14_sig.append(0.5 * (sigmas[i] + sigmas[i + 3]))
        e14_eps.append(math.sqrt(epsilons[i] * epsilons[i + 3]))
        e14_qp.append(charges[i] * charges[i + 3])
    cmap_tors, cmap_midx = [], []
    for i in range(0, max(0, n_solute - 4), 5):
        cmap_tors.append([i, i + 1, i + 2, i + 3, i + 4])
        cmap_midx.append(0)

    def _arr(lst: list[Any], shape_tail: tuple[int, ...], dt: Any) -> np.ndarray:
        if not lst:
            return np.zeros((0, *shape_tail), dtype=dt)
        return np.asarray(lst, dtype=dt)

    return {
        "coords": coords,
        "masses": masses,
        "charges": charges,
        "sigmas": sigmas,
        "epsilons": epsilons,
        "radii": radii,
        "scaled_radii": scaled_radii,
        "c_pairs": _arr(c_pairs, (2,), np.int32),
        "c_lengths": _arr(c_lengths, (), np.float64),
        "b_idx": _arr(b_idx, (2,), np.int32),
        "b_prm": _arr(b_prm, (2,), np.float64),
        "a_idx": _arr(a_idx, (3,), np.int32),
        "a_prm": _arr(a_prm, (2,), np.float64),
        "d_idx": _arr(d_idx, (4,), np.int32),
        "d_prm": _arr(d_prm, (3,), np.float64),
        "h_idx": _arr(h_idx, (4,), np.int32),
        "h_prm": _arr(h_prm, (2,), np.float64),
        "e14_pairs": _arr(e14_pairs, (2,), np.int32),
        "e14_sig": _arr(e14_sig, (), np.float64),
        "e14_eps": _arr(e14_eps, (), np.float64),
        "e14_qp": _arr(e14_qp, (), np.float64),
        "cmap_tors": _arr(cmap_tors, (5,), np.int32),
        "cmap_midx": _arr(cmap_midx, (), np.int32),
    }


def _place_tip3p_waters(
    n_waters: int,
    n_solute: int,
    box_mat: np.ndarray,
    solute_coords: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Place ``n_waters`` exact-geometry TIP3P molecules inside ``box_mat`` avoiding solute."""
    if n_waters == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)

    # Exact TIP3P internal geometry
    half_hh = 0.5 * TIP3P_RHH
    h_y = math.sqrt(max(TIP3P_ROH * TIP3P_ROH - half_hh * half_hh, 1e-12))
    rel_h1 = np.array([half_hh, h_y, 0.0], dtype=np.float64)
    rel_h2 = np.array([-half_hh, h_y, 0.0], dtype=np.float64)

    # Generate candidate fractional grid points well separated from each other and solute
    grid_n = max(4, math.ceil((n_waters * 1.45) ** (1.0 / 3.0)))
    xs = (np.arange(grid_n, dtype=np.float64) + 0.5) / grid_n
    gx, gy, gz = np.meshgrid(xs, xs, xs, indexing="ij")
    frac = np.stack([gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)], axis=-1)
    cand_cart = frac @ box_mat

    if n_solute > 0:
        # Filter candidates far from solute bounding sphere / atoms (fast approximate clearance)
        s_min = np.min(solute_coords, axis=0) - 2.6
        s_max = np.max(solute_coords, axis=0) + 2.6
        outside_box = np.any((cand_cart < s_min) | (cand_cart > s_max), axis=1)
        chosen = cand_cart[outside_box]
        if chosen.shape[0] < n_waters:
            # Fallback: include remaining candidates sorted farthest from solute center
            rem = cand_cart[~outside_box]
            s_ctr = np.mean(solute_coords, axis=0)
            order = np.argsort(-np.linalg.norm(rem - s_ctr, axis=1))
            chosen = np.concatenate([chosen, rem[order]], axis=0)
        o_pos = chosen[:n_waters]
    else:
        o_pos = cand_cart[:n_waters]

    w_coords = np.zeros((3 * n_waters, 3), dtype=np.float64)
    w_coords[0::3] = o_pos
    w_coords[1::3] = o_pos + rel_h1[None, :]
    w_coords[2::3] = o_pos + rel_h2[None, :]
    base_idx = n_solute + 3 * np.arange(n_waters, dtype=np.int32)
    w_idx = np.stack([base_idx, base_idx + 1, base_idx + 2], axis=-1)
    return w_coords, w_idx


def _build_exclusion_tables(
    n_bucket: int,
    n_solute: int,
    water_indices: np.ndarray,
    n_waters: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build dense ``(N, K_excl)`` 1-2/1-3/1-4 exclusion tables for solute + waters."""
    k_excl = 8
    excl_idx = np.full((n_bucket, k_excl), -1, dtype=np.int32)
    excl_sv = np.zeros((n_bucket, k_excl), dtype=np.float64)
    excl_se = np.zeros((n_bucket, k_excl), dtype=np.float64)
    counts = np.zeros((n_bucket,), dtype=np.int32)

    def _add(u: int, v: int, sv: float, se: float) -> None:
        if u >= n_bucket or v >= n_bucket or u == v:
            return
        cu = int(counts[u])
        if cu < k_excl:
            excl_idx[u, cu] = v
            excl_sv[u, cu] = sv
            excl_se[u, cu] = se
            counts[u] = cu + 1

    # Solute 1-2, 1-3 (full), 1-4 (scaled)
    for i in range(n_solute):
        for off, (sv, se) in (
            (1, (0.0, 0.0)),
            (2, (0.0, 0.0)),
            (3, (_SCALE_14_VDW, _SCALE_14_ELEC)),
        ):
            j = i + off
            if j < n_solute:
                _add(i, j, sv, se)
                _add(j, i, sv, se)

    # Water intra-molecular full exclusions (O-H1, O-H2, H1-H2)
    for w in range(n_waters):
        o_i, h1_i, h2_i = int(water_indices[w, 0]), int(water_indices[w, 1]), int(water_indices[w, 2])
        _add(o_i, h1_i, 0.0, 0.0)
        _add(h1_i, o_i, 0.0, 0.0)
        _add(o_i, h2_i, 0.0, 0.0)
        _add(h2_i, o_i, 0.0, 0.0)
        _add(h1_i, h2_i, 0.0, 0.0)
        _add(h2_i, h1_i, 0.0, 0.0)

    return excl_idx, excl_sv, excl_se


def _build_offline_system(
    cfg: ScaleConfig,
    *,
    force_implicit: bool = False,
    ragged: bool = False,
    seed: int = 2026,
) -> dict[str, Any]:
    """Deterministically build an offline MD-realistic single/multi-replica system."""
    if cfg.precision == "mixed":
        _enable_x64()
    preset = _preset_for(cfg.system_idx)
    rng = np.random.default_rng(seed + cfg.system_idx)
    B = cfg.num_replicas
    n_sol = preset.n_solute
    n_wat = 0 if force_implicit else preset.n_waters
    n_real = n_sol + 3 * n_wat
    n_bucket = preset.n_bucket
    if n_real > n_bucket:
        raise ValueError(f"Preset {cfg.system_idx} n_real={n_real} > n_bucket={n_bucket}")

    if preset.is_triclinic:
        box0 = _make_rhombic_dodecahedron_box(preset.box_edge)
    else:
        box0 = np.diag([preset.box_edge, preset.box_edge, preset.box_edge]).astype(np.float64)

    center = 0.5 * np.sum(box0, axis=0)
    sol = _solute_positions_and_topology(n_sol, center, rng)
    w_coords, w_idx = _place_tip3p_waters(n_wat, n_sol, box0, sol["coords"])

    pos0 = np.zeros((n_bucket, 3), dtype=np.float64)
    pos0[:n_sol] = sol["coords"]
    if n_wat > 0:
        pos0[n_sol:n_real] = w_coords
    # Keep ghost padding atoms well outside real coordinates (deterministic lattice)
    if n_real < n_bucket:
        g_idx = np.arange(n_bucket - n_real, dtype=np.float64)
        pos0[n_real:, 0] = 0.5 + 0.01 * (g_idx % 32)
        pos0[n_real:, 1] = 0.5 + 0.01 * ((g_idx // 32) % 32)
        pos0[n_real:, 2] = 0.5

    q0 = np.zeros((n_bucket,), dtype=np.float64)
    sig0 = np.ones((n_bucket,), dtype=np.float64)
    eps0 = np.zeros((n_bucket,), dtype=np.float64)
    m0 = np.ones((n_bucket,), dtype=np.float64)
    rad0 = np.full((n_bucket,), 1.5, dtype=np.float64)
    sr0 = np.full((n_bucket,), 1.2, dtype=np.float64)

    q0[:n_sol] = sol["charges"]
    sig0[:n_sol] = sol["sigmas"]
    eps0[:n_sol] = sol["epsilons"]
    m0[:n_sol] = sol["masses"]
    rad0[:n_sol] = sol["radii"]
    sr0[:n_sol] = sol["scaled_radii"]

    if n_wat > 0:
        q0[n_sol:n_real:3] = _TIP3P_Q_O
        q0[n_sol + 1 : n_real : 3] = _TIP3P_Q_H
        q0[n_sol + 2 : n_real : 3] = _TIP3P_Q_H
        sig0[n_sol:n_real:3] = _TIP3P_SIG_O
        sig0[n_sol + 1 : n_real : 3] = _TIP3P_SIG_H
        sig0[n_sol + 2 : n_real : 3] = _TIP3P_SIG_H
        eps0[n_sol:n_real:3] = _TIP3P_EPS_O
        eps0[n_sol + 1 : n_real : 3] = _TIP3P_EPS_H
        eps0[n_sol + 2 : n_real : 3] = _TIP3P_EPS_H
        m0[n_sol:n_real:3] = _MASS_O
        m0[n_sol + 1 : n_real : 3] = _MASS_H
        m0[n_sol + 2 : n_real : 3] = _MASS_H

    excl_idx, excl_sv, excl_se = _build_exclusion_tables(n_bucket, n_sol, w_idx, n_wat)

    # Replicate across B replicas with small deterministic per-replica perturbations
    pos_b = np.broadcast_to(pos0[None, ...], (B, n_bucket, 3)).copy()
    mask_b = np.zeros((B, n_bucket), dtype=bool)
    for b in range(B):
        if ragged and B > 1:
            # Vary active atom count across replicas from ~65% to 100% of n_real
            frac = 0.65 + 0.35 * (b / max(B - 1, 1))
            nr_b = max(min(n_sol, n_real), round(n_real * frac))
            nr_b = min(n_real, nr_b)
        else:
            nr_b = n_real
        mask_b[b, :nr_b] = True
        if b > 0:
            jitter = rng.uniform(-0.04, 0.04, size=(nr_b, 3))
            pos_b[b, :nr_b] += jitter

    if preset.is_triclinic:
        if ragged and B >= 2:
            boxes = []
            for b in range(B):
                if b % 2 == 0:
                    boxes.append(_make_rhombic_dodecahedron_box(preset.box_edge))
                else:
                    boxes.append(
                        np.diag([preset.box_edge, preset.box_edge, preset.box_edge]).astype(
                            np.float64
                        )
                    )
            box_b = np.stack(boxes, axis=0)
        else:
            box_b = np.broadcast_to(box0[None, ...], (B, 3, 3)).copy()
    else:
        box_b = np.broadcast_to(
            np.array([preset.box_edge, preset.box_edge, preset.box_edge], dtype=np.float64)[None, :],
            (B, 3),
        ).copy()

    # Deterministic momenta and forces for integrator probes
    mom_b = rng.normal(0.0, 0.25, size=(B, n_bucket, 3)).astype(np.float64)
    mom_b = np.where(mask_b[:, :, None], mom_b, 0.0)
    force_b = rng.normal(0.0, 1.0, size=(B, n_bucket, 3)).astype(np.float64)
    force_b = np.where(mask_b[:, :, None], force_b, 0.0)

    cmap_raw = jnp.asarray(rng.uniform(-0.5, 0.5, size=(1, 24, 24)).astype(np.float32))
    cmap_coeffs = np.asarray(precompute_cmap_coefficients(cmap_raw), dtype=np.float64)

    return {
        "preset": preset,
        "B": B,
        "n_real": n_real,
        "n_bucket": n_bucket,
        "n_sol": n_sol,
        "n_wat": n_wat,
        "pos": pos_b,
        "mom": mom_b,
        "force": force_b,
        "q": q0,
        "sig": sig0,
        "eps": eps0,
        "mass": m0,
        "radii": rad0,
        "scaled_radii": sr0,
        "mask": mask_b,
        "box": box_b,
        "water_indices": w_idx,
        "water_mask": np.ones((n_wat,), dtype=bool),
        "excl_idx": excl_idx,
        "excl_sv": excl_sv,
        "excl_se": excl_se,
        "sol": sol,
        "cmap_coeffs": cmap_coeffs,
    }


def _wrap_box_pure(pos: jax.Array, box: jax.Array, is_triclinic: bool) -> jax.Array:
    if is_triclinic:
        bx_spec = (
            box[0, 0],
            box[1, 0],
            box[1, 1],
            box[2, 0],
            box[2, 1],
            box[2, 2],
        )
    else:
        bx_spec = (box[0], box[1], box[2])
    rx, ry, rz = _wrap_vec3_std(pos[:, 0], pos[:, 1], pos[:, 2], bx_spec)
    return jnp.stack([rx, ry, rz], axis=-1)


def _mic_box_pure(dr: jax.Array, box: jax.Array, is_triclinic: bool) -> jax.Array:
    if is_triclinic:
        bx_spec = (
            box[0, 0],
            box[1, 0],
            box[1, 1],
            box[2, 0],
            box[2, 1],
            box[2, 2],
        )
    else:
        bx_spec = (box[0], box[1], box[2])
    dx, dy, dz = _min_image_vec3_std(dr[:, 0], dr[:, 1], dr[:, 2], bx_spec)
    return jnp.stack([dx, dy, dz], axis=-1)


def _infer_tri_flag(box: jax.Array, B: int) -> bool:
    if box.ndim == 3 and box.shape[-2:] == (3, 3):
        return True
    return bool(box.ndim == 2 and box.shape == (3, 3) and B != 3)


def _box_to_box6_batch(box: jax.Array, B: int, dtype: Any) -> jax.Array:
    b = jnp.asarray(box, dtype=dtype)
    if b.ndim == 3 and b.shape[-2:] == (3, 3):
        return jnp.stack(
            [b[:, 0, 0], b[:, 1, 1], b[:, 2, 2], b[:, 1, 0], b[:, 2, 0], b[:, 2, 1]],
            axis=-1,
        )
    if b.ndim == 2 and b.shape == (3, 3) and B != 3:
        b6 = jnp.stack([b[0, 0], b[1, 1], b[2, 2], b[1, 0], b[2, 0], b[2, 1]])[None, :]
        return jnp.broadcast_to(b6, (B, 6))
    if b.ndim == 2 and b.shape[1] == 3:
        return jnp.concatenate([b, jnp.zeros((b.shape[0], 3), dtype=dtype)], axis=-1)
    if b.ndim == 2 and b.shape[1] == 6:
        return b
    b6 = jnp.concatenate([b[:3], jnp.zeros((3,), dtype=dtype)], axis=-1)[None, :]
    return jnp.broadcast_to(b6, (B, 6))


# ---------------------------------------------------------------------------
# 1. morton_tile_pairs
# ---------------------------------------------------------------------------


def inputs_morton_tile_pairs(scale: int) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Build plain-array inputs for ``run_morton_tile_pairs``."""
    cfg = decode_scale(scale)
    sys_d = _build_offline_system(cfg)
    pos = jnp.asarray(sys_d["pos"], dtype=jnp.float32)
    q = jnp.asarray(sys_d["q"], dtype=jnp.float32)
    sig = jnp.asarray(sys_d["sig"], dtype=jnp.float32)
    eps = jnp.asarray(sys_d["eps"], dtype=jnp.float32)
    mask = jnp.asarray(sys_d["mask"], dtype=jnp.bool_)
    box = jnp.asarray(sys_d["box"], dtype=jnp.float32)
    is_tri = bool(sys_d["preset"].is_triclinic)
    n_act = int(sys_d["n_bucket"])
    cutoff_a = _probe_cutoff_a()

    tp = build_tile_pair_neighbor_list(
        pos,
        box,
        charges=q,
        sigmas=sig,
        epsilons=eps,
        atom_mask=mask,
        excl_indices=sys_d["excl_idx"],
        excl_scales_vdw=sys_d["excl_sv"],
        excl_scales_elec=sys_d["excl_se"],
        n_act=n_act,
        cutoff=cutoff_a,
        skin=_SKIN_A,
        is_triclinic=is_tri,
        interpret=(not _triton_gpu_available()),
    )
    args: tuple[Any, ...] = (
        pos,
        q,
        sig,
        eps,
        box,
        mask,
        tp.perm,
        tp.inv_perm,
        tp.q_m,
        tp.sig_m,
        tp.eps_m,
        tp.mask_m,
        tp.pair_ti,
        tp.pair_tj,
        tp.excl_full_bits,
        tp.excl_14_bits,
        tp.n_valid_pairs,
        tp.ref_positions,
    )
    if _probe_use_pair_chunk_mask() and tp.pair_chunk_mask is not None:
        args = (*args, tp.pair_chunk_mask)
    return args, {}


def _unpack_morton_tp_state(args: tuple[Any, ...]) -> MortonTilePairState:
    pos = args[0]
    n_act = int(pos.shape[1])
    n_act_blocks = max(1, (n_act + 31) // 32)
    pair_ti = args[12]
    max_pairs = int(pair_ti.shape[1])
    chunk_mask = args[18] if len(args) >= 19 else None
    return MortonTilePairState(
        perm=args[6],
        inv_perm=args[7],
        q_m=args[8],
        sig_m=args[9],
        eps_m=args[10],
        mask_m=args[11],
        pair_ti=pair_ti,
        pair_tj=args[13],
        excl_full_bits=args[14],
        excl_14_bits=args[15],
        n_valid_pairs=args[16],
        ref_positions=args[17],
        n_act=n_act,
        n_act_blocks=n_act_blocks,
        max_pairs=max_pairs,
        pair_chunk_mask=chunk_mask,
    )


@_jit_unless_export
def run_morton_tile_pairs(  # noqa: PLR0913
    positions: jax.Array,
    charges: jax.Array,
    sigmas: jax.Array,
    epsilons: jax.Array,
    box: jax.Array,
    atom_mask: jax.Array,
    perm: jax.Array,
    inv_perm: jax.Array,
    q_m: jax.Array,
    sig_m: jax.Array,
    eps_m: jax.Array,
    mask_m: jax.Array,
    pair_ti: jax.Array,
    pair_tj: jax.Array,
    excl_full_bits: jax.Array,
    excl_14_bits: jax.Array,
    n_valid_pairs: jax.Array,
    ref_positions: jax.Array,
    pair_chunk_mask: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Execute ``pallas_morton_tile_pairs_forces(..., return_energy=True)``."""
    args: tuple[Any, ...] = (
        positions,
        charges,
        sigmas,
        epsilons,
        box,
        atom_mask,
        perm,
        inv_perm,
        q_m,
        sig_m,
        eps_m,
        mask_m,
        pair_ti,
        pair_tj,
        excl_full_bits,
        excl_14_bits,
        n_valid_pairs,
        ref_positions,
    )
    if pair_chunk_mask is not None:
        args = (*args, pair_chunk_mask)
    tp = _unpack_morton_tp_state(args)
    B = int(positions.shape[0])
    is_tri = _infer_tri_flag(box, B)
    interp = (not _triton_gpu_available()) or in_export_context()
    cutoff_a = _probe_cutoff_a()
    res = pallas_morton_tile_pairs_forces(
        positions,
        charges,
        sigmas,
        epsilons,
        box,
        atom_mask=atom_mask,
        tile_state=tp,
        n_act=tp.n_act,
        pme_alpha=_PME_ALPHA,
        cutoff=cutoff_a,
        include_pme_excl_erf=True,
        scale_14_vdw=_SCALE_14_VDW,
        scale_14_elec=_SCALE_14_ELEC,
        is_triclinic=is_tri,
        return_energy=True,
        interpret=interp,
    )
    return cast("tuple[jax.Array, jax.Array]", res)


def _nonbonded_ref_energy_and_forces_per_replica(
    pos_b: jax.Array,
    q_b: jax.Array,
    sig_b: jax.Array,
    eps_b: jax.Array,
    mask_b: jax.Array,
    tile_pairs_b: jax.Array,
    ef_b: jax.Array,
    e14_b: jax.Array,
    box6_b: jax.Array,
    n_valid_b: jax.Array,
    *,
    cutoff_a: float = _CUTOFF_A,
) -> tuple[jax.Array, jax.Array]:
    """Evaluate ``_nonbonded_tile_pairs_ragged_reference`` replica-by-replica to bound VRAM."""
    B = int(pos_b.shape[0])
    dtype = pos_b.dtype
    lam_1 = jnp.ones((1,), dtype=dtype)
    s14v_1 = jnp.full((1,), _SCALE_14_VDW, dtype=dtype)
    s14e_1 = jnp.full((1,), _SCALE_14_ELEC, dtype=dtype)

    def _slice_rep(arr: jax.Array, b_idx: jax.Array) -> jax.Array:
        if arr.shape[0] == 1:
            return arr[:1]
        return jax.lax.dynamic_index_in_dim(arr, b_idx, axis=0, keepdims=True)

    def _eval_one(
        p_1: jax.Array,
        q_1: jax.Array,
        sig_1: jax.Array,
        eps_1: jax.Array,
        m_1: jax.Array,
        tp_1: jax.Array,
        ef_1: jax.Array,
        e14_1: jax.Array,
        bx_1: jax.Array,
        nv_1: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        def _sum_e(p_in: jax.Array) -> tuple[jax.Array, jax.Array]:
            ev = _nonbonded_tile_pairs_ragged_reference(
                p_in,
                q_1,
                sig_1,
                eps_1,
                m_1,
                tp_1,
                ef_1,
                e14_1,
                bx_1,
                lam_1,
                s14v_1,
                s14e_1,
                has_box=True,
                cutoff=cutoff_a,
                pme_alpha=_PME_ALPHA,
                coulomb_constant=COULOMB_CONSTANT,
                lj_switch_width=0.0,
                softcore_alpha=0.5,
                softcore_exponent=2,
                include_pme_excl_erf=True,
                n_valid_per_replica=nv_1,
            )
            return jnp.sum(ev), ev

        (_, e_vec), g_pos = jax.value_and_grad(_sum_e, has_aux=True)(p_1)
        return e_vec[0].astype(dtype), (-g_pos[0]).astype(dtype)

    if B == 1:
        e_0, f_0 = _eval_one(
            pos_b,
            q_b,
            sig_b,
            eps_b,
            mask_b,
            tile_pairs_b,
            ef_b,
            e14_b,
            box6_b,
            n_valid_b,
        )
        return e_0[None], f_0[None]

    def _step(b_idx: jax.Array) -> tuple[jax.Array, jax.Array]:
        return _eval_one(
            _slice_rep(pos_b, b_idx),
            _slice_rep(q_b, b_idx),
            _slice_rep(sig_b, b_idx),
            _slice_rep(eps_b, b_idx),
            _slice_rep(mask_b, b_idx),
            _slice_rep(tile_pairs_b, b_idx),
            _slice_rep(ef_b, b_idx),
            _slice_rep(e14_b, b_idx),
            _slice_rep(box6_b, b_idx),
            _slice_rep(n_valid_b, b_idx),
        )

    return jax.lax.map(_step, jnp.arange(B, dtype=jnp.int32))


def _reference_morton_tile_pairs(*args: Any) -> tuple[jax.Array, jax.Array]:
    positions, _q, _sig, _eps, box, _atom_mask = args[:6]
    tp = _unpack_morton_tp_state(args)
    B = int(positions.shape[0])
    dtype = positions.dtype
    box6 = _box_to_box6_batch(box, B, dtype)
    pos_m = jnp.take_along_axis(positions, tp.perm[:, :, None], axis=1)
    tile_pairs = jnp.stack([tp.pair_ti, tp.pair_tj], axis=-1)
    e_vec, f_m = _nonbonded_ref_energy_and_forces_per_replica(
        pos_m,
        tp.q_m,
        tp.sig_m,
        tp.eps_m,
        tp.mask_m,
        tile_pairs,
        tp.excl_full_bits,
        tp.excl_14_bits,
        box6,
        tp.n_valid_pairs,
        cutoff_a=_probe_cutoff_a(),
    )
    f_atom = jnp.take_along_axis(f_m, tp.inv_perm[:, :, None], axis=1)
    return e_vec.astype(dtype), f_atom.astype(dtype)


# ---------------------------------------------------------------------------
# 1b. prolate_tile_pairs (optional Prolate P=1 splitting probe)
# ---------------------------------------------------------------------------


def inputs_prolate_tile_pairs(scale: int) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Build plain-array inputs for ``run_prolate_tile_pairs`` (single & mixed)."""
    cfg = decode_scale(scale)
    if cfg.precision == "single":
        return inputs_morton_tile_pairs(scale)
    sys_d = _build_offline_system(cfg)
    pos = jnp.asarray(sys_d["pos"], dtype=jnp.float64)
    q = jnp.asarray(sys_d["q"], dtype=jnp.float32)
    sig = jnp.asarray(sys_d["sig"], dtype=jnp.float32)
    eps = jnp.asarray(sys_d["eps"], dtype=jnp.float32)
    mask = jnp.asarray(sys_d["mask"], dtype=jnp.bool_)
    box = jnp.asarray(sys_d["box"], dtype=jnp.float32)
    is_tri = bool(sys_d["preset"].is_triclinic)
    n_act = int(sys_d["n_bucket"])
    cutoff_a = _probe_cutoff_a()

    tp = build_tile_pair_neighbor_list(
        pos.astype(jnp.float32),
        box,
        charges=q,
        sigmas=sig,
        epsilons=eps,
        atom_mask=mask,
        excl_indices=sys_d["excl_idx"],
        excl_scales_vdw=sys_d["excl_sv"],
        excl_scales_elec=sys_d["excl_se"],
        n_act=n_act,
        cutoff=cutoff_a,
        skin=_SKIN_A,
        is_triclinic=is_tri,
        interpret=(not _triton_gpu_available()),
    )
    args: tuple[Any, ...] = (
        pos,
        q,
        sig,
        eps,
        box,
        mask,
        tp.perm,
        tp.inv_perm,
        tp.q_m,
        tp.sig_m,
        tp.eps_m,
        tp.mask_m,
        tp.pair_ti,
        tp.pair_tj,
        tp.excl_full_bits,
        tp.excl_14_bits,
        tp.n_valid_pairs,
        tp.ref_positions,
    )
    if _probe_use_pair_chunk_mask() and tp.pair_chunk_mask is not None:
        args = (*args, tp.pair_chunk_mask)
    return args, {}


@_jit_unless_export
def run_prolate_tile_pairs(  # noqa: PLR0913
    positions: jax.Array,
    charges: jax.Array,
    sigmas: jax.Array,
    epsilons: jax.Array,
    box: jax.Array,
    atom_mask: jax.Array,
    perm: jax.Array,
    inv_perm: jax.Array,
    q_m: jax.Array,
    sig_m: jax.Array,
    eps_m: jax.Array,
    mask_m: jax.Array,
    pair_ti: jax.Array,
    pair_tj: jax.Array,
    excl_full_bits: jax.Array,
    excl_14_bits: jax.Array,
    n_valid_pairs: jax.Array,
    ref_positions: jax.Array,
    pair_chunk_mask: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Execute ``pallas_morton_tile_pairs_forces(..., electrostatic_splitting='prolate_p1', return_energy=True)``."""
    args: tuple[Any, ...] = (
        positions,
        charges,
        sigmas,
        epsilons,
        box,
        atom_mask,
        perm,
        inv_perm,
        q_m,
        sig_m,
        eps_m,
        mask_m,
        pair_ti,
        pair_tj,
        excl_full_bits,
        excl_14_bits,
        n_valid_pairs,
        ref_positions,
    )
    if pair_chunk_mask is not None:
        args = (*args, pair_chunk_mask)
    tp = _unpack_morton_tp_state(args)
    B = int(positions.shape[0])
    is_tri = _infer_tri_flag(box, B)
    interp = (not _triton_gpu_available()) or in_export_context()
    cutoff_a = _probe_cutoff_a()
    res = pallas_morton_tile_pairs_forces(
        positions,
        charges,
        sigmas,
        epsilons,
        box,
        atom_mask=atom_mask,
        tile_state=tp,
        n_act=tp.n_act,
        pme_alpha=0.0,
        cutoff=cutoff_a,
        include_pme_excl_erf=True,
        scale_14_vdw=_SCALE_14_VDW,
        scale_14_elec=_SCALE_14_ELEC,
        is_triclinic=is_tri,
        return_energy=True,
        interpret=interp,
        electrostatic_splitting="prolate_p1",
    )
    return cast("tuple[jax.Array, jax.Array]", res)


def _prolate_tile_pairs_ref_energy_and_forces_per_replica(
    pos_b: jax.Array,
    q_b: jax.Array,
    sig_b: jax.Array,
    eps_b: jax.Array,
    mask_b: jax.Array,
    tile_pairs_b: jax.Array,
    ef_b: jax.Array,
    e14_b: jax.Array,
    box6_b: jax.Array,
    n_valid_b: jax.Array,
    *,
    cutoff_a: float = _CUTOFF_A,
) -> tuple[jax.Array, jax.Array]:
    """Pure-JAX Prolate P=1 tile-pair reference energy and forces per replica."""
    B, N, _ = pos_b.shape
    M_pairs = int(tile_pairs_b.shape[1])
    dtype = pos_b.dtype
    if B == 0 or N == 0 or M_pairs == 0:
        return jnp.zeros((B,), dtype=dtype), jnp.zeros_like(pos_b)

    n_blocks = max(1, (N + 31) // 32)
    n_pad = n_blocks * 32
    pad_n = n_pad - N
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    four = jnp.asarray(4.0, dtype=dtype)
    cut_sq = jnp.asarray(cutoff_a * cutoff_a, dtype=dtype)
    s14_v = jnp.asarray(_SCALE_14_VDW, dtype=dtype)
    s14_e = jnp.asarray(_SCALE_14_ELEC, dtype=dtype)
    coul_c = jnp.asarray(COULOMB_CONSTANT, dtype=dtype)
    lane = jnp.arange(32, dtype=jnp.int32)
    upper_tri = lane[:, None] < lane[None, :]
    shifts = lane[None, :]

    def _eval_one(
        p_1: jax.Array,
        q_1: jax.Array,
        sig_1: jax.Array,
        eps_1: jax.Array,
        m_1: jax.Array,
        tp_1: jax.Array,
        ef_1: jax.Array,
        e14_1: jax.Array,
        bx_1: jax.Array,
        nv_1: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        q_i = q_1[0].astype(dtype)
        sig_i = sig_1[0].astype(dtype)
        eps_i = eps_1[0].astype(dtype)
        msk_i = m_1[0].astype(jnp.bool_)
        tp_i = tp_1[0]
        ef_i = ef_1[0]
        e14_i = e14_1[0]
        bx_i = bx_1[0]
        nv_i = nv_1[0].astype(jnp.int32)
        if pad_n > 0:
            q_i = jnp.pad(q_i, (0, pad_n))
            sig_i = jnp.pad(sig_i, (0, pad_n), constant_values=1.0)
            eps_i = jnp.pad(eps_i, (0, pad_n))
            msk_i = jnp.pad(msk_i, (0, pad_n), constant_values=False)

        def _chunk_e(
            p_in: jax.Array,
            p_idx_c: jax.Array,
            tp_c: jax.Array,
            ef_c: jax.Array,
            e14_c: jax.Array,
        ) -> jax.Array:
            pos_1 = p_in[0]
            if pad_n > 0:
                pos_1 = jnp.pad(pos_1, ((0, pad_n), (0, 0)))

            def _pair_e(p_idx, tp_entry, ef_bits, e14_bits):
                ti, tj = tp_entry[0], tp_entry[1]
                v_tp = (p_idx < nv_i) & (ti >= 0) & (tj >= 0) & (ti < n_blocks) & (tj < n_blocks)
                s_ti = jnp.clip(ti, 0, n_blocks - 1)
                s_tj = jnp.clip(tj, 0, n_blocks - 1)
                oi = s_ti * 32 + lane
                oj = s_tj * 32 + lane
                pi = pos_1[oi]
                pj = pos_1[oj]
                mi = msk_i[oi] & (oi < N)
                mj = msk_i[oj] & (oj < N)
                is_full = ((ef_bits[:, None] >> shifts) & jnp.int32(1)) != 0
                is_14 = ((e14_bits[:, None] >> shifts) & jnp.int32(1)) != 0
                geom_ok = jnp.where(s_ti == s_tj, upper_tri, True)
                valid = v_tp & mi[:, None] & mj[None, :] & geom_ok

                dx = pi[:, None, 0] - pj[None, :, 0]
                dy = pi[:, None, 1] - pj[None, :, 1]
                dz = pi[:, None, 2] - pj[None, :, 2]
                ax, by, cz, bx_t, cx_t, cy_t = bx_i[0], bx_i[1], bx_i[2], bx_i[3], bx_i[4], bx_i[5]
                sz = jnp.where(cz > zero, jnp.floor(dz / jnp.where(cz > zero, cz, one) + half), zero)
                dx = dx - sz * cx_t
                dy = dy - sz * cy_t
                dz = dz - sz * cz
                sy = jnp.where(by > zero, jnp.floor(dy / jnp.where(by > zero, by, one) + half), zero)
                dx = dx - sy * bx_t
                dy = dy - sy * by
                sx = jnp.where(ax > zero, jnp.floor(dx / jnp.where(ax > zero, ax, one) + half), zero)
                dx = dx - sx * ax

                raw_r2 = dx * dx + dy * dy + dz * dz
                act = valid & (raw_r2 < cut_sq)
                r2 = raw_r2 + jnp.asarray(1e-12, dtype=dtype)
                dist = jnp.sqrt(r2)
                inv_d = jnp.where(act, one / dist, zero)
                w_v = jnp.where(is_full, zero, jnp.where(is_14, s14_v, one))
                w_e = jnp.where(is_full, zero, jnp.where(is_14, s14_e, one))

                sig_ij = half * (sig_i[oi][:, None] + sig_i[oj][None, :])
                eps_prod = eps_i[oi][:, None] * eps_i[oj][None, :]
                eps_pos = eps_prod > zero
                eps_ij = jnp.where(eps_pos, jnp.sqrt(jnp.where(eps_pos, eps_prod, one)), zero)
                s2 = sig_ij * sig_ij
                s6 = s2 * s2 * s2
                r2_lj = jnp.where(act, r2, one)
                r6 = r2_lj * r2_lj * r2_lj
                denom_lj = jnp.maximum(r6, jnp.asarray(1e-6, dtype=dtype) * s6 + jnp.asarray(1e-30, dtype=dtype))
                x_inv6 = jnp.where(act, s6 / denom_lj, zero)
                e_lj = w_v * four * eps_ij * (x_inv6 * x_inv6 - x_inv6)

                qq = coul_c * q_i[oi][:, None] * q_i[oj][None, :]
                r2_safe = jnp.where(act, raw_r2, cut_sq)
                l1, _ = prolate_p1_long_range_value_and_d_dr2(r2_safe, cutoff_a)
                e_coul = qq * (w_e * inv_d - l1)
                return jnp.sum(jnp.where(act, e_lj + e_coul, zero))

            return jnp.sum(jax.vmap(_pair_e)(p_idx_c, tp_c, ef_c, e14_c))

        chunk_size = min(512, M_pairs)
        n_chunks = (M_pairs + chunk_size - 1) // chunk_size
        m_pad = n_chunks * chunk_size - M_pairs
        p_idx_all = jnp.arange(M_pairs, dtype=jnp.int32)
        if m_pad > 0:
            p_idx_all = jnp.pad(p_idx_all, (0, m_pad), constant_values=M_pairs)
            tp_i = jnp.pad(tp_i, ((0, m_pad), (0, 0)), constant_values=0)
            ef_i = jnp.pad(ef_i, ((0, m_pad), (0, 0)), constant_values=0)
            e14_i = jnp.pad(e14_i, ((0, m_pad), (0, 0)), constant_values=0)
        p_idx_chunks = p_idx_all.reshape((n_chunks, chunk_size))
        tp_chunks = tp_i.reshape((n_chunks, chunk_size, 2))
        ef_chunks = ef_i.reshape((n_chunks, chunk_size, 32))
        e14_chunks = e14_i.reshape((n_chunks, chunk_size, 32))

        def _scan_chunk(
            carry: tuple[jax.Array, jax.Array],
            chunk: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
        ) -> tuple[tuple[jax.Array, jax.Array], None]:
            e_acc, g_acc = carry
            p_idx_c, tp_c, ef_c, e14_c = chunk
            e_c, g_c = jax.value_and_grad(_chunk_e)(p_1, p_idx_c, tp_c, ef_c, e14_c)
            return (e_acc + e_c, g_acc + g_c), None

        (e_val, g_pos), _ = jax.lax.scan(
            _scan_chunk,
            (zero, jnp.zeros_like(p_1)),
            (p_idx_chunks, tp_chunks, ef_chunks, e14_chunks),
        )
        return e_val.astype(dtype), (-g_pos[0]).astype(dtype)

    if B == 1:
        e_0, f_0 = _eval_one(pos_b, q_b, sig_b, eps_b, mask_b, tile_pairs_b, ef_b, e14_b, box6_b, n_valid_b)
        return e_0[None], f_0[None]

    def _slice_rep(arr: jax.Array, b_idx: jax.Array) -> jax.Array:
        if arr.shape[0] == 1:
            return arr[:1]
        return jax.lax.dynamic_index_in_dim(arr, b_idx, axis=0, keepdims=True)

    return jax.lax.map(
        lambda b_idx: _eval_one(
            _slice_rep(pos_b, b_idx),
            _slice_rep(q_b, b_idx),
            _slice_rep(sig_b, b_idx),
            _slice_rep(eps_b, b_idx),
            _slice_rep(mask_b, b_idx),
            _slice_rep(tile_pairs_b, b_idx),
            _slice_rep(ef_b, b_idx),
            _slice_rep(e14_b, b_idx),
            _slice_rep(box6_b, b_idx),
            _slice_rep(n_valid_b, b_idx),
        ),
        jnp.arange(B, dtype=jnp.int32),
    )


def _reference_prolate_tile_pairs(*args: Any) -> tuple[jax.Array, jax.Array]:
    positions, _q, _sig, _eps, box, _atom_mask = args[:6]
    tp = _unpack_morton_tp_state(args)
    B = int(positions.shape[0])
    dtype = positions.dtype
    box6 = _box_to_box6_batch(box, B, dtype)
    pos_m = jnp.take_along_axis(positions, tp.perm[:, :, None], axis=1)
    tile_pairs = jnp.stack([tp.pair_ti, tp.pair_tj], axis=-1)
    e_vec, f_m = _prolate_tile_pairs_ref_energy_and_forces_per_replica(
        pos_m,
        tp.q_m,
        tp.sig_m,
        tp.eps_m,
        tp.mask_m,
        tile_pairs,
        tp.excl_full_bits,
        tp.excl_14_bits,
        box6,
        tp.n_valid_pairs,
        cutoff_a=_probe_cutoff_a(),
    )
    f_atom = jnp.take_along_axis(f_m, tp.inv_perm[:, :, None], axis=1)
    return e_vec.astype(dtype), f_atom.astype(dtype)


def _corrupt_energy_forces(fn: Callable[..., Any]) -> Callable[..., Any]:
    def broken(*args: Any) -> tuple[jax.Array, jax.Array]:
        e, f = fn(*args)
        return e, f.at[..., 0, 0].add(jnp.asarray(1.0, dtype=f.dtype))

    return broken


def _work_morton_tile_pairs(
    args: tuple[Any, ...], _kwargs: dict[str, Any], _output: Any
) -> dict[str, float]:
    positions = args[0]
    n_valid_pairs = args[16]
    B = int(positions.shape[0])
    max_pairs = int(args[12].shape[1])
    n_act_blocks = max(1, (int(positions.shape[1]) + 31) // 32)
    active = max(1.0, float(jnp.sum(n_valid_pairs)))
    cap = max(1.0, float(B * max_pairs))
    return {
        "work_active_count": active,
        "active_work_ratio": min(1.0, max(1e-6, active / cap)),
        "ctas_per_atomic_target": active / float(B * n_act_blocks),
    }


# ---------------------------------------------------------------------------
# 2. spme_spread_gather
# ---------------------------------------------------------------------------


def inputs_spme_spread_gather(scale: int) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Build plain-array inputs for ``run_spme_spread_gather``."""
    cfg = decode_scale(scale)
    sys_d = _build_offline_system(cfg)
    preset = sys_d["preset"]
    grid_dims = preset.grid_dims
    pos = jnp.asarray(sys_d["pos"], dtype=jnp.float32)
    q = jnp.asarray(sys_d["q"], dtype=jnp.float32)
    mask = jnp.asarray(sys_d["mask"], dtype=jnp.bool_)
    box = jnp.asarray(sys_d["box"], dtype=jnp.float32)
    G_grid = influence_function(grid_dims, box, _PME_ALPHA, order=4).astype(jnp.float32)
    theta_template = jnp.zeros((pos.shape[0], *grid_dims), dtype=jnp.float32)
    return (pos, q, mask, box, G_grid, theta_template), {}


def _spme_context() -> Context:
    if in_export_context():
        return Context(kernels=False, target="export", export_format="stablehlo")
    return Context(kernels=True, backend=("gpu" if _triton_gpu_available() else "cpu"))


@_jit_unless_export
def run_spme_spread_gather(
    positions: jax.Array,
    charges: jax.Array,
    atom_mask: jax.Array,
    box: jax.Array,
    G_grid: jax.Array,
    theta_template: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Execute ``make_spread_op`` -> FFT Green's convolution -> ``make_gather_op``."""
    grid_dims = (
        int(theta_template.shape[-3]),
        int(theta_template.shape[-2]),
        int(theta_template.shape[-1]),
    )
    ctx = _spme_context()
    spread_op = make_spread_op(grid_dims, order=4, context=ctx)
    gather_op = make_gather_op(grid_dims, order=4, compute_dq=True, context=ctx)
    mesh = spread_op(positions, charges, atom_mask, box)
    q_hat = jnp.fft.rfftn(mesh, s=grid_dims, axes=(-3, -2, -1))
    theta = jnp.fft.irfftn(q_hat * G_grid, s=grid_dims, axes=(-3, -2, -1)).astype(positions.dtype)
    forces, potentials = gather_op(positions, charges, atom_mask, box, theta)
    return mesh, forces, potentials


def _reference_spme_spread_gather(
    positions: jax.Array,
    charges: jax.Array,
    atom_mask: jax.Array,
    box: jax.Array,
    G_grid: jax.Array,
    theta_template: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    grid_dims = (
        int(theta_template.shape[-3]),
        int(theta_template.shape[-2]),
        int(theta_template.shape[-1]),
    )
    mesh = spread_reference(positions, charges, atom_mask, box, grid_dims=grid_dims, order=4)
    q_hat = jnp.fft.rfftn(mesh, s=grid_dims, axes=(-3, -2, -1))
    theta = jnp.fft.irfftn(q_hat * G_grid, s=grid_dims, axes=(-3, -2, -1)).astype(positions.dtype)
    forces, potentials = gather_reference(
        positions, charges, atom_mask, box, theta, grid_dims=grid_dims, order=4
    )
    return mesh, forces, potentials


def _corrupt_spme(fn: Callable[..., Any]) -> Callable[..., Any]:
    def broken(*args: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
        mesh, forces, potentials = fn(*args)
        return mesh, forces.at[..., 0, 0].add(jnp.asarray(1.0, dtype=forces.dtype)), potentials

    return broken


def _work_spme_spread_gather(
    args: tuple[Any, ...], _kwargs: dict[str, Any], _output: Any
) -> dict[str, float]:
    positions, _q, atom_mask, _box, _G, theta_template = args
    B = int(positions.shape[0])
    N = int(positions.shape[1])
    active_atoms = max(1.0, float(jnp.sum(atom_mask > 0)))
    grid_vol = float(
        int(theta_template.shape[-3])
        * int(theta_template.shape[-2])
        * int(theta_template.shape[-1])
    )
    n_atom_ctas = float(B * max(1, (N + 31) // 32))
    return {
        "work_active_count": active_atoms,
        "active_work_ratio": min(1.0, max(1e-6, active_atoms / float(B * N))),
        "ctas_per_atomic_target": n_atom_ctas / max(grid_vol, 1.0),
    }


# ---------------------------------------------------------------------------
# 3. bonded_all_fused
# ---------------------------------------------------------------------------


def _normalize_box6_np(box: np.ndarray, B: int) -> np.ndarray:
    if box.ndim == 3 and box.shape[-2:] == (3, 3):
        return np.stack(
            [
                box[:, 0, 0],
                box[:, 1, 1],
                box[:, 2, 2],
                box[:, 1, 0],
                box[:, 2, 0],
                box[:, 2, 1],
            ],
            axis=-1,
        )
    if box.ndim == 2 and box.shape[1] == 3:
        return np.concatenate([box, np.zeros((B, 3), dtype=box.dtype)], axis=-1)
    return np.broadcast_to(box[None, :6], (B, 6)).copy()


def inputs_bonded_all_fused(scale: int) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Build 24 plain-array inputs matching ``bonded_all_fused_reference`` and ``make_bonded_all_fused_op``."""
    cfg = decode_scale(scale)
    sys_d = _build_offline_system(cfg)
    B = int(sys_d["B"])
    sol = sys_d["sol"]
    pos = jnp.asarray(sys_d["pos"], dtype=jnp.float32)
    box6 = jnp.asarray(_normalize_box6_np(sys_d["box"], B), dtype=jnp.float32)
    lam = jnp.full((B,), 0.85, dtype=jnp.float32)

    def _pad_or_nonempty(arr: np.ndarray, tail: tuple[int, ...], dt: Any) -> jax.Array:
        if arr.shape[0] == 0:
            return jnp.zeros((1, *tail), dtype=dt)
        return jnp.asarray(arr, dtype=dt)

    def _mask_for(arr: np.ndarray) -> jax.Array:
        if arr.shape[0] == 0:
            return jnp.zeros((1,), dtype=jnp.bool_)
        return jnp.ones((arr.shape[0],), dtype=jnp.bool_)

    b_idx = _pad_or_nonempty(sol["b_idx"], (2,), jnp.int32)
    b_prm = _pad_or_nonempty(sol["b_prm"], (2,), jnp.float32)
    b_msk = _mask_for(sol["b_idx"])

    a_idx = _pad_or_nonempty(sol["a_idx"], (3,), jnp.int32)
    a_prm = _pad_or_nonempty(sol["a_prm"], (2,), jnp.float32)
    a_msk = _mask_for(sol["a_idx"])

    d_idx = _pad_or_nonempty(sol["d_idx"], (4,), jnp.int32)
    d_prm = _pad_or_nonempty(sol["d_prm"], (3,), jnp.float32)
    d_msk = _mask_for(sol["d_idx"])

    h_idx = _pad_or_nonempty(sol["h_idx"], (4,), jnp.int32)
    h_prm = _pad_or_nonempty(sol["h_prm"], (2,), jnp.float32)
    h_msk = _mask_for(sol["h_idx"])

    e_pairs = _pad_or_nonempty(sol["e14_pairs"], (2,), jnp.int32)
    e_sig = _pad_or_nonempty(sol["e14_sig"], (), jnp.float32)
    e_eps = _pad_or_nonempty(sol["e14_eps"], (), jnp.float32)
    e_qp = _pad_or_nonempty(sol["e14_qp"], (), jnp.float32)
    e_msk = _mask_for(sol["e14_pairs"])

    c_tors = _pad_or_nonempty(sol["cmap_tors"], (5,), jnp.int32)
    c_midx = _pad_or_nonempty(sol["cmap_midx"], (), jnp.int32)
    c_coeffs = jnp.asarray(sys_d["cmap_coeffs"], dtype=jnp.float32)
    c_msk = _mask_for(sol["cmap_tors"])

    args = (
        pos,
        b_idx,
        b_prm,
        b_msk,
        a_idx,
        a_prm,
        a_msk,
        d_idx,
        d_prm,
        d_msk,
        h_idx,
        h_prm,
        h_msk,
        e_pairs,
        e_sig,
        e_eps,
        e_qp,
        e_msk,
        c_tors,
        c_midx,
        c_coeffs,
        c_msk,
        box6,
        lam,
    )
    return args, {}


@_jit_unless_export
def run_bonded_all_fused(  # noqa: PLR0913
    positions: jax.Array,
    bond_indices: jax.Array,
    bond_params: jax.Array,
    bond_mask: jax.Array,
    angle_indices: jax.Array,
    angle_params: jax.Array,
    angle_mask: jax.Array,
    dih_indices: jax.Array,
    dih_params: jax.Array,
    dih_mask: jax.Array,
    harm_imp_indices: jax.Array,
    harm_imp_params: jax.Array,
    harm_imp_mask: jax.Array,
    exc14_pairs: jax.Array,
    exc14_sigmas: jax.Array,
    exc14_epsilons: jax.Array,
    exc14_chargeprods: jax.Array,
    exc14_mask: jax.Array,
    cmap_torsions: jax.Array,
    cmap_map_indices: jax.Array,
    cmap_coeffs: jax.Array,
    cmap_mask: jax.Array,
    box: jax.Array,
    lam: jax.Array,
) -> jax.Array:
    """Execute ``pallas_bonded_all_fused`` across all 6 bonded groups."""
    interp = (not _triton_gpu_available()) or in_export_context()
    res = pallas_bonded_all_fused(
        positions,
        bond_indices=bond_indices,
        bond_params=bond_params,
        bond_mask=bond_mask,
        angle_indices=angle_indices,
        angle_params=angle_params,
        angle_mask=angle_mask,
        dihedral_indices=dih_indices,
        dihedral_params=dih_params,
        dihedral_mask=dih_mask,
        harm_improper_indices=harm_imp_indices,
        harm_improper_params=harm_imp_params,
        harm_improper_mask=harm_imp_mask,
        exception_pairs=exc14_pairs,
        exception_sigmas=exc14_sigmas,
        exception_epsilons=exc14_epsilons,
        exception_chargeprods=exc14_chargeprods,
        exception_mask=exc14_mask,
        cmap_torsions=cmap_torsions,
        cmap_map_indices=cmap_map_indices,
        cmap_coeffs=cmap_coeffs,
        cmap_mask=cmap_mask,
        box=box,
        soft_core_lambda=lam,
        dist_eps=1e-10,
        b0_is_ji=True,
        cmap_first_is_psi=False,
        return_forces=False,
        interpret=interp,
    )
    return cast("jax.Array", res)


def _reference_bonded_all_fused(*args: Any) -> jax.Array:
    """Plain-JAX bonded reference with ``stop_gradient`` on periodic ``box`` (arg 22).

    ``_pallas_bonded_all_fused_bwd`` intentionally returns zeros for ``box`` (differentiating
    coordinates and all 9 force-field parameter groups, not lattice vectors). Stopping the
    gradient on ``box`` prevents spurious PBC-straddling lattice-virial mismatches in VJP parity.
    """
    args_sg = (*args[:22], jax.lax.stop_gradient(args[22]), *args[23:])
    return bonded_all_fused_reference(
        *args_sg,
        has_box=True,
        dist_eps=1e-10,
        b0_is_ji=True,
        cmap_first_is_psi=False,
    )


def _corrupt_scalar_or_vec(fn: Callable[..., Any]) -> Callable[..., Any]:
    def broken(*args: Any) -> jax.Array:
        out = fn(*args)
        return out * jnp.asarray(1.01, dtype=out.dtype) + jnp.asarray(1.0, dtype=out.dtype)

    return broken


def _work_bonded_all_fused(
    args: tuple[Any, ...], _kwargs: dict[str, Any], _output: Any
) -> dict[str, float]:
    B = int(args[0].shape[0])
    N = int(args[0].shape[1])
    mask_indices = (3, 6, 9, 12, 17, 21)
    active_per_rep = sum(float(jnp.sum(args[idx] > 0)) for idx in mask_indices)
    total_per_rep = sum(float(args[idx].size) for idx in mask_indices)
    active = max(1.0, float(B) * active_per_rep)
    cap = max(1.0, float(B) * total_per_rep)
    n_ctas = float(B) * sum(float(math.ceil(int(args[idx].shape[-1]) / 32.0)) for idx in mask_indices)
    return {
        "work_active_count": active,
        "active_work_ratio": min(1.0, max(1e-6, active / cap)),
        "ctas_per_atomic_target": n_ctas / max(float(B * N), 1.0),
    }


def _build_bonded_vjp_kernel(_args: tuple[Any, ...], _kwargs: dict[str, Any]) -> Any:
    op = make_bonded_all_fused_op(
        has_box=True,
        dist_eps=1e-10,
        b0_is_ji=True,
        angle_regularization_mode="legacy_denom_eps",
        cmap_first_is_psi=False,
        compute_param_grads=True,
    )
    lane = "gpu" if _triton_gpu_available() else "cpu"
    return op.vjp_kernels[lane]


# ---------------------------------------------------------------------------
# 4. gbsa_tile
# ---------------------------------------------------------------------------


def inputs_gbsa_tile(scale: int) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Build plain-array inputs for ``run_gbsa_tile``."""
    cfg = decode_scale(scale)
    sys_d = _build_offline_system(cfg, force_implicit=True)
    pos = jnp.asarray(sys_d["pos"], dtype=jnp.float32)
    q = jnp.asarray(sys_d["q"], dtype=jnp.float32)
    rad = jnp.asarray(sys_d["radii"], dtype=jnp.float32)
    sr = jnp.asarray(sys_d["scaled_radii"], dtype=jnp.float32)
    sig = jnp.asarray(sys_d["sig"], dtype=jnp.float32)
    eps = jnp.asarray(sys_d["eps"], dtype=jnp.float32)
    mask = jnp.asarray(sys_d["mask"], dtype=jnp.int32)

    tl = build_gbsa_tile_pair_list(
        pos,
        atom_mask=mask,
        excl_indices=sys_d["excl_idx"],
        excl_scales_vdw=sys_d["excl_sv"],
        excl_scales_elec=sys_d["excl_se"],
        scale_14_vdw=_SCALE_14_VDW,
        scale_14_elec=_SCALE_14_ELEC,
        use_morton=False,
    )
    return (
        pos,
        q,
        rad,
        sr,
        sig,
        eps,
        mask,
        tl.tile_pairs,
        tl.excl_full_mask,
        tl.excl_14_mask,
        tl.num_valid_pairs,
    ), {}


def _unpack_gbsa_tile_list(args: tuple[Any, ...]) -> GBSATilePairList:
    return GBSATilePairList(
        tile_pairs=args[7],
        excl_full_mask=args[8],
        excl_14_mask=args[9],
        num_valid_pairs=args[10],
        scale_14_vdw=_SCALE_14_VDW,
        scale_14_elec=_SCALE_14_ELEC,
        is_batched=True,
    )


@_jit_unless_export
def run_gbsa_tile(
    positions: jax.Array,
    charges: jax.Array,
    radii: jax.Array,
    scaled_radii: jax.Array,
    sigmas: jax.Array,
    epsilons: jax.Array,
    atom_mask: jax.Array,
    tile_pairs: jax.Array,
    excl_full_mask: jax.Array,
    excl_14_mask: jax.Array,
    num_valid_pairs: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Execute ``pallas_gbsa_tile_energy_and_forces``."""
    args = (
        positions,
        charges,
        radii,
        scaled_radii,
        sigmas,
        epsilons,
        atom_mask,
        tile_pairs,
        excl_full_mask,
        excl_14_mask,
        num_valid_pairs,
    )
    tl = _unpack_gbsa_tile_list(args)
    interp = (not _triton_gpu_available()) or in_export_context()
    return pallas_gbsa_tile_energy_and_forces(
        positions,
        charges,
        radii,
        scaled_radii,
        sigmas,
        epsilons,
        tl,
        atom_mask=atom_mask,
        interpret=interp,
    )


def _reference_gbsa_tile(*args: Any) -> tuple[jax.Array, jax.Array]:
    pos, q, rad, sr, sig, eps, mask = args[:7]
    tl = _unpack_gbsa_tile_list(args)
    e, f, _br = gbsa_tile_reference(
        pos,
        q,
        rad,
        sr,
        sig,
        eps,
        tl,
        atom_mask=mask,
        return_forces=True,
    )
    return e, f


def _work_gbsa_tile(
    args: tuple[Any, ...], _kwargs: dict[str, Any], _output: Any
) -> dict[str, float]:
    pos = args[0]
    mask = args[6]
    tile_pairs = args[7]
    num_valid_pairs = args[10]
    B = int(pos.shape[0])
    M = max(1, int(tile_pairs.shape[1]))
    n_blk = max(1, (int(pos.shape[1]) + 31) // 32)
    # Count active pairs scaled by active-atom density so padded replicas reflect real work
    real_frac = float(jnp.sum(mask > 0)) / max(1.0, float(mask.size))
    active_pairs = max(1.0, float(jnp.sum(num_valid_pairs)) * real_frac)
    return {
        "work_active_count": active_pairs,
        "active_work_ratio": min(1.0, max(1e-6, active_pairs / float(B * M))),
        "ctas_per_atomic_target": float(jnp.sum(num_valid_pairs)) / float(B * n_blk),
    }


# ---------------------------------------------------------------------------
# 5. ragged_tile_pairs
# ---------------------------------------------------------------------------


def inputs_ragged_tile_pairs(scale: int) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Build plain-array inputs for ``run_ragged_tile_pairs``."""
    cfg = decode_scale(scale)
    sys_d = _build_offline_system(cfg, ragged=True)
    pos = jnp.asarray(sys_d["pos"], dtype=jnp.float32)
    q = jnp.asarray(sys_d["q"], dtype=jnp.float32)
    sig = jnp.asarray(sys_d["sig"], dtype=jnp.float32)
    eps = jnp.asarray(sys_d["eps"], dtype=jnp.float32)
    mask = jnp.asarray(sys_d["mask"], dtype=jnp.bool_)
    box = jnp.asarray(sys_d["box"], dtype=jnp.float32)
    is_tri = bool(sys_d["preset"].is_triclinic)

    rmp = build_ragged_morton_tile_pairs(
        pos,
        mask,
        box,
        cutoff=_CUTOFF_A,
        skin=_SKIN_A,
        excl_indices=sys_d["excl_idx"],
        excl_scales_vdw=sys_d["excl_sv"],
        excl_scales_elec=sys_d["excl_se"],
        tp_group=1 if cfg.system_idx == 0 else None,
        is_triclinic=is_tri,
    )
    q_s = rmp.reorder_atom_array(q)
    sig_s = rmp.reorder_atom_array(sig, pad_value=1.0)
    eps_s = rmp.reorder_atom_array(eps)
    pq = rmp.pair_queue
    tp_marker = jnp.zeros((int(pq.tile_size),), dtype=jnp.int32)
    return (
        rmp.positions_sorted,
        q_s,
        sig_s,
        eps_s,
        rmp.atom_mask_sorted,
        rmp.tile_pairs,
        rmp.excl_full_mask,
        rmp.excl_14_mask,
        box,
        pq.cta_to_replica,
        pq.cta_to_local_block,
        pq.n_real_per_replica,
        pq.blocks_per_replica,
        pq.block_offsets,
        tp_marker,
    ), {}


def _unpack_ragged_queue(args: tuple[Any, ...]) -> RaggedWorkQueue:
    pos_sorted = args[0]
    tile_pairs = args[5]
    cta_rep, cta_blk, n_real, blks, offsets, tp_marker = args[9:15]
    B = int(pos_sorted.shape[0])
    M_pairs = int(tile_pairs.shape[1])
    tile_size = max(1, int(tp_marker.shape[0]))
    return RaggedWorkQueue(
        cta_to_replica=cta_rep,
        cta_to_local_block=cta_blk,
        n_real_per_replica=n_real,
        blocks_per_replica=blks,
        block_offsets=offsets,
        total_blocks=int(cta_rep.shape[0]),
        tile_size=tile_size,
        batch_size=B,
        n_real_tuple=(),
        uniform_blocks_per_replica=max(1, (M_pairs + tile_size - 1) // tile_size),
    )


@_jit_unless_export
def run_ragged_tile_pairs(
    positions_sorted: jax.Array,
    q_sorted: jax.Array,
    sig_sorted: jax.Array,
    eps_sorted: jax.Array,
    atom_mask_sorted: jax.Array,
    tile_pairs: jax.Array,
    excl_full_mask: jax.Array,
    excl_14_mask: jax.Array,
    box: jax.Array,
    cta_to_replica: jax.Array,
    cta_to_local_block: jax.Array,
    n_real_per_replica: jax.Array,
    blocks_per_replica: jax.Array,
    block_offsets: jax.Array,
    tp_marker: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Execute ``pallas_nonbonded_tile_pairs_ragged(..., return_forces=True)``."""
    args = (
        positions_sorted,
        q_sorted,
        sig_sorted,
        eps_sorted,
        atom_mask_sorted,
        tile_pairs,
        excl_full_mask,
        excl_14_mask,
        box,
        cta_to_replica,
        cta_to_local_block,
        n_real_per_replica,
        blocks_per_replica,
        block_offsets,
        tp_marker,
    )
    pq = _unpack_ragged_queue(args)
    B = int(positions_sorted.shape[0])
    is_tri = _infer_tri_flag(box, B)
    interp = (not _triton_gpu_available()) or in_export_context()
    res = pallas_nonbonded_tile_pairs_ragged(
        positions_sorted,
        q_sorted,
        sig_sorted,
        eps_sorted,
        atom_mask_sorted,
        tile_pairs,
        excl_full_mask,
        excl_14_mask,
        pair_queue=pq,
        box=box,
        cutoff=_CUTOFF_A,
        pme_alpha=_PME_ALPHA,
        scale_14_vdw=_SCALE_14_VDW,
        scale_14_elec=_SCALE_14_ELEC,
        include_pme_excl_erf=True,
        tp_group=pq.tile_size,
        return_forces=True,
        interpret=interp,
        is_triclinic=is_tri,
    )
    return cast("tuple[jax.Array, jax.Array]", res)


def _reference_ragged_tile_pairs(*args: Any) -> tuple[jax.Array, jax.Array]:
    pos_s, q_s, sig_s, eps_s, m_s, tp, ef, e14, box = args[:9]
    n_real_per_rep = args[11]
    B = int(pos_s.shape[0])
    dtype = pos_s.dtype
    box6 = _box_to_box6_batch(box, B, dtype)
    return _nonbonded_ref_energy_and_forces_per_replica(
        pos_s,
        q_s,
        sig_s,
        eps_s,
        m_s,
        tp,
        ef,
        e14,
        box6,
        n_real_per_rep,
    )


def _work_ragged_tile_pairs(
    args: tuple[Any, ...], _kwargs: dict[str, Any], _output: Any
) -> dict[str, float]:
    pos_s = args[0]
    tp = args[5]
    cta_rep = args[9]
    n_real_rep = args[11]
    B = int(pos_s.shape[0])
    M_pairs = max(1, int(tp.shape[1]))
    n_blk = max(1, (int(pos_s.shape[1]) + 31) // 32)
    active = max(1.0, float(jnp.sum(n_real_rep)))
    return {
        "work_active_count": active,
        "active_work_ratio": min(1.0, max(1e-6, active / float(B * M_pairs))),
        "ctas_per_atomic_target": float(cta_rep.shape[0]) / float(B * n_blk),
    }


# ---------------------------------------------------------------------------
# 6. baoab_interstep
# ---------------------------------------------------------------------------


def inputs_baoab_interstep(scale: int) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Build plain-array inputs for ``run_baoab_interstep`` (single & mixed)."""
    cfg = decode_scale(scale)
    sys_d = _build_offline_system(cfg)
    B = int(sys_d["B"])
    state_dtype = jnp.float64 if cfg.precision == "mixed" else jnp.float32
    pos = jnp.asarray(sys_d["pos"], dtype=state_dtype)
    mom = jnp.asarray(sys_d["mom"], dtype=state_dtype)
    force = jnp.asarray(sys_d["force"], dtype=jnp.float32)
    mass = jnp.asarray(sys_d["mass"], dtype=state_dtype)
    rng = jnp.broadcast_to(jax.random.PRNGKey(42)[None, :], (B, 2))
    wi = jnp.asarray(sys_d["water_indices"], dtype=jnp.int32)
    wm = jnp.asarray(sys_d["water_mask"], dtype=jnp.bool_)
    box = jnp.asarray(sys_d["box"], dtype=state_dtype)
    dt = jnp.asarray(_DT_AKMA, dtype=state_dtype)
    # Dynamic kT=0.0 with gamma=0.2 executes the full O-step + Philox RNG while keeping
    # the trajectory deterministic for exact kernel-vs-pure-JAX parity verification.
    kT = jnp.asarray(0.0, dtype=state_dtype)
    atom_mask = jnp.asarray(sys_d["mask"], dtype=jnp.bool_)
    cp = jnp.asarray(sys_d["sol"]["c_pairs"], dtype=jnp.int32)
    cl = jnp.asarray(sys_d["sol"]["c_lengths"], dtype=state_dtype)
    cm = jnp.ones((cp.shape[0],), dtype=jnp.bool_)
    return (pos, mom, force, mass, rng, wi, wm, box, dt, kT, atom_mask, cp, cl, cm), {}


def _baoab_interstep_single(  # noqa: PLR0913
    pos: jax.Array,
    mom: jax.Array,
    force: jax.Array,
    mass: jax.Array,
    rng: jax.Array,
    water_indices: jax.Array,
    water_mask: jax.Array,
    box: jax.Array,
    dt: jax.Array,
    kT: jax.Array,
    atom_mask: jax.Array,
    constraint_pairs: jax.Array,
    constraint_lengths: jax.Array,
    constraint_mask: jax.Array,
    *,
    is_tri: bool,
    interp: bool,
) -> tuple[jax.Array, jax.Array]:
    f64_acc = pos.dtype == jnp.float64
    pos_new, mom_new, _key_new = pallas_baoab_interstep(
        pos,
        mom,
        force,
        mass,
        rng,
        water_indices,
        water_mask,
        box,
        dt,
        kT,
        _GAMMA_AKMA,
        r_OH=TIP3P_ROH,
        r_HH=TIP3P_RHH,
        mass_oxygen=_MASS_O,
        mass_hydrogen=_MASS_H,
        project_ou_momentum_rigid=True,
        interpret=interp,
        atom_mask=atom_mask,
        constraint_pairs=constraint_pairs,
        constraint_lengths=constraint_lengths,
        constraint_mask=constraint_mask,
        f64_accumulators=f64_acc,
        is_triclinic=is_tri,
    )
    return pos_new, mom_new


@_jit_unless_export
def run_baoab_interstep(
    positions: jax.Array,
    momentum: jax.Array,
    force: jax.Array,
    mass: jax.Array,
    rng: jax.Array,
    water_indices: jax.Array,
    water_mask: jax.Array,
    box: jax.Array,
    dt: jax.Array,
    kT: jax.Array,
    atom_mask: jax.Array,
    constraint_pairs: jax.Array,
    constraint_lengths: jax.Array,
    constraint_mask: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Execute ``pallas_baoab_interstep`` across ``B`` replicas."""
    B = int(positions.shape[0])
    is_tri = _infer_tri_flag(box, B)
    interp = (not _triton_gpu_available()) or in_export_context()
    return jax.vmap(
        lambda p, m, f, r, am, bx: _baoab_interstep_single(
            p,
            m,
            f,
            mass,
            r,
            water_indices,
            water_mask,
            bx,
            dt,
            kT,
            am,
            constraint_pairs,
            constraint_lengths,
            constraint_mask,
            is_tri=is_tri,
            interp=interp,
        )
    )(positions, momentum, force, rng, atom_mask, box)


def _rattle_vel_ab0_pure(
    mom: jax.Array,
    pos: jax.Array,
    mass: jax.Array,
    constraint_pairs: jax.Array,
    constraint_mask: jax.Array,
    box: jax.Array,
    *,
    is_tri: bool,
    n_iters: int = 6,
) -> jax.Array:
    if constraint_pairs.shape[0] == 0:
        return mom
    idx_a = constraint_pairs[:, 0]
    idx_b = constraint_pairs[:, 1]
    cm = (constraint_mask > 0)[:, None]
    ab0 = _mic_box_pure(pos[idx_b] - pos[idx_a], box, is_tri)
    ab0_sq = jnp.sum(ab0 * ab0, axis=-1, keepdims=True)
    inv_ma = (1.0 / jnp.maximum(mass[idx_a], 1e-30))[:, None]
    inv_mb = (1.0 / jnp.maximum(mass[idx_b], 1e-30))[:, None]
    denom = (inv_ma + inv_mb) * ab0_sq
    ok = cm & (denom > 1e-12)
    safe_denom = jnp.where(ok, denom, 1.0)

    def _step(_i: Any, m_cur: jax.Array) -> jax.Array:
        dv = m_cur[idx_b] * inv_mb - m_cur[idx_a] * inv_ma
        dot = jnp.sum(dv * ab0, axis=-1, keepdims=True)
        lam = jnp.where(ok, -dot / safe_denom, 0.0)
        dp = lam * ab0
        m_next = m_cur.at[idx_a].add(-dp)
        return m_next.at[idx_b].add(dp)

    return jax.lax.fori_loop(0, n_iters, _step, mom)


def _rattle_pos_ab0_pure(
    pos_unc: jax.Array,
    pos_ref: jax.Array,
    mass: jax.Array,
    constraint_pairs: jax.Array,
    constraint_lengths: jax.Array,
    constraint_mask: jax.Array,
    box: jax.Array,
    *,
    is_tri: bool,
    n_iters: int = 10,
) -> jax.Array:
    if constraint_pairs.shape[0] == 0:
        return pos_unc
    idx_a = constraint_pairs[:, 0]
    idx_b = constraint_pairs[:, 1]
    cm = (constraint_mask > 0)[:, None]
    ab0 = _mic_box_pure(pos_ref[idx_b] - pos_ref[idx_a], box, is_tri)
    ab_u = pos_ref[idx_a] + ab0
    # Unconstrained relative vector using unwrapped reference
    r_unc_b_rel = pos_unc[idx_b] - pos_unc[idx_a]
    r_unc_b_rel = _mic_box_pure(r_unc_b_rel, box, is_tri)
    del ab_u
    d_sq = (constraint_lengths * constraint_lengths)[:, None]
    inv_ma = (1.0 / jnp.maximum(mass[idx_a], 1e-30))[:, None]
    inv_mb = (1.0 / jnp.maximum(mass[idx_b], 1e-30))[:, None]
    inv_sum = inv_ma + inv_mb

    def _step(_i: Any, carry: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        dx_a, dx_b = carry
        ab = r_unc_b_rel + dx_b - dx_a
        dist_sq = jnp.sum(ab * ab, axis=-1, keepdims=True)
        dot = jnp.sum(ab * ab0, axis=-1, keepdims=True)
        denom = 2.0 * inv_sum * dot
        ok = cm & (jnp.abs(denom) > 1e-12)
        lam = jnp.where(ok, (d_sq - dist_sq) / jnp.where(ok, denom, 2.0), 0.0)
        dx_a = dx_a - (lam * inv_ma) * ab0
        dx_b = dx_b + (lam * inv_mb) * ab0
        return dx_a, dx_b

    z = jnp.zeros_like(ab0)
    dx_a, dx_b = jax.lax.fori_loop(0, n_iters, _step, (z, z))
    out = pos_unc.at[idx_a].add(dx_a)
    return out.at[idx_b].add(dx_b)


def _pure_jax_baoab_post_force_1(
    pos: jax.Array,
    mom: jax.Array,
    force: jax.Array,
    mass: jax.Array,
    water_indices: jax.Array,
    water_mask: jax.Array,
    box: jax.Array,
    dt: jax.Array,
    atom_mask: jax.Array,
    constraint_pairs: jax.Array,
    constraint_mask: jax.Array,
    *,
    is_tri: bool,
) -> jax.Array:
    out_dtype = pos.dtype
    acc_dtype = jnp.float64 if pos.dtype == jnp.float64 else jnp.float32
    pos64 = pos.astype(acc_dtype)
    mom64 = mom.astype(acc_dtype)
    f64 = force.astype(jnp.float32).astype(acc_dtype)
    m64 = mass.astype(acc_dtype)
    bx64 = box.astype(acc_dtype)
    dt64 = dt.astype(acc_dtype)
    dt_arg = cast("Any", dt64)
    m_col = m64[:, None]

    mom_b = _langevin_step_b(mom64, f64, dt_arg)
    mom_b = jnp.where(atom_mask[:, None], mom_b, jnp.asarray(0.0, dtype=acc_dtype))
    mom_b = _rattle_vel_ab0_pure(
        mom_b, pos64, m64, constraint_pairs, constraint_mask, bx64, is_tri=is_tri
    )
    if water_indices.shape[0] > 0:
        mom_b = _langevin_settle_vel(
            mom_b,
            pos64,
            pos64,
            m_col,
            water_indices,
            dt_arg,
            _MASS_O,
            _MASS_H,
            n_iters=10,
            water_mask=water_mask,
            atom_mask=atom_mask,
        )
    return jnp.where(atom_mask[:, None], mom_b, jnp.asarray(0.0, dtype=acc_dtype)).astype(out_dtype)


def _pure_jax_baoab_pre_force_1(
    pos: jax.Array,
    mom: jax.Array,
    force: jax.Array,
    mass: jax.Array,
    water_indices: jax.Array,
    water_mask: jax.Array,
    box: jax.Array,
    dt: jax.Array,
    atom_mask: jax.Array,
    constraint_pairs: jax.Array,
    constraint_lengths: jax.Array,
    constraint_mask: jax.Array,
    *,
    is_tri: bool,
) -> tuple[jax.Array, jax.Array]:
    out_dtype = pos.dtype
    acc_dtype = jnp.float64 if pos.dtype == jnp.float64 else jnp.float32
    pos64 = pos.astype(acc_dtype)
    mom64 = mom.astype(acc_dtype)
    f64 = force.astype(jnp.float32).astype(acc_dtype)
    m64 = mass.astype(acc_dtype)
    bx64 = box.astype(acc_dtype)
    dt64 = dt.astype(acc_dtype)
    dt_arg = cast("Any", dt64)
    cl64 = constraint_lengths.astype(acc_dtype)
    m_col = m64[:, None]
    half_dt = jnp.asarray(0.5, dtype=acc_dtype) * dt64
    shift_fn = lambda r, dr: _wrap_box_pure(r + dr, bx64, is_tri)  # noqa: E731

    def _r_half(p_cur: jax.Array, m_cur: jax.Array) -> tuple[jax.Array, jax.Array]:
        p_pre_a = m_cur
        x_unc = _langevin_step_a(p_cur, m_cur, m_col, dt_arg, shift_fn)
        x_before = x_unc
        x_unc = _rattle_pos_ab0_pure(
            x_unc, p_cur, m64, constraint_pairs, cl64, constraint_mask, bx64, is_tri=is_tri
        )
        if water_indices.shape[0] > 0:
            x_con = settle_positions(
                x_unc,
                p_cur,
                water_indices,
                TIP3P_ROH,
                TIP3P_RHH,
                _MASS_O,
                _MASS_H,
                bx64,
                water_mask,
            )
        else:
            x_con = x_unc
        dx = _mic_box_pure(x_con - x_before, bx64, is_tri)
        m_next = m_cur + m_col * dx / half_dt
        if water_indices.shape[0] > 0:
            m_next = _r_step_conserve_angular_momentum(
                m_next,
                p_pre_a,
                x_unc,
                x_con,
                water_indices,
                _MASS_O,
                _MASS_H,
                box=bx64,
                water_mask=water_mask,
            )
        x_con = jnp.where(atom_mask[:, None], x_con, p_cur)
        m_next = jnp.where(atom_mask[:, None], m_next, jnp.asarray(0.0, dtype=acc_dtype))
        return x_con, m_next

    # B(dt/2)
    mom1 = _langevin_step_b(mom64, f64, dt_arg)
    mom1 = jnp.where(atom_mask[:, None], mom1, jnp.asarray(0.0, dtype=acc_dtype))
    # R1
    pos1, mom1 = _r_half(pos64, mom1)
    # O(dt) deterministic damping (kT == 0)
    c1 = jnp.exp(-jnp.asarray(_GAMMA_AKMA, dtype=acc_dtype) * dt64)
    if water_indices.shape[0] > 0:
        mom1 = project_tip3p_waters_momentum_rigid(
            mom1, pos1, m_col, water_indices, water_mask=water_mask
        )
    mom_o = c1 * mom1
    # R2
    pos2, mom2 = _r_half(pos1, mom_o)
    return pos2.astype(out_dtype), mom2.astype(out_dtype)


def _reference_baoab_interstep(*args: Any) -> tuple[jax.Array, jax.Array]:
    (
        positions,
        momentum,
        force,
        mass,
        _rng,
        water_indices,
        water_mask,
        box,
        dt,
        _kT,
        atom_mask,
        constraint_pairs,
        constraint_lengths,
        constraint_mask,
    ) = args
    B = int(positions.shape[0])
    is_tri = _infer_tri_flag(box, B)

    def _one(p: jax.Array, m: jax.Array, f: jax.Array, am: jax.Array, bx: jax.Array) -> tuple[jax.Array, jax.Array]:
        m_post = _pure_jax_baoab_post_force_1(
            p,
            m,
            f,
            mass,
            water_indices,
            water_mask,
            bx,
            dt,
            am,
            constraint_pairs,
            constraint_mask,
            is_tri=is_tri,
        )
        return _pure_jax_baoab_pre_force_1(
            p,
            m_post,
            f,
            mass,
            water_indices,
            water_mask,
            bx,
            dt,
            am,
            constraint_pairs,
            constraint_lengths,
            constraint_mask,
            is_tri=is_tri,
        )

    return jax.vmap(_one)(positions, momentum, force, atom_mask, box)


def _corrupt_pos_mom(fn: Callable[..., Any]) -> Callable[..., Any]:
    def broken(*args: Any, **kwargs: Any) -> tuple[jax.Array, ...]:
        outs = fn(*args, **kwargs)
        p0 = outs[0]
        corrupted_pos = p0 * jnp.asarray(1.05, dtype=p0.dtype) + jnp.asarray(1.0, dtype=p0.dtype)
        return (corrupted_pos, *outs[1:])

    return broken


def _work_baoab_interstep(
    args: tuple[Any, ...], _kwargs: dict[str, Any], _output: Any
) -> dict[str, float]:
    positions = args[0]
    atom_mask = args[10]
    B = int(positions.shape[0])
    N = int(positions.shape[1])
    active = max(1.0, float(jnp.sum(atom_mask > 0)))
    n_ctas = float(B * max(1, (N + 31) // 32))
    return {
        "work_active_count": active,
        "active_work_ratio": min(1.0, max(1e-6, active / float(B * N))),
        "ctas_per_atomic_target": n_ctas / active,
    }


# ---------------------------------------------------------------------------
# 7. e2e_explicit_step
# ---------------------------------------------------------------------------


def inputs_e2e_explicit_step(scale: int) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Build plain-array inputs for ``run_e2e_explicit_step`` (single & mixed)."""
    cfg = decode_scale(scale)
    sys_d = _build_offline_system(cfg)
    preset = sys_d["preset"]
    grid_dims = preset.grid_dims
    B = int(sys_d["B"])
    state_dtype = jnp.float64 if cfg.precision == "mixed" else jnp.float32

    pos = jnp.asarray(sys_d["pos"], dtype=state_dtype)
    mom = jnp.asarray(sys_d["mom"], dtype=state_dtype)
    force = jnp.asarray(sys_d["force"], dtype=jnp.float32)
    mass = jnp.asarray(sys_d["mass"], dtype=state_dtype)
    rng = jnp.broadcast_to(jax.random.PRNGKey(77)[None, :], (B, 2))
    q = jnp.asarray(sys_d["q"], dtype=jnp.float32)
    sig = jnp.asarray(sys_d["sig"], dtype=jnp.float32)
    eps = jnp.asarray(sys_d["eps"], dtype=jnp.float32)
    mask = jnp.asarray(sys_d["mask"], dtype=jnp.bool_)
    box_f32 = jnp.asarray(sys_d["box"], dtype=jnp.float32)
    box_st = jnp.asarray(sys_d["box"], dtype=state_dtype)
    dt = jnp.asarray(_DT_AKMA, dtype=state_dtype)
    kT = jnp.asarray(0.0, dtype=state_dtype)
    wi = jnp.asarray(sys_d["water_indices"], dtype=jnp.int32)
    wm = jnp.asarray(sys_d["water_mask"], dtype=jnp.bool_)
    cp = jnp.asarray(sys_d["sol"]["c_pairs"], dtype=jnp.int32)
    cl = jnp.asarray(sys_d["sol"]["c_lengths"], dtype=state_dtype)
    cm = jnp.ones((cp.shape[0],), dtype=jnp.bool_)

    sol = sys_d["sol"]
    b_idx = jnp.asarray(sol["b_idx"], dtype=jnp.int32) if sol["b_idx"].shape[0] else jnp.zeros((1, 2), dtype=jnp.int32)
    b_prm = jnp.asarray(sol["b_prm"], dtype=jnp.float32) if sol["b_prm"].shape[0] else jnp.zeros((1, 2), dtype=jnp.float32)
    b_msk = jnp.ones((sol["b_idx"].shape[0],), dtype=jnp.bool_) if sol["b_idx"].shape[0] else jnp.zeros((1,), dtype=jnp.bool_)
    a_idx = jnp.asarray(sol["a_idx"], dtype=jnp.int32) if sol["a_idx"].shape[0] else jnp.zeros((1, 3), dtype=jnp.int32)
    a_prm = jnp.asarray(sol["a_prm"], dtype=jnp.float32) if sol["a_prm"].shape[0] else jnp.zeros((1, 2), dtype=jnp.float32)
    a_msk = jnp.ones((sol["a_idx"].shape[0],), dtype=jnp.bool_) if sol["a_idx"].shape[0] else jnp.zeros((1,), dtype=jnp.bool_)

    is_tri = bool(preset.is_triclinic)
    cutoff_a = _probe_cutoff_a()
    tp = build_tile_pair_neighbor_list(
        pos.astype(jnp.float32),
        box_f32,
        charges=q,
        sigmas=sig,
        epsilons=eps,
        atom_mask=mask,
        excl_indices=sys_d["excl_idx"],
        excl_scales_vdw=sys_d["excl_sv"],
        excl_scales_elec=sys_d["excl_se"],
        n_act=int(sys_d["n_bucket"]),
        cutoff=cutoff_a,
        skin=_SKIN_A,
        is_triclinic=is_tri,
        interpret=(not _triton_gpu_available()),
    )
    G_grid = influence_function(grid_dims, box_f32, _PME_ALPHA, order=4).astype(jnp.float32)
    theta_template = jnp.zeros((B, *grid_dims), dtype=jnp.float32)

    args: tuple[Any, ...] = (
        pos,
        mom,
        force,
        mass,
        rng,
        q,
        sig,
        eps,
        mask,
        box_st,
        dt,
        kT,
        wi,
        wm,
        cp,
        cl,
        cm,
        b_idx,
        b_prm,
        b_msk,
        a_idx,
        a_prm,
        a_msk,
        tp.perm,
        tp.inv_perm,
        tp.q_m,
        tp.sig_m,
        tp.eps_m,
        tp.mask_m,
        tp.pair_ti,
        tp.pair_tj,
        tp.excl_full_bits,
        tp.excl_14_bits,
        tp.n_valid_pairs,
        tp.ref_positions,
        G_grid,
        theta_template,
    )
    if _probe_use_pair_chunk_mask() and tp.pair_chunk_mask is not None:
        args = (*args, tp.pair_chunk_mask)
    return args, {}


def _e2e_unpack(args: tuple[Any, ...]) -> tuple[Any, ...]:
    tp_tail = (*args[23:35], args[37]) if len(args) >= 38 else args[23:35]
    tp = _unpack_morton_tp_state((args[0], args[5], args[6], args[7], args[9], args[8], *tp_tail))
    return (*args[:23], tp, args[35], args[36])


@_jit_unless_export
def run_e2e_explicit_step(*args: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Execute one full explicit-solvent MD step (BAOAB pre + tile-pairs/bonded + SPME + BAOAB post)."""
    (
        pos,
        mom,
        force,
        mass,
        rng,
        q,
        sig,
        eps,
        mask,
        box_st,
        dt,
        kT,
        wi,
        wm,
        cp,
        cl,
        cm,
        b_idx,
        b_prm,
        b_msk,
        a_idx,
        a_prm,
        a_msk,
        tp,
        G_grid,
        theta_template,
    ) = _e2e_unpack(args)
    B = int(pos.shape[0])
    is_tri = _infer_tri_flag(box_st, B)
    interp = (not _triton_gpu_available()) or in_export_context()
    f64_acc = pos.dtype == jnp.float64
    grid_dims = (
        int(theta_template.shape[-3]),
        int(theta_template.shape[-2]),
        int(theta_template.shape[-1]),
    )
    n_grid = float(grid_dims[0] * grid_dims[1] * grid_dims[2])
    box_f32 = box_st.astype(jnp.float32)

    # 1. Pre-force BAOAB + SETTLE + RATTLE
    def _pre_one(p, m, f, r, am, bx):
        out = pallas_baoab_pre_force(
            p,
            m,
            f,
            mass,
            r,
            wi,
            wm,
            bx,
            dt,
            kT,
            _GAMMA_AKMA,
            r_OH=TIP3P_ROH,
            r_HH=TIP3P_RHH,
            mass_oxygen=_MASS_O,
            mass_hydrogen=_MASS_H,
            project_ou_momentum_rigid=True,
            interpret=interp,
            atom_mask=am,
            constraint_pairs=cp,
            constraint_lengths=cl,
            constraint_mask=cm,
            f64_accumulators=f64_acc,
            is_triclinic=is_tri,
        )
        return out[0], out[1]

    pos_mid, mom_mid = jax.vmap(_pre_one)(pos, mom, force, rng, mask, box_st)
    pos_f32 = pos_mid.astype(jnp.float32)

    # 2. Direct + bonded forces
    bonded_bufs = prepare_fused_bonded_buffers(
        B,
        bonds=b_idx,
        bond_params=b_prm,
        bond_mask=b_msk,
        angles=a_idx,
        angle_params=a_prm,
        angle_mask=a_msk,
    )
    _, f_dir = cast(
        "tuple[jax.Array, jax.Array]",
        pallas_morton_tile_pairs_forces(
            pos_f32,
            q,
            sig,
            eps,
            box_f32,
            atom_mask=mask,
            tile_state=tp,
            bonded=bonded_bufs,
            n_act=tp.n_act,
            pme_alpha=_PME_ALPHA,
            cutoff=_probe_cutoff_a(),
            include_pme_excl_erf=True,
            scale_14_vdw=_SCALE_14_VDW,
            scale_14_elec=_SCALE_14_ELEC,
            is_triclinic=is_tri,
            return_energy=True,
            interpret=interp,
        ),
    )

    # 3. SPME reciprocal forces
    mesh = spread_charges_pallas(
        pos_f32, q, mask, box_f32, grid_dims, interpret=interp, is_triclinic=is_tri
    )
    q_hat = jnp.fft.rfftn(mesh, s=grid_dims, axes=(-3, -2, -1))
    theta = jnp.fft.irfftn(q_hat * G_grid, s=grid_dims, axes=(-3, -2, -1)).astype(jnp.float32)
    f_rec, _ = gather_pallas(
        pos_f32,
        q,
        mask,
        box_f32,
        theta,
        grid_dims,
        interpret=interp,
        compute_dq=False,
        force_scale=-COULOMB_CONSTANT * n_grid,
        is_triclinic=is_tri,
    )
    f_new = jnp.where(mask[:, :, None], f_dir + f_rec, jnp.asarray(0.0, dtype=jnp.float32))

    # 4. Post-force BAOAB + SETTLE-vel + RATTLE-vel
    def _post_one(p, m, f, am, bx):
        return pallas_baoab_post_force(
            p,
            m,
            f,
            mass,
            wi,
            wm,
            dt,
            mass_oxygen=_MASS_O,
            mass_hydrogen=_MASS_H,
            interpret=interp,
            atom_mask=am,
            constraint_pairs=cp,
            constraint_lengths=cl,
            constraint_mask=cm,
            f64_accumulators=f64_acc,
            box=bx,
            is_triclinic=is_tri,
        )

    mom_new = jax.vmap(_post_one)(pos_mid, mom_mid, f_new, mask, box_st)
    return pos_mid, mom_new, f_new


def _reference_e2e_explicit_step(*args: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
    (
        pos,
        mom,
        force,
        mass,
        _rng,
        q,
        _sig,
        _eps,
        mask,
        box_st,
        dt,
        _kT,
        wi,
        wm,
        cp,
        cl,
        cm,
        b_idx,
        b_prm,
        b_msk,
        a_idx,
        a_prm,
        a_msk,
        tp,
        G_grid,
        theta_template,
    ) = _e2e_unpack(args)
    B = int(pos.shape[0])
    is_tri = _infer_tri_flag(box_st, B)
    grid_dims = (
        int(theta_template.shape[-3]),
        int(theta_template.shape[-2]),
        int(theta_template.shape[-1]),
    )
    n_grid = float(grid_dims[0] * grid_dims[1] * grid_dims[2])
    box_f32 = box_st.astype(jnp.float32)

    # 1. Pure-JAX pre-force
    pos_mid, mom_mid = jax.vmap(
        lambda p, m, f, am, bx: _pure_jax_baoab_pre_force_1(
            p,
            m,
            f,
            mass,
            wi,
            wm,
            bx,
            dt,
            am,
            cp,
            cl,
            cm,
            is_tri=is_tri,
        )
    )(pos, mom, force, mask, box_st)
    pos_f32 = pos_mid.astype(jnp.float32)

    # 2. Pure-JAX direct + bonded forces
    box6 = _box_to_box6_batch(box_f32, B, jnp.float32)
    pos_m = jnp.take_along_axis(pos_f32, tp.perm[:, :, None], axis=1)
    tile_pairs = jnp.stack([tp.pair_ti, tp.pair_tj], axis=-1)
    lam_arr = jnp.ones((B,), dtype=jnp.float32)

    _, f_dir_m = _nonbonded_ref_energy_and_forces_per_replica(
        pos_m,
        tp.q_m,
        tp.sig_m,
        tp.eps_m,
        tp.mask_m,
        tile_pairs,
        tp.excl_full_bits,
        tp.excl_14_bits,
        box6,
        tp.n_valid_pairs,
        cutoff_a=_probe_cutoff_a(),
    )
    f_dir = jnp.take_along_axis(f_dir_m, tp.inv_perm[:, :, None], axis=1)

    z_i4 = jnp.zeros((0, 4), dtype=jnp.int32)
    z_p3 = jnp.zeros((0, 3), dtype=jnp.float32)
    z_p2 = jnp.zeros((0, 2), dtype=jnp.float32)
    z_m0 = jnp.zeros((0,), dtype=jnp.bool_)
    z_e2 = jnp.zeros((0, 2), dtype=jnp.int32)
    z_e1 = jnp.zeros((0,), dtype=jnp.float32)
    z_ct = jnp.zeros((0, 5), dtype=jnp.int32)
    z_cc = jnp.zeros((0, 24, 24, 4), dtype=jnp.float32)

    def _bnd_e(p_in: jax.Array) -> jax.Array:
        return jnp.sum(
            bonded_all_fused_reference(
                p_in,
                b_idx,
                b_prm,
                b_msk,
                a_idx,
                a_prm,
                a_msk,
                z_i4,
                z_p3,
                z_m0,
                z_i4,
                z_p2,
                z_m0,
                z_e2,
                z_e1,
                z_e1,
                z_e1,
                z_m0,
                z_ct,
                z_m0.astype(jnp.int32),
                z_cc,
                z_m0,
                box6,
                lam_arr,
                has_box=True,
                dist_eps=1e-10,
                b0_is_ji=True,
                cmap_first_is_psi=False,
            )
        )

    f_bnd = -jax.grad(_bnd_e)(pos_f32)

    # 3. Pure-JAX SPME reciprocal forces
    pme_order = _probe_pme_order()
    mesh = spread_reference(pos_f32, q, mask, box_f32, grid_dims=grid_dims, order=pme_order)
    q_hat = jnp.fft.rfftn(mesh, s=grid_dims, axes=(-3, -2, -1))
    theta = jnp.fft.irfftn(q_hat * G_grid, s=grid_dims, axes=(-3, -2, -1)).astype(jnp.float32)
    f_rec, _ = gather_reference(
        pos_f32,
        q,
        mask,
        box_f32,
        theta,
        grid_dims=grid_dims,
        order=pme_order,
        force_scale=-COULOMB_CONSTANT * n_grid,
    )
    f_new = jnp.where(mask[:, :, None], f_dir + f_bnd + f_rec, jnp.asarray(0.0, dtype=jnp.float32))

    # 4. Pure-JAX post-force
    mom_new = jax.vmap(
        lambda p, m, f, am, bx: _pure_jax_baoab_post_force_1(
            p,
            m,
            f,
            mass,
            wi,
            wm,
            bx,
            dt,
            am,
            cp,
            cm,
            is_tri=is_tri,
        )
    )(pos_mid, mom_mid, f_new, mask, box_st)
    return pos_mid, mom_new, f_new


def _work_e2e_explicit_step(
    args: tuple[Any, ...], _kwargs: dict[str, Any], _output: Any
) -> dict[str, float]:
    pos = args[0]
    mask = args[8]
    n_valid_pairs = args[33]
    pair_ti = args[29]
    B = int(pos.shape[0])
    N = int(pos.shape[1])
    active_atoms = max(1.0, float(jnp.sum(mask > 0)))
    active_tp = max(1.0, float(jnp.sum(n_valid_pairs)))
    cap_tp = max(1.0, float(B * int(pair_ti.shape[1])))
    n_blk = max(1, (N + 31) // 32)
    return {
        "work_active_count": active_atoms + active_tp,
        "active_work_ratio": min(1.0, max(1e-6, active_tp / cap_tp)),
        "ctas_per_atomic_target": active_tp / float(B * n_blk),
    }


# ---------------------------------------------------------------------------
# 7b. e2e_prolate_step (optional Prolate P=1 end-to-end explicit step probe)
# ---------------------------------------------------------------------------


def _build_e2e_prolate_soa_kwargs(out_args: tuple[Any, ...]) -> dict[str, jax.Array]:
    """Pre-build plain-array SoA integrator, bonded, and Morton LJ buffers outside the timed step."""
    (
        pos,
        _mom,
        force,
        mass,
        _rng,
        _q,
        _sig,
        _eps,
        mask,
        _box_st,
        _dt,
        _kT,
        wi,
        wm,
        cp,
        cl,
        cm,
        b_idx,
        b_prm,
        b_msk,
        a_idx,
        a_prm,
        a_msk,
    ) = out_args[:23]
    perm = out_args[23]
    sig_m = out_args[26]
    eps_m = out_args[27]
    B = int(pos.shape[0])
    N = int(pos.shape[1])
    n_act_pad = int(perm.shape[1])
    state_dtype = pos.dtype

    sig_half_m = (0.5 * sig_m).astype(jnp.float32).reshape(B * n_act_pad)
    sq_eps_m = jnp.sqrt(
        jnp.maximum(eps_m.astype(jnp.float32), jnp.asarray(0.0, dtype=jnp.float32))
    ).reshape(B * n_act_pad)

    pad_tail = n_act_pad - N
    force_act = force.astype(jnp.float32)
    if pad_tail > 0:
        force_act = jnp.pad(force_act, ((0, 0), (0, pad_tail), (0, 0)))
    elif pad_tail < 0:
        force_act = force_act[:, :n_act_pad, :]
    force_m = jnp.take_along_axis(force_act, perm[:, :, None], axis=1)

    mass_b = jnp.broadcast_to(mass[None, :], (B, N))
    wi_b = jnp.broadcast_to(wi[None, :, :], (B, int(wi.shape[0]), 3))
    wm_b = jnp.broadcast_to(wm[None, :], (B, int(wm.shape[0])))
    cp_b = jnp.broadcast_to(cp[None, :, :], (B, int(cp.shape[0]), 2))
    cl_b = jnp.broadcast_to(cl[None, :], (B, int(cl.shape[0])))
    cm_b = jnp.broadcast_to(cm[None, :], (B, int(cm.shape[0])))
    soa_plan = build_baoab_soa_static_plan(
        B,
        N,
        state_dtype,
        mass_b,
        wi_b,
        wm_b,
        atom_mask_b=mask,
        constraint_pairs_b=cp_b,
        constraint_lengths_b=cl_b,
        constraint_mask_b=cm_b,
    )
    sol_idx = (
        soa_plan["solute_idx"]
        if soa_plan["solute_idx"] is not None
        else jnp.full((B,), -1, dtype=jnp.int32)
    )
    sol_ghost_idx = (
        soa_plan["solute_or_ghost_idx"]
        if soa_plan["solute_or_ghost_idx"] is not None
        else jnp.full((B,), -1, dtype=jnp.int32)
    )
    wO_in, wH1_in, wH2_in, wm_in = soa_plan["water_in"]
    if soa_plan["has_rattle"]:
        cX, cH0, cH1, cH2, cH3, cD0, cD1, cD2, cD3, cM = soa_plan["rattle_in"]
    else:
        ei = jnp.zeros((0,), dtype=jnp.int32)
        ef = jnp.zeros((0,), dtype=state_dtype)
        cX = cH0 = cH1 = cH2 = cH3 = cM = ei
        cD0 = cD1 = cD2 = cD3 = ef

    bonded_bufs = prepare_fused_bonded_buffers(
        B,
        bonds=b_idx,
        bond_params=b_prm,
        bond_mask=b_msk,
        angles=a_idx,
        angle_params=a_prm,
        angle_mask=a_msk,
    )
    ei0 = jnp.zeros((0,), dtype=jnp.int32)
    ef0 = jnp.zeros((0,), dtype=jnp.float32)
    has_b = bonded_bufs.B_real > 0
    has_a = bonded_bufs.A_real > 0

    return {
        "sig_half_m": sig_half_m,
        "sq_eps_m": sq_eps_m,
        "fx_m0": force_m[:, :, 0].reshape(B * n_act_pad),
        "fy_m0": force_m[:, :, 1].reshape(B * n_act_pad),
        "fz_m0": force_m[:, :, 2].reshape(B * n_act_pad),
        "soa_m_in": soa_plan["m_in"],
        "soa_am_in": soa_plan["am_in"],
        "soa_is_water_flat": soa_plan["is_water_flat"],
        "soa_solute_idx": sol_idx,
        "soa_solute_or_ghost_idx": sol_ghost_idx,
        "soa_wO": wO_in,
        "soa_wH1": wH1_in,
        "soa_wH2": wH2_in,
        "soa_wm": wm_in,
        "soa_cX": cX,
        "soa_cH0": cH0,
        "soa_cH1": cH1,
        "soa_cH2": cH2,
        "soa_cH3": cH3,
        "soa_cD0": cD0,
        "soa_cD1": cD1,
        "soa_cD2": cD2,
        "soa_cD3": cD3,
        "soa_cM": cM,
        "bnd_bi": bonded_bufs.b_i if has_b else ei0,
        "bnd_bj": bonded_bufs.b_j if has_b else ei0,
        "bnd_br0": bonded_bufs.b_r0 if has_b else ef0,
        "bnd_bk": bonded_bufs.b_k if has_b else ef0,
        "bnd_bm": bonded_bufs.b_msk if has_b else ef0,
        "ang_ai": bonded_bufs.a_i if has_a else ei0,
        "ang_aj": bonded_bufs.a_j if has_a else ei0,
        "ang_ak": bonded_bufs.a_k if has_a else ei0,
        "ang_ath0": bonded_bufs.a_th0 if has_a else ef0,
        "ang_akval": bonded_bufs.a_kval if has_a else ef0,
        "ang_am": bonded_bufs.a_msk if has_a else ef0,
    }


def _reconstruct_e2e_prolate_soa_and_bonded(
    B: int,
    N: int,
    n_act_pad: int,
    args: tuple[Any, ...],
    tp: MortonTilePairState,
    kwargs: dict[str, Any],
) -> tuple[dict[str, Any], FusedBondedBuffers, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Reconstruct ``BaoabSoaStaticPlan`` and ``FusedBondedBuffers`` from prebuilt plain-array kwargs."""
    (
        pos,
        _mom,
        force,
        mass,
        _rng,
        _q,
        _sig,
        _eps,
        mask,
        _box_st,
        _dt,
        _kT,
        wi,
        wm,
        cp,
        cl,
        cm,
        b_idx,
        b_prm,
        b_msk,
        a_idx,
        a_prm,
        a_msk,
    ) = args[:23]
    state_dtype = pos.dtype
    mass_b = jnp.broadcast_to(mass[None, :], (B, N))
    wi_b = jnp.broadcast_to(wi[None, :, :], (B, int(wi.shape[0]), 3))
    wm_b = jnp.broadcast_to(wm[None, :], (B, int(wm.shape[0])))

    if "soa_m_in" not in kwargs:
        cp_b = jnp.broadcast_to(cp[None, :, :], (B, int(cp.shape[0]), 2))
        cl_b = jnp.broadcast_to(cl[None, :], (B, int(cl.shape[0])))
        cm_b = jnp.broadcast_to(cm[None, :], (B, int(cm.shape[0])))
        soa_plan = build_baoab_soa_static_plan(
            B,
            N,
            state_dtype,
            mass_b,
            wi_b,
            wm_b,
            atom_mask_b=mask,
            constraint_pairs_b=cp_b,
            constraint_lengths_b=cl_b,
            constraint_mask_b=cm_b,
        )
        bonded_bufs = prepare_fused_bonded_buffers(
            B,
            bonds=b_idx,
            bond_params=b_prm,
            bond_mask=b_msk,
            angles=a_idx,
            angle_params=a_prm,
            angle_mask=a_msk,
        )
        pad_tail = n_act_pad - N
        force_act = force.astype(jnp.float32)
        if pad_tail > 0:
            force_act = jnp.pad(force_act, ((0, 0), (0, pad_tail), (0, 0)))
        elif pad_tail < 0:
            force_act = force_act[:, :n_act_pad, :]
        force_m = jnp.take_along_axis(force_act, tp.perm[:, :, None], axis=1)
        fx_m0 = force_m[:, :, 0].reshape(B * n_act_pad)
        fy_m0 = force_m[:, :, 1].reshape(B * n_act_pad)
        fz_m0 = force_m[:, :, 2].reshape(B * n_act_pad)
        sig_half_m = (
            tp.sig_half_m.reshape(B * n_act_pad)
            if tp.sig_half_m is not None
            else (0.5 * tp.sig_m).astype(jnp.float32).reshape(B * n_act_pad)
        )
        sq_eps_m = (
            tp.sq_eps_m.reshape(B * n_act_pad)
            if tp.sq_eps_m is not None
            else jnp.sqrt(
                jnp.maximum(tp.eps_m.astype(jnp.float32), jnp.asarray(0.0, dtype=jnp.float32))
            ).reshape(B * n_act_pad)
        )
        return soa_plan, bonded_bufs, fx_m0, fy_m0, fz_m0, sig_half_m, sq_eps_m

    W = int(wi.shape[0])
    W_eff = max(W, 1)
    soa_cX = kwargs["soa_cX"]
    has_rattle = int(soa_cX.size) > 0
    C = int(cp.shape[0]) if has_rattle else 0
    C_eff = max(C, 1)
    n_blk_a = (N + 31) // 32
    n_blk_w = (W + 31) // 32
    n_blk_c = (C + 31) // 32 if has_rattle else 0

    sol_idx = kwargs["soa_solute_idx"]
    sol_ghost_idx = kwargs["soa_solute_or_ghost_idx"]
    n_solute_free = int(sol_idx.shape[0]) // B
    n_solute_or_ghost = int(sol_ghost_idx.shape[0]) // B
    rattle_in: tuple[Any, ...] = (
        (
            soa_cX,
            kwargs["soa_cH0"],
            kwargs["soa_cH1"],
            kwargs["soa_cH2"],
            kwargs["soa_cH3"],
            kwargs["soa_cD0"],
            kwargs["soa_cD1"],
            kwargs["soa_cD2"],
            kwargs["soa_cD3"],
            kwargs["soa_cM"],
        )
        if has_rattle
        else (None,) * 10
    )
    cp_b = jnp.broadcast_to(cp[None, :, :], (B, C, 2)) if has_rattle else None
    cl_b = jnp.broadcast_to(cl[None, :], (B, C)) if has_rattle else None
    cm_b = jnp.broadcast_to(cm[None, :], (B, C)) if has_rattle else None

    soa_plan = {
        "B": B,
        "N": N,
        "W": W,
        "W_eff": W_eff,
        "C": C,
        "C_eff": C_eff,
        "dtype": state_dtype,
        "has_rattle": has_rattle,
        "n_blk_a": n_blk_a,
        "n_blk_w": n_blk_w,
        "n_blk_c": n_blk_c,
        "n_blk_s": (n_solute_free + 31) // 32 if n_solute_free > 0 else 0,
        "n_solute_free": n_solute_free,
        "n_solute_free_eff": max(n_solute_free, 1),
        "solute_idx": sol_idx,
        "n_blk_sg": (n_solute_or_ghost + 31) // 32 if n_solute_or_ghost > 0 else 0,
        "n_solute_or_ghost": n_solute_or_ghost,
        "n_solute_or_ghost_eff": max(n_solute_or_ghost, 1),
        "solute_or_ghost_idx": sol_ghost_idx,
        "m_in": kwargs["soa_m_in"],
        "am_in": kwargs["soa_am_in"],
        "am_b": kwargs["soa_am_in"].reshape(B, N),
        "mass_b": mass_b,
        "wi_b": wi_b,
        "wm_b": wm_b,
        "cp_b": cp_b,
        "cl_b": cl_b,
        "cm_b": cm_b,
        "is_water_flat": kwargs["soa_is_water_flat"],
        "water_in": (kwargs["soa_wO"], kwargs["soa_wH1"], kwargs["soa_wH2"], kwargs["soa_wm"]),
        "rattle_in": rattle_in,
        "n_active_atoms": None,
        "n_active_waters": None,
    }

    zi = jnp.zeros((1,), dtype=jnp.int32)
    zf = jnp.zeros((1,), dtype=jnp.float32)
    zcc = jnp.zeros((1, 24, 24, 4), dtype=jnp.float32)
    bnd_bi = kwargs["bnd_bi"]
    B_real = int(bnd_bi.size)
    ang_ai = kwargs["ang_ai"]
    A_real = int(ang_ai.size)
    bonded_bufs = FusedBondedBuffers(
        b_i=bnd_bi if B_real > 0 else zi,
        b_j=kwargs["bnd_bj"] if B_real > 0 else zi,
        b_r0=kwargs["bnd_br0"] if B_real > 0 else zf,
        b_k=kwargs["bnd_bk"] if B_real > 0 else zf,
        b_msk=kwargs["bnd_bm"] if B_real > 0 else zf,
        B_real=B_real,
        s_bi=0,
        s_bp=0,
        s_bm=0,
        a_i=ang_ai if A_real > 0 else zi,
        a_j=kwargs["ang_aj"] if A_real > 0 else zi,
        a_k=kwargs["ang_ak"] if A_real > 0 else zi,
        a_th0=kwargs["ang_ath0"] if A_real > 0 else zf,
        a_kval=kwargs["ang_akval"] if A_real > 0 else zf,
        a_msk=kwargs["ang_am"] if A_real > 0 else zf,
        A_real=A_real,
        s_ai=0,
        s_ap=0,
        s_am=0,
        d_i=zi, d_j=zi, d_k=zi, d_l=zi, d_p0=zf, d_p1=zf, d_p2=zf, d_msk=zf,
        D_real=0, s_di=0, s_dp=0, s_dm=0,
        h_i=zi, h_j=zi, h_k=zi, h_l=zi, h_kval=zf, h_phi0=zf, h_msk=zf,
        H_real=0, s_hi=0, s_hp=0, s_hm=0,
        e_i=zi, e_j=zi, e_sig=zf, e_eps=zf, e_qp=zf, e_msk=zf,
        E_real=0, s_ep=0, s_es=0, s_ee=0, s_eq=0, s_em=0,
        c_0=zi, c_1=zi, c_2=zi, c_3=zi, c_4=zi, c_midx=zi, c_coeffs=zcc.reshape(-1), c_msk=zf,
        C_real=0, G_cmap=24, N_maps=1, s_ct=0, s_cmi=0, s_cc=0, s_cm=0,
    )
    return (
        soa_plan,
        bonded_bufs,
        kwargs["fx_m0"],
        kwargs["fy_m0"],
        kwargs["fz_m0"],
        kwargs["sig_half_m"],
        kwargs["sq_eps_m"],
    )


def inputs_e2e_prolate_step(scale: int) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Build plain-array inputs for ``run_e2e_prolate_step`` (single & mixed)."""
    args, _ = inputs_e2e_explicit_step(scale)
    cfg = decode_scale(scale)
    preset = _preset_for(cfg.system_idx)
    cutoff_a = _probe_cutoff_a()
    pme_order = _probe_pme_order()
    is_tri = bool(preset.is_triclinic)
    box_f32 = args[9].astype(jnp.float32)
    grid_dims = _probe_prolate_grid_dims(preset.grid_dims, box_f32, cutoff_a)
    G_prolate = prolate_p1_influence_function(
        grid_dims,
        box_f32,
        cutoff_a,
        order=pme_order,
        deconv_mode="ik_rms16",
        is_triclinic=is_tri,
    ).astype(jnp.float32)
    B = int(args[0].shape[0])
    theta_template = jnp.zeros((B, *grid_dims), dtype=jnp.float32)
    out_args: tuple[Any, ...] = (*args[:35], G_prolate, theta_template)
    if len(args) >= 38:
        out_args = (*out_args, args[37])
    soa_kwargs = _build_e2e_prolate_soa_kwargs(out_args)
    return out_args, soa_kwargs


def _run_e2e_prolate_step_impl(
    cutoff_a: float,
    pme_order: int,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Core implementation of one Prolate P=1 explicit-solvent MD step on flat Morton/SoA buffers."""
    (
        pos,
        mom,
        force,
        mass,
        rng,
        _q,
        _sig,
        _eps,
        mask,
        box_st,
        dt,
        kT,
        wi,
        wm,
        cp,
        cl,
        cm,
        b_idx,
        b_prm,
        b_msk,
        a_idx,
        a_prm,
        a_msk,
        tp,
        G_grid,
        theta_template,
    ) = _e2e_unpack(args)
    B = int(pos.shape[0])
    N = int(pos.shape[1])
    n_act_pad = tp.n_act_blocks * 32
    is_tri = _infer_tri_flag(box_st, B)
    in_exp = in_export_context()
    interp = (not _triton_gpu_available()) or in_exp
    f64_acc = pos.dtype == jnp.float64
    grid_dims = (
        int(theta_template.shape[-3]),
        int(theta_template.shape[-2]),
        int(theta_template.shape[-1]),
    )
    n_grid = float(grid_dims[0] * grid_dims[1] * grid_dims[2])
    box_f32 = box_st.astype(jnp.float32)
    box_flat_elems = 9 if is_tri else 3
    box_f32_flat = box_f32.reshape(B * box_flat_elems)

    soa_plan, bonded_bufs, fx_m0, fy_m0, fz_m0, sig_half_m, sq_eps_m = (
        _reconstruct_e2e_prolate_soa_and_bonded(B, N, n_act_pad, args, tp, kwargs)
    )

    px_in = pos[:, :, 0].reshape(B * N)
    py_in = pos[:, :, 1].reshape(B * N)
    pz_in = pos[:, :, 2].reshape(B * N)
    mx_in = mom[:, :, 0].reshape(B * N)
    my_in = mom[:, :, 1].reshape(B * N)
    mz_in = mom[:, :, 2].reshape(B * N)
    dt_b = jnp.broadcast_to(dt.reshape(-1), (B,))
    kT_b = jnp.broadcast_to(kT.reshape(-1), (B,))
    inv_n = tp.inv_perm if n_act_pad == N else tp.inv_perm[:, :N]
    has_rattle = bool(soa_plan["has_rattle"])
    in_b_pre = (True,) * (12 + (3 if has_rattle else 0))

    px_mid, py_mid, pz_mid, mxh, myh, mzh, px_m, py_m, pz_m = _pallas_baoab_pre_force_batch(
        B,
        in_b_pre,
        pos,
        mom,
        force,
        mass,
        rng,
        wi,
        wm,
        box_st,
        dt_b,
        kT_b,
        _GAMMA_AKMA,
        TIP3P_ROH,
        TIP3P_RHH,
        _MASS_O,
        _MASS_H,
        True,
        True,
        interp,
        atom_mask=mask,
        constraint_pairs=cp,
        constraint_lengths=cl,
        constraint_mask=cm,
        f64_accumulators=f64_acc,
        fuse_prev_post=False,
        morton_inv_perm=inv_n,
        morton_pad=n_act_pad,
        prebuilt_soa=(px_in, py_in, pz_in, mx_in, my_in, mz_in, fx_m0, fy_m0, fz_m0, soa_plan),
        is_triclinic=is_tri,
    )

    q_mf = tp.q_m.reshape(B * n_act_pad)
    m_mf = tp.mask_m.reshape(B * n_act_pad)
    lam_flat = jnp.ones((1,), dtype=jnp.float32)

    _, fx_d, fy_d, fz_d = _pallas_bonded_and_tile_pairs_soa(
        B,
        px_m,
        py_m,
        pz_m,
        q_mf,
        tp.sig_m.reshape(B * n_act_pad),
        tp.eps_m.reshape(B * n_act_pad),
        m_mf,
        tp.inv_perm.reshape(B * n_act_pad),
        tp.pair_ti.reshape(B * tp.max_pairs),
        tp.pair_tj.reshape(B * tp.max_pairs),
        tp.excl_full_bits.reshape(B * tp.max_pairs * 32),
        tp.excl_14_bits.reshape(B * tp.max_pairs * 32),
        tp.n_valid_pairs.reshape(B),
        box_f32_flat,
        lam_flat,
        bonded_bufs,
        n_act=tp.n_act,
        n_act_blocks=tp.n_act_blocks,
        max_pairs=tp.max_pairs,
        pme_alpha=0.0,
        cutoff=cutoff_a,
        include_pme_excl_erf=True,
        scale_14_vdw=_SCALE_14_VDW,
        scale_14_elec=_SCALE_14_ELEC,
        compute_energy=False,
        is_triclinic=is_tri,
        is_unit_lam=True,
        interpret=interp,
        pair_chunk_mask=(
            None if tp.pair_chunk_mask is None else tp.pair_chunk_mask.reshape(B * tp.max_pairs)
        ),
        electrostatic_splitting="prolate_p1",
        sig_eff_m_pre=sig_half_m,
        sq_eps_m_pre=sq_eps_m,
    )

    if can_use_ffi_spme(
        interpret=interp,
        in_export=in_exp,
        dtype=jnp.float32,
        is_triclinic=is_tri,
        order=pme_order,
    ):
        _, fx_tot, fy_tot, fz_tot = ffi_spme_fused_f32(
            px_m,
            py_m,
            pz_m,
            q_mf,
            m_mf,
            box_f32_flat,
            G_grid,
            fx_d,
            fy_d,
            fz_d,
            B=B,
            n_act_pad=n_act_pad,
            grid_dims=grid_dims,
            order=pme_order,
            s_q=(n_act_pad if int(q_mf.size) == B * n_act_pad else 0),
            s_msk=(n_act_pad if int(m_mf.size) == B * n_act_pad else 0),
            s_box=3,
            coulomb_constant=float(COULOMB_CONSTANT),
            compute_energy=False,
        )
    else:
        mesh = _spread_charges_pallas_soa(
            B,
            (True, True, True, True),
            px_m,
            py_m,
            pz_m,
            q_mf,
            m_mf,
            box_f32_flat,
            grid_dims,
            n_act_pad,
            n_act_pad,
            interp,
            is_triclinic=is_tri,
            order=pme_order,
        )
        q_hat = jnp.fft.rfftn(mesh, s=grid_dims, axes=(-3, -2, -1))
        theta = jnp.fft.irfftn(q_hat * G_grid, s=grid_dims, axes=(-3, -2, -1)).astype(jnp.float32)
        fx_tot, fy_tot, fz_tot, _ = _gather_pallas_soa(
            B,
            (True, True, True, True, True),
            px_m,
            py_m,
            pz_m,
            q_mf,
            m_mf,
            box_f32_flat,
            theta.reshape(-1),
            grid_dims,
            n_act_pad,
            n_act_pad,
            tp.n_act_blocks,
            interp,
            force_scale=-COULOMB_CONSTANT * n_grid,
            force_accum=(fx_d, fy_d, fz_d),
            is_triclinic=is_tri,
            order=pme_order,
        )

    f_m_3 = jnp.stack(
        [fx_tot.reshape(B, n_act_pad), fy_tot.reshape(B, n_act_pad), fz_tot.reshape(B, n_act_pad)],
        axis=-1,
    )
    f_unperm = jnp.take_along_axis(f_m_3, inv_n[:, :, None], axis=1)
    f_new = jnp.where(mask[:, :, None], f_unperm, jnp.asarray(0.0, dtype=jnp.float32))
    fx_orig = f_new[:, :, 0].reshape(B * N)
    fy_orig = f_new[:, :, 1].reshape(B * N)
    fz_orig = f_new[:, :, 2].reshape(B * N)

    in_b_post = (True, True, True, True, True, True, True, True, True) + (
        (True, True, True) if has_rattle else ()
    )
    mx_new, my_new, mz_new = cast(
        "tuple[jax.Array, jax.Array, jax.Array]",
        _pallas_baoab_post_force_batch(
            B,
            in_b_post,
            px_mid,
            mxh,
            fx_orig,
            soa_plan["mass_b"],
            soa_plan["wi_b"],
            soa_plan["wm_b"],
            dt_b,
            _MASS_O,
            _MASS_H,
            interp,
            atom_mask=soa_plan["am_b"],
            is_water_or_ghost=soa_plan["is_water_flat"].reshape(B, N),
            constraint_pairs=soa_plan["cp_b"],
            constraint_lengths=soa_plan["cl_b"],
            constraint_mask=soa_plan["cm_b"],
            f64_accumulators=f64_acc,
            prebuilt_soa=(
                px_mid,
                py_mid,
                pz_mid,
                mxh,
                myh,
                mzh,
                fx_orig,
                fy_orig,
                fz_orig,
                soa_plan,
            ),
            box=box_st,
            is_triclinic=is_tri,
            _box_is_batched=True,
        ),
    )
    pos_mid = jnp.stack(
        [px_mid.reshape(B, N), py_mid.reshape(B, N), pz_mid.reshape(B, N)],
        axis=-1,
    )
    mom_new = jnp.stack(
        [mx_new.reshape(B, N), my_new.reshape(B, N), mz_new.reshape(B, N)],
        axis=-1,
    )
    return pos_mid, mom_new, f_new


_run_e2e_prolate_step_jit = jax.jit(_run_e2e_prolate_step_impl, static_argnums=(0, 1))


def run_e2e_prolate_step(*args: Any, **kwargs: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Execute one full Prolate P=1 explicit-solvent MD step on flat Morton/SoA buffers."""
    cutoff_a = _probe_cutoff_a()
    pme_order = _probe_pme_order()
    if in_export_context() or isinstance(args[0], jax.core.Tracer):
        return _run_e2e_prolate_step_impl(cutoff_a, pme_order, args, kwargs)
    return _run_e2e_prolate_step_jit(cutoff_a, pme_order, args, kwargs)


def _reference_e2e_prolate_step(*args: Any, **_kwargs: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
    (
        pos,
        mom,
        force,
        mass,
        _rng,
        q,
        _sig,
        _eps,
        mask,
        box_st,
        dt,
        _kT,
        wi,
        wm,
        cp,
        cl,
        cm,
        b_idx,
        b_prm,
        b_msk,
        a_idx,
        a_prm,
        a_msk,
        tp,
        G_grid,
        theta_template,
    ) = _e2e_unpack(args)
    B = int(pos.shape[0])
    is_tri = _infer_tri_flag(box_st, B)
    grid_dims = (
        int(theta_template.shape[-3]),
        int(theta_template.shape[-2]),
        int(theta_template.shape[-1]),
    )
    n_grid = float(grid_dims[0] * grid_dims[1] * grid_dims[2])
    box_f32 = box_st.astype(jnp.float32)

    pos_mid, mom_mid = jax.vmap(
        lambda p, m, f, am, bx: _pure_jax_baoab_pre_force_1(
            p,
            m,
            f,
            mass,
            wi,
            wm,
            bx,
            dt,
            am,
            cp,
            cl,
            cm,
            is_tri=is_tri,
        )
    )(pos, mom, force, mask, box_st)
    pos_f32 = pos_mid.astype(jnp.float32)

    box6 = _box_to_box6_batch(box_f32, B, jnp.float32)
    pos_m = jnp.take_along_axis(pos_f32, tp.perm[:, :, None], axis=1)
    tile_pairs = jnp.stack([tp.pair_ti, tp.pair_tj], axis=-1)
    lam_arr = jnp.ones((B,), dtype=jnp.float32)

    _, f_dir_m = _prolate_tile_pairs_ref_energy_and_forces_per_replica(
        pos_m,
        tp.q_m,
        tp.sig_m,
        tp.eps_m,
        tp.mask_m,
        tile_pairs,
        tp.excl_full_bits,
        tp.excl_14_bits,
        box6,
        tp.n_valid_pairs,
        cutoff_a=_probe_cutoff_a(),
    )
    f_dir = jnp.take_along_axis(f_dir_m, tp.inv_perm[:, :, None], axis=1)

    z_i4 = jnp.zeros((0, 4), dtype=jnp.int32)
    z_p3 = jnp.zeros((0, 3), dtype=jnp.float32)
    z_p2 = jnp.zeros((0, 2), dtype=jnp.float32)
    z_m0 = jnp.zeros((0,), dtype=jnp.bool_)
    z_e2 = jnp.zeros((0, 2), dtype=jnp.int32)
    z_e1 = jnp.zeros((0,), dtype=jnp.float32)
    z_ct = jnp.zeros((0, 5), dtype=jnp.int32)
    z_cc = jnp.zeros((0, 24, 24, 4), dtype=jnp.float32)

    def _bnd_e(p_in: jax.Array) -> jax.Array:
        return jnp.sum(
            bonded_all_fused_reference(
                p_in,
                b_idx,
                b_prm,
                b_msk,
                a_idx,
                a_prm,
                a_msk,
                z_i4,
                z_p3,
                z_m0,
                z_i4,
                z_p2,
                z_m0,
                z_e2,
                z_e1,
                z_e1,
                z_e1,
                z_m0,
                z_ct,
                z_m0.astype(jnp.int32),
                z_cc,
                z_m0,
                box6,
                lam_arr,
                has_box=True,
                dist_eps=1e-10,
                b0_is_ji=True,
                cmap_first_is_psi=False,
            )
        )

    f_bnd = -jax.grad(_bnd_e)(pos_f32)

    pme_order = _probe_pme_order()
    mesh = spread_reference(pos_f32, q, mask, box_f32, grid_dims=grid_dims, order=pme_order)
    q_hat = jnp.fft.rfftn(mesh, s=grid_dims, axes=(-3, -2, -1))
    theta = jnp.fft.irfftn(q_hat * G_grid, s=grid_dims, axes=(-3, -2, -1)).astype(jnp.float32)
    f_rec, _ = gather_reference(
        pos_f32,
        q,
        mask,
        box_f32,
        theta,
        grid_dims=grid_dims,
        order=pme_order,
        force_scale=-COULOMB_CONSTANT * n_grid,
    )
    f_new = jnp.where(mask[:, :, None], f_dir + f_bnd + f_rec, jnp.asarray(0.0, dtype=jnp.float32))

    mom_new = jax.vmap(
        lambda p, m, f, am, bx: _pure_jax_baoab_post_force_1(
            p,
            m,
            f,
            mass,
            wi,
            wm,
            bx,
            dt,
            am,
            cp,
            cm,
            is_tri=is_tri,
        )
    )(pos_mid, mom_mid, f_new, mask, box_st)
    return pos_mid, mom_new, f_new


# ---------------------------------------------------------------------------
# Common atom-count / capacity helpers + Registry
# ---------------------------------------------------------------------------


def _n_atoms_mask_at(idx: int) -> Callable[[tuple[Any, ...], dict[str, Any]], int]:
    def _fn(args: tuple[Any, ...], _kwargs: dict[str, Any]) -> int:
        m = args[idx]
        first = m[0] if m.ndim >= 2 else m
        return max(1, int(jnp.sum(first > 0)))

    return _fn


def _n_atoms_max_mask_at(idx: int) -> Callable[[tuple[Any, ...], dict[str, Any]], int]:
    """Return max active-atom count across replicas (system capacity benchmark invariance)."""

    def _fn(args: tuple[Any, ...], _kwargs: dict[str, Any]) -> int:
        m = args[idx]
        if m.ndim >= 2:
            return max(1, int(jnp.max(jnp.sum(m > 0, axis=-1))))
        return max(1, int(jnp.sum(m > 0)))

    return _fn


def _bucket_cap_pos0(args: tuple[Any, ...], _kwargs: dict[str, Any]) -> int:
    return int(args[0].shape[1])


KERNEL_PROBE_SPECS: dict[str, KernelProbeSpec] = {
    "morton_tile_pairs": KernelProbeSpec(
        name="morton_tile_pairs",
        fn_spec="prolix.profiling.specs:run_morton_tile_pairs",
        inputs_spec="prolix.profiling.specs:inputs_morton_tile_pairs",
        reference_fn=_reference_morton_tile_pairs,
        corrupt_fn=_corrupt_energy_forces,
        work_metrics_fn=_work_morton_tile_pairs,
        default_scale=encode_scale(0, 1, "single"),
        gpu_default_scale=encode_scale(2, 1, "single"),
        extent_axis="positions",
        known_labels=frozenset({"morton_tile_pairs_direct", "morton_bonded_groups", "pallas_bonded_and_tile_pairs_fused"}),
        supports_mixed=False,
        supports_batch_scaling=True,
        n_atoms_fn=_n_atoms_mask_at(5),
        bucket_capacity_fn=_bucket_cap_pos0,
        vjp_kernel_builder=None,
        export_check_fn=None,
        default_max_rel_err=1e-4,
    ),
    "spme_spread_gather": KernelProbeSpec(
        name="spme_spread_gather",
        fn_spec="prolix.profiling.specs:run_spme_spread_gather",
        inputs_spec="prolix.profiling.specs:inputs_spme_spread_gather",
        reference_fn=_reference_spme_spread_gather,
        corrupt_fn=_corrupt_spme,
        work_metrics_fn=_work_spme_spread_gather,
        default_scale=encode_scale(0, 1, "single"),
        gpu_default_scale=encode_scale(2, 1, "single"),
        extent_axis="positions",
        known_labels=frozenset({"pme_charge_spread", "pme_bwd_gather", "pme_fft_forward", "pme_fft_inverse"}),
        supports_mixed=False,
        supports_batch_scaling=True,
        n_atoms_fn=_n_atoms_mask_at(2),
        bucket_capacity_fn=_bucket_cap_pos0,
        vjp_kernel_builder=None,
        export_check_fn=None,
        default_max_rel_err=1e-4,
    ),
    "bonded_all_fused": KernelProbeSpec(
        name="bonded_all_fused",
        fn_spec="prolix.profiling.specs:run_bonded_all_fused",
        inputs_spec="prolix.profiling.specs:inputs_bonded_all_fused",
        reference_fn=_reference_bonded_all_fused,
        corrupt_fn=_corrupt_scalar_or_vec,
        work_metrics_fn=_work_bonded_all_fused,
        default_scale=encode_scale(0, 1, "single"),
        gpu_default_scale=encode_scale(2, 1, "single"),
        extent_axis="positions",
        known_labels=frozenset({"pallas_bonded_all_fused", "dense_bonded_all_fused"}),
        supports_mixed=False,
        supports_batch_scaling=True,
        n_atoms_fn=lambda args, _kw: int(args[0].shape[1]),
        bucket_capacity_fn=_bucket_cap_pos0,
        vjp_kernel_builder=_build_bonded_vjp_kernel,
        export_check_fn=None,
        default_max_rel_err=1e-4,
    ),
    "gbsa_tile": KernelProbeSpec(
        name="gbsa_tile",
        fn_spec="prolix.profiling.specs:run_gbsa_tile",
        inputs_spec="prolix.profiling.specs:inputs_gbsa_tile",
        reference_fn=_reference_gbsa_tile,
        corrupt_fn=_corrupt_energy_forces,
        work_metrics_fn=_work_gbsa_tile,
        default_scale=encode_scale(0, 1, "single"),
        gpu_default_scale=encode_scale(5, 1, "single"),
        extent_axis="positions",
        known_labels=frozenset({"pallas_gbsa_tile", "gbsa_tile_pass1", "gbsa_tile_pass2"}),
        supports_mixed=False,
        supports_batch_scaling=True,
        n_atoms_fn=_n_atoms_mask_at(6),
        bucket_capacity_fn=_bucket_cap_pos0,
        vjp_kernel_builder=None,
        export_check_fn=None,
        default_max_rel_err=1e-4,
    ),
    "ragged_tile_pairs": KernelProbeSpec(
        name="ragged_tile_pairs",
        fn_spec="prolix.profiling.specs:run_ragged_tile_pairs",
        inputs_spec="prolix.profiling.specs:inputs_ragged_tile_pairs",
        reference_fn=_reference_ragged_tile_pairs,
        corrupt_fn=_corrupt_energy_forces,
        work_metrics_fn=_work_ragged_tile_pairs,
        default_scale=encode_scale(0, 2, "single"),
        gpu_default_scale=encode_scale(4, 4, "single"),
        extent_axis="positions_sorted",
        known_labels=frozenset({"nonbonded_tile_pairs_ragged", "pallas_nonbonded_tile_pairs_ragged"}),
        supports_mixed=False,
        supports_batch_scaling=True,
        n_atoms_fn=_n_atoms_max_mask_at(4),
        bucket_capacity_fn=_bucket_cap_pos0,
        vjp_kernel_builder=None,
        export_check_fn=None,
        default_max_rel_err=1e-4,
    ),
    "baoab_interstep": KernelProbeSpec(
        name="baoab_interstep",
        fn_spec="prolix.profiling.specs:run_baoab_interstep",
        inputs_spec="prolix.profiling.specs:inputs_baoab_interstep",
        reference_fn=_reference_baoab_interstep,
        corrupt_fn=_corrupt_pos_mom,
        work_metrics_fn=_work_baoab_interstep,
        default_scale=encode_scale(0, 1, "single"),
        gpu_default_scale=encode_scale(2, 1, "mixed"),
        extent_axis="positions",
        known_labels=frozenset({"baoab_pre_solute", "baoab_pre_settle", "baoab_pre_rattle", "baoab_post_solute", "baoab_post_settle", "baoab_post_rattle"}),
        supports_mixed=True,
        supports_batch_scaling=True,
        n_atoms_fn=_n_atoms_mask_at(10),
        bucket_capacity_fn=_bucket_cap_pos0,
        vjp_kernel_builder=None,
        export_check_fn=None,
        default_max_rel_err=1.5e-2,
        mixed_max_rel_err=1e-5,
    ),
    "e2e_explicit_step": KernelProbeSpec(
        name="e2e_explicit_step",
        fn_spec="prolix.profiling.specs:run_e2e_explicit_step",
        inputs_spec="prolix.profiling.specs:inputs_e2e_explicit_step",
        reference_fn=_reference_e2e_explicit_step,
        corrupt_fn=_corrupt_pos_mom,
        work_metrics_fn=_work_e2e_explicit_step,
        default_scale=encode_scale(0, 1, "single"),
        gpu_default_scale=encode_scale(2, 1, "mixed"),
        extent_axis="positions",
        known_labels=frozenset({
            "morton_tile_pairs_direct",
            "morton_bonded_groups",
            "pme_charge_spread",
            "pme_bwd_gather",
            "baoab_pre_solute",
            "baoab_pre_settle",
            "baoab_post_solute",
            "baoab_post_settle",
        }),
        supports_mixed=True,
        supports_batch_scaling=True,
        n_atoms_fn=_n_atoms_mask_at(8),
        bucket_capacity_fn=_bucket_cap_pos0,
        vjp_kernel_builder=None,
        export_check_fn=None,
        default_max_rel_err=3e-3,
        mixed_max_rel_err=1e-4,
    ),
    "prolate_tile_pairs": KernelProbeSpec(
        name="prolate_tile_pairs",
        fn_spec="prolix.profiling.specs:run_prolate_tile_pairs",
        inputs_spec="prolix.profiling.specs:inputs_prolate_tile_pairs",
        reference_fn=_reference_prolate_tile_pairs,
        corrupt_fn=_corrupt_energy_forces,
        work_metrics_fn=_work_morton_tile_pairs,
        default_scale=encode_scale(0, 1, "single"),
        gpu_default_scale=encode_scale(2, 1, "single"),
        extent_axis="positions",
        known_labels=frozenset({"morton_tile_pairs_direct", "morton_bonded_groups", "pallas_bonded_and_tile_pairs_fused"}),
        supports_mixed=True,
        supports_batch_scaling=True,
        n_atoms_fn=_n_atoms_mask_at(5),
        bucket_capacity_fn=_bucket_cap_pos0,
        vjp_kernel_builder=None,
        export_check_fn=None,
        default_max_rel_err=1e-4,
        mixed_max_rel_err=2e-4,
    ),
    "e2e_prolate_step": KernelProbeSpec(
        name="e2e_prolate_step",
        fn_spec="prolix.profiling.specs:run_e2e_prolate_step",
        inputs_spec="prolix.profiling.specs:inputs_e2e_prolate_step",
        reference_fn=_reference_e2e_prolate_step,
        corrupt_fn=_corrupt_pos_mom,
        work_metrics_fn=_work_e2e_explicit_step,
        default_scale=encode_scale(0, 1, "single"),
        gpu_default_scale=encode_scale(2, 1, "mixed"),
        extent_axis="positions",
        known_labels=frozenset({
            "morton_tile_pairs_direct",
            "morton_bonded_groups",
            "pme_charge_spread",
            "pme_bwd_gather",
            "baoab_pre_solute",
            "baoab_pre_settle",
            "baoab_post_solute",
            "baoab_post_settle",
        }),
        supports_mixed=True,
        supports_batch_scaling=True,
        n_atoms_fn=_n_atoms_mask_at(8),
        bucket_capacity_fn=_bucket_cap_pos0,
        vjp_kernel_builder=None,
        export_check_fn=None,
        # Float32 SETTLE/RATTLE vs float64 reference reaches 2.48e-3 at B=16 and
        # 3.33e-3 at B=32 (cf. corruption_rel_err=6.63e-2, baoab_interstep=1.5e-2).
        default_max_rel_err=5e-3,
        mixed_max_rel_err=1e-4,
    ),
}


def get_kernel_probe_spec(name: str) -> KernelProbeSpec:
    """Look up a registered :class:`KernelProbeSpec` by kernel name."""
    if name not in KERNEL_PROBE_SPECS:
        raise KeyError(
            f"Unknown kernel probe spec {name!r}; available: {sorted(KERNEL_PROBE_SPECS)}"
        )
    return KERNEL_PROBE_SPECS[name]


def list_kernel_probe_specs() -> tuple[str, ...]:
    """Return the ordered tuple of all registered kernel probe spec names."""
    return tuple(KERNEL_PROBE_SPECS.keys())


__all__ = [
    "KERNEL_PROBE_SPECS",
    "SYSTEM_NAME_TO_IDX",
    "SYSTEM_PRESETS",
    "KernelProbeSpec",
    "ScaleConfig",
    "decode_scale",
    "encode_scale",
    "get_kernel_probe_spec",
    "inputs_baoab_interstep",
    "inputs_bonded_all_fused",
    "inputs_e2e_explicit_step",
    "inputs_e2e_prolate_step",
    "inputs_gbsa_tile",
    "inputs_morton_tile_pairs",
    "inputs_prolate_tile_pairs",
    "inputs_ragged_tile_pairs",
    "inputs_spme_spread_gather",
    "list_kernel_probe_specs",
    "run_baoab_interstep",
    "run_bonded_all_fused",
    "run_e2e_explicit_step",
    "run_e2e_prolate_step",
    "run_gbsa_tile",
    "run_morton_tile_pairs",
    "run_prolate_tile_pairs",
    "run_ragged_tile_pairs",
    "run_spme_spread_gather",
]
