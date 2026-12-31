"""Unit tests for NaN H-bond propagation (debt:4384) and dense pair-matrix memory guard (backlog:4985)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.validation._release_observables_helpers import (
    compute_protein_replica_observables,
)


def _make_minimal_hbond_spec(positions: np.ndarray) -> SimpleNamespace:
    """Minimal spec with one valid backbone H-bond donor (res 0: N=0, H=1) and acceptor (res 4: O=2)."""
    n_atoms = positions.shape[0]
    bundle_f64 = SimpleNamespace(
        box=np.diag([40.0, 40.0, 40.0]),
        shape_spec=SimpleNamespace(has_pbc=False),
        masses=np.array([14.0, 1.0, 16.0], dtype=np.float64),
    )
    return SimpleNamespace(
        n_real_atoms=n_atoms,
        bundle_f64=bundle_f64,
        positions_A=positions,
        solute_indices=np.arange(n_atoms, dtype=np.int32),
        ca_indices=np.array([0, 2], dtype=np.int32),
        protein_heavy_indices=np.array([0, 2], dtype=np.int32),
        phi_indices=np.zeros((0, 4), dtype=np.int32),
        psi_indices=np.zeros((0, 4), dtype=np.int32),
        hbond_donors=np.array([[0, 1]], dtype=np.int32),
        hbond_donor_res=np.array([0], dtype=np.int32),
        hbond_acceptors=np.array([2], dtype=np.int32),
        hbond_acceptor_res=np.array([4], dtype=np.int32),
        pocket_heavy_indices=np.zeros((0,), dtype=np.int32),
        ligand_heavy_indices=np.zeros((0,), dtype=np.int32),
        key_contacts=[],
    )


def _load_b1_parity_module():
    path = (
        Path(__file__).resolve().parents[1]
        / "physics"
        / "test_b1_protein_nl_pme_openmm_parity.py"
    )
    spec = importlib.util.spec_from_file_location("b1_parity_mod", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_hbond_persistence_propagates_nan_on_corrupted_frame() -> None:
    """debt:4384: NaN donor/H/acceptor coords must yield NaN persistence/count, not False (0.0)."""
    # Collinear ideal H-bond geometry: N at (0,0,0), H at (1,0,0), O at (2.8,0,0)
    base_pos = np.array(
        [
            [0.0, 0.0, 0.0],  # N
            [1.0, 0.0, 0.0],  # H
            [2.8, 0.0, 0.0],  # O
        ],
        dtype=np.float64,
    )
    spec = _make_minimal_hbond_spec(base_pos)

    # Clean trajectory: 2 frames, 1 replica -> intact H-bond in both frames
    traj_clean = np.stack([base_pos, base_pos], axis=0)[None, :, :, :]
    obs_clean = compute_protein_replica_observables(traj_clean, spec)
    assert obs_clean["hbond_intact_count_mean"] == 1.0
    np.testing.assert_allclose(obs_clean["_hbond_persistence_vec"], [1.0])

    # Partial blow-up: frame 1 has NaN on donor H coordinate (non-CA atom, so Kabsch succeeds)
    traj_nan = traj_clean.copy()
    traj_nan[0, 1, 1, 0] = np.nan
    obs_nan = compute_protein_replica_observables(traj_nan, spec)
    assert np.isnan(obs_nan["hbond_intact_count_mean"])
    assert np.all(np.isnan(obs_nan["_hbond_persistence_vec"]))


def test_dense_pair_matrix_memory_guard_skips_above_threshold() -> None:
    """backlog:4985: dense branch must be skipped cleanly when pair matrix exceeds threshold."""
    mod = _load_b1_parity_module()

    run_small, reason_small = mod._should_run_dense_branch(n_atoms=1000, dtype_bytes=8)
    assert run_small is True
    assert reason_small is None

    # 12_000 atoms -> 12000^2 * 3 * 8 = 3.456e9 bytes (~3.22 GiB > 2.0 GiB)
    run_large, reason_large = mod._should_run_dense_branch(n_atoms=12_000, dtype_bytes=8)
    assert run_large is False
    assert reason_large is not None
    assert "exceeds" in reason_large
