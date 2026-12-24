"""Negative controls for the Tier C statistics (spec 261222, FR-5).

C-8: dipoles summed over atom-wrapped coordinates, without rejoining molecules, must be
caught by the build-level comparison. The uncorrected sum lives only here;
``water_box_dipoles`` has no switch that turns minimum image off.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from scripts.validation._md_statistics import _check_water_topology, compare_dielectric

if TYPE_CHECKING:
    from collections.abc import Mapping

_MIN_INFLATION = 1.2


def run_c8_control(
    pos_by_build: Mapping,
    M_ref_by_build: Mapping,
    *,
    box_by_build: Mapping,
    charges: np.ndarray,
    water_indices: np.ndarray,
    volume_ref_by_build: Mapping,
    kT: float,
    coulomb_constant: float,
    margin: float,
) -> dict[str, Any]:
    """Atom-wrap the test positions, sum dipoles naively and compare with the reference.

    Positions are ``(T, N, 3)`` or ``(S, T, N, 3)`` in A per build; each box is an
    orthorhombic ``(3,)`` or an array matching the leading axes. ``controls_held`` is true
    only if the corrupted eps is at least 1.2 times the reference and the verdict is
    ``different``.
    """
    M_bad, volume_bad = {}, {}
    for build_id, positions in pos_by_build.items():
        pos = np.asarray(positions, dtype=np.float64)
        q, indices = _check_water_topology(pos.shape[-2], charges, water_indices)
        box = np.broadcast_to(
            np.asarray(box_by_build[build_id], dtype=np.float64), (*pos.shape[:-2], 3)
        )
        wrapped = np.mod(pos, box[..., None, :])
        atoms = indices.ravel()
        M_bad[build_id] = np.einsum("a,...ad->...d", q[atoms], wrapped[..., atoms, :])
        volume_bad[build_id] = np.prod(box, axis=-1)
    result = compare_dielectric(
        M_ref_by_build,
        M_bad,
        volume_ref=volume_ref_by_build,
        volume_test=volume_bad,
        kT=kT,
        coulomb_constant=coulomb_constant,
        margin=margin,
    )
    ratio = result.test_value / result.ref_value
    return {
        "corrupted_over_ref": float(ratio),
        "verdict": result.verdict,
        "controls_held": bool(ratio >= _MIN_INFLATION and result.verdict == "different"),
    }
