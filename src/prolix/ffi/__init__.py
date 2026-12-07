"""Optional CUDA XLA FFI kernels for Prolix (zero prolix.* dependencies)."""

from __future__ import annotations

from prolix.ffi.nonbonded import (
    ELEC_MODE_COULOMB,
    ELEC_MODE_EWALD,
    ELEC_MODE_PROLATE_P1,
    ELEC_MODE_RF,
    FFI_TARGET_NAME,
    FLAG_COMPUTE_ENERGY,
    FLAG_HAS_CHUNK_MASK,
    FLAG_HAS_LJPME,
    FLAG_INC_LJPME_EX,
    FLAG_INCLUDE_EXCL_ERF,
    FLAG_IS_GEOM,
    FLAG_IS_TRICLINIC,
    FLAG_UNIT_LAM,
    can_use_ffi_nonbonded,
    ffi_available,
    ffi_enabled,
    ffi_last_error,
    ffi_nonbonded_tile_pairs_fwd,
)
from prolix.ffi.spme import (
    FFI_SPME_TARGET_NAME,
    can_use_ffi_spme,
    ffi_spme_available,
    ffi_spme_enabled,
    ffi_spme_fused_f32,
    ffi_spme_last_error,
)

__all__ = [
    "ELEC_MODE_COULOMB",
    "ELEC_MODE_EWALD",
    "ELEC_MODE_PROLATE_P1",
    "ELEC_MODE_RF",
    "FFI_SPME_TARGET_NAME",
    "FFI_TARGET_NAME",
    "FLAG_COMPUTE_ENERGY",
    "FLAG_HAS_CHUNK_MASK",
    "FLAG_HAS_LJPME",
    "FLAG_INCLUDE_EXCL_ERF",
    "FLAG_INC_LJPME_EX",
    "FLAG_IS_GEOM",
    "FLAG_IS_TRICLINIC",
    "FLAG_UNIT_LAM",
    "can_use_ffi_nonbonded",
    "can_use_ffi_spme",
    "ffi_available",
    "ffi_enabled",
    "ffi_last_error",
    "ffi_nonbonded_tile_pairs_fwd",
    "ffi_spme_available",
    "ffi_spme_enabled",
    "ffi_spme_fused_f32",
    "ffi_spme_last_error",
]
