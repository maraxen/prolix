
from collections.abc import Callable
from typing import Any

import jax

from prolix.typing import EnergyParams


def wrap_energy_fn_pure(
    energy_fn: Callable[..., jax.Array]
) -> Callable[[EnergyParams, jax.Array, jax.Array | None], jax.Array]:
    """
    Creates a pure energy function from a closure-based energy function.

    Args:
        energy_fn: A closure-based function with signature (positions, box, **kwargs).
                   Expected to use values from its closure.

    Returns:
        A function with signature (params: EnergyParams, positions: jax.Array, box: jax.Array | None).
    """

    def pure_energy_fn(params: EnergyParams, positions: jax.Array, box: jax.Array | None) -> jax.Array:
        # Pass params as kwargs to the energy_fn, assuming energy_fn can consume them.
        # This structure allows energy_fn to be pure by not capturing external state.
        raw_params = params.params
        if isinstance(raw_params, dict):
            kwargs: dict[str, Any] = {str(k): v for k, v in raw_params.items()}
            return energy_fn(positions, box, **kwargs)
        return energy_fn(
            positions,
            box,
            charges=raw_params.charges,
            sigmas=raw_params.sigmas,
            epsilons=raw_params.epsilons,
            bond_params=raw_params.bond_params,
            angle_params=raw_params.angle_params,
            dihedral_params=raw_params.dihedral_params,
            improper_params=raw_params.improper_params,
            urey_bradley_params=raw_params.urey_bradley_params,
            pme_alpha=raw_params.pme_alpha,
            box_size=raw_params.box_size,
            exception_sigmas=raw_params.exception_sigmas,
            exception_epsilons=raw_params.exception_epsilons,
            exception_chargeprods=raw_params.exception_chargeprods,
        )

    return pure_energy_fn
