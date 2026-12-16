"""JIT-safe xtrax Vmap/ChunkedMap on N_WATERS.

Imported from physics (settle) at module scope — not inside a jitted body.
Does not import ``prolix.api`` (physics must not depend on the API layer).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

from xtrax.tiling.dispatch import DispatchRejected, make_axis_dispatch
from xtrax.tiling.strategy import Bucket, ChunkedMap, DedupGather, Scan, Vmap

from prolix.tiling.axes import N_WATERS
from prolix.tiling.plan_types import BatchPlan

__all__ = [
    "ChunkedMap",
    "dispatch_n_waters",
    "n_waters_strategy",
]


def _vmap_or_safemap(
    plan: BatchPlan | None,
    axis_name: str,
    n: int,
) -> Vmap | ChunkedMap:
    if plan is None or n <= 1:
        return Vmap()
    try:
        decision = plan.decision_for(axis_name)
    except KeyError:
        return Vmap()
    batch_size = decision.batch_size
    if batch_size == 0 or batch_size >= n:
        return Vmap()
    return ChunkedMap(batch_size=batch_size)


def n_waters_strategy(plan: BatchPlan | None, n_waters: int) -> Vmap | ChunkedMap:
    return _vmap_or_safemap(plan, N_WATERS.name, n_waters)


def dispatch_n_waters(
    plan: BatchPlan | None,
    n_waters: int,
    fn: Callable[[Any], Any],
    stacked_waters: Any,
) -> Any:
    """Dispatch ``fn(water_slice)`` over the leading N_WATERS axis."""
    strategy = n_waters_strategy(plan, n_waters)
    if isinstance(strategy, (Bucket, DedupGather, Scan)):
        raise DispatchRejected(
            f"{N_WATERS.name} dispatch rejects {type(strategy).__name__}; "
            "only Vmap/ChunkedMap are supported."
        )
    if not isinstance(strategy, (Vmap, ChunkedMap)):
        raise TypeError(
            f"{N_WATERS.name} dispatch unsupported strategy type: {type(strategy)!r}"
        )
    iterator = cast("Callable[..., Any]", make_axis_dispatch(strategy, axis=N_WATERS.name))
    return iterator(fn, stacked_waters, in_axes=0)
