"""``EnsemblePlan.run`` refuses a pressure that the selected path would ignore.

Only the Morton SoA runner has a barostat. Runners are stubbed and bundles are
stand-ins, so these tests cover path selection without compiling any dynamics.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, NamedTuple

import jax.numpy as jnp
import pytest

from prolix.api import ensemble_plan as ep_mod
from prolix.api.ensemble_plan import EnsemblePlan
from prolix.knob_surface import BarostatControls, KnobSurface

pytestmark = pytest.mark.fast

_REFUSAL = r"pressure_atm=1\.0 was requested"


class _Spec(NamedTuple):
    has_pbc: bool = True
    has_implicit_solvent: bool = False
    has_real_cosolvents: bool = False
    tag: int = 0


def _bundle(tag: int = 0) -> Any:
    return SimpleNamespace(
        shape_spec=_Spec(tag=tag),
        positions=jnp.zeros((6, 3), dtype=jnp.float32),
        charges=jnp.zeros((6,), dtype=jnp.float32),
        box=jnp.full((3,), 24.0, dtype=jnp.float32),
        excl_dense_indices=jnp.zeros((6, 1), dtype=jnp.int32),
        n_atoms=6,
    )


@pytest.fixture(autouse=True)
def _isolate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PROLIX_USE_PALLAS", raising=False)
    monkeypatch.delenv("PROLIX_PME_EVERY", raising=False)
    # Keep stand-in bundles out of the id()-keyed cutoff cache.
    monkeypatch.setattr(ep_mod, "_cached_bundle_cutoff", lambda *_a, **_k: 9.0)


def _forbid_runners(monkeypatch: pytest.MonkeyPatch) -> None:
    def _unreachable(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("a runner was called before the pressure refusal")

    for name in (
        "_run_trajectory",
        "_run_inference",
        "_run_morton_soa_batch",
        "_run_ragged_mk68_batch",
    ):
        monkeypatch.setattr(EnsemblePlan, name, _unreachable)


@pytest.mark.parametrize(
    ("plan_kwargs", "run_kwargs"),
    [
        ({"pressure_atm": 1.0}, {}),
        ({}, {"pressure_atm": 1.0}),
        ({}, {"target_pressure": 1.0}),
        ({"knob_surface": KnobSurface(barostat=BarostatControls(pressure_atm=1.0))}, {}),
    ],
    ids=["constructor", "run", "run-alias", "knob-surface"],
)
def test_trajectory_mode_refuses_pressure(
    monkeypatch: pytest.MonkeyPatch,
    plan_kwargs: dict[str, Any],
    run_kwargs: dict[str, Any],
) -> None:
    _forbid_runners(monkeypatch)
    plan = EnsemblePlan([_bundle()], **plan_kwargs)
    with pytest.raises(ValueError, match=_REFUSAL):
        plan.run(2, 1.0, 0.6, **run_kwargs)


def test_inference_without_morton_runner_refuses_pressure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ("_run_morton_soa_batch", "_run_ragged_mk68_batch"):
        monkeypatch.setattr(EnsemblePlan, name, lambda *_a, **_k: pytest.fail("ran"))
    plan = EnsemblePlan([_bundle()], pressure_atm=1.0, precision="double")
    with pytest.raises(ValueError, match=_REFUSAL):
        plan.run(2, 1.0, 0.6, run_mode="inference")


def test_ragged_batch_refuses_pressure(monkeypatch: pytest.MonkeyPatch) -> None:
    _forbid_runners(monkeypatch)
    monkeypatch.setattr(EnsemblePlan, "_can_use_ragged_mk68_runner", lambda *_a, **_k: True)
    monkeypatch.setattr(ep_mod, "_align_bundles_for_stacking", list)
    monkeypatch.setattr(ep_mod, "can_jit_vmap_n_mols", lambda _b: True)
    planner = SimpleNamespace(plan=lambda _b: None)
    plan = EnsemblePlan([_bundle(0), _bundle(1)], planner, pressure_atm=1.0)
    with pytest.raises(ValueError, match="ragged tile-pair runner"):
        plan.run(2, 1.0, 0.6, run_mode="inference")


def test_morton_path_accepts_pressure(monkeypatch: pytest.MonkeyPatch) -> None:
    sentinel = object()
    seen: list[float | None] = []

    def _fake_morton(self: EnsemblePlan[Any], *_a: Any, **_k: Any) -> list[Any]:
        seen.append(self._current_v35_knobs()["pressure_atm"])
        return [sentinel]

    monkeypatch.setattr(EnsemblePlan, "_run_morton_soa_batch", _fake_morton)
    plan = EnsemblePlan([_bundle()], nonbonded_engine="morton_tile_pairs", pressure_atm=1.0)
    assert plan.run(2, 1.0, 0.6, run_mode="inference") is sentinel
    assert seen == [1.0]


def test_no_pressure_is_not_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    sentinel = object()
    monkeypatch.setattr(EnsemblePlan, "_run_trajectory", lambda *_a, **_k: sentinel)
    plan = EnsemblePlan([_bundle()], barostat_interval=5)
    assert plan.run(2, 1.0, 0.6) is sentinel
