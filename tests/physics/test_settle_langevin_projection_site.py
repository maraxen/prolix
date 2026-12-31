"""Regression: ``projection_site=post_settle_vel`` must not skip post-O rigid OU projection."""

from __future__ import annotations

import jax
import pytest

# XA-CI: API drift / heavy compile — deselect from GitHub-faithful suite; tracked under XA-DRIFT.
pytestmark = pytest.mark.slow
import jax.numpy as jnp
import numpy as np

from prolix.physics import pbc, settle, system
from prolix.physics.rigid_water_ke import rigid_tip3p_box_ke_kcal
from prolix.simulate import AKMA_TIME_UNIT_FS, BOLTZMANN_KCAL

from .test_explicit_langevin_tip3p_parity import _grid_water_positions, _proxide_params_pure_water


def _dof_rigid_tip3p_waters(n_waters: int, *, remove_linear_com_momentum: bool) -> float:
  """True rigid-body DOF matching ``rigid_tip3p_box_ke_kcal``."""
  return float(6 * n_waters - (3 if remove_linear_com_momentum else 0))


def _mean_rigid_t_after_burn(
  *,
  projection_site: str,
  n_waters: int,
  seed: int,
  steps: int,
  burn: int,
  dt_fs: float = 1.0,
  gamma_ps: float = 20.0,
  remove_linear_com_momentum: bool = False,
) -> float:
  jax.config.update("jax_enable_x64", True)
  temperature_k = 300.0
  positions_a, box_edge = _grid_water_positions(n_waters, spacing_angstrom=10.0)
  box_vec = jnp.array([box_edge, box_edge, box_edge], dtype=jnp.float64)
  dt_akma = float(dt_fs) / float(AKMA_TIME_UNIT_FS)
  kT = float(temperature_k) * BOLTZMANN_KCAL
  gamma_reduced = float(gamma_ps) * float(AKMA_TIME_UNIT_FS) * 1e-3
  sys_dict = _proxide_params_pure_water(n_waters)
  displacement_fn, shift_fn = pbc.create_periodic_space(box_vec)
  energy_fn = system.make_energy_fn(
    displacement_fn,
    sys_dict,
    box=box_vec,
    use_pbc=True,
    implicit_solvent=False,
    pme_grid_points=32,
    pme_alpha=0.34,
    cutoff_distance=9.0,
    strict_parameterization=False,
  )
  n_atoms = n_waters * 3
  mass = jnp.array([[15.999], [1.008], [1.008]] * n_waters).reshape(n_atoms)
  water_indices = settle.get_water_indices(0, n_waters)
  init_s, apply_s = settle.settle_langevin(
    energy_fn,
    shift_fn,
    dt=dt_akma,
    kT=kT,
    gamma=gamma_reduced,
    mass=mass,
    water_indices=water_indices,
    box=box_vec,
    remove_linear_com_momentum=remove_linear_com_momentum,
    project_ou_momentum_rigid=True,
    projection_site=projection_site,
    settle_velocity_iters=10,
  )
  apply_j = jax.jit(apply_s)
  dof_rigid = _dof_rigid_tip3p_waters(
    n_waters, remove_linear_com_momentum=remove_linear_com_momentum
  )
  state = init_s(jax.random.key(seed), jnp.array(positions_a), mass=mass)
  acc: list[float] = []
  for step in range(steps):
    state = apply_j(state)
    if step >= burn:
      ke_r = float(rigid_tip3p_box_ke_kcal(state.positions, state.momentum, state.mass, n_waters))
      acc.append(2.0 * ke_r / (dof_rigid * BOLTZMANN_KCAL))
  return float(np.mean(acc)) if acc else float("nan")


def test_post_settle_vel_rigid_mean_t_near_post_o() -> None:
  """Both projection sites should keep rigid temperature near 300 K with true DOF.

  Regression (debt-4410): the previous test setup had two bugs:
  1. ``remove_linear_com_momentum=False`` keeps all ``6 * n_waters`` rigid DOF
     thermalized (including the 3 system-COM modes), but the test divided total
     ``rigid_tip3p_box_ke_kcal`` by ``6 * n_waters - 3`` (+100 K bias at N=2).
  2. ``dt=2.0 fs, gamma=1.0 ps^-1, steps=600, burn=200`` spanned only 0.8 OU
     correlation times on 12 DOF, producing ~500-690 K single-seed swings even
     with zero forces.
  """
  n_waters = 2
  seed = 701
  steps = 600
  burn = 200
  t_post_o = _mean_rigid_t_after_burn(
    projection_site="post_o",
    n_waters=n_waters,
    seed=seed,
    steps=steps,
    burn=burn,
    dt_fs=1.0,
    gamma_ps=20.0,
    remove_linear_com_momentum=False,
  )
  t_post_sv = _mean_rigid_t_after_burn(
    projection_site="post_settle_vel",
    n_waters=n_waters,
    seed=seed,
    steps=steps,
    burn=burn,
    dt_fs=1.0,
    gamma_ps=20.0,
    remove_linear_com_momentum=False,
  )
  assert 180.0 < t_post_o < 420.0, f"post_o temperature out of range: {t_post_o} K"
  assert 180.0 < t_post_sv < 420.0, f"post_settle_vel temperature out of range: {t_post_sv} K"
  # Both should be within ~50K of each other
  assert abs(t_post_o - t_post_sv) < 50.0, f"projection sites diverged: post_o={t_post_o}, post_settle_vel={t_post_sv}"


def test_dof_rigid_tip3p_waters_matches_com_removal() -> None:
  """Rigid DOF must subtract 3 system-COM modes only when COM momentum is removed."""
  assert _dof_rigid_tip3p_waters(2, remove_linear_com_momentum=False) == 12.0
  assert _dof_rigid_tip3p_waters(2, remove_linear_com_momentum=True) == 9.0
