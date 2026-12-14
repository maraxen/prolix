---
title: Specification 2 — Unified API Control Knobs, Fail-Closed Backend Dispatch, & Behavioral Validation
description: Complete contract across KnobSurface (9 sub-surfaces), ProlixOpenMMConfig, EnsemblePlan, ProlixContext/Simulation/BatchSimulation, and prolix.export; decoupled cutoff_elec and fail-closed precision/backend routing; full audit and remediation of the redsox U1 AST-reachability blind spot with a behavioral sensitivity & negative-control test matrix; and feature comparison against OpenMM 8.x, acellera/acemd-engine, NVIDIA cuPotential, and JAX-MD.
status: final
date: '261211'
sources: 'src/prolix/knob_surface.py; src/prolix/openmm/config.py; src/prolix/openmm/context.py; src/prolix/openmm/converter.py; src/prolix/openmm/simulation.py; src/prolix/openmm/units.py; src/prolix/governance/redsox_adapter.py; src/prolix/governance/pending_knobs.py; src/prolix/api/ensemble_plan.py; src/prolix/api/bundle_md.py; src/prolix/api/observables.py; src/prolix/physics/nonbonded_config.py; src/prolix/physics/system.py; src/prolix/physics/settle.py; src/prolix/physics/fltflt_pallas.py; src/prolix/physics/pme.py; src/prolix/physics/prolate_splitting.py; src/prolix/physics/pallas_tile_pairs.py; src/prolix/physics/kups_adapter.py; src/prolix/ffi/nonbonded.py; src/prolix/ffi/spme.py; src/prolix/export.py; tests/test_redsox_openmm_knob_governance.py; tests/governance/test_knob_superset_parity.py; tests/test_import_architecture.py; tests/test_stablehlo_export_guardrails.py; tests/test_export_roundtrip.py; scripts/experiments/knob_parity_matrix.bth.toml; .bth/claims/knob-governance-matrix.claim.toml; docs/source/guides/knob_governance.md; redsox.toml; pyproject.toml; setup.py; .github/workflows/publish.yml; .praxia/docs/specs/261210_decoupled-rc-elec-water-h-tiles-4018.md; .praxia/docs/specs/261210_track-b4-multistream-cuda-overlap-4021.md; .praxia/docs/research/261210_acemd-engine-audit.md; docs/plans/2026-11-17-v36-cupotential-audit-and-roadmap.md'
---

# Specification 2 — Unified API Control Knobs, Fail-Closed Backend Dispatch, & Behavioral Validation

---

## 1. Unified API & `KnobSurface` Schema Contract

### 1.1 Architecture & Zero-Cycle Leaf Invariants

Prolix enforces a strict import-DAG layering (`tests/test_import_architecture.py`, `scripts/ci/import_graph.py`) with zero module-level `prolix.*` cycles and zero unallowlisted lazy imports:

- **Zero-`prolix`-dependency leaves**: `prolix.typing`, `prolix.constants`, `prolix.openmm.config`, `prolix.openmm.exceptions`, `prolix.openmm.units`, `prolix.physics.water_models`, `prolix.physics.electrostatic_methods`, `prolix.physics.constraint_projection`, `prolix.tiling.plan_types`, and FFI C-ABI shims (`prolix.ffi.nonbonded`, `prolix.ffi.spme`, plus planned `prolix.ffi.integrator` for `baoab_fltflt_cuda.cu`). FFI leaves MUST inspect `_in_export_context()` and raise cleanly when `backend="cuda_ffi"` is pinned inside `export_context()`, `jax.grad`, or `run_mode="trajectory"`.
- **One-dependency leaves**: `prolix.knob_surface` and `prolix.physics.step_base` may import **only** `prolix.typing` (under `TYPE_CHECKING` in `knob_surface.py:15-16`; enforced by `tests/governance/test_knob_superset_parity.py:216-250`). `knob_surface.py` MUST NOT import `_DefaultFloat` or any helper from `prolix.openmm.*`.
- **PEP 562 lazy boundary (`src/prolix/openmm/__init__.py`)**: `config`, `exceptions`, `ProlixOpenMMConfig`, `ProlixPlatform`, and `parse_platform_properties` load eagerly; `context`, `converter`, `simulation`, `units`, `ProlixContext`, `ProlixSimulation`, and `ProlixBatchSimulation` resolve lazily via `__getattr__` so `prolix.api.ensemble_plan` imports `prolix.openmm.converter` and `prolix.openmm.units` without circular imports.

### 1.2 `KnobSurface` Composite Schema (9 Sub-Surfaces, 92 Current Leaves + Cycle-2 Extensions)

`KnobSurface` (`src/prolix/knob_surface.py:180-250`) is a frozen `@dataclass` composing 9 frozen sub-surfaces (`SUB_SURFACE_TYPES`). Callers may access leaves hierarchically (`ks.nonbonded.cutoff_angstrom`), via flat delegation (`ks.cutoff_angstrom`), or via `to_flat_dict()` / `KnobSurface.from_flat_dict(...)`.

| Sub-Surface (`KnobSurface.<attr>`) | Class (`src/prolix/knob_surface.py`) | Current Leaves (Count) | Target Cycle-2 Additions & Default Fixes | Primary Lowering / Consumer Sites |
| :--- | :--- | :--- | :--- | :--- |
| `thermostat` | `ThermostatControls` (L21-31) | `integrator_method`, `temperature_k`, `gamma_inv_ps`, `timestep_fs`, `n_steps`, `save_interval`, `seed`, `cmm_frequency` (**8**) | — | `bundle_md`, `EnsemblePlan` (`cmm_frequency`, `settle_langevin`), `ProlixContext`, `ProlixBatchSimulation` |
| `barostat` | `BarostatControls` (L35-43) | `pressure_atm`, `barostat_method`, `barostat_interval`, `anisotropic`, `compressibility_inv_bar`, `tau_p_ps` (**6**) | Reclassify / fail-closed wire `compressibility_inv_bar`, `tau_p_ps`, and `anisotropic` (§3.3) | `bundle_md.lower_knob_surface` (raises `NotImplementedError` on `anisotropic=True`), `EnsemblePlan` (MC isotropic), `ProlixContext` |
| `nonbonded` | `NonbondedControls` (L47-66) | `nonbonded_method`, `cutoff_angstrom`, `switch_width_angstrom`, `ewald_error_tolerance`, `pme_alpha`, `pme_grid_dims`, `pme_order`, `dispersion_correction`, `reaction_field_dielectric`, `dsf_alpha`, `coulomb_constant`, `scale_14_lj`, `scale_14_elec`, `lj_combining_rule`, `exceptions_use_pbc`, `dispersion_follows_parameters`, `use_lj_pme` (**17**) | Add `cutoff_elec_angstrom: float \| None = None`, `skin_angstrom: float \| None = None`; unify defaults: `cutoff_angstrom: float \| None = None` (`None` inherits bundle/9.0 Å), `switch_width_angstrom: float = 0.0`, `pme_alpha: float \| None = None`, `lj_combining_rule: str \| None = None` | `bundle_md.physics_system_from_bundle`, `EnsemblePlan._build_morton_soa_runner`, `ProlixContext`, `ProlixBatchSimulation._build_knob_surface` |
| `implicit_solvent` | `ImplicitSolventControls` (L70-83) | `solvent_model`, `solvent_dielectric`, `solute_dielectric`, `obc_alpha`, `obc_beta`, `obc_gamma`, `surface_tension_kcal_mol_a2`, `probe_radius_angstrom`, `dielectric_offset_angstrom`, `salt_concentration_m`, `kappa_inv_angstrom` (**11**) | Forward all 11 parameters into `EnsemblePlan` GBSA tile path & `ProlixBatchSimulation._build_knob_surface` | `generalized_born.py`, `pallas_gbsa_tile.py`, `EnsemblePlan._run_single_inference`, `ProlixContext` |
| `constraints` | `ConstraintControls` (L87-97) | `constraint_mode`, `rigid_water`, `r_oh_angstrom`, `r_hh_angstrom`, `shake_tolerance`, `rattle_tolerance`, `max_shake_iterations`, `virtual_site_mode` (**8**) | Forward into `ProlixBatchSimulation._build_knob_surface` | `EnsemblePlan._extract_water_settle_params`, `converter.py` (`virtual_site_mode`, `_partition_constraints`), `ProlixContext` |
| `cosolvent` | `CosolventControls` (L101-110) | `cosolvent_entries`, `protein_radius_angstrom`, `cosolvent_placement_radius_angstrom`, `repulsive_eps_kcal`, `repulsive_r0_angstrom`, `repulsive_cutoff_angstrom`, `deduplicate_interaction_groups` (**7**) | Track `UNIMPLEMENTED_FAIL_CLOSED_KNOBS` for cosolvent-only runners (§3.3) | `cosolvent` packer / `PhysicsSystem` |
| `softcore_restraints` | `SoftcoreRestraintControls` (L114-125) | `lambda_schedule`, `softcore_alpha`, `softcore_exponent`, `soft_coulomb`, `restraint_selection`, `restraint_k_kcal_mol_a2`, `flat_bottom_radius_angstrom`, `per_stage_max_iterations`, `tolerance_kcal_mol_a` (**9**) | Wire active restraint/softcore fields in `tests/governance/test_knob_behavioral_sensitivity.py` | `softcore_minimizer.py`, `ProlixContext` |
| `cv_bias` | `CollectiveVariableBiasControls` (L129-141) | `cv_specs`, `bias_mode`, `umbrella_k`, `umbrella_center`, `smd_velocity`, `metad_height`, `metad_sigma`, `metad_bias_factor`, `metad_pace`, `plumed_min_beta_nm` (**10**) | — | `cv_bias` / enhanced sampling modules |
| `pallas` | `PallasControls` (L145-163) | `use_pallas`, `use_pallas_pme`, `gb_use_neighbor_list`, `precision`, `nonbonded_engine`, `pallas_interpret`, `nb_k_splits`, `tp_group`, `deterministic_forces`, `disable_pme_stream`, `custom_force_mode`, `custom_nonbonded_chunk_size`, `use_size_buckets`, `max_steps_per_scan`, `execution_mode`, `minimizer_backend` (**16**) | Add `backend: Literal["auto","cuda_ffi","pallas","jax"] = "auto"`, `accumulator_mode: Literal["auto","f32","fltflt","f64"] = "auto"`, `split_coulomb_only_tiles: bool = False`, `predictive_skin: bool = False`, `nl_update_every: int \| None = None` (`C2C-05`: `None` preserves `EnsemblePlan.run`'s `20` default!) | `EnsemblePlan.__init__` / `.run`, `ProlixContext`, `ProlixBatchSimulation`, `pallas_tile_pairs.py`, `settle.py` |

### 1.3 Cross-Frontend Entry-Point Contract

Every public entry point converges onto identical canonical parameter semantics without silent loss across wrappers:

1. **`ProlixOpenMMConfig` & `ProlixPlatform` (`src/prolix/openmm/config.py`)**:
   - Currently declares **44** typed, validated fields (`test_redsox_openmm_knob_governance.py:153-160`), canonical OpenMM PascalCase property keys (`_CANONICAL_NAMES`), and case/separator-insensitive aliases (`_EXTRA_ALIASES`, parsed via `parse_platform_properties`).
   - **Promote `use_pallas` & `use_pallas_pme` to `bool | None = None` (`C2C-01`)**: `config.py:92-93` currently defaults `use_pallas: bool = False` and `use_pallas_pme: bool = False`, which would immediately fail closed when `backend="cuda_ffi"` or `"pallas"` is pinned (`ProlixOpenMMConfig(backend="cuda_ffi")` / `ProlixPlatform` `{"Backend": "cuda_ffi"}`). Promote both to `bool | None = None` (matching `PallasControls`; `ProlixPlatform` parses `"none"` / `"auto"` -> `None`, `"true"` -> `True`, `"false"` -> `False`).
   - **Deprecate `_DefaultFloat`**: `DEFAULT_PME_GRID_SPACING = _DefaultFloat(1.0)` (`config.py:71`) already breaks under `ProlixPlatform` because `ProlixPlatform.__init__` (`config.py:685-693`) stringifies defaults to `"1.0"` and `_parse_float` parses back a plain `float(1.0)`, silently failing `isinstance(config.pme_grid_spacing, _DefaultFloat)` in `converter.py:1847`. Replace `_DefaultFloat` with `None` sentinels:
     - `pme_grid_spacing: float | None = None` (`None` -> use OpenMM-matched `compute_openmm_pme_params` grid dims; explicit `float` overrides grid spacing).
     - `lj_switch_width: float = 0.0` (matches `NonbondedControls.switch_width_angstrom = 0.0` and OpenMM default unswitched LJ).
     - `lj_combining_rule: LjCombiningRuleType | None = None` (`None` inherits `ConvertedOpenMMSystem.lj_combining_rule`; explicit `"lorentz_berthelot"` or `"geometric"` overrides or fails closed if incompatible).
   - **Exact Field Expansion (`44 -> 49` fields)**: Add **5** new fields: `cutoff_elec_angstrom: float | None = None`, `split_coulomb_only_tiles: bool = False`, `predictive_skin: bool = False`, `backend: BackendType = "auto"`, and `accumulator_mode: AccumulatorModeType = "auto"`. Keep existing `nl_skin: float = 2.0` (do **not** add a duplicate `skin_angstrom` field on `ProlixOpenMMConfig`; alias `nl_skin -> skin_angstrom` in `SUPERSET_ALIAS_MAP`). Keep `nl_update_every: int = 10` on `ProlixOpenMMConfig` for OpenMM, while `EnsemblePlan.run(..., nl_update_every=20)` preserves `20` unless `KnobSurface.pallas.nl_update_every` is explicitly non-`None` (`C2C-05`). Add `"ragged_tile_pairs"` to `NonbondedEngineType` (`config.py:46-53`) and forbid `"cuda_ffi"`/`"pallas"`/`"jax"` in `NonbondedEngineType`.

2. **`ProlixContext` & `ProlixSimulation` (`src/prolix/openmm/context.py`, `simulation.py`)**:
   - `from_openmm_system(omm_system, integrator, config, positions)` (`converter.py:1191-2491`) converts an OpenMM `System` + `Integrator` into `ConvertedOpenMMSystem` + `MolecularBundle`.
   - **`converter.py` `cutoff_elec` & `lj_switch_width` validation**:
     - Validate `0.0 < cutoff_elec <= cutoff_lj` and `nonbonded_method` eligibility inside `from_openmm_system` (`ProlixOpenMMConfig.__post_init__` cannot validate `cutoff_elec_angstrom <= cutoff_lj` alone because `cutoff_lj` lives on OpenMM `NonbondedForce`).
     - When `config.cutoff_elec_angstrom is not None` and `config.cutoff_elec_angstrom < nonbonded_cutoff`, check `f.getPMEParameters()` (`converter.py:1814-1839`): if the OpenMM `System` carries non-zero explicit `alpha` or `(nx, ny, nz)` calibrated for `cutoff_lj`, **fail closed (`ValueError`)** rather than silently mismatching direct vs reciprocal Ewald splitting (unless explicit `pme_alpha`/`pme_grid_dims` match the `cutoff_elec` calibration or an explicit override is requested).
     - In `converter.py:1625-1632`, default `lj_switch_width = 0.0` when `not f.getUseSwitchingFunction()`, unless `config.lj_switch_width > 0.0` was explicitly set by the caller (under `lj_pme`, always force `lj_switch_width = 0.0` and `use_dispersion_correction = False`).
   - **`ProlixContext` wiring fixes**:
     - Wire `ffi_spme_fused_f32` (`can_use_ffi_spme`) into `context.py:2873-2917` (and `#4021` `ffi_explicit_forces_fused_f32` when eligible) whenever `backend in ("auto", "cuda_ffi")`.
     - Propagate `self._config.accumulator_mode` (not only `f64_accumulators=(precision == "mixed")`) into all integrator calls (`context.py:2502-2507, 3384, 3469, 3552`).
     - Fix `context.py:5059-5063`: with `lj_combining_rule: LjCombiningRuleType | None = None`, inherit `self._converted_system.lj_combining_rule` only when `self._config.lj_combining_rule is None`; respect explicit `"lorentz_berthelot"` even when OpenMM `System` uses `"geometric"` (or raise if unsupported).
     - Fix `context.py:5109-5110`: never assign `self._nonbonded_engine = "pallas"` (invalid in `NonbondedEngineType`); assign `self._nonbonded_engine = "dense"` with `self._use_pallas = True` and `self._backend = "pallas"`.

3. **`ProlixBatchSimulation` (`src/prolix/openmm/simulation.py:2217-5266`)**:
   - `_build_knob_surface` (`simulation.py:2598-2652`) MUST populate all 9 relevant sub-surfaces from `self.config` + `cs0`:
     - `ThermostatControls` (`temperature_k`, `gamma_inv_ps`, `timestep_fs`, `cmm_frequency`, `seed`, `integrator_method`) — fixing the current omission.
     - `ConstraintControls` (`constraint_mode`, `rigid_water`, `virtual_site_mode`, tolerances).
     - `ImplicitSolventControls` when implicit solvent is active.
     - `NonbondedControls.cutoff_elec_angstrom = self.config.cutoff_elec_angstrom`, `skin_angstrom = self.config.nl_skin`, `switch_width_angstrom = eff_lj_switch_width`.
     - `PallasControls.disable_pme_stream = self.config.disable_pme_stream`, `backend = self.config.backend`, `accumulator_mode = self.config.accumulator_mode`, `split_coulomb_only_tiles = self.config.split_coulomb_only_tiles`, `predictive_skin = self.config.predictive_skin`, `nl_update_every = self.config.nl_update_every`.
   - `_per_replica_plans` (`simulation.py:3037-3054` for `need_morton and not self._boxes_match`): MUST forward `cmm_frequency=eff_cmm_freq`, `gb_use_neighbor_list=self.config.gb_use_neighbor_list`, `backend=self.config.backend`, and `accumulator_mode=self.config.accumulator_mode` into `plan_cls.from_bundle(...)` so diverging-box Morton runs do **not** silently default to `cmm_frequency=1` when `remove_com_motion=False` or `cmm_frequency=0/50`.
   - Validate `cutoff_elec_angstrom <= cutoff_lj` in `ProlixBatchSimulation.__init__` and forbid silent downgrade in `ProlixBatchSimulation.step()` (`L3080-3114`) whenever `nonbonded_engine != "auto"` or `backend != "auto"`.

4. **`EnsemblePlan` (`src/prolix/api/ensemble_plan.py`)**:
   - Entry points: `EnsemblePlan(bundles, ...)`, `EnsemblePlan.from_bundle(...)`, `EnsemblePlan.from_bundles(...)`, and `EnsemblePlan.from_openmm_systems(...)` (L3007-3203).
   - Add `backend: str | None = None` and `accumulator_mode: str | None = None` to `EnsemblePlan.__init__`, `from_bundle*`, and `EnsemblePlan.run(...)` (`L1050-1120, 3242-3476`).
   - Fix `EnsemblePlan.from_openmm_systems` (`L3149-3181`): unconditionally construct `eff_ks` from `first_conv` **and** `config` when `knob_surface is None` (removing the 6-flag gate), propagating `config.cmm_frequency` / `remove_com_motion`, `precision`, `backend`, `accumulator_mode`, `nonbonded_engine`, `deterministic_forces`, `disable_pme_stream`, `nl_skin`, and `cutoff_elec_angstrom`.
   - **Fix `cmm_frequency=1` chunk-boundary bug (`ensemble_plan.py:2184-2201`)**: Currently `_rm_cmm` executes **only once per outer `_chunk_body`** (`chunk_k = 20` steps, rising to `40` under `predictive_skin`), never inside `_inner_step`, silently violating `cmm_frequency=1` on 19/20 (or 39/40) steps. **Required fix**: when `cmm_freq > 0`, execute `_rm_cmm` inside `_inner_step` whenever `(step_next // cmm_freq) > (step_i // cmm_freq)` (or cap `k_cur <= cmm_freq` when `cmm_freq == 1` only if fused into `post_soa`), guaranteeing $\|P_{\text{COM}}(t)\| < 10^{-6}$ at **every** requested cadence step.

5. **`prolix.export` (`src/prolix/export.py`, `src/prolix/physics/system.py`)**:
   - `make_energy_fn_pure(displacement_fn, physics_system, cutoff_distance=9.0, ...)` (`system.py:470-739`) returns `(DifferentiableParams, total_energy_pure_impl)` with explicit force-field parameter arrays (`charges`, `sigmas`, `epsilons`, `radii`, `scaled_radii`, `bond_*`, `angle_*`, `dihedral_*`, `improper_*`, `urey_*`, `exception_*`, `cmap_*`, `pme_alpha`, `box_size`).
   - `export_energy_fn` (`export.py:125-156`) and `export_langevin_step` (`export.py:159-200`) lower inside `with export_context():`, guaranteeing `in_export_context() == True` routes to pure JAX with zero Triton/Pallas/CUDA FFI `custom_call` targets (`WASM_ARTIFACT_MAX_BYTES = 50 MiB`). Update `tests/test_export_roundtrip.py:64-67` (which still asserts `export_langevin_step` raises `NotImplementedError`) to validate `export_langevin_step` roundtrip lowering.
   - **Required `make_energy_fn_pure` parity & differentiability fixes (`AK-03`)**:
     1. Replace truncated `COULOMB_CONSTANT = 332.0637` (`system.py:527`) with `prolix.constants.COULOMB_CONSTANT` (`332.06371329919216`).
     2. Wire `params.pme_alpha` consistently into `pallas_morton_tile_pairs_energy` / `chunked_coulomb_energy_nl` / `chunked_coulomb_energy` / `pme.spme_energy_with_forces` (`L680-700`) — today `system.py` closes over `float(pme_alpha)` there and reads `params.pme_alpha` only in `spme_background_energy` (`L701`)!
     3. Propagate `_lj_sw` into `chunked_lj_energy` when `neighbor is None` (`L690`), support `cutoff_elec: float | None = None`, `lj_combining_rule`, `use_dispersion_correction`, configurable `pme_order in (3, 4)` (instead of hardcoded `4` at `L699`), `reaction_field`, `prolate_p1`, `lj_pme`, and `exceptions_use_pbc` (`tests/governance/test_knob_behavioral_sensitivity.py` narrows `Export` assertions to supported modes until landed).
   - **Required `pallas_tile_pairs.py` VJP & `in_export_context()` fixes (`AK-03`)**:
     1. Shift `nondiff_argnums` on `_pallas_bonded_and_tile_pairs_energy_diff` (`pallas_tile_pairs.py:4752`) from `tuple(range(15, 44))` to `tuple(range(15, 45))` when adding `cutoff_elec` (plus thread `cutoff_elec` and `pair_chunk_mask` into `_fwd`/`_bwd` at `L5066-5098`, `pallas_tile_pairs_param_grads` at `L4282-4341`, and `pallas_morton_tile_pairs_forces` AD branch at `L5550-5621`) so `jax.grad` wrt coordinates/charges/box integrates electrostatics strictly out to `cutoff_elec`, not `cutoff_lj`.
     2. Fix the `in_export_context()` `else:` branch in `pallas_build_morton_tile_pairs_gpu` (`L2015-2031`) so `pair_chunk_mask` supports decoupled `(cutoff_lj, cutoff_elec)` and sets `CHUNK_MASK_HAS_LJ` identically to the GPU Triton builder.

### 1.4 Unit-System Boundaries

All internal physics kernels run in **AKMA** units (`src/prolix/openmm/units.py`, `src/prolix/physics/kups_adapter.py`, `src/prolix/api/observables.py`):

| Quantity | Prolix Internal (AKMA) | `EnsemblePlan.run` Public API | `prolix.openmm` (`openmm.unit`) | `kups_adapter` (kUPS) | Exact Conversion to AKMA |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Length** | `Å` | `Å` (`cutoff`, `skin`, `box`) | `nm` | `Å` | `nm × 10.0 → Å` (`NM_TO_ANGSTROM = 10.0`) |
| **Time** | `τ_AKMA` (`48.88821291839 fs`) | `fs` (`dt_unit="fs"` default) or `akma` | `ps` | `τ_kUPS` (`≈ 10.18050571 fs`) | `ps × (1000 / 48.88821291839) → τ_AKMA`; `fs / 48.88821291839 → τ_AKMA` |
| **Energy** | `kcal/mol` | `kcal/mol` (`kT`) | `kJ/mol` | `eV` | `kJ/mol / 4.184 → kcal/mol`; `eV × 23.060549 → kcal/mol` |
| **Force** | `kcal/(mol·Å)` | `kcal/(mol·Å)` | `kJ/(mol·nm)` | `eV/Å` | `kJ/(mol·nm) / 41.84 → kcal/(mol·Å)`; `eV/Å × 23.060549` |
| **Velocity** | `Å / τ_AKMA` | `Å / τ_AKMA` (in `NVTLangevinState`) | `nm / ps` | `Å / τ_kUPS` | `(nm/ps) × 0.4888821291839 → Å/τ_AKMA` |
| **Pressure** | `kcal/(mol·Å³)` | `atm` (`pressure_atm` / `target_pressure`) | `bar` | — | **Target fix (`AK-10`)**: unify `BAR_PER_AKMA_PRESSURE` (`units.py:104`, currently `69477.0`, `0.65 ppm` off) and `KCAL_MOL_PER_A3_TO_BAR` (`observables.py:18`) to exact CODATA **`69476.95457`**; `1 atm = 1.01325 bar` |
| **Friction ($\gamma$)** | `τ_AKMA⁻¹` | `ps⁻¹` (`gamma`) | `ps⁻¹` | `τ_kUPS⁻¹` | `ps⁻¹ × 0.04888821291839 → τ_AKMA⁻¹` (`gamma_ps_to_akma`) |
| **Bond $k$** | `kcal/(mol·Å²)` (`½k(r-r₀)²`) | `kcal/(mol·Å²)` | `kJ/(mol·nm²)` | `eV/Å²` | `k_omm / 418.4 → k_akma` (`BOND_K_OMM_TO_AKMA`) |
| **Angle $k$** | `kcal/(mol·rad²)` (`½k(θ-θ₀)²`) | `kcal/(mol·rad²)` | `kJ/(mol·rad²)` | — | `k_omm / 4.184 → k_akma` (`ANGLE_K_OMM_TO_AKMA`) |
| **Torsion $k$** | `kcal/mol` (`k(1+cos(nφ-φ₀))`) | `kcal/mol` | `kJ/mol` | — | `k_omm / 4.184 → k_akma` (`TORSION_K_OMM_TO_AKMA`) |
| **Improper $k$** | `kcal/mol` (`k(ψ-ψ₀)²`) | `kcal/mol` | `kJ/(mol·rad²)` (`½k(ψ-ψ₀)²`) | — | **`0.5 * k_omm / 4.184`** (`IMPROPER_K_OMM_TO_AKMA = 0.5 / 4.184`, `units.py:125-130`) |
| **PME $\alpha$** | `Å⁻¹` | `Å⁻¹` | `nm⁻¹` | — | `alpha_nm / 10.0 → Å⁻¹` (`converter.py:1821`) |
| **ACE SASA $\sigma_{\text{np}}$** | `kcal/(mol·Å²)` (`0.0054`) | `kcal/(mol·Å²)` | `kJ/(mol·nm²)` (`2.25936`) | — | `sa_kj_nm2 / 418.4 → kcal/(mol·Å²)` (`converter.py:1954-1956`) |
| **Coulomb $k_e$** | `332.06371329919216` `kcal·Å/(mol·e²)` | Same (`prolix.constants.COULOMB_CONSTANT`) | OpenMM `ONE_4PI_EPS0` | `14.399645... eV·Å/e²` | Exact match across direct-space, reciprocal-space, and `make_energy_fn_pure` |

---

## 2. Configurable Cutoffs, Precision, & Fail-Closed Backend Controls

### 2.1 Configurable `cutoff_lj` & Decoupled `cutoff_elec`

Building on `.praxia/docs/specs/261210_decoupled-rc-elec-water-h-tiles-4018.md`, Prolix exposes two distinct cutoffs with strict physical validity enforcement and **zero `_DefaultFloat` usage**:

1. **Canonical Fields**:
   - `cutoff_lj`: resolved default **`9.0 Å`** (`cutoff_lj: float | None = 9.0` on public energy builders; `NonbondedControls.cutoff_angstrom: float | None = None` where `None` inherits `bundle.cutoff_distance` or `9.0 Å`, while any explicit float e.g. `9.0` overrides `bundle.cutoff_distance` cleanly without `_DefaultFloat`; OpenMM `NonbondedForce.getCutoffDistance() * 10.0`). Never silently truncate `9.0 -> 8.4 Å`.
   - `cutoff_elec`: governed by `NonbondedControls.cutoff_elec_angstrom: float | None = None`, `NeighborListConfig.cutoff_elec: float | None = None`, and `ProlixOpenMMConfig.cutoff_elec_angstrom: float | None = None` (`CutoffElecAngstrom`). When `None`, `cutoff_elec` inherits `cutoff_lj`.

2. **Exact-Hamiltonian Validation Matrix (`lower_knob_surface`, `converter.from_openmm_system`, `EnsemblePlan`, `ProlixContext`, `ProlixBatchSimulation`)**:

| `nonbonded_method` | `cutoff_elec is None` or `cutoff_elec == cutoff_lj` | `0 < cutoff_elec < cutoff_lj` | `cutoff_elec > cutoff_lj` or `cutoff_elec <= 0` or non-finite |
| :--- | :--- | :--- | :--- |
| `"pme"` / `"spme"` | Permitted (`α`, `grid_dims` from `cutoff_lj`) | **Permitted** — auto-recalibrates `α` & 5-smooth `K` from `cutoff_elec` via `compute_openmm_pme_params(box, cutoff=cutoff_elec, ewald_error_tolerance=tol)` unless user explicitly set non-`None` `pme_alpha` or `pme_grid_dims` | **Fail-closed `ValueError`** |
| `"prolate_pme"` / `"prolate"` | Permitted (`r_c = cutoff_lj`) | **Permitted** — parameterizes `prolate_p1_influence_function`, `prolate_p1_self_energy_coeff`, `prolate_p1_dc_coeff`, direct Horner $P_1(1 - r^2/r_{c,\text{elec}}^2)$, and `compute_prolate_p1_grid_dims(..., r_c=cutoff_elec)` | **Fail-closed `ValueError`** |
| `"lj_pme"` / `"ljpme"` | Permitted | **Permitted** for electrostatic split (`α_elec`, `K_elec` on `cutoff_elec`); dispersion `resolve_ljpme_parameters` & direct `g_6` stay strictly on **`cutoff_lj`** | **Fail-closed `ValueError`** |
| `"bcc"` *(Debt `#4019` when enabled)* | Permitted | **Permitted** — BCC mesh & splitting recalibrated on `cutoff_elec` | **Fail-closed `ValueError`** |
| `"cutoff"` / `"cutoff_nonperiodic"` / `"no_cutoff"` / `"coulomb"` | Permitted | **Fail-closed `ValueError`**: unsplit Coulomb truncation at `cutoff_elec < cutoff_lj` alters the Hamiltonian | **Fail-closed `ValueError`** |
| `"reaction_field"` / `"rf"` / `"cutoff_periodic"` / `"dsf"` | Permitted | **Fail-closed `ValueError`**: Reaction Field ($k_{\text{rf}}, c_{\text{rf}}$) and DSF have no exact reciprocal compensation when $r_{c,\text{elec}} \neq r_{c,\text{LJ}}$ | **Fail-closed `ValueError`** |

3. **Reconciled SPME & Prolate $\alpha$ / Grid Calibration Math (`PB-03`)**:
   - **`compute_openmm_pme_params` (`src/prolix/physics/pme.py:334-362`)**: computes $\alpha = \sqrt{-\ln(2\varepsilon_{\text{tol}})} / r_{c,\text{elec}}$ and $K_d = \operatorname{snap\_fft\_dim}(\lceil 2\alpha L_d / (3\varepsilon_{\text{tol}}^{1/5})\rceil)$.
     - At $\varepsilon_{\text{tol}} = 5\times 10^{-4}$ ($\sqrt{-\ln(10^{-3})} \approx 2.62826$), `dhfr_24k` ($L = 62.23\text{ Å}$) yields **`α = 0.2920 Å⁻¹`** (`60³`) at `9.0 Å`, **`0.4044 Å⁻¹` (`80³`, `raw_k=77`)** at `6.5 Å`, and **`0.4380 Å⁻¹` (`90³`, `raw_k=84`)** at `6.0 Å` (correcting `#4018` §2.2's uncalibrated `0.2810 -> 0.4215 Å⁻¹` table!). Note (`C2C-06`): any co-tuned `(6.5 Å, 64³/72³)` or `(6.0 Å, 80³)` regime in Spec 3 §2.2 uses `Prolate P=1` (`72³`), explicit `pme_grid_dims`, or relaxed `ewald_error_tolerance`, **not** automatic `compute_openmm_pme_params(tol=5e-4)`.
   - **`compute_prolate_p1_grid_dims` (`src/prolix/physics/prolate_splitting.py:1105-1135`)**: uses $k_{\max} = \text{PROLATE\_C1} / r_{c,\text{elec}} = 10.75 / r_{c,\text{elec}}$ and $K_d = \operatorname{snap\_fft\_dim}(\lceil \text{oversample} \cdot k_{\max} L_d / \pi \rceil)$.
     - With 2x B-spline oversampling (`oversample=2.0`) on `dhfr_24k`, $r_{c,\text{elec}} = 6.0\text{ Å}$ requires **$72^3$** (`snap_fft_dim(71) = 72`), NOT `54³` (`7a_ord3_54` violates 2x Prolate Nyquist and incurs `2.656e-3` force relative L2 error, which belongs to Tier A1 coarse discretization checks rather than Tier A0 `<= 5e-4` SPME parity!).
   - **Mandatory `EnsemblePlan` wiring & `nl_update_every` precedence (`ensemble_plan.py:1593, 3256`)**: `_build_morton_soa_runner` currently calls `compute_pme_grid_dims(box_for_gd, mean(box)/64)` instead of `compute_openmm_pme_params` (SPME) or `compute_prolate_p1_grid_dims` (Prolate P=1); wire both helpers whenever `pme_grid_dims is None`. For `nl_update_every` (`C2C-05`), resolve explicit `EnsemblePlan.run(nl_update_every=...)` if passed, else `ks.pallas.nl_update_every` if not `None`, else `20` (preserving `EnsemblePlan`'s default rebuild horizon when `KnobSurface()` is used).
   - **Sentinel fix (`AK-04`)**: Change `NonbondedControls.pme_alpha: float | None = None` (`None` -> derive from `ewald_error_tolerance` and `cutoff_elec`; removing the brittle `abs(alpha - 0.34) < 1e-9` heuristic in `bundle_md.py:1260` without violating leaf purity).

4. **Non-Negotiable LJ Preservation Invariant**:
   - `lj_dispersion_tail_energy`, `_compute_morton_npt_vol_constants` `c_tail`, `lj_switch_width` quintic switching ($[r_{c,\text{LJ}} - w_{\text{sw}}, r_{c,\text{LJ}})$), and `lj_pme` MUST receive **`cutoff_lj`**, never `cutoff_elec`.
   - Exclusions with `include_pme_excl_erf=True` MUST evaluate $-\operatorname{erf}(\alpha r)/r$ across all excluded/1-4 pairs bounded by `r2 < cut_lj_sq`.

### 2.2 Cutoff Flow Audit (`NonbondedForce` / `OPENMM_NONBONDED_CUTOFF` / `cutoff_angstrom`)

Inspection confirms **`OPENMM_NONBONDED_CUTOFF` does not exist in `src/prolix/`** (benchmarks define module constants like `NONBONDED_CUTOFF` or `REGRESSION_EXPLICIT_PME["cutoff_angstrom"]`). Currently, cutoff flows through two separate channels with **three concrete seams to fix**:

1. **OpenMM `NonbondedForce` -> `converter.py` (`L1590-1618`) -> `ConvertedOpenMMSystem` / `MolecularBundle`**:
   - `f.getCutoffDistance().value_in_unit(unit.nanometer) * NM_TO_ANGSTROM` populates `bundle.cutoff_distance` and `ConvertedOpenMMSystem.nonbonded_cutoff`; `ProlixContext` reads `self._converted_system.nonbonded_cutoff` (`context.py:6237`).
2. **Seam Bug #1 (`EnsemblePlan._build_morton_soa_runner`, `ensemble_plan.py:1388-1398`)**:
   - Reads `float(ks_nb.cutoff_angstrom)` **only if `abs(ks_nb.cutoff_angstrom - 9.0) > 1e-12`**, otherwise `_cached_bundle_cutoff(bundles[0], 9.0)` wins! Explicitly passing `cutoff_angstrom=9.0` against a `10.0 Å` bundle is silently ignored. **Fix**: set `NonbondedControls.cutoff_angstrom: float | None = None`; use `float(ks_nb.cutoff_angstrom)` whenever `ks_nb is not None and ks_nb.cutoff_angstrom is not None`, else `_cached_bundle_cutoff(bundles[0], 9.0)`.
3. **Seam Bug #2 (`EnsemblePlan.run`, `ensemble_plan.py:3396`)**:
   - Passes `cutoff0 = _cached_bundle_cutoff(self.bundles[0], 9.0)` into `resolve_nonbonded_config(...)` ignoring `self.knob_surface.nonbonded.cutoff_angstrom`. **Fix**: apply the identical `ks_nb.cutoff_angstrom is not None` precedence rule.
4. **Seam Bug #3 (`EnsemblePlan.from_openmm_systems`, `ensemble_plan.py:3150-3181`)**:
   - Skips creating `eff_ks` when standard `PME` is used. **Fix**: always materialize `eff_ks` from `first_conv` + `config`.

### 2.3 `lj_switch_width`, `use_dispersion_correction`, `precision`, & `accumulator_mode`

#### `lj_switch_width` & `use_dispersion_correction` (`AK-02`)
- **Current default conflict & drop bug**:
  - `NonbondedControls.switch_width_angstrom` (`knob_surface.py:52`) defaults to **`1.0`**, `ProlixOpenMMConfig.lj_switch_width` (`config.py:106`) defaults to **`1.5`**, whereas `converter.py:1625-1632` defaults to **`0.0`** (`getUseSwitchingFunction() == False`) and `energy_fn_from_bundle` defaults to `0.0`.
  - Worse, `bundle_md.py:764,1201` silently applies `1.0 Å` LJ switching whenever default `KnobSurface()` is used on an unswitched bundle, while `EnsemblePlan._build_morton_soa_runner` (`ensemble_plan.py:1406`) calls `lj_switch_width_from_config(nb_cfg)`, silently dropping both `ks_nb.switch_width_angstrom` and `bundle.lj_switch_width`.
- **Unified fix**:
  - Set BOTH `NonbondedControls.switch_width_angstrom: float = 0.0` and `ProlixOpenMMConfig.lj_switch_width: float = 0.0`.
  - Unify precedence in `bundle_md.py`, `converter.py`, `ProlixContext`, and `EnsemblePlan._build_morton_soa_runner`:
    `NeighborListConfig.switch_width` (if non-zero / explicitly set) `>` `NonbondedControls.switch_width_angstrom` (if `> 0.0`) `>` `bundle.lj_switch_width` `>` `0.0`. Validate `0.0 <= lj_switch_width < cutoff_lj` (`ValueError` otherwise).
  - Under `nonbonded_method == "lj_pme"`, force `lj_switch_width = 0.0` and `use_dispersion_correction = False` (`converter.py:1621-1623`, `bundle_md.py:1251,1271`, `ensemble_plan.py:1560-1561`). Elsewhere, `use_dispersion_correction` AND-combines `ProlixOpenMMConfig.use_dispersion_correction` and `NonbondedForce.getUseDispersionCorrection()`.

#### `precision` + `accumulator_mode` (`AK-01` & `#383`)
Promote `accumulator_mode` onto `PallasControls`, `ProlixOpenMMConfig`, `EnsemblePlan`, `ProlixContext`, and `ProlixBatchSimulation`:

| `precision` | `accumulator_mode` | External State / Mass Dtype | Force / SPME Kernel Dtype | BAOAB / SETTLE / RATTLE Internal Accumulator | `jax_enable_x64` Required | Allowed Backends & Fail-Closed Guard |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| `"single"` | `"auto"` or `"f32"` | `float32` | `float32` | `float32` | No | `auto`, `cuda_ffi`, `pallas`, `jax` |
| `"single"` | `"fltflt"` | — | — | — | — | **Fail-closed `ValueError`** unless/until SoA `(positions_lo, momentum_lo)` carry buffers are wired (`settle.py:4951-4965, 6184-6195` currently cast `ff_to_f32` when `soa_plan is not None` and `orig_dtype == float32`, truncating all 24 `lo` compensation bits at every step boundary!). Use `precision="mixed", accumulator_mode="fltflt"`. |
| `"mixed"` | `"auto"` or `"f64"` | `float64` | `float32` (pre-cast) | `float64` | **Yes** | `auto`, `cuda_ffi`, `pallas`, `jax` |
| `"mixed"` | `"fltflt"` | `float64` (`ff_from_float64` carrier) | `float32` (pre-cast) | `(hi, lo)` `FltFlt` (`rn.f32` PTX / Dekker) | **Yes** | `auto`, `pallas`, `jax` *(fail-closed `ValueError` if `cuda_ffi` pinned until `baoab_fltflt_cuda.cu` lands)* |
| `"double"` | `"auto"` or `"f64"` | `float64` | `float64` | `float64` | **Yes** | `auto` (resolves to `jax`), `jax` *(**fail-closed `ValueError`** if `cuda_ffi`, `pallas`, `morton_tile_pairs`, or `gbsa_tile` pinned)* |
| `"single"` | `"f64"` | — | — | — | — | **Fail-closed `ValueError`** (`float32` external state cannot carry `f64` precision; use `precision="mixed"`) |
| `"double"` | `"f32"` / `"fltflt"` | — | — | — | — | **Fail-closed `ValueError`** (contradictory precision downgrade) |

- **`PROLIX_BAOAB_ACCUMULATOR` precedence fix (`settle.py:2944-2958`)**: Currently `_resolve_baoab_accumulator_mode` only reads `PROLIX_BAOAB_ACCUMULATOR` when `mode_raw is None`, so passing `accumulator_mode="auto"` skips the env var and resolves to `(False, False)` at `L2957`. **Fix**: consult `PROLIX_BAOAB_ACCUMULATOR` when `mode_raw in (None, "", "auto")`, while explicit `"f32"` / `"fltflt"` / `"f64"` on `KnobSurface` / `ProlixOpenMMConfig` overrides the env var.

### 2.4 Explicit Engine Selection (`backend` & `nonbonded_engine`) & Fail-Closed Contract

Standardize two **orthogonal** axes across `KnobSurface`, `ProlixOpenMMConfig`, `EnsemblePlan`, `ProlixContext`, `ProlixBatchSimulation`, and all three specs (`AK-05`, `#383`):

1. **`backend: Literal["auto", "cuda_ffi", "pallas", "jax"] = "auto"`**: selects the kernel execution tier.
2. **`nonbonded_engine: Literal["auto", "morton_tile_pairs", "ragged_tile_pairs", "neighbor_list", "gbsa_tile", "flash", "dense"] = "auto"`**: selects the algorithmic nonbonded structure (`"cuda_ffi"`, `"pallas"`, and `"jax"` MUST be rejected with `ValueError` if passed to `nonbonded_engine`, never silently aliased or written to `self._nonbonded_engine`).

#### Fail-Closed Dispatch Matrix (Never Silent Downgrade!)

| Pinned Setting | Mandatory Preconditions | Behavior on Unmet Precondition / Missing Feature |
| :--- | :--- | :--- |
| `backend="auto"` | — | Selects fastest valid path: `cuda_ffi` -> `pallas` -> `jax` (forces `jax` inside `export_context()`). |
| `backend="cuda_ffi"` | Linux + CUDA GPU + `_prolix_ffi_cuda*.so` loads cleanly + `not in_export_context()` + `not inside_jax_grad_or_vjp` + `run_mode != "trajectory"` + `use_pallas is not False` + `precision in ("single", "mixed")` + `accumulator_mode != "fltflt"` + orthorhombic PBC + `unit_lam=True` + `has_ljpme=False` + `lj_switch_width == 0.0` + `deterministic_forces=False` + `pme_order in (3, 4)` + `nonbonded_engine in ("auto", "morton_tile_pairs")` | **MUST raise `RuntimeError` or `ValueError` immediately!** Never emit `RuntimeWarning` and fall back to Pallas (`ffi/nonbonded.py:143`, `ffi/spme.py:135` may warn-and-fallback **only** when `backend == "auto"`). Also note `PP-05`: PyPI wheels built on CPU `ubuntu-latest` (`setup.py:109`, `.github/workflows/publish.yml:30` Python `3.12` vs `>=3.13`) ship without `_prolix_ffi_cuda*.so` — when `backend="cuda_ffi"` on such an install, raise an actionable `RuntimeError` rather than falling back! |
| `backend="pallas"` | `not in_export_context()` + `use_pallas is not False` + (`jax.default_backend() == "gpu"` or `pallas_interpret=True`) + `precision in ("single", "mixed")` + compatible `nonbonded_engine` (`auto`, `morton_tile_pairs`, `ragged_tile_pairs`, `neighbor_list`, `gbsa_tile`) | **MUST raise `ValueError` / `NotImplementedError`** if `precision == "double"`, `use_pallas=False` conflict, `in_export_context()`, `nonbonded_engine in ("flash", "dense")`, or on CPU without `pallas_interpret=True`. |
| `backend="jax"` | Any (`cpu`/`gpu`/`export_context()`), provided `use_pallas is not True` and `use_pallas_pme is not True` | Disables CUDA FFI & Pallas/Triton; raises `ValueError` on conflicting `use_pallas=True` or `nonbonded_engine="ragged_tile_pairs"` if pure-JAX ragged fallback is absent; otherwise uses pure-JAX kernels. |
| `nonbonded_engine="morton_tile_pairs"` | `has_pbc=True`, `has_implicit_solvent=False`, `has_finite_cutoff=True`, `precision != "double"`, `not has_real_cosolvents`, `run_mode="inference"` (in `EnsemblePlan`), supported combining rule / barostat / exclusions | **MUST raise `ValueError` / `NotImplementedError`** if any condition fails (fixing silent fallbacks in `ProlixBatchSimulation.step`, `ProlixContext`, and `EnsemblePlan._run_single_inference`). |
| `nonbonded_engine="ragged_tile_pairs"` | Heterogeneous/ragged batch in `EnsemblePlan`, `has_pbc=True`, `has_implicit_solvent=False`, `precision != "double"`, `backend != "cuda_ffi"` | **MUST raise `ValueError`** if conditions unmet. |
| `nonbonded_engine="gbsa_tile"` | `has_implicit_solvent=True`, `has_pbc=False`, `not is_triclinic`, `precision != "double"`, `n_atoms <= 8192` | **MUST raise `ValueError`** if periodic, triclinic, `precision == "double"`, or explicit solvent. |
| `nonbonded_engine="flash"` | `has_pbc=True`, `has_implicit_solvent=False`, `not use_neighbor_list`, `backend in ("auto", "jax")` | Raises `ValueError` in `force_fn_from_bundle` (`bundle_md.py:1119-1133`), `ProlixContext`, and `ProlixBatchSimulation`. |

**Existing Silent-Downgrade Bugs Exposed by Audit (Must Remediate)**:
1. `src/prolix/openmm/simulation.py:3080-3114` (`ProlixBatchSimulation.step`): `try: self.plan.run(...) except ValueError: self.plan.run(..., use_neighbor_list=False, use_flash_forces=...)` silently downgrades pinned `morton_tile_pairs` / `neighbor_list` to `flash`! Fix: catch `ValueError` **only** when `nonbonded_engine == "auto"` and `backend == "auto"`.
2. `src/prolix/openmm/context.py:5944-6037` (`_can_use_morton_obs`, `_can_use_morton_step_runner`, `_can_use_gbsa_step_runner`): silently fall back to dense/host-NL when pinned `nonbonded_engine` cannot run. Fix: validate pinned `backend` and `nonbonded_engine` in `ProlixContext.__init__` / `step`.
3. `src/prolix/api/ensemble_plan.py:1167-1262, 5121-5148`: `_run_single_inference` silently falls back from `morton_tile_pairs` / `ragged_tile_pairs` when `xtc_path` is set, `precision == "double"`, `has_real_cosolvents=True`, or `in_export_context()`. Fix: raise `ValueError` whenever a pinned engine/backend fails eligibility.
4. `src/prolix/ffi/nonbonded.py:141-148` & `src/prolix/ffi/spme.py:133-140`: warn and fall back to Pallas on `.so` load failure; MUST raise `RuntimeError` when `backend == "cuda_ffi"`.

---

## 3. Closing the U1 AST-Reachability Blind Spot (`redsox` U1 vs Behavioral Proof)

### 3.1 Root Causes of the U1/U5 Blind Spot

Static AST reachability (`check_prolix_reachability`, `redsox_adapter.py:518-618`) and superset parity (`check_superset`, `L387-461`) currently report **0 missing knobs** (U5) and **100% reachability** (U1), with `PENDING_EPIC_KNOBS == frozenset()`. Inspection reveals **four structural blind spots**:

1. **Blind Spot 1 — `bundle_md.lower_knob_surface` Acts as an AST Sink (`src/prolix/api/bundle_md.py:1163-1360`)**:
   Reading every `KnobSurface` leaf into a dict inside `lower_knob_surface` (in `DEFAULT_CONSUMER_PATHS`) satisfies `ast.Attribute` `Load` for all 92 leaves even when downstream ignores most dict keys.
2. **Blind Spot 2 — Attribute-Store Sink in `ProlixContext.__init__` (`src/prolix/openmm/context.py:5024-5074`)**:
   Copying `self._disable_pme_stream`, `self._device_index`, or `self._nb_k_splits` onto `self` passes U1 for `ProlixOpenMMConfig` even when never consumed downstream.
3. **Blind Spot 3 — Semantic & Unit Collapses in `SUPERSET_ALIAS_MAP` (`redsox_adapter.py:82-300`, mirrored in `redsox.toml:104-311`)**:
   Distinct concepts and inverted/wrong-unit OpenMM keys are mapped onto unrelated `KnobSurface` leaves.
4. **Blind Spot 4 — Partially Wired Consumers**:
   Knobs wired on one path (`ProlixContext` / `generalized_born.py`) are silently dropped on `EnsemblePlan._run_single_inference`, `EnsemblePlan._build_morton_soa_runner`, or `pallas_kernels.py`.

### 3.2 Complete Audit of Collapsed Aliases & Unwired/Dead Leaves

#### A. Many-to-One & Semantically Broken `SUPERSET_ALIAS_MAP` Entries (`src/prolix/governance/redsox_adapter.py`)

| Canonical `KnobSurface` Leaf | Mis-Mapped / Collapsed Keys in `SUPERSET_ALIAS_MAP` | Real Semantic / Unit Bug | Remediation |
| :--- | :--- | :--- | :--- |
| `switch_width_angstrom` | `switching_distance`, `switching_distance_nm`, `switch_distance_angstrom`, `use_switching_function` (`L135-137, 261`) | **Critical unit/formula bug (`AK-08`)**: OpenMM switching *distance* is $r_{\text{sw}}$ (e.g., `8.0 Å`), whereas Prolix switching *width* is $w_{\text{sw}} = r_c - r_{\text{sw}}$ (e.g., `1.0 Å`). | Remove distance->width aliases or introduce explicit `switching_distance` translation in converter/redsox (`w_sw = max(r_c - r_sw, 0.0)`), keeping `SUPERSET_ALIAS_MAP` semantically accurate. |
| `r_oh_angstrom` / `r_hh_angstrom` / `coulomb_constant` | `k_bond -> r_oh_angstrom`, `theta_HOH`, `k_angle -> r_hh_angstrom`, `charge_O`, `charge_H -> coulomb_constant` (`L186-192`) | **Bogus water-model collapses (`AK-08`)**: Force constants, water bond angles, and partial charges have nothing to do with bond lengths or Coulomb's constant! | Remap `theta_HOH` -> `r_hh_angstrom` ONLY via derived geometry check or document water force-field template params (`k_bond`, `k_angle`, `charge_O`, `charge_H`, `sigma_O`, `epsilon_O`) as model template fields / `DOCUMENTED_INERT_KNOBS` instead of bogus aliases. |
| `cutoff_angstrom` | `skin`, `nl_skin`, `capacity_multiplier`, `nl_capacity_multiplier`, `sigma_O`, `epsilon_O` (`L156-157, 189-190, 262-263`) | NL skin & capacity multiplier are distinct from `cutoff_angstrom`. | Add `NonbondedControls.skin_angstrom` (`#4018`) & alias `skin`/`nl_skin` -> `skin_angstrom`; classify `capacity_multiplier` in `DOCUMENTED_INERT_KNOBS` if unused on Morton SoA; remove `sigma_O`/`epsilon_O`. |
| `nonbonded_method` | `engine`, `use_pbc`, `has_pbc`, `box`, `neighbor_list`, `use_neighbor_list`, `nl_update_every`, `neighbor_update_interval_fs`, `fire_neighbor_update_interval`, `disable_cell_list`, `flash_tile_size`, `flash_remat`, `forcefield`, `nonbonded` (`L126-129, 151-160, 201, 249`) | Collapses engine selection (`engine`, `use_neighbor_list`, `flash_*`) and rebuild cadence (`nl_update_every`) onto electrostatic method. | Map `engine` -> `nonbonded_engine`; promote `nl_update_every` onto `PallasControls` and alias `neighbor_update_interval_fs` -> `nl_update_every`; map engine flags to `nonbonded_engine`. |
| `integrator_method` | `integrator`, `thermostat`, `ensemble`, `chain_length`, `chain_steps`, `n_nhc_chains`, `physics`, `integrator_scheme`, `thermostat_override`, `num_mts`, `num_yoshida_suzuki` (`L84-86, 103-105, 248, 254-255, 285-286`) | Nose-Hoover chain counts (`chain_length`, `num_mts`, `num_yoshida_suzuki`) are ignored (`integrator_method` is only a string). | Expose explicit NHC sub-knobs or fail closed (`NotImplementedError`) if non-default NHC chain counts are passed. |
| `constraint_mode` | `remove_cm_motion`, `remove_linear_com_momentum`, `hydrogen_mass_repartition`, `hydrogen_mass_amu`, `target_h_mass`, `min_heavy_mass`, `hmr`, `enabled`, `solute_constraint_mode`, `hydrogen_mass` (`L178-180, 193-200, 277, 279`) | `remove_cm_motion` mapped to `constraint_mode` (`L193-194`) even though `ThermostatControls.cmm_frequency` exists (`L256-257`); HMR config fields are unread. | Remap `remove_cm_motion` / `remove_linear_com_momentum` -> `cmm_frequency`; track unimplemented HMR auto-repartitioning knobs explicitly. |
| `use_pallas_pme` | `use_cpu_pme`, `UseCpuPme` (`L287, 292`) | Inverted semantics (`UseCpuPme="true"` means *disable* GPU Pallas PME). | Remove inverted alias; parse `UseCpuPme` as `use_pallas_pme = not val` or reject conflicts cleanly. |
| `deterministic_forces` | `use_blocking_sync`, `UseBlockingSync` (`L288, 293`) | Host CUDA stream sync flag is unrelated to deterministic force reduction. | Move `use_blocking_sync` / `UseBlockingSync` to `DOCUMENTED_INERT_KNOBS` (with warning) or implement explicit sync flag. |

#### B. AST-Reachable (`U1 PASS`) Yet Unwired / Partially-Wired Leaves Audit
1. **`disable_pme_stream`** (`context.py:5039`, `bundle_md.py:1353`): 0 runtime effect until `#4021` lands; MUST be classified as staged/fail-closed or no-op documented until `#4021`.
2. **`nb_k_splits`** (`EnsemblePlan.nb_k_splits`, `ProlixContext._nb_k_splits`): never forwarded to `pallas_nonbonded_nl` (`pallas_kernels.py:3916` reads only `PROLIX_NB_K_SPLITS`).
3. **`switch_width_angstrom`** (`bundle_md.py:1201`): ignored by `EnsemblePlan._build_morton_soa_runner` (`ensemble_plan.py:1406`).
4. **`compressibility_inv_bar` & `tau_p_ps`** (`bundle_md.py:1245-1246`): never forwarded from `KnobSurface` into `ProlixContext._apply_scr_barostat` or `EnsemblePlan`.
5. **`anisotropic`** (`bundle_md.py:1186`): ignored by `EnsemblePlan._build_morton_soa_runner` (silently runs isotropic MC instead of raising `NotImplementedError`).
6. **`ImplicitSolventControls` on `EnsemblePlan` GBSA tile path** (`ensemble_plan.py:4842-4854`): `EnsemblePlan._run_single_inference` omits forwarding `obc_*`, `salt_concentration_m`, `kappa_inv_angstrom`, `dielectric_*`, `surface_tension`, `probe_radius` from `self.knob_surface.implicit_solvent`.
7. **`device_index`** (`pending_knobs.py:32-33`): listed in `DOCUMENTED_INERT_KNOBS`, yet `context.py:5040` assigns `self._device_index` without pinning any JAX device.
8. **`dsf_alpha`** (`NonbondedControls`): unwired in `EnsemblePlan._build_morton_soa_runner` and `ProlixContext` Morton SoA.
9. **`custom_force_mode`, `max_steps_per_scan`, `execution_mode`, `minimizer_backend`, `virtual_site_mode`**: wired in `ProlixContext`/`ProlixSimulation`/`converter.py`, ignored by `EnsemblePlan`.

### 3.3 Concrete `redsox_adapter.py`, `redsox.toml`, Docs, `bathos`, & Governance Remediations (`AK-08`, `C2C-04`, `C2B-02/03/05`)

Because `ReachabilityResult.passed` (`redsox_adapter.py:317-322`), `tests/test_redsox_openmm_knob_governance.py:116,140`, and `tests/governance/test_knob_superset_parity.py:65-189, 317-356` currently subtract only `DOCUMENTED_INERT_KNOBS | PENDING_EPIC_KNOBS` and assert exact parity with `EXPECTED_SUB_SURFACES` and `redsox.toml`, **all remediations MUST synchronize 6 governance files + `docs` + `bathos` atomically**:

1. **Split `lower_knob_surface` out of AST consumer scan**: Move `lower_knob_surface` into `src/prolix/api/knob_lowering.py` and add `"knob_lowering.py"` to `DEFAULT_EXCLUDED_DECLARATION_MODULES` in both `redsox_adapter.py` and `redsox.toml` (and exclude `ProlixContext.__init__` blind attribute copies, or verify downstream usage of `self._*`).
2. **Introduce `UNIMPLEMENTED_FAIL_CLOSED_KNOBS` across `pending_knobs.py`, `redsox_adapter.py`, & governance tests (`C2C-04`)**:
   - Define `UNIMPLEMENTED_FAIL_CLOSED_KNOBS` alongside `DOCUMENTED_INERT_KNOBS` in `src/prolix/governance/pending_knobs.py` (keeping `PENDING_EPIC_KNOBS == frozenset()`).
   - Update `ReachabilityResult.passed` (`redsox_adapter.py:317-322`) to subtract `PENDING_EPIC_KNOBS | DOCUMENTED_INERT_KNOBS | UNIMPLEMENTED_FAIL_CLOSED_KNOBS` AND update `test_knob_superset_parity.py:351-356` to assert `unaccounted <= (DOCUMENTED_INERT_KNOBS | UNIMPLEMENTED_FAIL_CLOSED_KNOBS)` (while keeping the synthetic dead-knob negative control at `L372-389`).
   - Update `tests/test_redsox_openmm_knob_governance.py:116,140` to assert `res.passed` plus a new parameterized check proving every knob in `UNIMPLEMENTED_FAIL_CLOSED_KNOBS` raises `NotImplementedError`/`ValueError` when set non-default on an unsupported runner.
3. **Update `EXPECTED_SUB_SURFACES` and `redsox.toml`** (`test_knob_superset_parity.py:65-189, 317-338`) atomically when new `KnobSurface` leaves (`cutoff_elec_angstrom`, `skin_angstrom`, `backend`, `accumulator_mode`, `split_coulomb_only_tiles`, `predictive_skin`, `nl_update_every`) and cleaned `SUPERSET_ALIAS_MAP` entries land (`92 -> 99` leaves, `ProlixOpenMMConfig` `44 -> 49` fields).
4. **Tighten `SUPERSET_ALIAS_MAP` Bijectivity Check**: Flag any canonical leaf with `> 3` distinct semantic sources or cross-domain/inverted aliases (`switching_distance* -> switch_width_angstrom`, `use_cpu_pme -> use_pallas_pme`, `k_bond/k_angle/charge_O/charge_H -> r_oh/r_hh/coulomb_constant`, `skin -> cutoff_angstrom`, `remove_cm_motion -> constraint_mode`).
5. **Sync `bathos` Matrix, Documentation (`docs/source/`), & Engaging Slurm Contract (`C2B-02`, `C2B-03`, `C2B-05`)**:
   - Update `scripts/experiments/knob_parity_matrix.bth.toml` & `.bth/claims/knob-governance-matrix.claim.toml` (`72 -> 99` `KnobSurface` leaves + `49` `ProlixOpenMMConfig` fields + `NC-KB-1..5` fail-closed negative controls + flat SQL provenance gates `git_sha != 'unknown'`, `git_dirty`, `openmm_platform = 'CUDA'`, `max_margin_burn <= 1.0`), linking knob-governance outputs into `Spec 1` §5.3's `maraxiom` reproducibility manifest.
   - Update `docs/source/guides/knob_governance.md` (`L45, 47, 117-122` fixing stale `switch_width_angstrom=1.0`, `lj_switch_width=1.5`, `pme_alpha=0.34`, `pme_grid_spacing=1.0`, `use_pallas=False` and documenting `cutoff_elec_angstrom`, `skin_angstrom`, `backend`, `accumulator_mode`, `split_coulomb_only_tiles`, `predictive_skin`, `nl_update_every`), and enforce `sphinx-build -W` in CI alongside `.readthedocs.yaml` (`fail_on_warning: true`).
   - Enforce Engaging Slurm rules (`C2B-02`) on GPU behavioral/governance runs: `--nice=5000`, max 1 GPU active (`--gres=gpu:*:1` + `export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"`), `XLA_FLAGS=--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUDNN,CUSTOM_CALL,WHILE`, and Blackwell `--xla_gpu_shard_autotuning=false`.

### 3.4 Knob Behavioral Sensitivity Matrix & Negative Controls (`PB-06`, `AK-03`, `PP-03(b)`)

Every active knob MUST pass an automated parameterized test (`tests/governance/test_knob_behavioral_sensitivity.py`) proving observable physical/dispatch deltas (or fail-closed errors) across `CUDA FFI`, `Pallas`, `EnsemblePlan` (`EP`), `ProlixContext` (`Ctx`), and `prolix.export` (`Export`, narrowed to supported pure-JAX modes until `make_energy_fn_pure` adds remaining options):

| Knob (Canonical / OpenMM) | Perturbation Tested | Expected Observable Delta (Behavioral Proof) | Scope (`CUDA FFI` / `Pallas` / `EP` / `Ctx` / `Export`) |
| :--- | :--- | :--- | :--- |
| `cutoff_angstrom` (`cutoff_lj`) | `9.0` vs `7.5 Å` | Direct LJ energy, dispersion tail `E_tail`, & forces change (`\|ΔE_LJ\| > 1e-2 kcal/mol`) | All 5 |
| `cutoff_elec_angstrom` | `9.0` vs `6.0 Å` (`pme` vs `rf`/`cutoff`) | Under `pme`: `E_LJ` & `E_tail` **bitwise invariant** (`ΔE_LJ == 0`), `pme_alpha` (`0.2920 -> 0.4380 Å⁻¹` at `tol=5e-4`) & `grid_dims` recalibrate via `compute_openmm_pme_params`, `E_elec_total` matches within `ewald_error_tolerance`; under `rf`/`cutoff`: **raises `ValueError`** | `CUDA FFI`, `Pallas`, `EP`, `Ctx`, `Export` *(after `AK-03` fix)* |
| `switch_width_angstrom` (`lj_switch_width`) | `0.0` vs `1.5 Å` | Pair forces for $r \in (7.5, 9.0)\text{ Å}$ & `lj_dispersion_tail_energy` change (`\|ΔE_tail\| > 0`, `ΔE_LJ != 0`); `CUDA FFI` pinned raises until FFI switch lands | `Pallas`, `EP`, `Ctx`, `Export` (`CUDA FFI` fail-closed) |
| `dispersion_correction` | `True` vs `False` | Potential energy shifts by `-E_tail` (`> 0.1 kcal/mol`) & NPT volume shifts | `CUDA FFI`, `Pallas`, `EP`, `Ctx` (`Export` after `AK-03`) |
| `nonbonded_method` | `"pme"` vs `"prolate_pme"` vs `"reaction_field"` vs `"lj_pme"` vs `"cutoff"` | Dispatches distinct reciprocal/splitting paths; `lj_pme` zeroes `dispersion_correction` & `lj_switch_width`; `prolate_pme` uses `compute_prolate_p1_grid_dims` (`72³` at `6.0 Å`) | `CUDA FFI`, `Pallas`, `EP`, `Ctx` |
| `pme_alpha` / `ewald_error_tolerance` / `pme_grid_dims` / `pme_order` | `order=3` vs `4`; `tol=1e-4` vs `5e-4`; explicit `grid_dims` | `E_recip` & `E_direct` shift inversely while `E_elec_total` converges; `order=5` raises `ValueError` in `ProlixOpenMMConfig`/`EnsemblePlan`; `params.pme_alpha` grad non-zero (`Export`) | `CUDA FFI`, `Pallas`, `EP`, `Ctx`, `Export` *(after `AK-03`)* |
| `lj_combining_rule` | `None`/`"lorentz_berthelot"` vs `"geometric"` | Heterogeneous `σ_i != σ_j` pair LJ energy changes; explicit `"lorentz_berthelot"` overrides `"geometric"` System in `Ctx` (`AK-06`); `FLAG_IS_GEOM` toggles in `CUDA FFI` | `CUDA FFI`, `Pallas`, `EP`, `Ctx` (`Export` after `AK-03`) |
| `exceptions_use_pbc` / `scale_14_lj` / `scale_14_elec` | `False` vs `True`; `0.5/0.8333` vs `1.0/1.0` | Boundary 1-4 shifts by MIC delta; `E_elec` and `E_LJ` 1-4 terms scale linearly | `Pallas`, `EP`, `Ctx`, `Export` (`scale_14_*`) |
| `use_lj_pme` | `False` vs `True` | Activates order-5 dispersion PME (`_spread_and_gather_ljpme_order5_soa`) & zeroes `c_tail` | `Pallas`, `EP`, `Ctx` |
| `skin_angstrom` (`nl_skin`) & `predictive_skin` | `1.0` vs `2.0 Å`; `predictive_skin=True` | `estimate_max_tile_pairs` / rebuild cadence changes; 0 missed pairs vs fresh rebuild | `CUDA FFI`, `Pallas`, `EP`, `Ctx` |
| `split_coulomb_only_tiles` (`#4018`) | `False` vs `True` (TIP3P box) | Tile-pair list splits at `eps == 0` (`CHUNK_MASK_HAS_LJ` consistent in Triton & `in_export_context()`); force/energy invariant (`< 1e-5` rel) | `CUDA FFI`, `Pallas`, `EP`, `Export` |
| `precision` + `accumulator_mode` | `("single","f32")`, `("mixed","f64")`, `("mixed","fltflt")`, `("double","f64")` | State dtype (`f32` vs `f64`), sub-ULP drift, `PROLIX_BAOAB_ACCUMULATOR` respected when `"auto"`; **`("single","fltflt")`, `("single","f64")`, `("double","f32")` raise `ValueError`** | All 5 (per §2.3 matrix) |
| `backend` & `nonbonded_engine` | `"auto"`, `"cuda_ffi"`, `"pallas"`, `"jax"`; `"morton_tile_pairs"`, `"ragged_tile_pairs"`, `"dense"`, `"flash"`, `"gbsa_tile"` | Trace/HLO confirms exact target (`ffi_call` vs `triton` vs pure StableHLO); unsupported combo raises `ValueError`/`RuntimeError` | All 5 |
| `deterministic_forces` / `nb_k_splits` / `tp_group` / `disable_pme_stream` | Toggled vs default | Bitwise repeatability (`max_abs_diff == 0.0`); `nb_k_splits` reaches `pallas_nonbonded_nl`; `disable_pme_stream=True` fails closed or validates post-`#4021` stream HLO | `CUDA FFI`, `Pallas`, `EP`, `Ctx` |
| `cmm_frequency` (`remove_com_motion`) | `0` vs `1` vs `10` (`chunk_k=20`) | **`PP-03(b)` per-step check**: $\|P_{\text{COM}}(t)\| < 10^{-6}$ at **every step $t=1..20$** when `cmm_frequency=1` (NOT only at `t=20`!), nonzero drift at `0`, forwarded in diverging-box `_per_replica_plans` | `EP`, `Ctx` |
| `pressure_atm` / `barostat_*` / `anisotropic` | `None` vs `1.0 atm`; `anisotropic=True` | Volume fluctuates under NPT (`69476.95457` bar/AKMA unified); `anisotropic=True` activates `Ctx` anisotropic MC or **raises `NotImplementedError`** in `EP` | `EP`, `Ctx` |
| `temperature_k` / `gamma_inv_ps` / `timestep_fs` / `seed` | `300 K` vs `500 K`; `gamma=0` vs `10`; `seed=0` vs `1` | $\langle K \rangle$ scales with $T$; `gamma=0` NVE conserved; distinct `seed` diverges trajectories | `EP`, `Ctx` |
| `implicit_solvent.*` / `constraints.*` / `softcore_*` / `cv_bias.*` | Perturbed OBC/salt/SASA, constraints, virtual sites, restraints, umbrella | Monotonic solvation delta across `EP` GBSA tile & `Ctx`; constraints clamped; restraint/umbrella energy $> 0$ at displaced coords | `Pallas`, `EP`, `Ctx`, `Export` |

#### Mandatory Negative Controls (`PB-06` Alignment)
All CI runs MUST include explicit fail-closed negative controls that FAIL the build if an invalid configuration silently passes or downgrades:
1. **`NC-KB-1` (Pinned-Backend Silent-Downgrade Trap)**: Pin `backend="cuda_ffi"` inside `export_context()`, `jax.grad`, `run_mode="trajectory"`, or CPU-only environment (`PROLIX_FFI_DISABLE` / missing `.so`) -> MUST raise `RuntimeError` / `ValueError`, never silently fall back to Pallas or JAX.
2. **`NC-KB-2` (Pinned-Engine Silent-Downgrade Trap)**: Pin `nonbonded_engine="morton_tile_pairs"` with `precision="double"`, `has_real_cosolvents=True`, `xtc_path != None`, or `has_implicit_solvent=True` (and `ProlixBatchSimulation.step()` throwing `ValueError` in `self.plan.run`) -> MUST raise `ValueError`, never silently downgrade to `flash` or `dense`.
3. **`NC-KB-3` (`("single", "fltflt")` Precision-Truncation Trap)**: Request `precision="single", accumulator_mode="fltflt"` in `EnsemblePlan` / `ProlixContext` -> MUST raise `ValueError` rather than discarding 24 `lo` compensation bits via `ff_to_f32` at every step.
4. **`NC-KB-4` (Unsplit `cutoff_elec < cutoff_lj` & Stale OpenMM PME Trap)**: Pass `cutoff_elec < cutoff_lj` with `nonbonded_method="reaction_field"` or `"cutoff"`, OR pass OpenMM `NonbondedForce.getPMEParameters()` calibrated for `cutoff_lj` alongside `cutoff_elec < cutoff_lj` -> MUST raise `ValueError`.
5. **`NC-KB-5` (`redsox` Dead-Knob & Alias-Collapse Negative Control)**: Synthetic unread knob outside `DOCUMENTED_INERT_KNOBS | UNIMPLEMENTED_FAIL_CLOSED_KNOBS` fails `check_prolix_reachability`, and `switching_distance* -> switch_width_angstrom` / bogus water-template aliases fail `test_knob_superset_parity.py`.

---

## 4. API & Feature-Coverage Comparison vs Existing Engines

Comparison grounded in codebase inspection of Prolix (`src/prolix/`), `OpenMM 8.x`, `acellera/acemd-engine` (`reference-2` commit `bbb8729`, audited in `.praxia/docs/research/261210_acemd-engine-audit.md`), `NVIDIA/cuPotential` (audited in `docs/plans/2026-11-17-v36-cupotential-audit-and-roadmap.md`, gated by `LICENSE-cupo.txt §§2.7/2.11/2.12`), and `JAX-MD`:

| Capability / Surface | **Prolix (CUDA FFI + Pallas/JAX)** | **OpenMM (`8.x` Python + CUDA)** | **`acellera/acemd-engine` (MIT, `reference-2`)** | **NVIDIA `cuPotential` (OpenMM Plugin)** | **JAX-MD (`jax_md`)** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **License & Coupling** | MIT pure Python + JAX/Pallas + clean CUDA FFI (`_prolix_ffi_cuda.so`); zero LGPL C++ OpenMM header linking | LGPL-3.0 (`CUDA`/`OpenCL`) / MIT (`OpenMM` core) | **MIT** C++/CUDA standalone (`acemd5` commercial wrapper closed-source) | `Apache-2.0` OpenMM plugin + **`LicenseRef-NvidiaProprietary`** `include/cupo/` / `libcupo` | Apache-2.0 pure JAX |
| **Drop-In OpenMM API** | Yes (`ProlixPlatform`, `ProlixContext`, `ProlixSimulation`, `ProlixBatchSimulation`, Lepton compiler) | Native canonical API | Partial OpenMM XML / `System` ingestion (fails/falls back outside 15-clause fast-path) | Hooks stock `openmm.Context` via `KernelFactory` + SWIG `_force_cast` | None (manual dict/function wiring) |
| **Bonded & CHARMM CMAP** | Harmonic bonds/angles/impropers, periodic torsions, RB torsions, Urey-Bradley, 1-4 exceptions, **24x24 bicubic CMAP** (`pallas_bonded_all_fused` + pure JAX) | Full (all forces + CMAP + Drude/AMOEBABio) | AMBER bonded + 1-4; **0 test coverage / unverified CHARMM CMAP** | Delegates bonded terms back to OpenMM CUDA | Basic bonds/angles/dihedrals only (no CMAP, no OpenMM parser) |
| **Electrostatics & Long-Range LJ** | SPME (`order=3,4`), **`C²` Prolate `P=1`/`P=6`**, `LJ-PME` (`order=5`), Reaction Field (conductor-safe), switched LJ + exact switched continuum tail, decoupled `rc_elec < rc_lj` (`#4018`) | PME (`order=5`), Ewald, LJPME, RF, switched LJ + exact tail | BCC 2-coset Ewald (`32³–48³`), **silently truncates LJ `9.0→8.4 Å`** (`8.4 Å` compact LJ) | `C²` Prolate `P=1`/`P=6` (`C2OSpline<3>`), RMS-discrete deconv, switched tail, `LJPME` (nonbonded plugin only) | Basic PME / Ewald / Coulomb (no LJPME, no Prolate, no switched tail) |
| **Implicit Solvent** | Two-pass $32\times 32$ tile **OBC2 GBSA + ACE SASA** + Debye-Hückel salt (`pallas_gbsa_tile`), NL GBSA, analytical Born-radius VJP | `GBSAOBCForce`, `GBn`/`GBn2`, `CustomGBForce` | Untested / unimplemented in fast path | None | None built-in |
| **Constraints & Virtual Sites** | Analytical `SETTLE` + `SHAKE`/`RATTLE`, dynamic HMR (`4.0 fs`), `2/3`-particle, out-of-plane & `LocalCoordinatesSite` VJP | Full (`SETTLE`, `CCMA`, `SHAKE`, all virtual sites) | `SETTLE` + `RATTLE` (fast path omits per-step velocity projection until report; FP32 SETTLE leaks `-440 kcal/mol/ns`) | Integrator plugin (`SETTLE` + `fltflt`), delegates virtual sites to OpenMM | Rigid body / basic RATTLE (`jax_md.rigid_body`, no biological `SETTLE`/virtual sites) |
| **Barostats & Triclinic PBC** | Isotropic MC + SCR (`ProlixContext`), **Anisotropic & Membrane MC** (`ProlixContext`), **reduced lower-triangular triclinic GPU fast-path** (dodecahedron/octahedron) | `MonteCarloBarostat`, `Anisotropic`, `Membrane`, full triclinic | **No barostat & no triclinic** in Phase-3 fast path (`!barostat && !box_.tri`) | Delegates barostat/triclinic box handling via OpenMM | Basic isotropic NPT Nose-Hoover / Berendsen |
| **Restraints & Alchemical / Softcore** | Flat-bottom/harmonic `PositionRestraints`, Beutler softcore sweep, **sparse $O(\|U\|\cdot N)$ `InteractionGroup`**, live `setParameter` + `compute_parameter_derivatives` | `CustomExternalForce`, `CustomNonbondedForce` + `ParameterOffsets` (`CUDA` finite-diff / analytic offsets) | **None** in `acemd-engine` MIT repo | **`EnergyParameterDerivatives` rejected** (`NonbondedForce.h:605-606`) | Manual user-written energy terms |
| **Precision Modes** | `single`, `mixed/f64`, **`mixed/fltflt` (`rn.f32` PTX)**, `double` | `single`, `mixed` (f64 accumulators), `double` | `single` (`--use_fast_math`) & `mixed` (no `double`) | `single`, `fltflt` mixed, adaptive native `double` | `float32` / `float64` (no `fltflt` PTX) |
| **End-to-End AD (`jax.grad`)** | **Yes** — $O(N\cdot K)$ `@jax.custom_vjp` wrt coordinates, `charges`, `sigmas`, `epsilons`, bonded params, `radii`, `box`, & global $\lambda$ (`backend != "cuda_ffi"`) | **No** (no reverse-mode AD through forces/params) | **No** | **No** | **Yes** (coordinate AD; dense/NL only, no custom Pallas parameter VJPs) |
| **Portable Export (`StableHLO` / WASM)** | **Yes** (`prolix.export` `export_context()` -> zero-`custom_call` StableHLO -> `iree-compile` `wasm32 < 50 MiB`) | **No** (C++ / CUDA / OpenCL runtime) | **No** (CUDA-only C++) | **No** (proprietary NVIDIA `libcupo` + CUDA) | Partial (`jax.export` on pure-JAX subsets) |
| **Multi-Replica Shared Topology & Ragged Batching** | **Yes** — `stride=0` topology deduplication (`~45 MB/rep` vs `~450–580 MB/rep` `CUDA MPS`), `EnsemblePlan` `vmap`, **1D prefix-sum ragged CTA queue** (`MK-68`) + tiered SPME | **No** (`1` Context per replica, or `CUDA MPS` multi-process at `~450–580 MB/rep`) | **No** (single system per process) | **No** (single-replica only, `CustomPairParameters.cpp:119-120`) | `jax.vmap` over homogeneous shapes only (no `stride=0` dedup or ragged CTA queue) |

---

## 5. Challenge Resolution Ledger (Cycle 1 -> Cycle 2 -> Final)

| Challenge ID | Severity | Spec Sections Updated | Resolution Summary |
| :--- | :--- | :--- | :--- |
| **`AK-01`** | CRITICAL | §2.3, §3.4 (`NC-KB-3`) | Locked `("single", "fltflt")` to fail closed (`ValueError`) because `settle.py:4951-4965, 6184-6195` cast `ff_to_f32` on `soa_plan` (`float32` loses 24 `lo` bits per step); fixed `_resolve_baoab_accumulator_mode` (`settle.py:2944-2958`) to read `PROLIX_BAOAB_ACCUMULATOR` for `mode in (None, "", "auto")`. |
| **`AK-02`** | CRITICAL | §1.2, §1.3, §2.3 | Unified `NonbondedControls.switch_width_angstrom = 0.0` and `ProlixOpenMMConfig.lj_switch_width = 0.0` (eliminating `1.0` vs `1.5` vs `0.0` conflict) and specified exact precedence across `bundle_md.py`, `converter.py`, `ProlixContext`, and `EnsemblePlan._build_morton_soa_runner`. |
| **`AK-03`** | CRITICAL | §1.3 (item 5), §3.4 | Added explicit `cutoff_elec` & `pair_chunk_mask` propagation for `_pallas_bonded_and_tile_pairs_energy_diff` (`nondiff_argnums` `range(15, 45)`), `_fwd`/`_bwd`, `pallas_tile_pairs_param_grads`, `pallas_morton_tile_pairs_forces` AD branch, and `in_export_context()` `pair_chunk_mask`; enumerated exact `make_energy_fn_pure` parity gaps (`COULOMB_CONSTANT`, `params.pme_alpha`, `_lj_sw`, `pme_order`, combining rules) and scoped `Export` behavioral tests accordingly. |
| **`AK-04`** | HIGH | §1.1, §1.2, §1.3, §2.1, §2.2 | Banned `_DefaultFloat` in `KnobSurface` (preserving strict 1-dependency leaf purity) and deprecated `_DefaultFloat` in `ProlixOpenMMConfig` (already broken on `ProlixPlatform` string roundtrips); replaced with `None` sentinels (`cutoff_angstrom: float \| None = None`, `pme_alpha: float \| None = None`, `pme_grid_spacing: float \| None = None`). |
| **`AK-05`** | HIGH | §1.2, §1.3, §2.4 | Locked orthogonal `backend` + `nonbonded_engine` across all entry points and specs; corrected `ProlixOpenMMConfig` expansion to **`44 -> 49`** fields (keeping `nl_skin`, adding `"ragged_tile_pairs"` to `NonbondedEngineType`); added `backend="cuda_ffi"` fail-closed rules for `jax.grad`, `trajectory`, `export_context()`, and `use_pallas` conflicts. |
| **`AK-06`** | HIGH | §1.3 (item 2), §3.4 | Wired `ffi_spme_fused_f32` (and `#4021` `ffi_explicit_forces_fused_f32`) + `accumulator_mode` into `ProlixContext`; changed `lj_combining_rule` default to `None` so explicit `"lorentz_berthelot"` overrides `"geometric"` `System`s; prohibited invalid `self._nonbonded_engine = "pallas"` (`L5109-5110`). |
| **`AK-07`** | HIGH | §1.2, §1.3 (items 2, 3, 4), §2.1 | Wired `ThermostatControls`, `ConstraintControls`, `ImplicitSolventControls`, and `disable_pme_stream` in `ProlixBatchSimulation._build_knob_surface`; forwarded `cmm_frequency` & `gb_use_neighbor_list` into `_per_replica_plans`; removed `from_openmm_systems` 6-flag gate; added `converter.from_openmm_system` `getPMEParameters()` + `cutoff_elec` validation. |
| **`AK-08`** | HIGH | §3.2, §3.3, §3.4 (`NC-KB-5`) | Replaced `test_redsox_openmm_knob_governance.py` raw `unread_fields == frozenset()` obstacle with `UNIMPLEMENTED_FAIL_CLOSED_KNOBS` + `res.passed` and atomic `redsox.toml` / `EXPECTED_SUB_SURFACES` synchronization; exposed `switching_distance* -> switch_width_angstrom` unit/formula bug and `k_bond`/`theta_HOH`/`charge_O`/`sigma_O` water-template alias collapses. |
| **`AK-09`** | MEDIUM | §1.1, §1.3 (item 5) | Added planned `prolix.ffi.integrator` (`baoab_fltflt_cuda.cu`) to zero-`prolix.*` FFI leaf + fail-closed `export_context()` rules, and flagged `tests/test_export_roundtrip.py:64-67` update for `export_langevin_step`. |
| **`AK-10`** | MEDIUM | §1.4, §3.4 | Unified `BAR_PER_AKMA_PRESSURE` (`units.py:104`, `69477.0`) and `KCAL_MOL_PER_A3_TO_BAR` (`observables.py:18`) to exact CODATA **`69476.95457`** (`0.65 ppm` fix). |
| **`PB-03`** | CRITICAL | §2.1, §3.4 | Reconciled `pme.py:356` `compute_openmm_pme_params` (`0.2920 -> 0.4380 Å⁻¹` at `tol=5e-4`) vs `#4018` §2.2 (`0.2810 -> 0.4215 Å⁻¹`) and `prolate_splitting.py:1130` (`72³`, not `54³`, at `6.0 Å`); mandated replacing `compute_pme_grid_dims` (`ensemble_plan.py:1593`) with OpenMM/Prolate grid helpers; separated Tier A0 `<= 5e-4` from Tier A1 coarse discretization checks. |
| **`PB-06`** | HIGH | §3.4 (`NC-KB-1..5`) | Added explicit fail-closed Negative Controls (`NC-KB-1`..`NC-KB-5`) proving CI fails if pinned `backend`/`nonbonded_engine`, `("single", "fltflt")`, or unsplit `cutoff_elec < cutoff_lj` silently downgrades or passes. |
| **`PP-03(b)`** | CRITICAL | §1.3 (item 4), §3.4 | Documented and mandated fixing `ensemble_plan.py:2184-2201` (`_rm_cmm` running only once per outer `_chunk_body` instead of inside `_inner_step`), with per-step `cmm_frequency=1` verification in §3.4. |
| **`PP-05`** | CRITICAL | §2.4 | Documented fail-closed `backend="cuda_ffi"` behavior on CPU PyPI wheels lacking `_prolix_ffi_cuda*.so` (`publish.yml:30` Python `3.12` vs `>=3.13`, `setup.py:109`). |
| **`C2C-01`** | CRITICAL | §1.3 (item 1) | Promoted `ProlixOpenMMConfig.use_pallas` and `use_pallas_pme` from `bool = False` to `bool \| None = None` so `ProlixOpenMMConfig(backend="cuda_ffi")` / `ProlixPlatform` `{"Backend": "cuda_ffi"}` does not fail closed by default. |
| **`C2C-04`** | HIGH | §3.3 | Added `redsox_adapter.py:317-322` (`ReachabilityResult.passed`) and `test_knob_superset_parity.py:351-356` to the atomic 6-file governance sync so `UNIMPLEMENTED_FAIL_CLOSED_KNOBS` + `knob_lowering.py` do not fail U1 checks. |
| **`C2C-05`** | HIGH | §1.2, §1.3, §2.1 | Locked `NonbondedControls.cutoff_angstrom: float \| None = None` (fallback `9.0` at `ProlixOpenMMConfig`/bundle) across specs and set `PallasControls.nl_update_every: int \| None = None` so `KnobSurface()` preserves `EnsemblePlan`'s `20`-step horizon. |
| **`C2C-06`** | MEDIUM | §2.1 | Clarified `compute_openmm_pme_params(tol=5e-4)` produces `80³` @ `6.5 Å` (`raw_k=77`) / `90³` @ `6.0 Å` (`raw_k=84`), whereas `64³`/`72³` @ `6.5 Å` or `80³` @ `6.0 Å` require `Prolate P=1` (`72³`), explicit `pme_grid_dims`, or relaxed `ewald_error_tolerance`. |
| **`C2B-02`** | CRITICAL | §3.3 (item 5) | Added mandatory Engaging Slurm contract (`--nice=5000`, 1 GPU active via `CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"`, `--xla_gpu_enable_command_buffer=...`, Blackwell `--xla_gpu_shard_autotuning=false`) for GPU behavioral sweeps. |
| **`C2B-03` / `C2B-05`** | HIGH | §3.3 (item 5) | Required updating `scripts/experiments/knob_parity_matrix.bth.toml` & `.bth/claims/knob-governance-matrix.claim.toml` (`72 -> 99` leaves, flat SQL provenance + `NC-KB-1..5`), `docs/source/guides/knob_governance.md` (`L45,47,117-122`), CI `sphinx-build -W`, and `maraxiom` manifest linking. |
| **`C2C-08` / `C2B-08`** | PASS | All | Verified alignment on core Cycle 1 contracts, `pallas_tile_pairs.py` VJP/export fixes, distribution/CI blockers, and CODATA `69476.95457`. |
