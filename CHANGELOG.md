# Changelog

All notable changes to Prolix are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

### Added
- **Agent CLI and MCP server** (`prolix`, `prolix-mcp`; `prolix[agent]` extra, requires `xtrax[plugin]>=0.4.1b10`):
  seven tools (`load_system`, `inspect_params`, `energy_breakdown`, `minimize`, `md_smoke` on CPU with run records;
  `render_job`, `submit_job` for long runs through myxcel, dry-run by default and gated by `PROLIX_AGENT_ALLOW_SUBMIT=1`).
  The in-process caps (`MAX_ATOMS`, `MAX_MIN_STEPS`, `MAX_MD_STEPS`, `MAX_DT_FS`) are provisional and not yet
  calibrated; the calibration is pending on a real tiled protein with exclusions under `bth run`.

### Changed
- `scripts/ci/check_xtrax_pin.py` reads the base xtrax floor from `pyproject.toml`; CI installs the agent extra.

## v1.0.0 — 2026-04-26

### Added
- **Explicit Solvent Dynamics**: SETTLE rigid water constraints with TIP3P water model
- **NVT Thermostat**: `settle_langevin` integrator for constant-volume, constant-temperature simulations
- **NPT Barostat**: `settle_csvr_npt` implementing stochastic cell rescaling (Bernetti & Bussi 2020) for isothermal-isobaric ensemble
- **CSVR Thermostat**: `settle_csvr` for canonical (NVT) sampling with velocity rescaling
- **Batched Dynamics**: `safe_map` chunked batching for memory-efficient multi-trajectory runs
- **Quality Gates**: Per-trajectory warning accumulation in `LangevinState` for force capping, velocity limits, constraint violations
- **kUPs Cross-Validation**: Sprint 5 cross-validation of thermostat performance against kUPs reference (1CRN, 5k-step trajectories)

### Fixed
- **safe_map Reshape Bug**: Fixed crash on heterogeneous pytrees (different leaf leading dimensions)
  - Added explicit validation requiring all pytree leaves have consistent batch dimension B
  - Updated `LangevinState.tree_flatten` to properly batch `warn_counts` field
  - Prevents silent data corruption from incompatible tree structures

### Changed
- **Temperature Control**: Standard Langevin thermostat now accounts for SETTLE constraint-induced kinetic energy removal
  - Friction coefficient coupling ensures re-equilibration between constraint steps
  - Separate `project_ou_momentum_rigid=True` for 6D rigid-body noise sampling (water-specific)

### Known Constraints

#### Timestep Limit
- **dt ≤ 0.5 fs (AKMA units)** required for SETTLE + Langevin coupling
- Larger timesteps cause positive feedback: SETTLE removes KE → thermostat adds it → SETTLE removes again
- At dt ≤ 0.5 fs, per-step impulse magnitude is small enough for Langevin friction/noise to re-equilibrate
- **Roadmap**: Constraint-aware thermostat (v2.0, 2-4 weeks) will eliminate this limit

#### Batched Production
- **`batched_equilibrate` NaN issue**: Known NaN emergence in batched initialization (Sprint 8 fix)
- **Workaround**: Initialize states directly with cold-start positions, skip equilibration step
- Impact: Batched production runs OK; multi-system equilibration requires sequential initialization

#### NPT Validation
- **Validated**: 20ps runs at dt=0.5fs, 4 TIP3P waters, T=300±5K, P=1±50bar (Sprint 7)
- **Status**: Experimental for production use; consider NVT + external pressure rescaling until v1.1

### Removed
- None

### Deprecated

## v1.1.x — Deprecations

### Migration Guide (HP1: Legacy API Deprecation)

| Deprecated symbol | Module | Replacement | Removal |
|---|---|---|---|
| `batched_produce` | `prolix.batched_simulate` | `EnsemblePlan.run()` | v2.0 |
| `batched_equilibrate` | `prolix.batched_simulate` | `EnsemblePlan.run()` (use burn-in steps) | v2.0 |
| `pad_protein` | `prolix.padding` | `MolecularBundle.from_pdb()` | v2.0 |
| `bucket_proteins` | `prolix.padding` | `MolecularBundle.from_pdb()` (auto-bucketing) | v2.0 |
| `collate_batch` | `prolix.padding` | `EnsemblePlan.from_bundles()` (v1.2+) | v1.2 |
| `PaddedSystem` | `prolix` | `MolecularBundle` | v2.0 |
| `LangevinState` | `prolix.batched_simulate` | `prolix.typing.LangevinState` | v2.0 |

### Deprecated

- **`batched_produce`** (`src/prolix/batched_simulate.py`): Issues `DeprecationWarning` on call.
  Replacement: `EnsemblePlan.from_bundles(...).run(...)` (available v1.2).
  Removal target: v2.0.

- **Remaining `prolix.batched_simulate` functions** (`make_langevin_step`, `make_langevin_step_nl`,
  `make_langevin_step_nl_fused`, `make_langevin_step_nl_dynamic`, `batched_minimize`,
  `batched_produce_streaming`, `batched_equilibrate_nl`, `batched_equilibrate_nl_dynamic`,
  `build_neighbor_list`, `build_neighbor_list_jaxmd`, `build_batched_neighbor_list_jaxmd`, `safe_map`,
  `safe_map_no_output`, `recenter_com`, `remove_rotation_kabsch`, `apply_com_correction`): Issue
  `DeprecationWarning` on call; behaviour unchanged.
  Replacement: `EnsemblePlan.from_bundles(...).run(...)` or `prolix.openmm.ProlixBatchSimulation`.
  Removal target: v2.0.

- **Removed (no callers)** from `prolix.batched_simulate`: `make_langevin_step_explicit`,
  `batched_produce_streaming_nl`, `batched_produce_streaming_nl_dynamic`, `check_position_sanity`.

- **`LangevinState` re-export from `prolix.batched_simulate`**: Issues `DeprecationWarning` on import.
  Replacement: `from prolix.types.integrators import LangevinState`.
  Removal target: v2.0.

- **`pad_protein`** (`src/prolix/padding.py`): Issues `DeprecationWarning` on call.
  Replacement: `MolecularBundle.from_protein()` (available v1.2).
  Removal target: v2.0.

- **`PaddedSystem`** (`src/prolix/__init__.py`, `src/prolix/typing.py`): Docstring-level deprecation note + single `DeprecationWarning` in `__init__.py` re-export.
  Replacement: `MolecularBundle` (`prolix.types.bundles`).
  Removal target: v2.0.

- **`collate_batch`** (`src/prolix/padding.py`): Issues `DeprecationWarning` on call.
  Replacement: `EnsemblePlan.from_bundles(bundles)` (available v1.2).
  **Removal target: v1.2** (hard-deprecate, one cycle only).

### Security
- None

### Roadmap (v2.0, estimated 4-8 weeks)

1. **Constraint-Aware Thermostat** (2-4 weeks)
   - Couple thermostat only to unconstrained degrees of freedom
   - Eliminates dt ≤ 0.5 fs limitation
   - Enables dt ≥ 1.0 fs with stable temperature control

2. **Fix batched_equilibrate NaN** (1 week)
   - Root cause analysis of multi-trajectory equilibration
   - Sentinel checks and debugging

3. **LINCS/CCMA Alternative to SETTLE** (3-4 weeks, high risk)
   - More flexible constraint solver
   - Enables longer timesteps independent of coupling method
   - Requires extensive validation against reference ensembles

### Contributors

- Implementation and validation: Marielle Russo
- Oracle guidance and decision gates: Sprint 7 Oracle Review

### Acknowledgments

- SETTLE algorithm: Miyamoto & Kollman (1992)
- CSVR barostat: Bernetti & Bussi (2020)
- JAX molecular dynamics framework: DeepMind JAX-MD project
