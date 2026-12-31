# Sprint 233 Spec — Hardening, Physics Correctness & Equilibration Readiness

- **Status:** Draft (Phase 1 adversarial review — Round 2)
- **Base Commit:** `origin/main` @ `58cc48f` (`feat(nonbonded): decouple rc_elec < rc_lj with Coulomb-only water-H tiles (#4018, #7240) (#67)`)
- **Spec Branch:** `docs/sprint-233-spec`
- **Decision Ledger:** [261230_sprint-hardening-decisions.md](../decisions/261230_sprint-hardening-decisions.md)

---

## 1. Purpose & Constraints

Sprint 233 hardens Prolix's energy/force correctness, barostat physics, `EnsemblePlan` NPT continuity, equilibration tooling, and CI/lint/docs hygiene strictly off `origin/main` (`58cc48f`).

All work in this stack MUST preserve the repository invariants in `AGENTS.md`:

1. **Zero import cycles & lazy-import discipline** (`scripts/ci/import_graph.py`, `tests/test_import_architecture.py`): `ALLOWED_CYCLE_DODGES` and `ALLOWED_PHYSICS_LAZY` only ever shrink.
2. **Unit & potential consistency**: exact `COULOMB_CONSTANT = 332.06371329919216`, AKMA internal units, `IMPROPER_K_OMM_TO_AKMA`, masked `N_dof` from real atoms (`atom_mask`).
3. **Analytical AD & StableHLO export** (`tests/test_stablehlo_export_guardrails.py`): every energy/force path preserves `jax.grad` / `@jax.custom_vjp` and falls back to pure JAX inside `prolix.export.export_context()`.
4. **Knob Governance (`KnobSurface` U1/U5)** (`tests/test_redsox_openmm_knob_governance.py`): zero dead/unrouted configuration fields; `PENDING_EPIC_KNOBS == frozenset()`.
5. **No GPU/SSH dependency for Phase 2–N CPU merges**: GPU/cluster verification halves are cleanly split and deferred until Engaging SSH + GPU capacity are available.
6. **Zero duplication with open PRs**:
   - **PR #68** — Sprint 232 trustworthy gates
   - **PR #69** — `backlog:7387`, `debt:4365` (`src/prolix/api/ensemble_plan.py`)
   - **PR #70** — `debt:4410` (`tests/physics/test_settle_langevin_projection_site.py`), `debt:4387` (root-cause investigation)
   - **PR #71** — `debt:4401` (`src/prolix/visualization/viewer.py`)

---

## 2. Ground-Truth Audit on `origin/main` (`58cc48f`)

Every candidate item from `/home/marielle/projects/prolix/.praxia/tmp/pm_triage/261230_1351_pm-triage/items.jsonl` was inspected directly against `58cc48f` source code.

| Item | Priority | Disposition | Ground-Truth Evidence on `58cc48f` | Target PR |
| :--- | :--- | :--- | :--- | :--- |
| `debt:4386` | P1 | **Included** | `src/prolix/physics/system.py:355-365` (`make_energy_fn`) and `:672-685` (`make_energy_fn_pure`) silently substitute `excl_idx = jnp.zeros((n_atoms, 0), dtype=jnp.int32)` when `excl_idx is None` and `exclusion_spec is None`, counting 1-2/1-3 pairs with zero error or warning. | PR 1 |
| `backlog:4999` | P2 | **Included** | `src/prolix/physics/bonded.py:134-136` and `src/prolix/physics/analytical_forces.py:508-510` index `dihedral_params[:, :, 0..2]` (rank-3) while `src/prolix/typing.py:78-80` defines single-row index constants (`DIHEDRAL_IDX_PERIODICITY = 0`, `DIHEDRAL_IDX_PHASE = 1`, `DIHEDRAL_IDX_K = 2`) without documenting rank-3 `(N_dihedrals, N_terms, 3)`. `bonded.py:133` comment (`# components: periodicity (0), phase (1), k (2)`) describes a row without clarifying rank-3. | PR 1 |
| `debt:4655` | P2 | **Included** | `make_spme_energy_fn` (`src/prolix/physics/pme.py:1329`, param `order: int = 4`) is called WITHOUT forwarding `pme_order` at: `src/prolix/physics/system.py:375` (`make_energy_fn`), `src/prolix/physics/flash_explicit.py:693`, `src/prolix/batched_energy.py:604,613,968`, and `src/prolix/api/bundle_md.py:1046`. `make_energy_fn_pure` (`system.py:601-603,931,966`) and Morton `ensemble_plan.py:1959-1969` already validate `pme_order in (3, 4)` and forward it. | PR 1 (`system.py`, `flash_explicit.py`, `batched_energy.py`), PR 3 (`bundle_md.py`) |
| `debt:4433` | P1 | **Included** | Anchor-atom minimum image unwrap splits molecules longer than $L/2$: `src/prolix/openmm/context.py:2267-2279` (`_unwrap_molecules_and_com_jax`), `:2770-2773` (`_unwrap_whole_and_reconstruct_vs`), `:7444-7450` (`_compute_virial`), `src/prolix/physics/barostat.py:111-119` (`MC_Barostat_Step`), and `src/prolix/api/ensemble_plan.py:2073-2096,2730` (Morton barostat). | PR 2 (`context.py`, `barostat.py`), PR 3 (`ensemble_plan.py`) |
| `debt:4434` | P3 | **Included** | Follow-ups to `debt:4433`: (1) host-side `barostat.py` build-time check that bond-graph components agree with `molecule_indices`; (2) `ensemble_plan.py` per-replica molecule count instead of replica 0 only (PR 3); (3) multi-replica ($B>1$) and triclinic tests in `tests/physics/test_molecule_unwrap.py` *(new)*. | PR 2 (items 1, 3), PR 3 (item 2) |
| `debt:4360` | P2 | **Included** | `src/prolix/openmm/context.py:7470-7475` (`_apply_scr_barostat`) computes `ke_total = float(0.5 * jnp.sum(masses * (vel**2)))` over **all atoms** and pairs it with molecular-COM finite-difference `virial = self._compute_virial()`, overcounting rigid internal water DOF by $\sim N_{\text{mol}} k_B T / V$ ($\approx +1.4\text{ kbar}$). | PR 2 |
| `debt:4366` | P2 | **Included** | `src/prolix/api/ensemble_plan.py:2832` always initializes the chunk `while_loop` step counter at `jnp.int32(0)`, and `:2670` checks `((step_next // jnp.int32(baro_int)) > (step_i // jnp.int32(baro_int)))`. Repeated `run(20)` calls with `barostat_interval=25` never attempt a volume move. | PR 3 |
| `backlog:4988` | P2 | **Included (repro-first)** | `src/prolix/api/bundle_md.py:821` (`return PhysicsSystem(...)`) reported emitting `UserWarning: A JAX array is being set as static!`. Reproduce on CPU under `-W error::UserWarning`; fix the offending field/tracer if live on `58cc48f`, otherwise lock in the regression test. | PR 3 |
| `backlog:7386` | P1 | **Split: CPU driver included; GPU density deferred** | No `minimise -> NVT -> NPT` equilibration driver with completion stamps and bathos sidecar exists yet on `58cc48f`. Build CPU-testable driver on `ProlixSimulation` with `openmm.MonteCarloBarostat` (`mc`/`auto` mode, each build keeps its own box). Pre-registered TIP3P NPT density run vs OpenMM (>25 ps) and fused-GPU vs host-`ProlixContext` parity require Engaging SSH + GPU. | PR 4 (CPU), Deferred (GPU) |
| `debt:4384` | P2 | **Included** | `scripts/validation/_release_observables_helpers.py:1810-1824`: `intact = (d_NO < 3.5) & (cos_nho < -0.5)` evaluates to `False` for `NaN` coordinates, yielding finite lowered H-bond count/persistence with no non-finite flag. | PR 4 |
| `backlog:4985` | P2 | **Included** | `tests/physics/test_b1_protein_nl_pme_openmm_parity.py:266` calls `energy_fn(bundle.positions)` (dense branch) unconditionally with no atom-count/memory guard (known 13.97 GiB OOM on A100/H200). | PR 4 |
| `backlog:7243` | P2 | **Split: local `ffi.md` + `-W` gate included; RTD/PyPI release deferred** | `docs/source/ffi.md` does not exist on `58cc48f`. `docs/source/installation.md:101` (`PROLIX_PALLAS_NUM_STAGES`) is **already updated** (`1` megakernel / `sm_120`, `2` `sm_80`/`sm_89`/`sm_90` NL/PME). | PR 5 (local), Deferred (release) |
| `debt:4138` | P3 | **Included** | `pyproject.toml:200-205` still carries the 6 `per-file-ignores` entries: `batched_energy.py` (`E402`), `physics/sharding.py` (`E402`), `physics/simulate.py` (`E402`, `E702`), `simulate.py` (`E402`), `physics/system.py` (`E731`), `tiling/xtrax_adapter.py` (`PLR0911`). | PR 5 |
| `debt:4137` | P3 | **Included** | `pyproject.toml:215` still excludes `src/prolix/physics/sharding.py`. Restore dedicated `ShardedPaddedSystem` dataclass (`D-08`) and remove exclusion. | PR 5 |
| `backlog:4987` | P2 | **Excluded (already fixed)** | Bare `class PhysicsSystem:` / `class IntegratorState:` stubs at `src/prolix/typing.py:44/:47` no longer exist on `58cc48f`; only the real `eqx.Module` definitions remain at `:281` and `:592`. Recommend closing in triage. | — |
| `debt:4654` | P2 | **Excluded (already fixed)** | `_shake_water_fltflt_core` does not exist on `58cc48f`; `_rattle_shake_cluster_fltflt_vec3` (`src/prolix/physics/settle.py:3634-3706`) already uses `jax.lax.fori_loop`. Recommend closing in triage. | — |
| `backlog:4857` | P2 | **Excluded (already fixed / intentional warning)** | `NeighborListConfig.disable_cell_list` is now threaded at `src/prolix/api/ensemble_plan.py:5216` and `:6224`. Remaining 3 inert fields (`safety_factor`, `max_exclusions`, `on_overflow`) emit explicit `UserWarning` in `__post_init__` (`src/prolix/physics/nonbonded_config.py:58-72`) and are documented for API stability. Recommend closing in triage. | — |
| `debt:4442` | P2 | **Deferred (GPU)** | `src/prolix/physics/pme_pallas.py:599,891` pass `input_output_aliases={6: 0}` to `pl.pallas_call`. Do not blind-fix without reproducing `'JVP with aliasing not supported'` on CUDA GPU. | Deferred (GPU) |
| `debt:4684` | P3 | **Record-only** | Explanatory aside in `diag/261230-flat-bottom-precision` sidecar erroneously says `k`/`r0` are `float32` in double mode; run `dc0b4a52` outcome unaffected. Per policy, do **not** edit the run-time sidecar; recorded in Decision Ledger `D-09`. | PR 0 (ledger) |

---

## 3. Exact Stacked PR Plan

```text
main (58cc48f)
 └── PR 0: docs/sprint-233-spec
      └── PR 1: fix/energy-exclusions-dihedral-pme-order
           └── PR 2: fix/barostat-unwrap-and-scr-pressure
                └── PR 3: fix/ensemble-plan-baro-counter-and-unwrap   [rebase onto PR #69 when merged]
                     └── PR 4: feat/equilibration-driver-cpu-and-validation-guards
                          └── PR 5: docs/ffi-and-ruff-hygiene
```

| PR | Branch | Base | Items | Key Owned Files |
| :--- | :--- | :--- | :--- | :--- |
| **PR 0** | `docs/sprint-233-spec` | `main` (`58cc48f`) | Spec + Ledger (`debt:4684` in `D-09`) | `.praxia/docs/specs/261230_sprint-hardening-and-correctness-spec.md`, `.praxia/docs/decisions/261230_sprint-hardening-decisions.md` |
| **PR 1** | `fix/energy-exclusions-dihedral-pme-order` | PR 0 | `debt:4386`, `backlog:4999`, `debt:4655` (3 modules) | `src/prolix/physics/system.py`*, `bonded.py`, `analytical_forces.py`, `flash_explicit.py`, `src/prolix/batched_energy.py`*, `src/prolix/typing.py` |
| **PR 2** | `fix/barostat-unwrap-and-scr-pressure` | PR 1 | `debt:4433` (`context.py`, `barostat.py`), `debt:4434` (#1, #3), `debt:4360` | `src/prolix/physics/barostat.py`, `src/prolix/openmm/context.py`, `tests/physics/test_molecule_unwrap.py` *(new)*, `tests/openmm/test_scr_barostat_pressure.py` *(new)* |
| **PR 3** | `fix/ensemble-plan-baro-counter-and-unwrap` | PR 2 *(rebase onto PR #69)* | `debt:4366`, `debt:4433` (`ensemble_plan.py`), `debt:4434` (#2), `debt:4655` (`bundle_md.py`), `backlog:4988` | `src/prolix/api/ensemble_plan.py`, `src/prolix/api/bundle_md.py`, `tests/test_ensemble_plan_baro_counter.py` *(new)* |
| **PR 4** | `feat/equilibration-driver-cpu-and-validation-guards` | PR 3 | `backlog:7386` (CPU driver), `debt:4384`, `backlog:4985` | `src/prolix/api/equilibration.py` *(new)*, `scripts/validation/_release_observables_helpers.py`, `tests/physics/test_b1_protein_nl_pme_openmm_parity.py` |
| **PR 5** | `docs/ffi-and-ruff-hygiene` | PR 4 | `backlog:7243` (local `ffi.md` + `-W`), `debt:4138`, `debt:4137` | `docs/source/ffi.md` *(new)*, `pyproject.toml`, `src/prolix/physics/sharding.py`, `src/prolix/physics/simulate.py`, `src/prolix/simulate.py`, `src/prolix/tiling/xtrax_adapter.py`, `system.py`*, `batched_energy.py`* |

*\*`system.py` and `batched_energy.py` are edited sequentially by PR 1 (functional fixes) and then PR 5 (`E731`/`E402` cleanup) with zero rebase conflict.*

### PR 0 — `docs/sprint-233-spec` (base: `main` @ `58cc48f`)

- **Owned files**:
  - `.praxia/docs/specs/261230_sprint-hardening-and-correctness-spec.md`
  - `.praxia/docs/decisions/261230_sprint-hardening-decisions.md`
- **Verification**: Adversarial coherence sign-off by `@spec-critic`. Zero `src/` changes.

### PR 1 — `fix/energy-exclusions-dihedral-pme-order` (base: PR 0)

- **Items**: `debt:4386` [P1], `backlog:4999` [P2], `debt:4655` [P2] (`system.py`, `flash_explicit.py`, `batched_energy.py`)
- **Owned files**:
  - `src/prolix/physics/system.py`
  - `src/prolix/physics/bonded.py`
  - `src/prolix/physics/analytical_forces.py`
  - `src/prolix/physics/flash_explicit.py`
  - `src/prolix/batched_energy.py`
  - `src/prolix/typing.py`
  - `tests/physics/test_exclusions_contract.py` *(new)*
  - `tests/physics/test_dihedral_rank_contract.py` *(new)*
  - `tests/physics/test_pme_order_forwarding.py` *(new)*
  - `tests/physics/test_openmm_equivalence.py`
- **Design**:
  1. **`debt:4386` (exclusions contract, `D-02`)**: In both `make_energy_fn` (`system.py:355-365`) and `make_energy_fn_pure` (`system.py:672-685`), when `excl_idx is None` and `exclusion_spec is None`:
     - Raise `ValueError` naming the missing `excl_indices`/`exclusion_spec` whenever `sys_obj` carries non-empty `bonds`, unless the caller explicitly passes `allow_no_exclusions=True` (plain function kwarg; no new `KnobSurface` field, no silent derivation).
     - Allow empty `(n_atoms, 0)` silently only when `bonds` is empty/absent (e.g., monatomic LJ gas).
  2. **`backlog:4999` (dihedral rank contract, `D-03`)**: Standardize canonical layout as rank-3 `(N_dihedrals, N_terms, 3)` in `bonded.py`, `analytical_forces.py`, and `typing.py:78-80` comments/docstrings. Promote rank-2 `(N_dihedrals, 3)` to `(N_dihedrals, 1, 3)` via a single shared validation helper (raising `ValueError` on any rank outside `{2, 3}` or last dim `!= 3`). Clarify comment at `bonded.py:133`. Preserve `jax.grad` and StableHLO compatibility.
  3. **`debt:4655` (`pme_order` forwarding, `D-04`)**: Validate `pme_order in (3, 4)` (raising `ValueError` otherwise) and pass `order=pme_order` into `make_spme_energy_fn` at:
     - `src/prolix/physics/system.py:375` (`make_energy_fn`)
     - `src/prolix/physics/flash_explicit.py:693`
     - `src/prolix/batched_energy.py:604, 613, 968`
     *(The fourth remaining call site, `src/prolix/api/bundle_md.py:1046`, is updated in PR 3 alongside other `bundle_md.py` edits.)*
- **Invariants**: `COULOMB_CONSTANT` unchanged; `jax.grad` / `@jax.custom_vjp` preserved; `StableHLO` export guardrails green; zero new import cycles; `KnobSurface` U1/U5 unchanged.
- **CPU Verification**:
  ```bash
  uv run pytest tests/physics/test_exclusions_contract.py tests/physics/test_dihedral_rank_contract.py tests/physics/test_pme_order_forwarding.py tests/physics/test_openmm_equivalence.py -q
  uv run pytest tests/test_stablehlo_export_guardrails.py tests/test_import_architecture.py -q
  python3 scripts/ci/import_graph.py
  uv run ruff check src/ && uv run ty check
  ```

### PR 2 — `fix/barostat-unwrap-and-scr-pressure` (base: PR 1)

- **Items**: `debt:4433` [P1] (`context.py`, `barostat.py`), `debt:4434` [P3] (items 1 & 3), `debt:4360` [P2]
- **Owned files**:
  - `src/prolix/physics/barostat.py`
  - `src/prolix/openmm/context.py`
  - `tests/physics/test_molecule_unwrap.py` *(new)*
  - `tests/openmm/test_scr_barostat_pressure.py` *(new)*
- **Design**:
  1. **`debt:4433` (JAX-jittable bond-graph spanning-forest unwrap, `D-05`)**:
     - Add a pure host-side helper `build_molecule_spanning_forest(n_atoms, bonds, molecule_indices)` in `src/prolix/physics/barostat.py` (no new import cycles) that runs BFS once at system-build time and returns level-batched / depth-ordered arrays `(parent_idx: np.ndarray, child_idx: np.ndarray, level_offsets: np.ndarray)` (or fixed-depth level edge pairs) plus component IDs.
     - Add a JAX-jittable helper `unwrap_positions_by_forest(pos, box, parent_idx, child_idx, ..., has_pbc)` using `jax.lax.fori_loop` over depth levels so each covalent edge is minimum-image unwrapped **after** its parent is resolved (zero Python graph traversal inside `@jax.jit` / `@eqx.filter_jit`).
     - Extend `IntegratorParams` (optional fields, defaulting to `None`) so `MC_Barostat_Step` (`barostat.py:23-85`) accepts the precomputed forest arrays directly; fall back to anchor-atom MIC only when the forest arrays are `None` (unbonded/monatomic atoms or rigid TIP3P waters where O–H $\approx 0.96\text{ Å} \ll L/2$).
     - Wire the same precomputed forest arrays into `ProlixContext`'s `_unwrap_molecules_and_com_jax` (`context.py:2267`), `_unwrap_whole_and_reconstruct_vs` (`context.py:2770`), and `_compute_virial` (`context.py:7444`).
  2. **`debt:4434` (items 1 & 3)**:
     - Perform the bond-graph component vs `molecule_indices` consistency assertion **host-side at build time** inside `build_molecule_spanning_forest` (never inside `jit`).
     - Create `tests/physics/test_molecule_unwrap.py` *(new)* covering long molecules ($> L/2$), batched ($B > 1$), and triclinic box geometries.
  3. **`debt:4360` (SCR barostat pressure for rigid water, `D-06`)**:
     - In `_apply_scr_barostat` (`context.py:7454`), replace all-atom `ke_total` with true **mass-weighted** molecular center-of-mass kinetic energy:
       $$K_{\text{mol}} = \tfrac{1}{2} \sum_m M_m \|\mathbf{v}_{\text{COM}, m}\|^2, \qquad \mathbf{v}_{\text{COM}, m} = \frac{\sum_{i \in m} m_i \mathbf{v}_i}{\sum_{i \in m} m_i}$$
       reusing the existing `self._mol_of_atom_jnp` segment map (`context.py:7494`) and per-atom masses — **NOT** `self._inv_mol_size_jnp` (number-averaged).
     - Add failing-first `tests/openmm/test_scr_barostat_pressure.py` *(new)* comparing rigid-water instantaneous pressure against an independent mass-weighted molecular-COM KE reference.
- **Invariants**: No edits to `settle.py` or BAOAB loop; `KnobSurface` U1/U5 untouched; `OpenMM` unit conversions preserved (`BAR_PER_AKMA_PRESSURE`).
- **CPU Verification**:
  ```bash
  uv run pytest tests/physics/test_molecule_unwrap.py tests/openmm/test_scr_barostat_pressure.py -q
  uv run pytest tests/test_redsox_openmm_knob_governance.py tests/test_import_architecture.py -q
  python3 scripts/ci/import_graph.py
  uv run ruff check src/ && uv run ty check
  ```

### PR 3 — `fix/ensemble-plan-baro-counter-and-unwrap` (base: PR 2; **rebase dependency: PR #69**)

- **Items**: `debt:4366` [P2], `debt:4433` (`ensemble_plan.py`), `debt:4434` (item 2), `debt:4655` (`bundle_md.py:1046`), `backlog:4988` [P2] (repro-first)
- **Owned files**:
  - `src/prolix/api/ensemble_plan.py`
  - `src/prolix/api/bundle_md.py`
  - `tests/test_ensemble_plan_baro_counter.py` *(new)*
- **Coordination Note**: PR #69 (`backlog:7387`, `debt:4365`) also modifies `src/prolix/api/ensemble_plan.py`. PR 3 **must** be rebased onto PR #69 once PR #69 lands on `main` (or branched after PR #69 merges) to avoid duplicate edits or conflicts.
- **Design**:
  1. **`debt:4366` (persistent barostat step counter, `D-07`)**: Persist `global_step` across `EnsemblePlan.run()` calls in state/plan metadata and pass it as the initial step index to `_chunk_body` (`ensemble_plan.py:2832`) so `((step_next // baro_int) > (step_i // baro_int))` (`:2670`) fires cleanly across repeated short `run(20)` calls with `barostat_interval=25`.
  2. **`debt:4433` (Morton barostat unwrap in `ensemble_plan.py`)**: Replace anchor-atom unwrap at `ensemble_plan.py:2073-2096,2730` by reusing the host-side `build_molecule_spanning_forest` + jittable `unwrap_positions_by_forest` helper from PR 2.
  3. **`debt:4434` (item 2)**: Replace replica-0-only molecule count in `ensemble_plan.py` (`~941` / barostat setup) with per-replica molecule counts (`(B,)` array).
  4. **`debt:4655` (`bundle_md.py:1046`)**: Validate `pme_order in (3, 4)` and forward `order=pme_order` into `make_spme_energy_fn(...)` at `src/prolix/api/bundle_md.py:1046`.
  5. **`backlog:4988` (`bundle_md.py:821` static-array warning)**: Run `physics_system_from_bundle` under `warnings.catch_warnings(record=True)` / `-W error::UserWarning` in a unit test; fix any field holding a JAX array if reproduced on `58cc48f`, otherwise lock in the regression test.
- **Invariants**: `KnobSurface` U1/U5 green; Morton NPT path behavior unchanged for single long `run()` calls; zero new lazy imports or cycles.
- **CPU Verification**:
  ```bash
  uv run pytest tests/test_ensemble_plan_baro_counter.py tests/test_redsox_openmm_knob_governance.py -q
  python3 scripts/ci/import_graph.py
  uv run ruff check src/ && uv run ty check
  ```

### PR 4 — `feat/equilibration-driver-cpu-and-validation-guards` (base: PR 3)

- **Items**: `backlog:7386` [P1] (CPU driver half), `debt:4384` [P2], `backlog:4985` [P2]
- **Owned files**:
  - `src/prolix/api/equilibration.py` *(new)*
  - `scripts/validation/_release_observables_helpers.py`
  - `tests/api/test_equilibration_driver.py` *(new)*
  - `tests/validation/test_release_observables_nan.py` *(new)*
  - `tests/physics/test_b1_protein_nl_pme_openmm_parity.py`
- **Design**:
  1. **`backlog:7386` (CPU-testable equilibration driver, `D-11`)**: Build staged `minimise -> NVT -> NPT` driver in `src/prolix/api/equilibration.py` on `ProlixSimulation` with `openmm.MonteCarloBarostat` (`mc`/`auto` mode — explicitly rejects `scr` pending GPU validation of `debt:4360`). Each build keeps its own box; writes per-build volume trace and atomic completion stamps so interrupted runs resume cleanly; hands off final positions + box vectors. Use clean top-level imports respecting `prolix.openmm`'s PEP 562 lazy `__getattr__` boundary (zero unallowlisted function-level lazy imports; `scripts/ci/import_graph.py` green). Pair with a `bathos`-compatible JSON metadata writer (cluster TIP3P NPT density run >25 ps stays deferred until Engaging SSH + GPU).
  2. **`debt:4384` (NaN H-bond persistence flagging, `D-12`)**: In `scripts/validation/_release_observables_helpers.py:1810-1824`, check `np.isfinite` on `(r_N, r_H, r_O)` per frame before computing `d_NO` / `cos_nho`. Propagate `NaN` (not `False`) for non-finite frames so the D-07 non-finite check catches partial blow-ups.
  3. **`backlog:4985` (dense OOM guard, `D-12`)**: In `tests/physics/test_b1_protein_nl_pme_openmm_parity.py:266`, skip or guard the dense `energy_fn(bundle.positions)` branch when estimated dense pair-matrix bytes exceed a threshold (e.g., 2 GiB), allowing the NL/PME branch to run without OOM.
- **Invariants**: No edits to `settle.py` or BAOAB loop; zero import cycles; zero unallowlisted lazy imports.
- **CPU Verification**:
  ```bash
  uv run pytest tests/api/test_equilibration_driver.py tests/validation/test_release_observables_nan.py -q
  python3 scripts/ci/import_graph.py
  uv run ruff check src/ && uv run ty check
  ```

### PR 5 — `docs/ffi-and-ruff-hygiene` (base: PR 4)

- **Items**: `backlog:7243` [P2] (local docs + `-W` gate), `debt:4138` [P3], `debt:4137` [P3]
- **Owned files**:
  - `docs/source/ffi.md` *(new)*
  - `docs/source/index.md` *(toctree entry for `ffi` if missing)*
  - `pyproject.toml` *(remove the 6 Ruff `per-file-ignores` at `:200-205` and `sharding.py` exclude at `:215`)*
  - `src/prolix/batched_energy.py` *(`E402` only — sequential after PR 1)*
  - `src/prolix/physics/sharding.py`
  - `src/prolix/physics/simulate.py`
  - `src/prolix/simulate.py`
  - `src/prolix/physics/system.py` *(`E731` lambdas only — sequential after PR 1)*
  - `src/prolix/tiling/xtrax_adapter.py`
- **Design**:
  1. **`backlog:7243` (local docs half)**: Author `docs/source/ffi.md` covering SPME/Pallas FFI caching, LRU eviction (`CachedSpmePlan`), and export fallback; keep `installation.md:101` as-is (already documents `num_stages=1`). Ensure `sphinx-build -W --keep-going -b html docs/source docs/_build/html` passes cleanly.
  2. **`debt:4138` (structural Ruff debt)**: Convert `E731` lambdas in `system.py` to `def` helpers, split `E702` semicolons in `physics/simulate.py`, hoist `E402` imports cleanly (respecting `scripts/ci/import_graph.py`), simplify `PLR0911` in `xtrax_adapter.py`, and remove the 6 entries from `[tool.ruff.lint.per-file-ignores]`.
  3. **`debt:4137` (legacy `sharding.py`, `D-08`)**: Restore a dedicated `ShardedPaddedSystem` dataclass in `src/prolix/physics/sharding.py` (minimal risk, unblocks `tests/physics/test_sharding.py` without breaking external importers) and remove the `pyproject.toml:215` `ty` exclude. Keep `batched_simulate.py` deprecation notice clean (`ty check` green).
- **Invariants**: Zero new cycles or lazy imports; `ruff check src/`, `ty check`, and `sphinx-build -W` all exit 0.
- **CPU Verification**:
  ```bash
  uv run ruff check src/
  uv run ty check
  python3 scripts/ci/import_graph.py
  sphinx-build -W --keep-going -b html docs/source docs/_build/html
  ```

---

## 4. Deferred GPU / Cluster / Release Work

The following items are explicitly **out of scope** for CPU-only Sprint 233 merges and resume once Engaging SSH + GPU capacity or release CI are available:

1. **`debt:4442` (GPU verification)**: Reproduce `'JVP with aliasing not supported'` on `pme_pallas.py:599,891` (`input_output_aliases={6: 0}`) on CUDA before altering kernel aliasing.
2. **`backlog:7386` (cluster density validation)**: Pre-registered TIP3P NPT density run (>25 ps) vs OpenMM on the exact `ProlixSimulation` equilibration driver path, plus fused-GPU vs host-`ProlixContext` parity under `bathos`.
3. **`backlog:7243` (release publishing)**: RTD remote build verification, PyPI non-prerelease `proxide`/`xtrax` pin audit, BSD-3/MIT `NOTICE` check, and Python 3.13 + CUDA wheel artifact publishing.
