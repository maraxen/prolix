# Sprint 233 Decision Ledger

- **Status:** Draft (Phase 1 adversarial review — Round 2)
- **Base Commit:** `origin/main` @ `58cc48f`
- **Paired Spec:** [261230_sprint-hardening-and-correctness-spec.md](../specs/261230_sprint-hardening-and-correctness-spec.md)

---

### D-01 — Stack order and PR #69 rebase boundary
- **Decision:** Use a 6-branch linear stack (`PR 0: spec/ledger` -> `PR 1: energy/dihedral/pme_order` -> `PR 2: barostat unwrap/SCR` -> `PR 3: ensemble_plan baro counter & unwrap` -> `PR 4: equilibration driver/guards` -> `PR 5: docs/ruff/sharding`). Place all `src/prolix/api/ensemble_plan.py` edits in PR 3 and explicitly rebase PR 3 onto PR #69 (`backlog:7387`, `debt:4365`) once PR #69 merges.
- **Rationale:** Keeps P1 physics fixes (`debt:4386`, `debt:4433`) unblocked by PR #69 while preventing merge conflicts in `ensemble_plan.py`.
- **Rejected alternatives:** (a) Bundling `ensemble_plan.py` edits into PR 1/PR 2 (would conflict immediately with PR #69); (b) One monolithic PR (unreviewable, mixes physics fixes with Ruff/docs churn).

### D-02 — `debt:4386` exclusion contract (`make_energy_fn` / `make_energy_fn_pure`)
- **Decision:** Fail loudly with `ValueError` when `excl_idx is None` and `exclusion_spec is None` on any system with non-empty `bonds`, unless the caller explicitly passes `allow_no_exclusions=True` (plain function kwarg, not a `KnobSurface` field). No silent derivation and no silent zero-exclusions. Preserve empty `(n_atoms, 0)` silently only when `bonds` is empty/absent.
- **Rationale:** Silent zero-exclusions causes catastrophic 1-2/1-3 overcounting without warning, violating fail-loudly semantics while avoiding unnecessary breakage for monatomic LJ tests.
- **Rejected alternatives:** (a) Emit a `UserWarning` and continue (still returns silently wrong energies in automated runs); (b) Silently derive exclusions from `bonds` (masks missing `ExclusionSpec` / 1-4 scaling bugs); (c) Add a new `KnobSurface` field (triggers unnecessary `redsox` U1/U5 surface expansion for a pure API contract check).

### D-03 — `backlog:4999` canonical `dihedral_params` layout
- **Decision:** Keep rank-3 `(N_dihedrals, N_terms, 3)` as the canonical internal layout in `bonded.py` and `analytical_forces.py`, clarify `typing.py:78-80` and `bonded.py:133` comments/docstrings to match, and promote rank-2 `(N_dihedrals, 3)` inputs to `(N_dihedrals, 1, 3)` through a single validated boundary helper (raising `ValueError` for invalid ranks or last dim `!= 3`).
- **Rationale:** Multi-term Fourier dihedrals genuinely require `(N_dihedrals, N_terms, 3)`. Promoting rank-2 cleanly unblocks `test_openmm_equivalence.py` without breaking existing rank-3 callers or `bundle_md.py`'s rank-agnostic slicing.
- **Rejected alternatives:** (a) Flattening everything to rank-2 (breaks multi-term Fourier torsions); (b) Silently broadcasting without rank validation (hides shape bugs).

### D-04 — `debt:4655` PME order forwarding across all `make_spme_energy_fn` call sites
- **Decision:** Validate `pme_order in (3, 4)` and forward `order=pme_order` (default `4`) at every `make_spme_energy_fn` call site missing it: `src/prolix/physics/system.py:375`, `src/prolix/physics/flash_explicit.py:693`, and `src/prolix/batched_energy.py:604,613,968` in PR 1; `src/prolix/api/bundle_md.py:1046` in PR 3. Matches `make_energy_fn_pure` (`system.py:601-603`) and Morton `ensemble_plan.py:1959-1969`.
- **Rationale:** Eliminates silent fallback to order 4 when order 3 is requested across all SPME entry points.
- **Rejected alternatives:** (a) Fixing only `system.py:375` (leaves `flash_explicit.py`, `batched_energy.py`, and `bundle_md.py` silently ignoring order 3); (b) Raising `NotImplementedError` for order 3 (inconsistent with `make_energy_fn_pure`).

### D-05 — `debt:4433` / `debt:4434` JAX-jittable spanning-forest molecule unwrap
- **Decision:** Precompute bond-graph BFS spanning forests **host-side at build time** (`build_molecule_spanning_forest` in `barostat.py`, including the `debt:4434` #1 `molecule_indices` consistency assertion), and perform level-batched edge minimum-image unwrapping inside JAX via `jax.lax.fori_loop` (`unwrap_positions_by_forest`). Pass the precomputed forest arrays explicitly via optional `IntegratorParams` fields to `MC_Barostat_Step`, and share the same helper with `ProlixContext` (PR 2) and Morton `EnsemblePlan` (PR 3). Keep anchor-atom MIC solely as fallback when forest arrays are absent (unbonded atoms / rigid TIP3P water).
- **Rationale:** Proteins like DHFR span $> L/2$ from any single anchor atom; anchor-atom MIC tears covalent bonds across PBC on NPT acceptance moves and corrupts both virial and acceptance energy. Host-side precomputation keeps the `@eqx.filter_jit` / `@jax.jit` hot path purely array-based.
- **Rejected alternatives:** (a) Running Python BFS inside `@jax.jit` (fails tracing); (b) Requiring larger boxes ($L > 2 \times \text{protein diameter}$, wastes solvent volume).

### D-06 — `debt:4360` SCR barostat mass-weighted molecular COM kinetic energy
- **Decision:** Pair the molecular-COM finite-difference virial in `ProlixContext._apply_scr_barostat` with true **mass-weighted** molecular COM kinetic energy $K_{\text{mol}} = \tfrac{1}{2} \sum_m M_m \|\mathbf{v}_{\text{COM}, m}\|^2$ where $\mathbf{v}_{\text{COM},m} = (\sum_{i \in m} m_i \mathbf{v}_i) / (\sum_{i \in m} m_i)$, reusing `self._mol_of_atom_jnp` (`context.py:7494`) and per-atom masses — NOT `self._inv_mol_size_jnp`.
- **Rationale:** Virial theorem consistency requires kinetic and virial terms under the same coordinate scaling generator. Pairing molecular virial with atomic KE overcounts internal constrained DOF by $\sim N_{\text{mol}} k_B T / V$ ($\approx +1.4\text{ kbar}$ in liquid water); unweighted velocity averaging is wrong for heteronuclear molecules like water ($m_{\text{O}} \approx 16 m_{\text{H}}$).
- **Rejected alternatives:** (a) Number-averaged COM velocity via `inv_mol_size` (wrong mass weighting for water); (b) Switching `_compute_virial` to atomic scaling without constraint virial terms (still wrong for rigid water).

### D-07 — `debt:4366` persistent barostat step counter across `EnsemblePlan.run()` calls
- **Decision:** Thread a persistent `global_step` counter across `EnsemblePlan.run()` calls into `_chunk_body` (`ensemble_plan.py:2832`) instead of hard-coding `jnp.int32(0)`.
- **Rationale:** Preserves exact move cadence when callers chunk equilibration or trajectory collection into `run(20)` calls with `barostat_interval=25`.
- **Rejected alternatives:** Attempting a barostat move on step 0 of every `run()` call (biases short-chunked ensembles by over-sampling volume moves).

### D-08 — `debt:4137` disposition of `src/prolix/physics/sharding.py`
- **Decision:** Restore a dedicated `ShardedPaddedSystem` dataclass in `src/prolix/physics/sharding.py` rather than deleting the module outright, and remove the `pyproject.toml:215` `ty` exclude.
- **Rationale:** Minimal-blast-radius fix that restores `tests/physics/test_sharding.py` and clears `ty` diagnostics without breaking any downstream scripts or docs referencing `sharding.py`.
- **Rejected alternatives:** Deleting `sharding.py` and `test_sharding.py` (higher risk of breaking unindexed scripts/examples).

### D-09 — `debt:4684` flat-bottom diagnostic sidecar aside correction
- **Decision:** Record the factual correction here instead of mutating the run-time sidecar: the explanatory aside on branch `diag/261230-flat-bottom-precision` (`666b983`) incorrectly states that flat-bottom `k` and `r0` are `float32` in double mode. The outcome of run `dc0b4a52` is unaffected.
- **Rationale:** Preserves immutability of recorded experiment sidecars under `bathos` rules.
- **Rejected alternatives:** Editing the sidecar post-run (violates run-record immutability).

### D-10 — Exclusions & deferrals verified against `origin/main` (`58cc48f`)
- **Decision:** Exclude `backlog:4987` (`typing.py` stubs gone; real `eqx.Module` classes at `:281` and `:592`), `debt:4654` (`_shake_water_fltflt_core` gone; `_rattle_shake_cluster_fltflt_vec3` already uses `lax.fori_loop`), and `backlog:4857` (`disable_cell_list` already wired at `ensemble_plan.py:5216,6224`; remaining 3 inert fields emit explicit `UserWarning`). Defer `debt:4442` (`pme_pallas.py` aliasing JVP check), `backlog:7386` cluster TIP3P NPT density validation, and `backlog:7243` RTD/PyPI release publishing until GPU/SSH/release infra are available.
- **Rationale:** Avoids redundant churn on already-fixed code and avoids speculative kernel edits without CUDA reproduction.

### D-11 — `backlog:7386` CPU equilibration driver scope & barostat restriction
- **Decision:** Build the staged `minimise -> NVT -> NPT` driver (`src/prolix/api/equilibration.py`) on `ProlixSimulation` with `openmm.MonteCarloBarostat` (`mc`/`auto` mode only), explicitly rejecting `scr` pending GPU validation of `debt:4360`. Each build keeps its own box, writes per-build volume traces and atomic completion stamps for restartability, and uses clean top-level imports respecting `prolix.openmm`'s PEP 562 boundary. Defer the >25 ps TIP3P density validation run vs OpenMM to Engaging SSH + GPU.
- **Rationale:** Delivers a testable, restartable driver on CPU now without relying on an unvalidated SCR barostat or blocked cluster access.
- **Rejected alternatives:** (a) Blocking the driver implementation on Engaging SSH (stalls testable infrastructure); (b) Allowing `scr` before `debt:4360` is fixed and validated.

### D-12 — `debt:4384` NaN H-bond propagation & `backlog:4985` dense memory guard
- **Decision:** In `_release_observables_helpers.py:1810-1824`, check `np.isfinite` on `(r_N, r_H, r_O)` per frame and emit `NaN` (not `False`) for non-finite frames so the D-07 non-finite check catches partial blow-ups. In `tests/physics/test_b1_protein_nl_pme_openmm_parity.py:266`, skip the dense `energy_fn(bundle.positions)` branch when estimated dense pair-matrix bytes exceed a threshold (e.g., 2 GiB) so the NL/PME branch runs without OOM.
- **Rationale:** Prevents silent masking of blown-up trajectories in release observables and unblocks the NL/PME parity test without needing >14 GiB dense allocations.
- **Rejected alternatives:** (a) Dropping non-finite frames silently in H-bond persistence (hides blow-ups); (b) Marking the entire `b1` parity test skipped on all proteins (loses NL/PME coverage).
