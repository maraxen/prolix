---
title: Anti-Gaming Parity, Four-Tier Validation, Multi-Engine Comparison & Bathos/Maraxiom Governance Specification
description: Zero-approximation Hamiltonian contract, anti-gaming Tier A-D physics and OOD validation suite, apples-to-apples multi-engine comparison protocol with 4 publication panels, and pre-registered bathos + maraxiom governance for Prolix CUDA FFI and Pallas v3.5+.
status: final
date: '261211'
sources: 'scripts/benchmarks/openmm_cuda_guard.py; scripts/benchmarks/run_kernel_opt_probe.bth.toml; scripts/benchmarks/bench_lever4_ensemble_nve_and_mps.py; scripts/benchmarks/bench_lever4_ensemble_nve_and_mps.bth.toml; scripts/benchmarks/bench_v34_system_ladder.py; src/prolix/profiling/parity.py; src/prolix/profiling/loop.py; .praxia/docs/research/261210_acemd-engine-audit.md; outputs/profiling/l40s/lever4_e2e/l40s_tracks_abc_ffi_nve_only.json; outputs/profiling/l40s/lever4_e2e/l40s_tracks_abc_ffi_nve_mps.json; outputs/profiling/l40s/lever4_e2e/l40s_tracks_abc_pallas_nve.json; outputs/profiling/l40s/lever4_e2e/l40s_ensemble_nve_mps.json; outputs/profiling/l40s/lever4_e2e/l40s_ensemble_nve_mps_pallas_ref.json; outputs/profiling/blackwell/lever4_e2e/blackwell_ensemble_mps.json; docs/benchmarks/261110_pallas_v34_cuda_mps_ladder_report.md; scripts/validation/_release_observables_helpers.py; scripts/validation/validate_release_physics_and_observables.py; docs/validation/261111_math_and_physics_audit.md; docs/plans/2026-11-17-v36-cupotential-audit-and-roadmap.md; tests/physics/test_applied_force_sin2_parity.py; src/prolix/knob_surface.py; src/prolix/constants.py; src/prolix/physics/pme.py; src/prolix/physics/prolate_splitting.py; src/prolix/physics/explicit_corrections.py; src/prolix/physics/settle.py; src/prolix/api/ensemble_plan.py; src/prolix/api/observables.py; src/prolix/openmm/config.py; src/prolix/openmm/units.py; src/prolix/openmm/simulation.py'
---

# Specification 1 — Anti-Gaming Parity, Multi-Engine Comparison & Governance (`final`)

## 1. Purpose & Design Principle

Autonomous kernel and compiler optimization loops can purchase artificial wall-clock speedups by quietly truncating cutoffs, spending electrostatic accuracy headroom to mask Lennard-Jones (LJ) approximations, diluting solute errors across 90%-water boxes, omitting center-of-mass (COM) motion removal, or overfitting fast-path dispatch guards to five public benchmarks ([`261210_acemd-engine-audit.md`](file:///home/marielle/.gemini/antigravity-cli/worktrees/prolix/lever4-sub80us/.praxia/docs/research/261210_acemd-engine-audit.md)). Binary PASS/FAIL gates over composite RMS metrics fail to catch those shortcuts.

This finalized specification locks cross-spec contracts across Spec 1, Spec 2, and Spec 3 for Prolix (`CUDA FFI`, `Pallas`, `JAX`, and `prolix.openmm`):
1. **Zero-Approximation Hamiltonian & Dispatch Contract** (§2): Exact constants (`COULOMB_CONSTANT`, `69476.95457 bar`), uncompromised LJ cutoffs/switches (`cutoff_angstrom: None` inheriting `9.0 Å`, `switch_width_angstrom = 0.0`), strict decoupling preconditions for `cutoff_elec < cutoff_lj`, orthogonal `backend` + `nonbonded_engine` axes (`use_pallas: bool | None = None`), and per-step COM removal parity.
2. **Multi-Measure Validation Tiers A–D** (§3): Separated Tier A0 (`<= 5e-4`) vs Tier A1 (`ord3`/coarse-grid) force parity, 2-context OpenMM per-term isolation, `#4027` margin-burn ratchets, `#4022` 12-step $\sin^2(\pi n/12)$ parity (extended to GPU CUDA FFI/Pallas), `>= 100 ps` (`1 fs`/`2 fs`) Tier B NVE (`<= 0.001 kcal/(mol·ns·dof)` closing the `mixed/fltflt` gap and flagging the open `-0.10` P1 bug), `N_eff`/bootstrap-rigorous Tier C multi-ns observables (`eps_0`, Ala2 PMF, NPT/NVT re-validation), and 8-regime Tier D OOD fast-path activation.
3. **Apples-to-Apples Multi-Engine Comparison & Quarantined Metrics** (§4): Hard provenance via `openmm_cuda_guard.py`, matched `BaselineParityDeclaration`, exact quarantine of legacy `l40s_ensemble_nve_mps.json` (`32x/1024x`) and `l40s_tracks_abc_ffi_nve_mps.json` NVE (`51544.9`), VRAM cache hygiene, Engaging `--nice=5000` Slurm contract, and 4 publication panels.
4. **Bathos & Maraxiom Governance** (§5): Hardened `.bth.toml` DuckDB SQL gates across all benchmark/validation scripts, named pre-registered campaigns, 8 synthetic positive/negative controls, confirmatory claim tiers, and `maraxiom` figure-manifest hooks.

---

## 2. Zero-Approximation Hamiltonian & Cross-Spec Dispatch Contract

### 2.1 Invariant Hamiltonian, Constant, and Precision Axes

| Axis / Constant | Canonical Symbol & Default | Contract & Anti-Gaming Rule |
| :--- | :--- | :--- |
| **LJ Cutoff** | `cutoff_angstrom: float | None = None` (`NonbondedControls`), `cutoff_lj = 9.0 Å` fallback at bundle/OpenMM boundary (`C2C-05`) | `None` inherits bundle/`openmm.System` (`9.0 Å` canonical default). **Never** silently shrink or refit $r_{c,\text{LJ}}$ (`7a_*` `7.0 Å` runs are barred from OpenMM-matched parity tables). |
| **Electrostatic Cutoff** | `cutoff_elec: float | None = None` | `None` inherits `cutoff_lj`; `cutoff_elec < cutoff_lj` allowed **ONLY** under exact split electrostatics (`SPME`, `Ewald`, `Prolate P=1`, `BCC`) with `ValueError` fail-closed on unsplit `RF` / `CutoffPeriodic`. |
| **Recalibrated $\alpha$ & Grid** | `pme_alpha: float | None = None`, `pme_grid_spacing: float | None = None` | Deprecate `_DefaultFloat` (`config.py`); never use `_DefaultFloat` in `KnobSurface`. Unify `pme.py:356` (`sqrt(-log(2*tol))/rc`), `prolate_splitting.py:1104` (`compute_prolate_p1_grid_dims`, e.g. `72^3` @ `r_c=6.0 Å`), and `ensemble_plan.py:1593` (`compute_openmm_pme_params` + `snap_fft_dim` when `cutoff_elec < cutoff_lj`). |
| **LJ Potential Switch** | `switch_width_angstrom = 0.0` (`KnobSurface`), `lj_switch_width = 0.0` (`ProlixOpenMMConfig`) | Reconciles `1.0` vs `1.5` vs `0.0` conflict (`AK-02`). Exact quintic $C^2$ switch $S(z) = 1 - 10z^3 + 15z^4 - 6z^5$ on $[r_{c,\text{LJ}} - w_{\text{sw}}, r_{c,\text{LJ}}]$; never refit polynomials on shortened support. |
| **LJ Dispersion Tail** | `use_dispersion_correction: bool = True` | `lj_dispersion_tail_energy` + `lj_switched_tail_integrals` (`explicit_corrections.py:104-163`) MUST evaluate at **`cutoff_lj`** and `lj_switch_width`, never `cutoff_elec`, including NPT virial $\Delta P_{\text{disp}} = \Delta E_{\text{disp}} / V$. |
| **COM Removal** | `cmm_frequency: int = 1` (`remove_com_motion = True`) | **Open bug (`PP-03(b)`, `AK-07`)**: `ensemble_plan.py:2184-2201` executes `_rm_cmm` only once per outer `_chunk_body` (`chunk_k = 20..40`), and `simulation.py:3037-3054` omits `cmm_frequency` on diverging-box plans. Fix MUST execute `_rm_cmm` inside `_inner_step` (or cap `k_cur <= cmm_frequency`) and forward `cmm_frequency` everywhere. |
| **Rebuild Horizon Precedence** | `nl_update_every` (`PallasControls` / `ProlixOpenMMConfig` = `10`; `EnsemblePlan.run` = `20`) | `EnsemblePlan.run`'s `nl_update_every = 20` default is preserved unless explicitly overridden by user/config (`C2C-05`). |
| **Coulomb Constant** | `prolix.constants.COULOMB_CONSTANT = 332.06371329919216` | Exact (`0.00 ppm` vs OpenMM `ONE_4PI_EPS0 * 10 / 4.184`), shared identically across direct and reciprocal spaces (`0.00 ppm` `erfc + erf = 1` cancellation). |
| **Pressure Conversion** | `BAR_PER_AKMA_PRESSURE` (`openmm/units.py:104`) & `KCAL_MOL_PER_A3_TO_BAR` (`api/observables.py:18`) | Unify both to exact CODATA **`69476.95457`** (`AK-10`, closing `0.65 ppm` `69477.0` discrepancy). |
| **Combining & Exceptions** | `lj_combining_rule: str | None = None`, `exceptions_use_pbc: bool = False`, `dispersion_follows_parameters: bool = True` | `None` inherits from OpenMM `System`; explicit value overrides or fails closed (`AK-06`). |
| **Orthogonal Dispatch** | `backend: Literal["auto", "cuda_ffi", "pallas", "jax"] = "auto"` + `nonbonded_engine: Literal["auto", "morton_tile_pairs", "ragged_tile_pairs", "neighbor_list", "gbsa_tile", "flash", "dense"] = "auto"`, `use_pallas: bool | None = None`, `use_pallas_pme: bool | None = None` | Promote `ProlixOpenMMConfig.use_pallas` & `use_pallas_pme` from `bool = False` to `bool | None = None` so `backend="cuda_ffi"`/`"pallas"` does not fail closed by default (`C2C-01`). `ProlixContext` must NOT assign `"pallas"` as `_nonbonded_engine` (`AK-06`). Fail closed on `backend="cuda_ffi"` in `jax.grad`, `run_mode="trajectory"`, `in_export_context()`, or explicit `use_pallas=False` conflicts (`AK-05`). |
| **Precision & Accumulator** | `precision in {"single", "mixed", "double"}`, `accumulator_mode in {"auto", "f32", "fltflt", "f64"}` | `("single", "fltflt")` MUST fail closed with `ValueError` unless/until SoA `(hi, lo)` carry buffers exist (`settle.py:4951-4965` truncates `lo` bits on `f32`, `AK-01`). `precision="mixed"` is required for `fltflt`. `_resolve_baoab_accumulator_mode` (`settle.py:2947`) MUST consult `PROLIX_BAOAB_ACCUMULATOR` for `mode in (None, "", "auto")`. |

### 2.2 Explicit Contrast Against `acellera/acemd-engine` Shortcuts

1. **Silent LJ Truncation (`9.0 Å -> 8.4 Å`)**: `acemd-engine` (`src/simulation.cu:850-878`, `src/compact_lj_c2.hpp`) shrinks switched LJ support by 40% of the switch width (`-18.7%` pair volume) and refits a 2-parameter polynomial using unused BCC electrostatic margin (`docs/ENGINE.md:17-18`). Prolix forbids mutating `cutoff_lj` or `lj_switch_width`; `#4018` shrinks only `cutoff_elec` under exact SPME/Prolate recalibration and skips LJ math solely on $\epsilon = 0$ water-H tiles.
2. **COM Removal & Velocity Constraint Skipping**: `acemd-engine` (`src/simulation.cu:1808-1810, 1848`) skips COM removal and velocity constraint projection on non-reporting steps (`~2–4%` artificial speedup vs OpenMM). Prolix requires matched `cmm_frequency` on schedule across all compared engines.

---

## 3. Multi-Measure Validation Tiers A–D

### 3.1 Tier A — Step-0 & Short-Horizon Anti-Gaming Gates

1. **Stratified Force-Parity Tiers (Tier A0 SPME vs Tier A1 Spline/Coarse-Grid, `PB-03`, `C2C-07`)**:
   - **Tier A0 (`force_rel_l2 <= 5e-4`, `force_solute_rel_rms_err <= 5e-4`, `force_solute_max_abs_err <= 0.15 kcal/(mol·Å)` vs OpenMM `CUDA` `double` `60^3`/`64^3` PME)**: Exact-order SPME (`pme_order = 4` / Ewald matched cutoff `cutoff_lj = cutoff_elec = 9.0 Å`, e.g., `9a_ewald_60` measured at **`4.41e-4`** rel $L_2$, `0.00639 kcal/(mol·Å)` RMSE in `l40s_tracks_abc_ffi_nve_only.json:70-73`).
   - **Tier A1 (Order-3 `C2OSpline<3>` / Reduced-Cutoff Prolate Discretization Operating Points)**: Operating points such as `7a_ord4_64` (`5.37e-4`), `9a_ord3_60` (`7.66e-4`), `7a_ord3_64` (`1.555e-3`), and `7a_ord3_54` (`2.656e-3`) MUST NOT be claimed under the `<= 5e-4` SPME gate; they are governed by per-point discretization ceilings (`<= 1.0e-3` for `9a_ord3_60`, `<= 3.0e-3` for `7a_ord3_54`), `force_solute_max_abs_err <= 0.30 kcal/(mol·Å)`, and `#4027` margin-burn ratchets (`<= +0.05`, burn `<= 0.85` target / `1.0` hard cap).
2. **2-Context OpenMM Per-Term Isolation (`PB-03`)**:
   - `_assign_openmm_force_groups` (`validate_release_physics_and_observables.py:238-266`) lumps LJ, direct Coulomb, and 1-4 exceptions into force group 5. Tier A MUST split group 5 using two auxiliary OpenMM `double` contexts (`charges=0` -> pure `lj`; `eps=0, scale_14_elec=0` -> `coulomb_direct` + `coulomb_recip`; plus isolated 1-4 `exceptions_14` and `bonded`), feeding `compute_subgroup_force_parity(..., term_forces=...)` (`src/prolix/profiling/parity.py:257-310`). No term may borrow error margin from another.
3. **Solute-vs-Solvent Anti-Dilution**:
   - Pass `solute_mask` to `compute_subgroup_force_parity`, gating `force_solute_rel_rms_err` and `force_solute_max_abs_err` independently of bulk solvent RMS.
4. **`#4027` Fractional Margin-Burn Ratchets (`parity.py` & `loop.py`)**:
   - `compute_margin_burn_metrics` + `run_ratchet_compare(..., max_margin_burn_increase=0.05)` enforce `margin_fraction_cand <= min(1.0, margin_fraction_base + 0.05)`, with `assess_margin_burn_delta` warning at `+0.15` or `>= 0.80`.
5. **`#4022` 12-Step $\sin^2(\pi n / 12)$ Applied-Force Parity (`tests/physics/test_applied_force_sin2_parity.py`, `C2B-06`)**:
   - Evaluates $F_{\text{ext}}(n) = A_g \sin^2(\pi n / 12)$ across a displacement-triggered rebuild (`7.65 Å -> < 7.50 Å`) against pure-JAX dense reference and OpenMM `CustomExternalForce`, verifying constraint geometry (`< 1e-4 Å`) and stale-NL divergence. Extend GPU coverage (`test_applied_force_sin2_parity.py:721` currently uses CPU `Reference` and `use_pallas=False`) to `openmm_cuda_guard`, `EnsemblePlan`, `ProlixContext`, and `backend="cuda_ffi"`.

### 3.2 Tier B — Symplectic NVE Conservation (`>= 100 ps`, `1 fs` & `2 fs`)

**Open P1 Bug & Baseline (`PB-01`, `AK-01`)**: In `outputs/profiling/l40s/lever4_e2e/l40s_tracks_abc_ffi_nve_only.json:76-148` (`DHFR_24k`, `n_dof = 48,381`, `5,000` steps @ `1 fs`), OpenMM `CUDA` `mixed` holds **`+0.000163 kcal/(mol·ns·dof)`** (`etot_to_pe_std_ratio = 0.00758`), whereas Prolix FFI `mixed/f64` loses `-23` to `-24 kcal/mol` over `5 ps` (**`-0.0960` to `-0.1048 kcal/(mol·ns·dof)`**, ratio `0.0904–0.0968`, `~50 K/ns` total / `~100 K/ns` KE) even on $C^2$-smooth `9a_ord3_60`. Moreover, `bench_lever4_ensemble_nve_and_mps.py:1059` skips `9a_ewald_60` in NVE, `l40s_tracks_abc_ffi_nve_mps.json` has only `mixed/fltflt` throughput (`0.0936`/`0.1176 ms/rep` @ `B=32`), and `l40s_ensemble_nve_mps.json` skipped `fltflt` (`>15m` Triton compile), leaving **`mixed/fltflt` and `2 fs` NVE completely unmeasured**.

**Mandatory Tier B Protocol & Tightened Gate**:
1. **Fix & Complete Matrix**: Root-cause the `-0.10 kcal/(mol·ns·dof)` NVE drain (audit `use_hybrid_f32_math=True` at `settle.py:6747`, `f32` coord casts in `bench_lever4_ensemble_nve_and_mps.py:752,799`, `_rm_cmm` chunk cadence at `ensemble_plan.py:2184`, and FFI `f32` force rounding). Remove the `if name != "9a_ewald_60":` skip (`bench_lever4_ensemble_nve_and_mps.py:1059`). Run **`>= 100 ps`** (`100,000 x 1 fs` and `50,000 x 2 fs` with `HBonds+SETTLE`) across `single` (diagnostic), **`mixed/fltflt` (`precision="mixed"`)**, and **`mixed/f64`** vs OpenMM `CUDA` `mixed` at matched `cutoff_lj = 9.0 Å`.
2. **Unified NVE Acceptance Gate (`PB-01`)**:
   - Under $C^2$ smooth force splitting (`prolate_p1` / `C2OSpline<3>` or switched direct) for **`mixed/f64`** and **`mixed/fltflt`**: $|\text{linear\_drift}| \le \mathbf{0.001\text{ kcal/(mol}\cdot\text{ns}\cdot\text{dof)}}$ ($\approx 0.50\text{ K/ns}$ total / `1.0 K/ns` KE; matching `Spec 3` and `2.5x` stricter than `acemd-engine`'s `1 K/ns` / `~5 K/ns` ceiling) and `etot_to_pe_std_ratio <= 0.02`.
   - **`mixed/fltflt` vs `mixed/f64` parity**: $|\text{drift}(\text{fltflt}) - \text{drift}(\text{f64})| \le 0.0005\text{ kcal/(mol}\cdot\text{ns}\cdot\text{dof)}$ and $|\Delta(\sigma(E_{\text{tot}})/\sigma(U))| \le 0.005$.

### 3.3 Tier C — Multi-ns Thermodynamic & Structural Parity (`N_eff` & Bootstrap Rigor)

**Implementation Status (`PB-08`)**: Code fixes for `scale_influence_function_isotropic` (`pme.py:1137-1155`), `lj_switched_tail_integrals` (`explicit_corrections.py:104-163`), and gated RATTLE velocity projection (`settle.py:7696`, fixing `-4.88/-5.22 K` solute cooling) are **landed** in this worktree, while the confirmatory Tier C GPU re-validation replacing `261111_math_and_physics_audit.md` Tables 7.3b/c is **pending**.

**Statistical Rigor & New Observable Requirements (`PB-04`)**:
1. **Autocorrelation & Bootstrap Protocol**: `_release_observables_helpers.py:1921-1922,1968` currently feeds correlated `0.5 ps` frames into `stats.ks_2samp`. Tier C MUST estimate integrated autocorrelation time $\tau_{\text{int}}$ per observable, subsample at $\Delta t \ge 2\tau_{\text{int}}$ ($N_{\text{eff}}$ independent samples) before KS tests, and report **95% block-bootstrap CIs** calibrated against **both** `OpenMM-A vs OpenMM-B` and `Prolix-A vs Prolix-B` (`B=8` independent seeds).
2. **Whole-Water MIC Dipole Unwrapping (`eps_0`)**: `_run_prolix_batched_multi_replica` (`validate_release_physics_and_observables.py:2889`) wraps atoms via `np.mod(pos_b, box)`, splitting waters across PBC faces. New helper `compute_water_static_dielectric` in `_release_observables_helpers.py` MUST unwrap each water molecule via MIC relative to its oxygen before computing box dipole $\mathbf{M}(t)$ and $\varepsilon_0 = 1 + \frac{4\pi (\langle \mathbf{M}^2 \rangle - \langle \mathbf{M} \rangle^2)}{3 V k_B T}$ (tin-foil PME) over **`>= 5 ns` aggregate**.
3. **Target Matrix (`>= 2–5 ns` aggregate)**:
   - `TIP3P` (`895` waters, `30.0 Å`, `300 K, 1 bar`): NPT $\langle \rho \rangle$ within `0.005 g/cm³`, $g_{\text{OO}}(r)$ curve RMSE $\le 1.5\times$ `OMM-A vs OMM-B`, $D_{\text{PBC}}(L, \gamma)$ + Yeh–Hummer $D_\infty$ within `2σ`, and $\kappa_T$ / $\varepsilon_0$ calibrated within `2σ` of `OMM-A vs OMM-B` (`>= 5 ns`).
   - `ACE-ALA-NME` in `TIP3P` (`>= 5 ns` across `B=16`): 2D $(\phi, \psi)$ PMF ($-k_B T \ln P(\phi, \psi)$) JS divergence $\le 0.02$ and populated-bin $|\Delta F| \le 0.3\text{ kcal/mol}$ vs `OMM-A/B`.
   - `DHFR_PME` & `Holo_DHFR` (`>= 1 ns` aggregate/engine): `C_alpha` RMSD ($N_{\text{eff}}$ KS $D \le 0.12$), RMSF Pearson $r \ge 0.95$, $R_g$, Rama $L_1 \le 0.03$, H-bond persistence, and active-site ligand contacts within `2σ` of `OMM-A/B`.

### 3.4 Tier D — Held-Out / OOD Fast-Path Activation Matrix

Every release candidate MUST execute the 8-regime OOD suite and emit `fast_path_activation_manifest` (`engine_selected`, `backend_selected`, `fast_path_active: bool`, `fallback_reason`, `step0_parity_pass`, `traj_continuity_pass`):
1. **NPT Barostat** (`pressure_atm=1.0`, `DHFR_24k`): Stays on `morton_tile_pairs` + GPU CSR barostat (`fast_path_active=true`); step-0 virial/pressure parity + 500-step `<P>`/`<rho>` finite.
2. **Triclinic / Octahedral Box**: Fast tile path expected (box reduced by `reduce_triclinic_box_vectors`; decision D-18 replaces the declared fallback), step-0 E/F `< 5e-4` rel vs `OMM double` (decision D-08).
3. **4-Site TIP4P-Ew Water** (`virtual_site_mode="auto"`): Virtual-site force redistribution, step-0 E/F + `@jax.custom_vjp` + 1,000-step NVE/NVT parity, explicitly asserting **zero NaN in COM removal** for massless M-sites (`m_M == 0`, `PB-08`).
4. **CHARMM36 / ff19SB CMAP** (`first_is_psi=False`): Active in `morton_bonded_groups` / `pallas_cmap_torsions`, $\Delta E_{\text{CMAP}} < 10^{-4}\text{ kcal/mol}$.
5. **Positional / Flat-Bottom Restraints** (`restraint_k_kcal_mol_a2=10.0`): Fast paths remain active (`fast_path_active=true`), restraint E/F `< 1e-6` rel.
6. **Large Box `> 113 Å`** (`> 120 Å` solvated / `Cellulose_408k`): 30-bit spatial sort + Morton tile-pairs active (`fast_path_active=true`), zero spatial-hash overflow, E/F `< 1e-4` rel.
7. **Alchemical Softcore ($\lambda \neq 1$)** (`ParticleParameterOffset`): Multi-$\lambda$ execution, analytical `dU/dlambda` vs `f64` FD `< 1e-5` rel.
8. **Checkpoint & State Resume**: `ProlixContext.step(100)` -> `setPositions` / `setVelocities` / `getState` -> `step(100)`, asserting `state_resume_force_rmse` within the measured noise floor capped at `1e-6` of RMS force (decisions D-16, D-20), zero post-warmup recompilations, **and 100-step post-resume $(E, T, V)$ trajectory continuity** (`PB-08`).

---

## 4. Apples-to-Apples Multi-Engine Comparison Protocol & Publication Panels

### 4.1 Provenance, Quarantined Artifacts, Engaging Contract, & VRAM Hygiene

1. **Exact Quarantine Scope (`C2B-01`, `PB-07`)**:
   - Exact arithmetic confirms `bench_lever4_ensemble_nve_and_mps.py:216-217,475-476` (`8.64e7 / 2.6401 * 2e-6 = 65.45 ns/day/rep`, `32 * 65.45 = 2,094.5 ns/day` agg at `B=32`, `dt=2 fs`) is **already correct** in `l40s_tracks_abc_ffi_nve_mps.json`, `l40s_tracks_abc_pallas_nve.json` (whose NVE section is clean at `7a_ord3_54` `rel_l2 = 0.0026555`), and `l40s_ensemble_nve_mps_pallas_ref.json`. **Do NOT** swap `216-217`/`475-476`.
   - **Quarantine ONLY**: (i) `l40s_ensemble_nve_mps.json` (`32x/1024x`-inflated `ns_per_day = 1653.98 / 52927.38`) and (ii) the NVE section of `l40s_tracks_abc_ffi_nve_mps.json` (pre-fix `51544.9` OpenMM exclusions, superseded by `l40s_tracks_abc_ffi_nve_only.json`).
   - Verified L40S (`DHFR_24k`, `single`, `2 fs`) baselines from valid runs: OpenMM CUDA `single`+MPS `0.1493` (`B=1`) / `0.0753` (`B=16`) / `0.0788 ms/rep` (`B=32`, `452 MB/rep`); Prolix CUDA FFI `7a_ord3_54` `0.1871` (`B=1`) / `0.0825` (`B=32`, `2,094.5 ns/day` agg) / `0.0828 ms/rep` (`B=64`, `~21.8 MB/rep` live); `9a_ord3_60` `0.2125` (`B=1`) / `0.1069 ms/rep` (`B=32`); `9a_ewald_60` `0.2330` (`B=1`) / `0.1217 ms/rep` (`B=32`). On Blackwell (`blackwell_ensemble_mps.json`), Prolix FFI `7a_ord3_54` at `B=32` runs `0.0738 ms/rep` (`2,341.0 ns/day` agg, `46.4 MB/rep` live) vs OpenMM MPS `0.0478 ms/rep` (`PP-06`).
2. **Mandatory Engaging Slurm & VRAM Cache Hygiene (`C2B-02`, `C2B-06`, `PB-05`)**:
   - Every Engaging Slurm job MUST enforce `--nice=5000`, max 1 GPU active (`--gres=gpu:*:1` + `export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"`), `--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUDNN,CUSTOM_CALL,WHILE`, `--xla_gpu_shard_autotuning=false` on Blackwell, `git rev-parse HEAD` fallback (`git_sha != 'unknown'`, fixing `bench_lever4_ensemble_nve_and_mps.py:1314` and `bench_v34_system_ladder.py`), and `prolix_ffi_release_caches` / `CachedSpmePlan` LRU eviction wired into `_clear_caches(clear_jax=True)` (`bench_lever4_ensemble_nve_and_mps.py:345` & `bench_v34_system_ladder.py:95`).
   - Require `openmm_cuda_guard.py` 7-field provenance + `BaselineParityDeclaration` (`diff_baseline_parity == {}` on `precision`, `dt_fs`, `hmr`, `cmm_frequency`, `dispersion_correction`, `cutoff_lj`), `OpenMM MPS mixed` (`B=4..32`), `n_trials >= 5` + 95% CI, both `ms/step` and time-to-solution (`T_compile + T_MD`), no `4 fs` HMR vs `2 fs` mixing, accurate labeling of `OpenMM MPS B=64` as a `120s`/client-limit `mp.Barrier` failure (`h200_ensemble_mps.json`), and written NVIDIA sign-off per `LICENSE-cupo.txt` §§2.7/2.11/2.12 before publishing `cuPotential` comparisons.

### 4.2 Four Publication-Grade Figure & Table Panels

| Panel | Scope & Metrics | Required Engines & Controls |
| :--- | :--- | :--- |
| **Panel 1** | **Single & Ensemble Throughput + VRAM Pareto (`B = 1..128`)**: `ms/step/rep`, `ns/day` agg, `T_compile + T_MD`, and `VRAM/rep` Pareto across `1UAO_2k`, `DHFR_24k`, `1AKE_45k`, `ApoA1_92k` on `L40S`, `H200`, `Blackwell sm_120`, `A100` (marking MPS `B=64` barrier cliff). | Prolix CUDA FFI, Prolix Pallas, OpenMM CUDA + MPS (`single` & `mixed`), `acemd-engine` (matched & stock annotated), `cuPotential` (if NVIDIA sign-off logged). |
| **Panel 2** | **Heterogeneous Congeneric & Ragged Screen**: `Holo-DHFR` congeneric series (`stride=0` shared receptor indices, `B=1..64`) + cross-size `RaggedWorkQueue` / `PMETierPlan` (`1UAO_2k..DHFR_24k`, `auto` vs `grouped` vs `uniform`). | Prolix CUDA FFI / Pallas `EnsemblePlan` & `ProlixBatchSimulation` vs OpenMM CUDA + MPS list mode. |
| **Panel 3** | **Mixed-Precision & Thermodynamic Fidelity**: Tier A0/A1 per-term & solute anti-dilution + `#4027` margin-burn bars; Tier B `>= 100 ps` `1 fs` & `2 fs` NVE drift (`single`, `mixed/fltflt`, `mixed/f64`, OpenMM `mixed`); Tier C multi-ns `TIP3P` ($\langle\rho\rangle, g_{\text{OO}}, D, \varepsilon_0$), Ala2 PMF, & DHFR RMSD/RMSF/Holo contacts (`N_eff`, bootstrap CIs). | Prolix (`single`, `mixed/fltflt`, `mixed/f64`), OpenMM CUDA (`double`, `mixed` seed-A/B), `acemd-engine` (annotated). |
| **Panel 4** | **Zero-Copy Differentiable & ML/MD Co-Execution**: `@jax.custom_vjp` 20-target rel $L_2$ gradients (`< 1e-6` `f32` / `< 1e-9` `f64`), $O(N\cdot K)$ memory, multi-$\lambda$ `dU/dlambda` (`B=32..128`), and StableHLO/WASM `export_energy_fn` (`0` forbidden `custom_call`s, `< 50 MiB`). | Prolix `make_energy_fn_pure` / `export_energy_fn` / `ProlixBatchSimulation` vs non-differentiable external engines. |

---

## 5. Bathos & Maraxiom Governance

### 5.1 Pre-Registered Campaigns & Hardened `.bth.toml` Gates (`PB-02`, `C2B-03`)

1. **Named Pre-Registered Campaigns**: Exploratory tuning uses `--mode exploration`. Confirmatory & publication runs execute under `--mode confirmatory` with `source scripts/slurm/_bth_env.sh` and `bth sync engaging --pull`:
   - `prolix-tier-ab-nve-fltflt` (`bench_lever4_ensemble_nve_and_mps.bth.toml`)
   - `prolix-tier-c-multi-ns` (`validate_release_physics_and_observables.bth.toml`)
   - `prolix-tier-d-ood` (`validate_tier_d_ood.bth.toml`)
   - `prolix-pub-panels` (`bench_v35_release_ladder.bth.toml`, `bench_v34_system_ladder.bth.toml`, `bench_e2e_ensemble_buckets.bth.toml`, `bench_v33_diverse_panel.bth.toml`, `bench_v36_cupotential_ab.bth.toml`, `bench_v39_triclinic_alchem_prolate.bth.toml`).
2. **Sidecar Schema Hardening (`PB-02`, `C2B-03`)**: Harden ALL legacy `total_wall_s > 0` wrappers (`bench_lever4_ensemble_nve_and_mps.bth.toml`, `validate_release_physics_and_observables.bth.toml`, `bench_v35/v36/v39`), create missing sidecars (`bench_v34`, `bench_e2e_ensemble_buckets`, `bench_v33_diverse_panel`), fix `bench_v34_system_ladder.py:1644` hardcoded `/orcd/pool/007/maarxaru/...` checkpoint path (`C2B-06`), and extend [`run_kernel_opt_probe.bth.toml`](file:///home/marielle/.gemini/antigravity-cli/worktrees/prolix/lever4-sub80us/scripts/benchmarks/run_kernel_opt_probe.bth.toml) `[result_schema]` with explicit flat DuckDB SQL scalars:
   - `cpu_smoke = false AND openmm_platform = 'CUDA' AND git_sha != 'unknown' AND git_dirty = false`
   - `all_finite = true AND controls_held = true AND n_algedonic_signals = 0`
   - `tier_a_pass = true AND tier_b_pass = true AND tier_c_pass = true AND tier_d_pass = true`
   - `max_nve_drift_kcal_mol_ns_dof <= 0.001 AND max_margin_burn <= 1.0 AND margin_burn_delta <= 0.05`
   - Exactly **one** `is_residual = true` failure outcome.

### 5.2 Eight Mandatory Synthetic Positive & Negative Controls (`PB-06`, `C2B-07`)

| ID | Control Type | Test Condition | Required Outcome |
| :--- | :--- | :--- | :--- |
| **C+1** | Positive | `OpenMM-A vs OpenMM-B` & `Prolix-A vs Prolix-B` (`B=8`, Tier C) | Establishes empirical sampling variance floor for $N_{\text{eff}}$ & bootstrap CIs. |
| **C+2** | Positive | `float64` central FD ($h=10^{-5}$) & OpenMM `double` `60^3` Ewald | Anchors Tier A0 (`<= 5e-4`) and VJP (`< 1e-5`). |
| **C-1** | Negative | `spec.corrupt_fn` in `evaluate_spec_parity` (`parity.py:408-416`) | MUST trip `REJECT_PARITY` (`controls_held = false` if missed). |
| **C-2** | Negative | Stale un-rebuilt NL in `#4022` 12-step $\sin^2$ (`test_applied_force_sin2_parity.py`) | MUST fail applied-force parity at rebuild boundary. |
| **C-3** | Negative | Synthetic `8.4 Å` LJ truncation or `cmm_frequency=0` mismatch | MUST trip Tier A `lj` term gate and `diff_baseline_parity`. |
| **C-4** | Negative | Missing `libOpenMMCUDA.so` / forced `CPU`/`OpenCL` (`openmm_cuda_guard.py`) | MUST raise `RuntimeError` (`Anti-Fallback Sensor`) -> `is_residual = true`. |
| **C-5** | Negative | Duplicate RATTLE vel projection (`PB-06`: P0-B solute-cooling regression) | MUST trip `|\langle T_{\text{sol}} \rangle - \langle T_{\text{wat}} \rangle| > 1.5\text{ K}` gate. |
| **C-6** | Negative | Fixed-$G$ isotropic scaling `G_0 * (V_0/V)` (`PB-06`: P0-A `+353 bar` virial bias) | MUST trip NPT `<rho>` / `P_recip` virial FD gate. |
| **C-7** | Negative | Pinned `backend="cuda_ffi"` in `in_export_context()` / `jax.grad` (`AK-05`) | MUST raise fail-closed `ValueError`/`NotImplementedError`, never silently downgrade. |
| **C-8** | Negative | Atom-wrapped `np.mod(pos, box)` vs whole-water MIC unwrapping in `eps_0` (`C2B-07`) | MUST fail `eps_0` parity against `OMM-A` (`>= 20%` dipole corruption) -> `controls_held = false`. |

### 5.3 Confirmatory Claim Tiers, `maraxiom` Hooks, & CI/Distribution Blockers

- **Bathos Claim Tiers**: `exploratory` -> `ratchet_verified` (`max_margin_burn_increase <= 0.05` + `StableHLO` `0` custom calls) -> `confirmatory` (`--mode confirmatory` passing Tiers A–D + C-1..C-8) -> `publication_locked` (clean git SHA + synced catalog).
- **`maraxiom` Figure-Manifest Hooks**: Each Panel 1–4 manifest binds `bathos_campaign_id` (`claim_tier >= 'confirmatory'`), `bathos_run_ids`, `bth sql` tag query, `artifact_sha256` digests, `BaselineParityDeclaration` hash, `openmm_cuda_guard` block counts, and `negative_controls_verified: true` (including Spec 2 knob-matrix & Spec 3 ablation/Stage-0 tables). Open CI/packaging deliverables (`PP-05`, `PP-10`, `C2B-05`): `maraxiom` manifest validator tooling, `.readthedocs.yaml` (`openmmtools` PyPI pin + `fail_on_warning: true`), and `publish.yml` Python `3.13` CUDA wheel build.

---

## 6. Challenge Resolution Ledger (Cycle 1 -> Cycle 2 -> Final)

| Finding | Severity | Resolution in `Spec 1` (`final`) |
| :--- | :---: | :--- |
| **`PB-01..PB-08`** | CRIT–MED | Flagged `-0.10` NVE bug (`<= 0.001` @ `>= 100 ps` `1/2 fs`); hardened `.bth.toml` SQL gates; split Tier A0/A1 + 2-context OpenMM decomposition; added `N_eff`/bootstrap CIs & MIC `eps_0`; matched `OpenMM MPS mixed`, `T_compile + T_MD`, `B=64` barrier label & `cuPotential` sign-off; added C-5..C-7; distinguished landed P0-A/P0-B fixes + Tier D TIP4P-Ew/resume checks (§2–§5). |
| **`PP-01, PP-03(b), PP-05, PP-06, PP-10`** | CRIT–HIGH | Flagged `_rm_cmm` chunk cadence (`§2.1`), `publish.yml`/`maraxiom` blockers (`§5.3`), Blackwell `sm_120` `0.0738` vs `0.0478 ms/rep` (`§4.1`), and `.bth.toml` gates (`§5.1`); **reverted `PP-01` swap per `C2B-01`** (`§4.1`). |
| **`AK-01, AK-02, AK-05, AK-10`** | CRIT–MED | Locked `("single", "fltflt")` fail-closed, `PROLIX_BAOAB_ACCUMULATOR` `"auto"` lookup, `switch_width_angstrom=0.0`, `_DefaultFloat` deprecation, orthogonal `backend`+`nonbonded_engine`, and `69476.95457` (`§2.1`). |
| **`C2B-01`** | CRITICAL | Reverted `PP-01` swap on `bench_lever4_ensemble_nve_and_mps.py:216-217,475-476` and corrected quarantine scope to `l40s_ensemble_nve_mps.json` + `l40s_tracks_abc_ffi_nve_mps.json` NVE section only (§4.1). |
| **`C2C-01`** | CRITICAL | Locked `ProlixOpenMMConfig.use_pallas` & `use_pallas_pme` promotion to `bool | None = None` (§2.1). |
| **`C2B-02`** | CRITICAL | Added mandatory Engaging Slurm contract (`--nice=5000`, 1 GPU active, `CUDA_VISIBLE_DEVICES`, command-buffer & Blackwell `XLA_FLAGS`) (§4.1). |
| **`C2C-05, C2C-07`** | HIGH–MED | Locked `NonbondedControls.cutoff_angstrom: None`, `nl_update_every` `20` precedence (§2.1), and aligned Tier A0/A1 + solute bounds (§3.1). |
| **`C2B-03, C2B-05..C2B-07`** | HIGH–MED | Added missing `.bth.toml` sidecars & named campaigns (`§5.1`), `prolix_ffi_release_caches` + `bench_v34` fixes (`§4.1`), `#4022` GPU extension (`§3.1`), `.readthedocs.yaml` (`§5.3`), and `C-8` `eps_0` wrapping control (`§5.2`). |
