# Lever 4 L40S NVE/MPS JSON Quarantine Ledger (W0-BRANCH-MERGE)

**Date:** 2026-12-11  
**Spec Reference:** `.praxia/docs/specs/261211_anti-gaming-parity-and-engine-comparison-spec.md` §4.1 (`C2B-01`); `.praxia/docs/specs/261211_prolix-master-backlog-dag-and-publication-roadmap.md` (`W0-BRANCH-MERGE`).

---

## 1. Quarantined Artifacts & Sections (Do NOT Cite)

| Artifact / Section | Defect | Superseded By |
| :--- | :--- | :--- |
| `outputs/profiling/l40s/lever4_e2e/l40s_ensemble_nve_mps.json` (entire file) | Early legacy output recorded `32x` / `1024x` inflated `ns/day` values (`1653.98 / 52927.38`) from pre-fix reporting logic. | `outputs/profiling/l40s/lever4_e2e/l40s_tracks_abc_pallas_nve.json` (`32568049`) & `l40s_tracks_abc_ffi_nve_mps.json` (`32550076` MPS/Ensemble sections) |
| `outputs/profiling/l40s/lever4_e2e/l40s_tracks_abc_ffi_nve_mps.json:1287-1313` (`nve` section ONLY) | Captured BEFORE OpenMM `_build_openmm_explicit_system` HBonds exception-list fix (`commit eff2408`), giving spurious OpenMM force discrepancy (`51,544.9`). **MPS & Ensemble sections in this file remain valid (`7a_ord3_54` FFI `B=32: 0.0825 ms/rep`).** | `outputs/profiling/l40s/lever4_e2e/l40s_tracks_abc_ffi_nve_only.json` (`32652259`, `bathos run 0a5e5054`) |

---

## 2. Preserved & Verified Artifacts / Code

- **`scripts/benchmarks/bench_lever4_ensemble_nve_and_mps.py:216-217, 475-476`**: **VERIFIED EXACT** (`8.64e7 / 2.6401 * 2e-6 = 65.45 ns/day/rep`; `32 * 65.45 = 2,094.5 ns/day agg` at `dt = 2.0 fs`). Must NOT be altered.
- **`outputs/profiling/l40s/lever4_e2e/l40s_tracks_abc_pallas_nve.json`** (Slurm `32568049`, `bathos run 402af5bf`): clean post-fix Pure Pallas MPS/Ensemble/NVE baseline (`9a_ewald_60 RMSE=0.00639, max=0.0372, rel=4.41e-4`).
- **`outputs/profiling/l40s/lever4_e2e/l40s_tracks_abc_ffi_nve_only.json`** (Slurm `32652259`, `bathos run 0a5e5054`): clean post-fix FFI `Part NVE` matching Pallas bit-for-bit (`openmm_mixed_nve drift=+0.000163`, `prolix_nve -0.0960` to `-0.1048 kcal/(mol*ns*dof)` — active Wave 1 drain target `#4071`).
- **`outputs/profiling/l40s/lever4_e2e/l40s_ensemble_nve_mps_pallas_ref.json`**: clean reference `ns/day` math.
