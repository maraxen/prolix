# 1vii neighbor-list residual: per-term decomposition against OpenMM

Run `29d1497c` (job 34166883, CPU, jax 0.10.2, OpenMM 8.3.1 Reference), sidecar
`scripts/experiments/nl_1vii_term_decomp.bth.toml`, registered outcome **localized**. All controls held.
The remote checkout had no git metadata (`git_sha` "unknown"); the code was pushed from branch
`exp/261222-1vii-term-decomp` at 4982122.

| Term | Prolix - OpenMM (kcal/mol) |
|---|---|
| Total (production path) | -8.649 |
| Reciprocal | -8.599 |
| LJ direct | -0.052 (float64: -2e-11) |
| Coulomb direct | +0.002 (float64: +2e-9) |
| 1-4 exceptions | +0.00004 |

Reciprocal carries 99.4% of the summed absolute differences. This is **not parity**: the strict xfail stays.

Diagnostics (they gate nothing): with both engines at a 64^3 grid the reciprocal difference is
-0.286 kcal/mol, against -8.599 at the gold's 32^3 grid. Prolix uses spline order 4. The sidecar notes
this does not by itself separate discretisation settings from a defect.

Not established: that OpenMM's spline order explains the rest (OpenMM's order was not read in this run);
force error; whether -0.29 at 64^3 is within tolerance (it exceeds 0.1).

Next probe: Prolix against OpenMM at matched spline order and grid. It needs Prolix to support the
order OpenMM uses, which is unchecked.

## Blind step-back review (`rev_d3c5d1820aac`)

PIVOT (scores 4/4/3/4/3). "localized" is supported; the cause is not. Open explanations: (a) spline order 4
against 5 (OpenMM's order is inferred from upstream source, not recorded in the run); (b) a Prolix
spread/deconvolution defect; (c) a constant offset up to about 0.29. Caveats: dirty tree at run time, campaign
created after the run, the JSON is not hash-verified against the catalog, and the JSON records float64
positions where the sidecar says float32. Next: exact Ewald k-sum plus SPME at orders 4 and 5 on the gold arrays.

## Discrimination run `27bdb3eb` (job 34171850): outcome `spline_order`

All controls held. Exact Ewald k-sum (reciprocal + self + background) -155783.175 kcal/mol.

| At 32^3 | Value | Minus exact |
|---|---|---|
| NumPy SPME order 4 | -155788.8414 (Prolix differs by 0.0016) | -5.67 |
| NumPy SPME order 5 | -155780.2438 (OpenMM differs by 2e-7) | +2.93 |

The 32^3 residual is spline order, not a Prolix spread or deconvolution defect. At 64^3 the errors are
-0.27 (order 4) and +0.02 (order 5). Not established: force accuracy; Pallas, GPU or triclinic paths;
whether either 32^3 setting is acceptable. The strict xfail stays until parity is redefined (matched order,
or a registered tolerance).
