# Debt #4071: water constraint test, outcome `supported`

Run `2703b563` (job 34142051, CPU float64, 16 seeds, 200 ps), sidecar
`scripts/benchmarks/bench_water_constraint_4071.bth.toml` (branch `run/4071-water`, 77ee00f),
campaign `7507be9e`. `git_sha` is "unknown" in the output (pushed checkout without git metadata).

Drift, kcal/(mol*ns*dof), mean [95% CI]:

| Arm | dt 1.0 fs | dt 0.5 fs |
|---|---|---|
| A production step | -0.0995 [-0.1019, -0.0971] | -0.0126 [-0.0129, -0.0123] |
| B reference SHAKE + RATTLE | -0.0000 [-0.0000, 0.0000] | -0.0000 [-0.0000, 0.0000] |
| C = A + rigid projection before half drift | -0.0012 [-0.0013, -0.0011] | -0.0002 |
| D = A with only the Horn fit replaced | -0.0000 [-0.0000, 0.0000] | 0.0000 |
| N damped (negative control, expect -0.01) | -0.0099 | -0.0099 |

Not covered (from the sidecar): float32 forces, hybrid float32 SETTLE/RATTLE, periodic boundaries, PME,
solute. So this does not show how much of the DHFR drift it explains.
