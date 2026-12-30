Vendored OpenMM 8.3.1 Reference gold for campaign `nonbonded-omm-parity`.

Emit (Reference platform only):

    uv run --extra openmm python scripts/experiments/nl_omm_parity.py --emit-oracle --probe water --out outputs/nonbonded_omm_parity/emit_nl.json
    uv run --extra openmm python scripts/experiments/flash_omm_parity.py --emit-oracle --probe water --out outputs/nonbonded_omm_parity/emit_flash.json
    uv run --extra openmm python scripts/experiments/nl_omm_parity.py --emit-oracle --probe 1vii --out outputs/nonbonded_omm_parity/emit_nl_1vii.json

Commit `nl_water.json` / `flash_water.json` / `nl_1vii.json` plus this README.
Record sha256 in `MANIFEST` after emit. Do not use CUDA OpenMM as the energy
oracle.

NL water gold: two LJ particles, pair at 8.5 Å (inside the OpenMM switch window),
cutoff 9 Å, switch 8 Å, CutoffPeriodic, 20 Å cubic box.

Flash water gold: same geometry, cutoff = MIC diameter (10 Å for the 20 Å box),
no switching.

NL 1vii gold: solvated 1VII (ff19SB + amber14/tip3p water, addHydrogens +
addSolvent padding=0.8 nm), OpenMM Reference PME + NL cutoff/switch matching
`REGRESSION_EXPLICIT_PME` (cutoff/alpha/grid), switch = cutoff - 1.0 Å,
dispersion correction off. Vendored energy/forces/positions/box/charges/LJ
params. The comparison is in `tests/physics/test_1vii_nl_nonbonded_parity.py` and
`nl_omm_parity.py`.

NL 1vii 64^3 gold (`nl_1vii_g64.json`, spec 261223 FR-8): the arrays of `nl_1vii.json` unchanged,
with energy and forces re-evaluated on a 64^3 PME grid. Emitted on the cluster by
`scripts/slurm/emit_nl_1vii_grid.slurm` (not by the commands above); the file is absent until that
job has run, and the job writes its MANIFEST line.

NL 1vii frames (`nl_1vii_frames.npz`, FR-3): 20 frames from
`scripts/slurm/emit_nl_1vii_frames.slurm`; absent until that job has run.
