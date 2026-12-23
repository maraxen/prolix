# Optional CUDA FFI kernels

Prolix ships two optional CUDA kernels, exposed through JAX's XLA FFI, that can replace parts of the
default nonbonded and PME (SPME) paths on NVIDIA GPUs. They are off unless you opt in, and every
path that uses them has a non-FFI fallback.

```{warning}
**GPU verification of these paths is pending.** The code and the GPU-gated tests exist, but this page
does not report speedups or parity results, and none were read from a tracked record when it was
written. Do not treat the FFI path as validated for production use until a tracked GPU run says so.
```

This page is written from the source: `src/prolix/ffi/` (Python wrappers and CUDA sources),
`scripts/build_ffi_cuda.py`, `setup.py`, and every `PROLIX_FFI_*` read in `src/`.

## What is shipped

| Piece | File | Notes |
| :--- | :--- | :--- |
| Nonbonded forward kernel | `src/prolix/ffi/warp_nonbonded.cu` | 1-atom-per-lane 32x32 Morton tile-pair direct nonbonded kernel. The header comment describes an exclusion-free fast path, a shared-memory j-tile, 8-atom quarter skipping and warp-level LJ skipping. Forward only. |
| Nonbonded wrapper | `src/prolix/ffi/nonbonded.py` | Registers target `prolix_warp_nonbonded_fwd_f32` (symbol `ProlixWarpNonbondedFwdF32`). Exposes `ffi_nonbonded_tile_pairs_fwd`. |
| Fused SPME kernel | `src/prolix/ffi/spme_cuda.cu` | Spread, cuFFT R2C, k-space `G_grid` multiply with optional Parseval energy, cuFFT C2R, and spline gather, for PME orders 3 and 4. cuFFT is loaded dynamically, so the library has no link-time `libcufft` dependency (see the header comment near line 32). |
| SPME wrapper | `src/prolix/ffi/spme.py` | Registers target `prolix_spme_fused_f32` with instantiate and execute handlers. Exposes `ffi_spme_fused_f32` and `prolix_ffi_release_caches`. |

Both wrappers load one shared library, `src/prolix/ffi/_prolix_ffi_cuda<EXT_SUFFIX>`, with `ctypes.CDLL`
(`nonbonded.py` and `spme.py`, `_find_cuda_ffi_so`). The library is looked up next to the module. If it
is missing, the wrappers report `Compiled _prolix_ffi_cuda*.so not found` and treat the FFI as unavailable.

## Environment variables

| Variable | Read in | Effect |
| :--- | :--- | :--- |
| `PROLIX_FFI_NONBONDED` | `src/prolix/ffi/nonbonded.py` (`ffi_enabled`) | When set to `1`, `true`, `yes` or `on` (case-insensitive, whitespace stripped), enables the nonbonded FFI for `backend="auto"` dispatch in `src/prolix/physics/pallas_tile_pairs.py`. Any other value, or unset, leaves it off. |
| `PROLIX_FFI_SPME` | `src/prolix/ffi/spme.py` (`ffi_spme_enabled`) | Same parsing. Enables the fused SPME FFI for `backend="auto"` in `src/prolix/api/ensemble_plan.py`, `src/prolix/openmm/context.py` and `src/prolix/profiling/specs.py`. |
| `PROLIX_BUILD_CUDA` | `setup.py` | Set to `0` to skip building the CUDA extension. This is a build-time variable and is not read at runtime. |
| `PROLIX_CUDA_ARCHS` | `scripts/build_ffi_cuda.py` (`filter_cuda_archs`), `setup.py` | Semicolon, comma or space separated SM list. Default `80;89;90;100;120`. Entries are dropped when the detected `nvcc` is too old (see below). If nothing survives, the build uses `80`. |
| `CUDA_HOME`, `CUDA_PATH`, `CXX` | `scripts/build_ffi_cuda.py`, `setup.py` | Locate `nvcc`, the CUDA headers and libraries, and the host C++ compiler. |

The benchmark scripts `scripts/benchmarks/bench_ablation_4076.py` and
`scripts/benchmarks/bench_lever4_ensemble_nve_and_mps.py` copy these two variables into their output
records, so a run's flag state can be read back from its JSON.

## Opt-in versus explicit backend

There are two ways to reach the FFI paths.

- **`backend="auto"` (the default).** The FFI is used only when the matching `PROLIX_FFI_*` flag is on
  and every requirement below holds. Otherwise the existing path runs. This is the only route that
  depends on the environment variable.
- **`backend="cuda_ffi"`.** Set on the engine or config (for example the `backend` field in
  `src/prolix/openmm/config.py`). The flag is ignored. The code calls `require_ffi_nonbonded` or
  `require_ffi_spme`, which raise `ValueError` or `RuntimeError` when a requirement is not met or the
  library does not load. There is no silent fallback.

## Requirements

The nonbonded path (`can_use_ffi_nonbonded` and `require_ffi_nonbonded` in `nonbonded.py`) needs all of:

- not `interpret`, not inside a StableHLO export context, and not `deterministic_forces`;
- `float32` forces;
- an orthorhombic box (`is_triclinic` is false);
- unit alchemical lambda (`unit_lam` true);
- no LJ-PME (`has_ljpme` false) and no LJ switch (`lj_switch_width` 0);
- an electrostatics mode of Ewald, prolate P=1, reaction field or Coulomb;
- Linux, `jax.default_backend() == "gpu"`, and the library loaded with its symbol registered.

The SPME path (`can_use_ffi_spme` and `require_ffi_spme` in `spme.py`) needs: not `interpret`, not export,
`float32`, not triclinic, PME order 3 or 4, Linux, a GPU backend, and a loaded library.

The engine layers add their own restrictions, which are checked before the kernels are reached:

- `src/prolix/api/ensemble_plan.py` (around lines 204–211): `backend="cuda_ffi"` requires
  `nonbonded_engine` to be `auto` or `morton_tile_pairs`, and refuses `accumulator_mode="fltflt"`. At run
  time (around lines 4162–4176) it requires inference mode, outside export, not double precision, not
  `fltflt`, and not `use_pallas=False`.
- `src/prolix/openmm/config.py` (around lines 217–240): `backend` of `cuda_ffi` or `pallas` is rejected
  with `precision="double"`, `use_pallas=False`, or `accumulator_mode="fltflt"`. `cuda_ffi` is also
  rejected with `deterministic_forces=True`.
- `src/prolix/openmm/simulation.py` (around lines 2555–2570): `cuda_ffi` is rejected for trajectory
  execution, `use_lj_pme`, non-periodic systems, and implicit solvent.

The export guarantee is enforced by tests. `tests/physics/test_ffi_warp_nonbonded.py` has a test whose
docstring says `export_context()` must lower to zero custom-call targets even with
`PROLIX_FFI_NONBONDED=1`.

## Fallback behaviour

| Situation | Result |
| :--- | :--- |
| Flag off (or unset), `backend="auto"` | No FFI. The existing path runs. |
| Flag on, GPU present, library fails to load | One `RuntimeWarning` per process, then the existing path. For nonbonded the message says "falling back to Pallas". For SPME it says "falling back to Pallas/JAX". |
| Flag on, not on a GPU or not on Linux | `ffi_available()` returns false before the library is loaded. No warning is emitted. |
| Flag on, a requirement not met (for example triclinic or LJ-PME) | Silent fallback. `can_use_ffi_*` returns false. |
| `backend="cuda_ffi"` and a requirement not met or the library missing | Exception from `require_ffi_*`. No fallback. |

## Building the library

Requirements: `nvcc` (from `CUDA_HOME`, `CUDA_PATH`, `PATH`, or the `nvidia.cuda_nvcc` wheel), and JAX's
FFI headers (`jax.ffi.include_dir()` must contain `xla/ffi/api/ffi.h`).

Option 1, the stdlib-only builder (intended for environments where `setuptools` is awkward):

```bash
uv run python scripts/build_ffi_cuda.py
```

Option 2, the extension build:

```bash
uv run python setup.py build_ext --inplace
```

Set `PROLIX_BUILD_CUDA=0` to skip either step. If `nvcc` or the JAX headers are missing, `setup.py`
skips the extension with no error.

What the builder does, from `scripts/build_ffi_cuda.py`:

- compiles `warp_nonbonded.cu` and `spme_cuda.cu` into one shared library with `-std=c++17 -O3 --use_fast_math`;
- uses the architectures from `PROLIX_CUDA_ARCHS`, dropping `100` and later for `nvcc` older than 12.8,
  `90` and later for `nvcc` older than 12.0, and `89` for `nvcc` older than 11.8;
- tries several link profiles (static `libstdc++` with static or shared `cudart`, then rpath variants);
- accepts a profile only if `ctypes.CDLL` loads the library in a subprocess with `PATH=/usr/bin:/bin`
  and all three symbols resolve (`ProlixWarpNonbondedFwdF32`, `ProlixSpmeFusedInstantiateF32`,
  `ProlixSpmeFusedExecuteF32`).

The output path is `src/prolix/ffi/_prolix_ffi_cuda<EXT_SUFFIX>`.

## Verification status

- Unit tests exist under `tests/physics/` (`test_ffi_warp_nonbonded.py`, `test_ffi_spme.py`,
  `test_ffi_warp_coulomb_only_split.py`). The GPU-dependent cases are gated on a CUDA device. CPU fallback
  cases run without one.
- `scripts/validation/verify_ffi_pr64_67.py` and `scripts/slurm/verify_ffi_pr64_67.slurm` are a harness
  that runs the FFI tests with `PROLIX_FFI_NONBONDED=1` and `PROLIX_FFI_SPME=1` set, then runs a second
  pytest call with those variables removed, and writes a JUnit XML for each. Neither was run for this page.
- No speedup, memory or parity numbers are stated here. Re-run on a GPU, under `bth`, before citing any.
