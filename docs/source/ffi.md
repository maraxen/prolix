# CUDA XLA FFI Kernels (`prolix.ffi`)

Prolix ships optional, clean-room **CUDA XLA FFI** kernels in `src/prolix/ffi/` for fused nonbonded tile-pair evaluation (`prolix.ffi.nonbonded`) and graph-capturable fused SPME (`prolix.ffi.spme`). The Python wrappers carry **zero `prolix.*` dependencies** and fall back cleanly to Pallas/Triton or pure JAX whenever the compiled `_prolix_ffi_cuda*.so` library is absent or incompatible with the current backend.

## Build & Runtime Selection

The compiled library is searched alongside `src/prolix/ffi/` as `_prolix_ffi_cuda<EXT_SUFFIX>` (or any matching `_prolix_ffi_cuda*.so`). On Linux with a CUDA GPU outside export mode, FFI dispatch is controlled by environment variables and explicit backend selection:

- `PROLIX_FFI_SPME=1` (also accepts `true`, `yes`, `on`): opts into fused CUDA XLA FFI SPME when `backend="auto"`.
- `backend="cuda_ffi"`: requires FFI preconditions and raises `ValueError`/`RuntimeError` if unavailable (`require_ffi_spme`).
- `backend="pallas"` or `backend="jax"`: bypasses FFI dispatch unconditionally.

If `PROLIX_FFI_SPME` is enabled on GPU but `_prolix_ffi_cuda*.so` fails to load or register (`jax.ffi.register_ffi_target(..., platform="CUDA", api_version=1)`), Prolix emits a single `RuntimeWarning` with `ffi_spme_last_error()` and falls back to Pallas/JAX.

## Fused SPME Plan Caching & LRU Eviction

In `src/prolix/ffi/spme_cuda.cu`, the fused SPME kernel (charge spread + cuFFT R2C + reciprocal `G_grid` multiply / Parseval energy + cuFFT C2R + analytical spline gather for `order in {3, 4}`) dynamically loads `libcufft` (`dlopen`/`dlsym`, zero link-time `NEEDED libcufft.so`) and caches plans per `(device_ordinal, B, kx, ky, kz)` key in `CachedSpmePlan`:

- Each `CachedSpmePlan` holds its `r2c_plan` and `c2r_plan` cuFFT handles, shared `work_area`, `mesh_buf`, `qhat_buf`, and monotonic `last_used` timestamp.
- Per-device plan count is bounded by `kMaxSpmePlansPerDevice = 4`. When adding a new plan at capacity, `EvictLruSpmePlanForDeviceLocked` destroys the least-recently-used plan for that device (freeing its cuFFT handles and device buffers) before inserting the new entry.
- Python callers can release all cached plans explicitly via `prolix.ffi.prolix_ffi_release_caches()`, which invokes `ProlixSpmeReleaseCaches` and returns the number of destroyed plans (`0` on CPU-only or non-FFI builds).

## Export & CPU Fallback Semantics

`prolix.ffi.spme` detects active StableHLO export contexts by checking `sys.modules.get("prolix.export")` for `in_export_context()` without importing `prolix.*`, preserving the zero-dependency leaf invariant. `can_use_ffi_spme(...)` returns `False` (falling back to pure JAX / Pallas) whenever any of the following hold:

- `sys.platform != "linux"` or `jax.default_backend() != "gpu"`
- `in_export=True` or `prolix.export.in_export_context()` is active
- `interpret=True` (Pallas interpret mode)
- `dtype != jnp.float32`
- `is_triclinic=True`
- `order not in (3, 4)`
- `backend in ("pallas", "jax")` or (`backend == "auto"` and `PROLIX_FFI_SPME` is unset/false)

When lowering inside `with prolix.export.export_context():`, the resulting StableHLO contains zero CUDA FFI custom calls, keeping exported artifacts portable across CPU and WebAssembly targets.
