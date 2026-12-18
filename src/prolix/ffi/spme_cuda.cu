// Clean-room graph-capturable CUDA XLA FFI fused SPME kernel (spread + cuFFT R2C +
// k-space G_grid mul / Parseval energy + cuFFT C2R + analytical spline gather) for order in {3, 4}.

#include "xla/ffi/api/ffi.h"

#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace ffi = xla::ffi;

namespace {

constexpr uint32_t kFullMask = 0xFFFFFFFFu;
constexpr int32_t kBlockSize = 256;
constexpr int32_t kWarpsPerBlock = kBlockSize / 32;  // 8
constexpr int32_t kMaxSpmePlansPerDevice = 4;

// C2OSpline<3> coefficients (matching prolix.constants.C2OSPLINE3_S_COEFFS).
constexpr float kC2oS3C3 = 8.12993714f;
constexpr float kC2oS3C4 = -42.75175137f;
constexpr float kC2oS3C5 = 73.29978769f;

// Minimal C ABI definitions for dynamic libcufft loading (zero link-time NEEDED libcufft.so).
using cufftHandle = int;
using cufftResult = int;
using cufftReal = float;
using cufftComplex = float2;

constexpr cufftResult kCufftSuccess = 0;
constexpr int kCufftR2C = 0x2a;
constexpr int kCufftC2R = 0x2c;

struct CufftApi {
  cufftResult (*create)(cufftHandle*) = nullptr;
  cufftResult (*destroy)(cufftHandle) = nullptr;
  cufftResult (*set_auto_allocation)(cufftHandle, int) = nullptr;
  cufftResult (*make_plan_many)(
      cufftHandle, int, int*, int*, int, int, int*, int, int, int, int, size_t*) = nullptr;
  cufftResult (*set_work_area)(cufftHandle, void*) = nullptr;
  cufftResult (*set_stream)(cufftHandle, cudaStream_t) = nullptr;
  cufftResult (*exec_r2c)(cufftHandle, cufftReal*, cufftComplex*) = nullptr;
  cufftResult (*exec_c2r)(cufftHandle, cufftComplex*, cufftReal*) = nullptr;
  void* dl_handle = nullptr;
  bool loaded = false;
  std::string error;
};

struct SpmePlanKey {
  int32_t device_ordinal;
  int32_t B;
  int32_t kx;
  int32_t ky;
  int32_t kz;

  bool operator==(const SpmePlanKey& o) const {
    return device_ordinal == o.device_ordinal && B == o.B && kx == o.kx && ky == o.ky &&
           kz == o.kz;
  }
};

struct SpmePlanKeyHash {
  size_t operator()(const SpmePlanKey& k) const {
    size_t h = std::hash<int32_t>{}(k.device_ordinal);
    h ^= std::hash<int32_t>{}(k.B) + 0x9e3779b9u + (h << 6) + (h >> 2);
    h ^= std::hash<int32_t>{}(k.kx) + 0x9e3779b9u + (h << 6) + (h >> 2);
    h ^= std::hash<int32_t>{}(k.ky) + 0x9e3779b9u + (h << 6) + (h >> 2);
    h ^= std::hash<int32_t>{}(k.kz) + 0x9e3779b9u + (h << 6) + (h >> 2);
    return h;
  }
};

struct CachedSpmePlan {
  cufftHandle r2c_plan = 0;
  cufftHandle c2r_plan = 0;
  void* work_area = nullptr;
  float* mesh_buf = nullptr;
  cufftComplex* qhat_buf = nullptr;
  uint64_t last_used = 0;
};

std::mutex& GetSpmeMutex() {
  static auto* mtx = new std::mutex();
  return *mtx;
}

CufftApi& GetCufftApi() {
  static auto* api = new CufftApi();
  return *api;
}

std::unordered_map<SpmePlanKey, std::unique_ptr<CachedSpmePlan>, SpmePlanKeyHash>& GetPlanMap() {
  static auto* map =
      new std::unordered_map<SpmePlanKey, std::unique_ptr<CachedSpmePlan>, SpmePlanKeyHash>();
  return *map;
}

uint64_t& GetSpmeLruClock() {
  static auto* clock = new uint64_t(0);
  return *clock;
}

void TouchSpmePlanLocked(CachedSpmePlan* plan) {
  if (plan != nullptr) {
    plan->last_used = ++GetSpmeLruClock();
  }
}

int32_t CountSpmePlansForDeviceLocked(int32_t eff_dev) {
  int32_t n = 0;
  for (const auto& kv : GetPlanMap()) {
    if (kv.first.device_ordinal == eff_dev) {
      ++n;
    }
  }
  return n;
}

void DestroyCachedSpmePlanLocked(int32_t eff_dev, CachedSpmePlan* plan) {
  if (plan == nullptr) {
    return;
  }
  int prev_dev = 0;
  const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
  if (!have_prev || prev_dev != static_cast<int>(eff_dev)) {
    (void)cudaSetDevice(static_cast<int>(eff_dev));
  }
  const CufftApi& cufft = GetCufftApi();
  if (cufft.destroy != nullptr) {
    (void)cufft.destroy(plan->r2c_plan);
    (void)cufft.destroy(plan->c2r_plan);
  }
  plan->r2c_plan = 0;
  plan->c2r_plan = 0;
  if (plan->work_area != nullptr) {
    (void)cudaFree(plan->work_area);
    plan->work_area = nullptr;
  }
  if (plan->mesh_buf != nullptr) {
    (void)cudaFree(plan->mesh_buf);
    plan->mesh_buf = nullptr;
  }
  if (plan->qhat_buf != nullptr) {
    (void)cudaFree(plan->qhat_buf);
    plan->qhat_buf = nullptr;
  }
  if (have_prev && prev_dev != static_cast<int>(eff_dev)) {
    (void)cudaSetDevice(prev_dev);
  }
}

void EvictLruSpmePlanForDeviceLocked(int32_t eff_dev) {
  auto& map = GetPlanMap();
  auto victim = map.end();
  uint64_t oldest = ~uint64_t{0};
  for (auto it = map.begin(); it != map.end(); ++it) {
    if (it->first.device_ordinal != eff_dev) {
      continue;
    }
    if (victim == map.end() || it->second->last_used < oldest) {
      oldest = it->second->last_used;
      victim = it;
    }
  }
  if (victim == map.end()) {
    return;
  }
  DestroyCachedSpmePlanLocked(eff_dev, victim->second.get());
  map.erase(victim);
}

void EvictSpmePlansToCapLocked(int32_t eff_dev) {
  while (CountSpmePlansForDeviceLocked(eff_dev) >= kMaxSpmePlansPerDevice) {
    const int32_t before = CountSpmePlansForDeviceLocked(eff_dev);
    EvictLruSpmePlanForDeviceLocked(eff_dev);
    if (CountSpmePlansForDeviceLocked(eff_dev) >= before) {
      break;
    }
  }
}

template <typename FnPtr>
bool ResolveCufftSym(void* handle, const char* name, FnPtr* out) {
  dlerror();
  void* sym = dlsym(handle, name);
  if (sym == nullptr) {
    return false;
  }
  *out = reinterpret_cast<FnPtr>(sym);
  return true;
}

bool TryLoadCufftFromHandle(void* handle, CufftApi* out) {
  CufftApi cand;
  const bool ok = ResolveCufftSym(handle, "cufftCreate", &cand.create) &&
                  ResolveCufftSym(handle, "cufftDestroy", &cand.destroy) &&
                  ResolveCufftSym(handle, "cufftSetAutoAllocation", &cand.set_auto_allocation) &&
                  ResolveCufftSym(handle, "cufftMakePlanMany", &cand.make_plan_many) &&
                  ResolveCufftSym(handle, "cufftSetWorkArea", &cand.set_work_area) &&
                  ResolveCufftSym(handle, "cufftSetStream", &cand.set_stream) &&
                  ResolveCufftSym(handle, "cufftExecR2C", &cand.exec_r2c) &&
                  ResolveCufftSym(handle, "cufftExecC2R", &cand.exec_c2r);
  if (!ok) {
    return false;
  }
  cand.dl_handle = handle;
  cand.loaded = true;
  *out = std::move(cand);
  return true;
}

bool EnsureCufftLoadedLocked(std::string* err_out) {
  CufftApi& api = GetCufftApi();
  if (api.loaded) {
    return true;
  }
  if (TryLoadCufftFromHandle(RTLD_DEFAULT, &api)) {
    return true;
  }
  const char* const candidates[] = {"libcufft.so.11", "libcufft.so.12", "libcufft.so"};
  std::string errs;
  for (const char* lib_name : candidates) {
    dlerror();
    void* handle = dlopen(lib_name, RTLD_LAZY | RTLD_LOCAL);
    if (handle == nullptr) {
      const char* msg = dlerror();
      errs += std::string(lib_name) + ": " + (msg ? msg : "dlopen failed") + "; ";
      continue;
    }
    if (TryLoadCufftFromHandle(handle, &api)) {
      return true;
    }
    errs += std::string(lib_name) + ": missing required cufft symbols; ";
    dlclose(handle);
  }
  api.error = "Unable to load libcufft dynamically (" + errs + ")";
  if (err_out != nullptr) {
    *err_out = api.error;
  }
  return false;
}

int32_t ResolveEffectiveDeviceOrdinal(int32_t device_ordinal) {
  int dev_count = 0;
  const cudaError_t cnt_err = cudaGetDeviceCount(&dev_count);
  if (device_ordinal >= 0 && (cnt_err != cudaSuccess || device_ordinal < dev_count)) {
    return device_ordinal;
  }
  int cur_dev = 0;
  if (cudaGetDevice(&cur_dev) == cudaSuccess && cur_dev >= 0 &&
      (cnt_err != cudaSuccess || cur_dev < dev_count)) {
    return static_cast<int32_t>(cur_dev);
  }
  return 0;
}

CachedSpmePlan* FindSpmePlan(
    int32_t device_ordinal, int32_t B, int32_t kx, int32_t ky, int32_t kz) {
  const int32_t eff_dev = ResolveEffectiveDeviceOrdinal(device_ordinal);
  std::lock_guard<std::mutex> lock(GetSpmeMutex());
  auto& map = GetPlanMap();
  auto it = map.find(SpmePlanKey{eff_dev, B, kx, ky, kz});
  if (it == map.end()) {
    return nullptr;
  }
  TouchSpmePlanLocked(it->second.get());
  return it->second.get();
}

ffi::Error GetOrCreateSpmePlan(
    int32_t device_ordinal,
    int32_t B,
    int32_t kx,
    int32_t ky,
    int32_t kz,
    CachedSpmePlan** out_plan) {
  const int32_t eff_dev = ResolveEffectiveDeviceOrdinal(device_ordinal);
  std::lock_guard<std::mutex> lock(GetSpmeMutex());
  auto& map = GetPlanMap();
  const SpmePlanKey key{eff_dev, B, kx, ky, kz};
  auto it = map.find(key);
  if (it != map.end()) {
    TouchSpmePlanLocked(it->second.get());
    *out_plan = it->second.get();
    return ffi::Error::Success();
  }

  std::string dl_err;
  if (!EnsureCufftLoadedLocked(&dl_err)) {
    return ffi::Error::Internal(dl_err);
  }
  const CufftApi& cufft = GetCufftApi();

  int prev_dev = 0;
  const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
  if (!have_prev || prev_dev != eff_dev) {
    cudaError_t set_err = cudaSetDevice(eff_dev);
    if (set_err != cudaSuccess) {
      return ffi::Error::Internal("cudaSetDevice(" + std::to_string(eff_dev) +
                                  ", raw=" + std::to_string(device_ordinal) +
                                  ") failed: " + cudaGetErrorString(set_err));
    }
  }
  struct DeviceRestoreGuard {
    bool restore;
    int prev_dev;
    ~DeviceRestoreGuard() {
      if (restore) {
        (void)cudaSetDevice(prev_dev);
      }
    }
  } dev_guard{have_prev && prev_dev != eff_dev, prev_dev};

  auto plan = std::make_unique<CachedSpmePlan>();
  bool has_r2c = false;
  bool has_c2r = false;
  auto cleanup = [&]() {
    if (has_r2c) {
      (void)cufft.destroy(plan->r2c_plan);
    }
    if (has_c2r) {
      (void)cufft.destroy(plan->c2r_plan);
    }
    if (plan->work_area != nullptr) {
      (void)cudaFree(plan->work_area);
    }
    if (plan->mesh_buf != nullptr) {
      (void)cudaFree(plan->mesh_buf);
    }
    if (plan->qhat_buf != nullptr) {
      (void)cudaFree(plan->qhat_buf);
    }
  };

  cufftResult res = cufft.create(&plan->r2c_plan);
  if (res != kCufftSuccess) {
    cleanup();
    return ffi::Error::Internal("cufftCreate(r2c) failed with code " + std::to_string(res));
  }
  has_r2c = true;

  res = cufft.create(&plan->c2r_plan);
  if (res != kCufftSuccess) {
    cleanup();
    return ffi::Error::Internal("cufftCreate(c2r) failed with code " + std::to_string(res));
  }
  has_c2r = true;

  res = cufft.set_auto_allocation(plan->r2c_plan, 0);
  if (res != kCufftSuccess) {
    cleanup();
    return ffi::Error::Internal("cufftSetAutoAllocation(r2c, 0) failed with code " +
                                std::to_string(res));
  }
  res = cufft.set_auto_allocation(plan->c2r_plan, 0);
  if (res != kCufftSuccess) {
    cleanup();
    return ffi::Error::Internal("cufftSetAutoAllocation(c2r, 0) failed with code " +
                                std::to_string(res));
  }

  const int32_t kz_r = kz / 2 + 1;
  int n_dims[3] = {kx, ky, kz};
  int rnembed[3] = {kx, ky, kz};
  int cnembed[3] = {kx, ky, kz_r};
  const int rdist = kx * ky * kz;
  const int cdist = kx * ky * kz_r;

  size_t r2c_ws = 0;
  size_t c2r_ws = 0;
  res = cufft.make_plan_many(
      plan->r2c_plan, 3, n_dims, rnembed, 1, rdist, cnembed, 1, cdist, kCufftR2C, B, &r2c_ws);
  if (res != kCufftSuccess) {
    cleanup();
    return ffi::Error::Internal("cufftMakePlanMany(R2C) failed with code " + std::to_string(res));
  }
  res = cufft.make_plan_many(
      plan->c2r_plan, 3, n_dims, cnembed, 1, cdist, rnembed, 1, rdist, kCufftC2R, B, &c2r_ws);
  if (res != kCufftSuccess) {
    cleanup();
    return ffi::Error::Internal("cufftMakePlanMany(C2R) failed with code " + std::to_string(res));
  }

  const size_t work_bytes = std::max<size_t>({r2c_ws, c2r_ws, size_t{1}});
  const size_t mesh_bytes = static_cast<size_t>(B) * static_cast<size_t>(rdist) * sizeof(float);
  const size_t qhat_bytes =
      static_cast<size_t>(B) * static_cast<size_t>(cdist) * sizeof(cufftComplex);

  cudaError_t cerr = cudaMalloc(&plan->work_area, work_bytes);
  if (cerr != cudaSuccess) {
    cleanup();
    return ffi::Error::Internal(std::string("cudaMalloc(work_area) failed: ") +
                                cudaGetErrorString(cerr));
  }
  cerr = cudaMalloc(&plan->mesh_buf, mesh_bytes);
  if (cerr != cudaSuccess) {
    cleanup();
    return ffi::Error::Internal(std::string("cudaMalloc(mesh_buf) failed: ") +
                                cudaGetErrorString(cerr));
  }
  cerr = cudaMalloc(&plan->qhat_buf, qhat_bytes);
  if (cerr != cudaSuccess) {
    cleanup();
    return ffi::Error::Internal(std::string("cudaMalloc(qhat_buf) failed: ") +
                                cudaGetErrorString(cerr));
  }

  res = cufft.set_work_area(plan->r2c_plan, plan->work_area);
  if (res != kCufftSuccess) {
    cleanup();
    return ffi::Error::Internal("cufftSetWorkArea(r2c) failed with code " + std::to_string(res));
  }
  res = cufft.set_work_area(plan->c2r_plan, plan->work_area);
  if (res != kCufftSuccess) {
    cleanup();
    return ffi::Error::Internal("cufftSetWorkArea(c2r) failed with code " + std::to_string(res));
  }

  EvictSpmePlansToCapLocked(eff_dev);
  CachedSpmePlan* raw_ptr = plan.get();
  TouchSpmePlanLocked(raw_ptr);
  map.emplace(key, std::move(plan));
  *out_plan = raw_ptr;
  return ffi::Error::Success();
}

__device__ __forceinline__ int32_t WrapGrid(int32_t idx, int32_t K) {
  const int32_t r = idx % K;
  return (r < 0) ? (r + K) : r;
}

template <int32_t Order>
__device__ __forceinline__ void EvalSpline1D(
    float pos,
    float box_len,
    int32_t K,
    int32_t stride,
    float* __restrict__ w,
    float* __restrict__ dw,
    int32_t* __restrict__ g_off,
    bool compute_deriv) {
  const float inv_box = 1.0f / fmaxf(box_len, 1e-6f);
  const float s = pos * inv_box;
  const float frac = (s - floorf(s)) * static_cast<float>(K);

  if constexpr (Order == 3) {
    const float g_f = floorf(frac + 0.5f);
    const int32_t g_i = static_cast<int32_t>(g_f);
    const float u = frac - g_f + 0.5f;
    const float s_t = u * (1.0f - u);
    const float poly =
        kC2oS3C3 + s_t * (kC2oS3C4 + kC2oS3C5 * s_t);
    const float g = s_t * (-0.5f + s_t * (-0.5f + s_t * poly));
    w[0] = 0.5f * (1.0f - u) + g;
    w[2] = 0.5f * u + g;
    w[1] = 1.0f - w[0] - w[2];
    if (compute_deriv) {
      const float q_poly =
          -0.5f +
          s_t * (-1.0f + s_t * (3.0f * kC2oS3C3 + s_t * (4.0f * kC2oS3C4 + 5.0f * kC2oS3C5 * s_t)));
      const float dg = (1.0f - 2.0f * u) * q_poly;
      dw[0] = -0.5f + dg;
      dw[1] = -2.0f * dg;
      dw[2] = 0.5f + dg;
    }
    g_off[0] = WrapGrid(g_i - 1, K) * stride;
    g_off[1] = WrapGrid(g_i, K) * stride;
    g_off[2] = WrapGrid(g_i + 1, K) * stride;
  } else {
    static_assert(Order == 4, "Order must be 3 or 4");
    const float g_f = floorf(frac);
    const int32_t g_i = static_cast<int32_t>(g_f);
    const float u = frac - g_f;
    const float u2 = u * u;
    const float u3 = u2 * u;
    constexpr float kInv6 = 1.0f / 6.0f;
    w[0] = (1.0f - 3.0f * u + 3.0f * u2 - u3) * kInv6;
    w[1] = (4.0f - 6.0f * u2 + 3.0f * u3) * kInv6;
    w[2] = (1.0f + 3.0f * u + 3.0f * u2 - 3.0f * u3) * kInv6;
    w[3] = u3 * kInv6;
    if (compute_deriv) {
      dw[0] = (-3.0f + 6.0f * u - 3.0f * u2) * kInv6;
      dw[1] = (-12.0f * u + 9.0f * u2) * kInv6;
      dw[2] = (3.0f + 6.0f * u - 9.0f * u2) * kInv6;
      dw[3] = (3.0f * u2) * kInv6;
    }
    g_off[0] = WrapGrid(g_i - 1, K) * stride;
    g_off[1] = WrapGrid(g_i, K) * stride;
    g_off[2] = WrapGrid(g_i + 1, K) * stride;
    g_off[3] = WrapGrid(g_i + 2, K) * stride;
  }
}

template <int32_t Order>
__global__ void __launch_bounds__(256)
SpmeSpreadKernel(
    const float* __restrict__ px_m,
    const float* __restrict__ py_m,
    const float* __restrict__ pz_m,
    const float* __restrict__ q_m,
    const int32_t* __restrict__ mask_m,
    const float* __restrict__ box_flat,
    int32_t B,
    int32_t n_act_pad,
    int32_t kx,
    int32_t ky,
    int32_t kz,
    int32_t s_q,
    int32_t s_msk,
    int32_t s_box,
    float* __restrict__ mesh_buf) {
  const int32_t b_id = static_cast<int32_t>(blockIdx.y);
  const int32_t a_idx = static_cast<int32_t>(blockIdx.x) * kBlockSize + static_cast<int32_t>(threadIdx.x);
  if (b_id >= B || a_idx >= n_act_pad) {
    return;
  }
  if (mask_m[b_id * s_msk + a_idx] <= 0) {
    return;
  }
  const float q = q_m[b_id * s_q + a_idx];
  if (q == 0.0f) {
    return;
  }

  const int32_t pos_idx = b_id * n_act_pad + a_idx;
  const int32_t box_base = b_id * s_box;
  const float px = px_m[pos_idx];
  const float py = py_m[pos_idx];
  const float pz = pz_m[pos_idx];
  const float bx = box_flat[box_base + 0];
  const float by = box_flat[box_base + 1];
  const float bz = box_flat[box_base + 2];

  float wx[Order], wy[Order], wz[Order];
  float dummy_dw[Order];
  int32_t ix[Order], iy[Order], iz[Order];
  EvalSpline1D<Order>(px, bx, kx, ky * kz, wx, dummy_dw, ix, false);
  EvalSpline1D<Order>(py, by, ky, kz, wy, dummy_dw, iy, false);
  EvalSpline1D<Order>(pz, bz, kz, 1, wz, dummy_dw, iz, false);

  const int32_t mesh_base = b_id * (kx * ky * kz);
#pragma unroll
  for (int ox = 0; ox < Order; ++ox) {
    const float q_wx = q * wx[ox];
    const int32_t mx = mesh_base + ix[ox];
#pragma unroll
    for (int oy = 0; oy < Order; ++oy) {
      const float q_wxy = q_wx * wy[oy];
      const int32_t mxy = mx + iy[oy];
#pragma unroll
      for (int oz = 0; oz < Order; ++oz) {
        atomicAdd(&mesh_buf[mxy + iz[oz]], q_wxy * wz[oz]);
      }
    }
  }
}

template <bool kComputeEnergy>
__global__ void __launch_bounds__(256)
SpmeKSpaceMulKernel(
    cufftComplex* __restrict__ qhat_buf,
    const float* __restrict__ G_grid,
    int32_t B,
    int32_t n_k,
    int32_t kz,
    int32_t kz_r,
    int32_t s_g,
    float coulomb_constant,
    float* __restrict__ e_out) {
  const int32_t b_id = static_cast<int32_t>(blockIdx.y);
  const int32_t k_idx =
      static_cast<int32_t>(blockIdx.x) * kBlockSize + static_cast<int32_t>(threadIdx.x);
  if (b_id >= B) {
    return;
  }

  float e_thread = 0.0f;
  if (k_idx < n_k) {
    const int32_t q_idx = b_id * n_k + k_idx;
    const int32_t g_idx = b_id * s_g + k_idx;
    const cufftComplex v = qhat_buf[q_idx];
    const float g_val = G_grid[g_idx];
    qhat_buf[q_idx] = make_float2(v.x * g_val, v.y * g_val);

    if constexpr (kComputeEnergy) {
      const int32_t kz_i = k_idx % kz_r;
      const float w_k =
          (kz_i == 0 || (((kz & 1) == 0) && (kz_i == (kz >> 1)))) ? 1.0f : 2.0f;
      e_thread = 0.5f * coulomb_constant * w_k * (v.x * v.x + v.y * v.y) * g_val;
    }
  }

  if constexpr (kComputeEnergy) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      e_thread += __shfl_xor_sync(kFullMask, e_thread, offset);
    }
    __shared__ float s_warp[kWarpsPerBlock];
    const int32_t warp_id = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    if (lane == 0) {
      s_warp[warp_id] = e_thread;
    }
    __syncthreads();
    if (warp_id == 0) {
      float e_blk = (lane < kWarpsPerBlock) ? s_warp[lane] : 0.0f;
#pragma unroll
      for (int offset = kWarpsPerBlock / 2; offset > 0; offset >>= 1) {
        e_blk += __shfl_xor_sync(kFullMask, e_blk, offset);
      }
      if (lane == 0 && e_blk != 0.0f) {
        atomicAdd(&e_out[b_id], e_blk);
      }
    }
  }
}

template <int32_t Order>
__global__ void __launch_bounds__(256)
SpmeGatherKernel(
    const float* __restrict__ px_m,
    const float* __restrict__ py_m,
    const float* __restrict__ pz_m,
    const float* __restrict__ q_m,
    const int32_t* __restrict__ mask_m,
    const float* __restrict__ box_flat,
    const float* __restrict__ mesh_buf,
    int32_t B,
    int32_t n_act_pad,
    int32_t kx,
    int32_t ky,
    int32_t kz,
    int32_t s_q,
    int32_t s_msk,
    int32_t s_box,
    float coulomb_constant,
    const float* fx_in,
    const float* fy_in,
    const float* fz_in,
    float* fx_out,
    float* fy_out,
    float* fz_out) {
  const int32_t b_id = static_cast<int32_t>(blockIdx.y);
  const int32_t a_idx = static_cast<int32_t>(blockIdx.x) * kBlockSize + static_cast<int32_t>(threadIdx.x);
  if (b_id >= B || a_idx >= n_act_pad) {
    return;
  }

  const int32_t pos_idx = b_id * n_act_pad + a_idx;
  const bool is_real = mask_m[b_id * s_msk + a_idx] > 0;
  const float q = is_real ? q_m[b_id * s_q + a_idx] : 0.0f;
  if (!is_real || q == 0.0f) {
    if (fx_out != fx_in) {
      fx_out[pos_idx] = fx_in[pos_idx];
      fy_out[pos_idx] = fy_in[pos_idx];
      fz_out[pos_idx] = fz_in[pos_idx];
    }
    return;
  }

  const int32_t box_base = b_id * s_box;
  const float px = px_m[pos_idx];
  const float py = py_m[pos_idx];
  const float pz = pz_m[pos_idx];
  const float bx = box_flat[box_base + 0];
  const float by = box_flat[box_base + 1];
  const float bz = box_flat[box_base + 2];

  float wx[Order], wy[Order], wz[Order];
  float dwx[Order], dwy[Order], dwz[Order];
  int32_t ix[Order], iy[Order], iz[Order];
  EvalSpline1D<Order>(px, bx, kx, ky * kz, wx, dwx, ix, true);
  EvalSpline1D<Order>(py, by, ky, kz, wy, dwy, iy, true);
  EvalSpline1D<Order>(pz, bz, kz, 1, wz, dwz, iz, true);

  float du_x = 0.0f;
  float du_y = 0.0f;
  float du_z = 0.0f;
  const int32_t mesh_base = b_id * (kx * ky * kz);
#pragma unroll
  for (int ox = 0; ox < Order; ++ox) {
    const int32_t mx = mesh_base + ix[ox];
    const float wx_v = wx[ox];
    const float dwx_v = dwx[ox];
#pragma unroll
    for (int oy = 0; oy < Order; ++oy) {
      const int32_t mxy = mx + iy[oy];
      const float wy_v = wy[oy];
      const float dwy_v = dwy[oy];
      const float w_xy = wx_v * wy_v;
      const float dw_xy_x = dwx_v * wy_v;
      const float dw_xy_y = wx_v * dwy_v;
#pragma unroll
      for (int oz = 0; oz < Order; ++oz) {
        const float t_val = mesh_buf[mxy + iz[oz]];
        du_x += dw_xy_x * wz[oz] * t_val;
        du_y += dw_xy_y * wz[oz] * t_val;
        du_z += w_xy * dwz[oz] * t_val;
      }
    }
  }

  // mesh_buf holds unnormalized cuFFT C2R output (= N_grid * theta_jax), so no N_grid factor.
  const float q_scale = -q * coulomb_constant;
  const float f_rec_x = q_scale * (static_cast<float>(kx) / fmaxf(bx, 1e-6f)) * du_x;
  const float f_rec_y = q_scale * (static_cast<float>(ky) / fmaxf(by, 1e-6f)) * du_y;
  const float f_rec_z = q_scale * (static_cast<float>(kz) / fmaxf(bz, 1e-6f)) * du_z;

  const float b_fx = fx_in[pos_idx];
  const float b_fy = fy_in[pos_idx];
  const float b_fz = fz_in[pos_idx];
  fx_out[pos_idx] = b_fx + f_rec_x;
  fy_out[pos_idx] = b_fy + f_rec_y;
  fz_out[pos_idx] = b_fz + f_rec_z;
}

ffi::Error SpmeFusedInstantiateImpl(int32_t device_ordinal, ffi::Dictionary attrs) {
  auto b_res = attrs.get<int32_t>("B");
  if (b_res.has_error()) {
    return b_res.error();
  }
  auto kx_res = attrs.get<int32_t>("kx");
  if (kx_res.has_error()) {
    return kx_res.error();
  }
  auto ky_res = attrs.get<int32_t>("ky");
  if (ky_res.has_error()) {
    return ky_res.error();
  }
  auto kz_res = attrs.get<int32_t>("kz");
  if (kz_res.has_error()) {
    return kz_res.error();
  }
  const int32_t B = *b_res;
  const int32_t kx = *kx_res;
  const int32_t ky = *ky_res;
  const int32_t kz = *kz_res;
  if (B <= 0 || B > 65535 || kx <= 0 || ky <= 0 || kz <= 0) {
    return ffi::Error::InvalidArgument("Invalid B or grid dimensions for SPME instantiate");
  }
  CachedSpmePlan* plan = nullptr;
  return GetOrCreateSpmePlan(device_ordinal, B, kx, ky, kz, &plan);
}

ffi::Error SpmeFusedExecuteImpl(
    cudaStream_t stream,
    int32_t device_ordinal,
    ffi::BufferR1<ffi::F32> px_m,
    ffi::BufferR1<ffi::F32> py_m,
    ffi::BufferR1<ffi::F32> pz_m,
    ffi::BufferR1<ffi::F32> q_m,
    ffi::BufferR1<ffi::S32> mask_m,
    ffi::BufferR1<ffi::F32> box_flat,
    ffi::BufferR1<ffi::F32> G_grid,
    ffi::BufferR1<ffi::F32> fx_in,
    ffi::BufferR1<ffi::F32> fy_in,
    ffi::BufferR1<ffi::F32> fz_in,
    int32_t B,
    int32_t n_act_pad,
    int32_t kx,
    int32_t ky,
    int32_t kz,
    int32_t order,
    int32_t s_q,
    int32_t s_msk,
    int32_t s_box,
    int32_t s_g,
    float coulomb_constant,
    int32_t compute_energy,
    ffi::ResultBufferR1<ffi::F32> e_out,
    ffi::ResultBufferR1<ffi::F32> fx_out,
    ffi::ResultBufferR1<ffi::F32> fy_out,
    ffi::ResultBufferR1<ffi::F32> fz_out) {
  if (B <= 0 || B > 65535) {
    return ffi::Error::InvalidArgument("B must be in [1, 65535]");
  }
  if (n_act_pad <= 0) {
    return ffi::Error::InvalidArgument("n_act_pad must be positive");
  }
  if (kx <= 0 || ky <= 0 || kz <= 0) {
    return ffi::Error::InvalidArgument("grid_dims must be positive");
  }
  if (order != 3 && order != 4) {
    return ffi::Error::InvalidArgument("SPME FFI supports order in {3, 4}");
  }

  const int32_t kz_r = kz / 2 + 1;
  const size_t n_pos = static_cast<size_t>(B) * static_cast<size_t>(n_act_pad);
  const size_t n_k = static_cast<size_t>(kx) * static_cast<size_t>(ky) * static_cast<size_t>(kz_r);
  const size_t need_q = static_cast<size_t>((B - 1) * s_q + n_act_pad);
  const size_t need_msk = static_cast<size_t>((B - 1) * s_msk + n_act_pad);
  const size_t need_box = static_cast<size_t>((B - 1) * s_box + 3);
  const size_t need_g = static_cast<size_t>((B - 1) * s_g) + n_k;

  if (px_m.element_count() < n_pos || py_m.element_count() < n_pos ||
      pz_m.element_count() < n_pos || q_m.element_count() < need_q ||
      mask_m.element_count() < need_msk || box_flat.element_count() < need_box ||
      G_grid.element_count() < need_g || fx_in.element_count() < n_pos ||
      fy_in.element_count() < n_pos || fz_in.element_count() < n_pos ||
      e_out->element_count() < static_cast<size_t>(B) || fx_out->element_count() < n_pos ||
      fy_out->element_count() < n_pos || fz_out->element_count() < n_pos) {
    return ffi::Error::InvalidArgument("SPME buffer element count smaller than expected shape");
  }

  CachedSpmePlan* plan = FindSpmePlan(device_ordinal, B, kx, ky, kz);
  if (plan == nullptr) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_status);
    if (cap_err == cudaSuccess && cap_status != cudaStreamCaptureStatusNone) {
      return ffi::Error(
          ffi::ErrorCode::kFailedPrecondition,
          "SPME plan missing during stream/CUDA-Graph capture; Instantiate must run first");
    }
    ffi::Error create_err = GetOrCreateSpmePlan(device_ordinal, B, kx, ky, kz, &plan);
    if (create_err.failure()) {
      return create_err;
    }
  }

  const CufftApi& cufft = GetCufftApi();
  if (!cufft.loaded) {
    return ffi::Error(ffi::ErrorCode::kFailedPrecondition, "libcufft API not loaded");
  }

  const size_t mesh_bytes =
      static_cast<size_t>(B) * static_cast<size_t>(kx) * static_cast<size_t>(ky) *
      static_cast<size_t>(kz) * sizeof(float);
  cudaError_t err = cudaMemsetAsync(plan->mesh_buf, 0, mesh_bytes, stream);
  if (err != cudaSuccess) {
    return ffi::Error::Internal(std::string("cudaMemsetAsync mesh_buf failed: ") +
                                cudaGetErrorString(err));
  }
  err = cudaMemsetAsync(e_out->typed_data(), 0, static_cast<size_t>(B) * sizeof(float), stream);
  if (err != cudaSuccess) {
    return ffi::Error::Internal(std::string("cudaMemsetAsync e_out failed: ") +
                                cudaGetErrorString(err));
  }

  const uint32_t atom_blocks_x = static_cast<uint32_t>((n_act_pad + kBlockSize - 1) / kBlockSize);
  const dim3 atom_grid(atom_blocks_x, static_cast<uint32_t>(B), 1u);
  const dim3 atom_block(static_cast<uint32_t>(kBlockSize), 1u, 1u);

  const auto* px_ptr = px_m.typed_data();
  const auto* py_ptr = py_m.typed_data();
  const auto* pz_ptr = pz_m.typed_data();
  const auto* q_ptr = q_m.typed_data();
  const auto* msk_ptr = mask_m.typed_data();
  const auto* box_ptr = box_flat.typed_data();

  if (order == 3) {
    SpmeSpreadKernel<3><<<atom_grid, atom_block, 0, stream>>>(
        px_ptr, py_ptr, pz_ptr, q_ptr, msk_ptr, box_ptr, B, n_act_pad, kx, ky, kz, s_q, s_msk,
        s_box, plan->mesh_buf);
  } else {
    SpmeSpreadKernel<4><<<atom_grid, atom_block, 0, stream>>>(
        px_ptr, py_ptr, pz_ptr, q_ptr, msk_ptr, box_ptr, B, n_act_pad, kx, ky, kz, s_q, s_msk,
        s_box, plan->mesh_buf);
  }
  err = cudaGetLastError();
  if (err != cudaSuccess) {
    return ffi::Error::Internal(std::string("SpmeSpreadKernel launch failed: ") +
                                cudaGetErrorString(err));
  }

  cufftResult cres = cufft.set_stream(plan->r2c_plan, stream);
  if (cres != kCufftSuccess) {
    return ffi::Error::Internal("cufftSetStream(r2c) failed with code " + std::to_string(cres));
  }
  cres = cufft.exec_r2c(plan->r2c_plan, plan->mesh_buf, plan->qhat_buf);
  if (cres != kCufftSuccess) {
    return ffi::Error::Internal("cufftExecR2C failed with code " + std::to_string(cres));
  }

  const int32_t n_k_i32 = static_cast<int32_t>(n_k);
  const uint32_t k_blocks_x = static_cast<uint32_t>((n_k_i32 + kBlockSize - 1) / kBlockSize);
  const dim3 k_grid(k_blocks_x, static_cast<uint32_t>(B), 1u);
  if (compute_energy != 0) {
    SpmeKSpaceMulKernel<true><<<k_grid, atom_block, 0, stream>>>(
        plan->qhat_buf, G_grid.typed_data(), B, n_k_i32, kz, kz_r, s_g, coulomb_constant,
        e_out->typed_data());
  } else {
    SpmeKSpaceMulKernel<false><<<k_grid, atom_block, 0, stream>>>(
        plan->qhat_buf, G_grid.typed_data(), B, n_k_i32, kz, kz_r, s_g, coulomb_constant,
        e_out->typed_data());
  }
  err = cudaGetLastError();
  if (err != cudaSuccess) {
    return ffi::Error::Internal(std::string("SpmeKSpaceMulKernel launch failed: ") +
                                cudaGetErrorString(err));
  }

  cres = cufft.set_stream(plan->c2r_plan, stream);
  if (cres != kCufftSuccess) {
    return ffi::Error::Internal("cufftSetStream(c2r) failed with code " + std::to_string(cres));
  }
  cres = cufft.exec_c2r(plan->c2r_plan, plan->qhat_buf, plan->mesh_buf);
  if (cres != kCufftSuccess) {
    return ffi::Error::Internal("cufftExecC2R failed with code " + std::to_string(cres));
  }

  if (order == 3) {
    SpmeGatherKernel<3><<<atom_grid, atom_block, 0, stream>>>(
        px_ptr, py_ptr, pz_ptr, q_ptr, msk_ptr, box_ptr, plan->mesh_buf, B, n_act_pad, kx, ky,
        kz, s_q, s_msk, s_box, coulomb_constant, fx_in.typed_data(), fy_in.typed_data(),
        fz_in.typed_data(), fx_out->typed_data(), fy_out->typed_data(), fz_out->typed_data());
  } else {
    SpmeGatherKernel<4><<<atom_grid, atom_block, 0, stream>>>(
        px_ptr, py_ptr, pz_ptr, q_ptr, msk_ptr, box_ptr, plan->mesh_buf, B, n_act_pad, kx, ky,
        kz, s_q, s_msk, s_box, coulomb_constant, fx_in.typed_data(), fy_in.typed_data(),
        fz_in.typed_data(), fx_out->typed_data(), fy_out->typed_data(), fz_out->typed_data());
  }
  err = cudaGetLastError();
  if (err != cudaSuccess) {
    return ffi::Error::Internal(std::string("SpmeGatherKernel launch failed: ") +
                                cudaGetErrorString(err));
  }

  return ffi::Error::Success();
}

}  // namespace

extern "C" int32_t ProlixSpmeCacheSize(int32_t device_ordinal) {
  const int32_t eff_dev = ResolveEffectiveDeviceOrdinal(device_ordinal);
  std::lock_guard<std::mutex> lock(GetSpmeMutex());
  return CountSpmePlansForDeviceLocked(eff_dev);
}

extern "C" int32_t ProlixSpmeReleaseCaches(void) {
  std::lock_guard<std::mutex> lock(GetSpmeMutex());
  auto& map = GetPlanMap();
  const int32_t released = static_cast<int32_t>(map.size());
  int prev_dev = 0;
  const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
  for (auto& kv : map) {
    DestroyCachedSpmePlanLocked(kv.first.device_ordinal, kv.second.get());
  }
  map.clear();
  if (have_prev) {
    (void)cudaSetDevice(prev_dev);
  }
  return released;
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    ProlixSpmeFusedInstantiateF32,
    SpmeFusedInstantiateImpl,
    ffi::Ffi::BindInstantiate().Ctx<ffi::DeviceOrdinal>().Attrs());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    ProlixSpmeFusedExecuteF32,
    SpmeFusedExecuteImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Ctx<ffi::DeviceOrdinal>()
        .Arg<ffi::BufferR1<ffi::F32>>()
        .Arg<ffi::BufferR1<ffi::F32>>()
        .Arg<ffi::BufferR1<ffi::F32>>()
        .Arg<ffi::BufferR1<ffi::F32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::F32>>()
        .Arg<ffi::BufferR1<ffi::F32>>()
        .Arg<ffi::BufferR1<ffi::F32>>()
        .Arg<ffi::BufferR1<ffi::F32>>()
        .Arg<ffi::BufferR1<ffi::F32>>()
        .Attr<int32_t>("B")
        .Attr<int32_t>("n_act_pad")
        .Attr<int32_t>("kx")
        .Attr<int32_t>("ky")
        .Attr<int32_t>("kz")
        .Attr<int32_t>("order")
        .Attr<int32_t>("s_q")
        .Attr<int32_t>("s_msk")
        .Attr<int32_t>("s_box")
        .Attr<int32_t>("s_g")
        .Attr<float>("coulomb_constant")
        .Attr<int32_t>("compute_energy")
        .Ret<ffi::BufferR1<ffi::F32>>()
        .Ret<ffi::BufferR1<ffi::F32>>()
        .Ret<ffi::BufferR1<ffi::F32>>()
        .Ret<ffi::BufferR1<ffi::F32>>(),
    {ffi::Traits::kCmdBufferCompatible});
