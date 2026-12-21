// Clean-room 1-atom-per-lane 32x32 Morton tile-pair direct nonbonded CUDA kernel
// for JAX XLA FFI (B1 exclusion-free fast path + B2 shared-memory j-tile, true 8-atom
// quarter skipping, per-tile-pair integer MIC pre-shift, and warp-level LJ skipping).

#include "xla/ffi/api/ffi.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

namespace ffi = xla::ffi;

namespace {

constexpr uint32_t kFullMask = 0xFFFFFFFFu;
constexpr int32_t kTileSize = 32;
constexpr int32_t kWarpsPerCta = 4;
constexpr int32_t kThreadsPerCta = kTileSize * kWarpsPerCta;  // 128

enum class ElecMode : int32_t {
  kEwald = 0,
  kProlateP1 = 1,
  kReactionField = 2,
  kCoulomb = 3,
};

constexpr int32_t kFlagComputeEnergy = 1 << 0;
constexpr int32_t kFlagUnitLam = 1 << 1;
constexpr int32_t kFlagIncludeExclErf = 1 << 2;
constexpr int32_t kFlagIsGeom = 1 << 3;
constexpr int32_t kFlagIsTriclinic = 1 << 4;
constexpr int32_t kFlagHasChunkMask = 1 << 5;
constexpr int32_t kFlagHasLjPme = 1 << 6;
constexpr int32_t kFlagIncLjPmeEx = 1 << 7;

// pair_chunk_mask bit layout: bits 0..3 = 8-atom j-quarter active flags, bit 4 = any exclusion,
// bit 5 = pair has LJ (both tiles contain at least one epsilon>0 atom).
constexpr int32_t kChunkMaskQuarterBits = 0xF;
constexpr int32_t kChunkMaskHasExcl = 1 << 4;
constexpr int32_t kChunkMaskHasLj = 1 << 5;
constexpr float kMaxFiniteF32 = 3.402823466e+38f;

// 90-digit optimal C^2 Prolate P=1 betas (matching prolix.constants.PROLATE_P1_BETAS).
constexpr float kProlateB0 = 1.0f;
constexpr float kProlateB1 = 0.5f;
constexpr float kProlateB2 = 0.375f;
constexpr float kProlateB3 = 0.24172490174584002f;
constexpr float kProlateB4 = 0.37912310262347643f;
constexpr float kProlateB5 = -0.14000915083912296f;
constexpr float kProlateB6 = 0.24981000628276703f;

__global__ void ZeroNonbondedOutputsKernel(
    int64_t n_pos,
    int32_t B,
    float* __restrict__ e_out,
    float* __restrict__ fx_out,
    float* __restrict__ fy_out,
    float* __restrict__ fz_out) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
      static_cast<int64_t>(threadIdx.x);
  if (idx < n_pos) {
    fx_out[idx] = 0.0f;
    fy_out[idx] = 0.0f;
    fz_out[idx] = 0.0f;
  }
  if (idx < static_cast<int64_t>(B)) {
    e_out[idx] = 0.0f;
  }
}

__device__ __forceinline__ void WarpMinMaxActive(
    float val, bool active, float& out_min, float& out_max) {
  float lo = active ? val : kMaxFiniteF32;
  float hi = active ? val : -kMaxFiniteF32;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    lo = fminf(lo, __shfl_xor_sync(kFullMask, lo, off));
    hi = fmaxf(hi, __shfl_xor_sync(kFullMask, hi, off));
  }
  out_min = lo;
  out_max = hi;
}

template <
    ElecMode kElecMode,
    bool kComputeEnergy,
    bool kIncludeExclErf,
    bool kIsGeom,
    bool kHasExcl,
    bool kNoMic>
__device__ __forceinline__ void EvalTilePairQuarters(
    const float (&w_pxj)[kTileSize],
    const float (&w_pyj)[kTileSize],
    const float (&w_pzj)[kTileSize],
    const float (&w_cqj)[kTileSize],
    const float (&w_sigj)[kTileSize],
    const float (&w_sqej)[kTileSize],
    int32_t t,
    int32_t cmask_val,
    uint32_t mj_mask,
    bool is_diag,
    float pxi,
    float pyi,
    float pzi,
    float cqi,
    float sigi,
    float sq_ei,
    int32_t mi,
    uint32_t ef_mask,
    uint32_t e14_mask,
    float bx,
    float by,
    float bz,
    float inv_bx,
    float inv_by,
    float inv_bz,
    float pme_alpha,
    float cut_sq,
    float cut_elec_sq,
    float scale_14_vdw,
    float scale_14_elec,
    float k_rf,
    float c_rf,
    float inv_rc,
    float inv_cut_sq,
    float two_inv_rc3,
    float a_twopi,
    float& fxi,
    float& fyi,
    float& fzi,
    float& fxj,
    float& fyj,
    float& fzj,
    float& e_acc) {
  (void)ef_mask;
  (void)e14_mask;
  (void)bx;
  (void)by;
  (void)bz;
  (void)inv_bx;
  (void)inv_by;
  (void)inv_bz;
  (void)pme_alpha;
  (void)scale_14_vdw;
  (void)scale_14_elec;
  (void)k_rf;
  (void)c_rf;
  (void)inv_rc;
  (void)inv_cut_sq;
  (void)two_inv_rc3;
  (void)a_twopi;
  (void)e_acc;

  constexpr bool kKeepExcl =
      kIncludeExclErf && (kElecMode == ElecMode::kEwald || kElecMode == ElecMode::kProlateP1);
  const int lane_in_8 = t & 7;
  const int subwarp_base = t & 24;
  const int next_in_8 = subwarp_base | ((lane_in_8 + 1) & 7);
  const int my_q = t >> 3;

#pragma unroll 1
  for (int q = 0; q < 4; ++q) {
    // True 8-atom quarter-tile skipping: zero distance checks, zero shuffles, zero FLOPs.
    if (((cmask_val >> q) & 1) == 0) {
      continue;
    }
    const int j_base = q << 3;
    if (((mj_mask >> j_base) & 0xFFu) == 0u) {
      continue;
    }

    float qfxj = 0.0f;
    float qfyj = 0.0f;
    float qfzj = 0.0f;
    bool q_dirty = false;

#pragma unroll 1
    for (int k = 0; k < 8; ++k) {
      const int j_lane = j_base + ((lane_in_8 + k) & 7);
      const bool mj_ok = ((mj_mask >> j_lane) & 1u) != 0u;
      // Preserves _stamp_excl_bitmasks_gpu upper-triangular self-tile invariant (i < j).
      const bool geom_ok = (!is_diag) || (t < j_lane);

      bool is_full = false;
      bool is_14 = false;
      bool vp = (mi != 0) && mj_ok && geom_ok;
      if constexpr (kHasExcl) {
        is_full = ((ef_mask >> j_lane) & 1u) != 0u;
        is_14 = ((e14_mask >> j_lane) & 1u) != 0u;
        if constexpr (!kKeepExcl) {
          vp = vp && (!is_full);
        }
      }

      float dx = pxi - w_pxj[j_lane];
      float dy = pyi - w_pyj[j_lane];
      float dz = pzi - w_pzj[j_lane];
      if constexpr (!kNoMic) {
        dx -= bx * nearbyintf(dx * inv_bx);
        dy -= by * nearbyintf(dy * inv_by);
        dz -= bz * nearbyintf(dz * inv_bz);
      }
      const float r2_raw = dx * dx + dy * dy + dz * dz;
      const bool act_lj_geom = vp && (r2_raw < cut_sq);
      const bool act_elec = vp && (r2_raw < cut_elec_sq);
      const bool eval_elec =
          act_elec || (kKeepExcl && (is_full || is_14) && vp && (r2_raw < cut_sq));
      const bool act = eval_elec || act_lj_geom;

      if (__any_sync(kFullMask, act)) {
        const float cqj = w_cqj[j_lane];
        const float sigj = w_sigj[j_lane];
        const float sq_ej = w_sqej[j_lane];

        const float r2 = r2_raw + 1e-12f;
        const float inv_r = rsqrtf(r2);
        const float inv_r2 = inv_r * inv_r;

        const float sig_ij = kIsGeom ? (sigi * sigj) : (sigi + sigj);
        const float eps_ij = sq_ei * sq_ej;
        bool has_lj = act_lj_geom && (sig_ij > 0.0f) && (eps_ij > 0.0f);
        if constexpr (kHasExcl) {
          has_lj = has_lj && (!is_full);
        }

        float e_lj = 0.0f;
        float neg_de_lj_r = 0.0f;
        if (__any_sync(kFullMask, has_lj)) {
          const float sr = has_lj ? fminf(sig_ij * inv_r, 10.0f) : 0.0f;
          const float sr2 = sr * sr;
          const float xi6 = sr2 * sr2 * sr2;
          const float xi6_2 = xi6 * xi6;
          if constexpr (kHasExcl) {
            const float w_v = is_14 ? scale_14_vdw : 1.0f;
            if constexpr (kComputeEnergy) {
              e_lj = has_lj ? (w_v * 4.0f * eps_ij * (xi6_2 - xi6)) : 0.0f;
            }
            neg_de_lj_r =
                has_lj ? (w_v * 24.0f * eps_ij * (2.0f * xi6_2 - xi6) * inv_r2) : 0.0f;
          } else {
            if constexpr (kComputeEnergy) {
              e_lj = has_lj ? (4.0f * eps_ij * (xi6_2 - xi6)) : 0.0f;
            }
            neg_de_lj_r =
                has_lj ? (24.0f * eps_ij * (2.0f * xi6_2 - xi6) * inv_r2) : 0.0f;
          }
        }

        const float qq = cqi * cqj;
        float e_c = 0.0f;
        float neg_de_c_r = 0.0f;

        if constexpr (kElecMode == ElecMode::kEwald) {
          const float dist = r2 * inv_r;
          const float ar = pme_alpha * dist;
          const float ex_t = __expf(-ar * ar);
          const float t_erfc = 1.0f / (1.0f + 0.3275911f * ar);
          float poly = 1.061405429f;
          poly = fmaf(t_erfc, poly, -1.453152027f);
          poly = fmaf(t_erfc, poly, 1.421413741f);
          poly = fmaf(t_erfc, poly, -0.284496736f);
          poly = fmaf(t_erfc, poly, 0.254829592f);
          const float erfc_v = t_erfc * poly * ex_t;
          if constexpr (kHasExcl) {
            const float w_e = is_full ? 0.0f : (is_14 ? scale_14_elec : 1.0f);
            if constexpr (kIncludeExclErf) {
              const float ew = (w_e - 1.0f) + erfc_v;
              const float ec_tmp = qq * ew * inv_r;
              if constexpr (kComputeEnergy) {
                e_c = ec_tmp;
              }
              neg_de_c_r = (ec_tmp + qq * a_twopi * ex_t) * inv_r2;
            } else {
              const float ec_tmp = qq * w_e * erfc_v * inv_r;
              if constexpr (kComputeEnergy) {
                e_c = ec_tmp;
              }
              neg_de_c_r = (ec_tmp + qq * w_e * a_twopi * ex_t) * inv_r2;
            }
          } else {
            const float ec_tmp = qq * erfc_v * inv_r;
            if constexpr (kComputeEnergy) {
              e_c = ec_tmp;
            }
            neg_de_c_r = (ec_tmp + qq * a_twopi * ex_t) * inv_r2;
          }
        } else if constexpr (kElecMode == ElecMode::kProlateP1) {
          const float y = fmaxf(1.0f - r2_raw * inv_cut_sq, 0.0f);
          float p_val = 0.0f;
          if constexpr (kComputeEnergy) {
            p_val = kProlateB6;
            p_val = fmaf(y, p_val, kProlateB5);
            p_val = fmaf(y, p_val, kProlateB4);
            p_val = fmaf(y, p_val, kProlateB3);
            p_val = fmaf(y, p_val, kProlateB2);
            p_val = fmaf(y, p_val, kProlateB1);
            p_val = fmaf(y, p_val, kProlateB0);
          }

          float dp_dy = 6.0f * kProlateB6;
          dp_dy = fmaf(y, dp_dy, 5.0f * kProlateB5);
          dp_dy = fmaf(y, dp_dy, 4.0f * kProlateB4);
          dp_dy = fmaf(y, dp_dy, 3.0f * kProlateB3);
          dp_dy = fmaf(y, dp_dy, 2.0f * kProlateB2);
          dp_dy = fmaf(y, dp_dy, 1.0f * kProlateB1);

          const float inv_r3 = inv_r * inv_r2;
          if constexpr (kHasExcl) {
            const float w_e = is_full ? 0.0f : (is_14 ? scale_14_elec : 1.0f);
            if constexpr (kIncludeExclErf) {
              if constexpr (kComputeEnergy) {
                e_c = qq * (w_e * inv_r - inv_rc * p_val);
              }
              neg_de_c_r = qq * (w_e * inv_r3 - two_inv_rc3 * dp_dy);
            } else {
              if constexpr (kComputeEnergy) {
                e_c = qq * w_e * (inv_r - inv_rc * p_val);
              }
              neg_de_c_r = qq * w_e * (inv_r3 - two_inv_rc3 * dp_dy);
            }
          } else {
            if constexpr (kComputeEnergy) {
              e_c = qq * (inv_r - inv_rc * p_val);
            }
            neg_de_c_r = qq * (inv_r3 - two_inv_rc3 * dp_dy);
          }
        } else if constexpr (kElecMode == ElecMode::kReactionField) {
          const float dist = r2 * inv_r;
          const bool vc = dist >= 1e-4f;
          if constexpr (kHasExcl) {
            const float w_e = is_full ? 0.0f : (is_14 ? scale_14_elec : 1.0f);
            if constexpr (kComputeEnergy) {
              e_c = vc ? (qq * w_e * (inv_r + k_rf * r2_raw - c_rf)) : 0.0f;
            }
            const float de_c = vc ? (qq * w_e * (2.0f * k_rf * dist - inv_r2)) : 0.0f;
            neg_de_c_r = -de_c * inv_r;
          } else {
            if constexpr (kComputeEnergy) {
              e_c = vc ? (qq * (inv_r + k_rf * r2_raw - c_rf)) : 0.0f;
            }
            const float de_c = vc ? (qq * (2.0f * k_rf * dist - inv_r2)) : 0.0f;
            neg_de_c_r = -de_c * inv_r;
          }
        } else {
          const float dist = r2 * inv_r;
          const bool vc = dist >= 1e-4f;
          if constexpr (kHasExcl) {
            const float w_e = is_full ? 0.0f : (is_14 ? scale_14_elec : 1.0f);
            if constexpr (kComputeEnergy) {
              e_c = vc ? (qq * w_e * inv_r) : 0.0f;
            }
            neg_de_c_r = vc ? (qq * w_e * inv_r2 * inv_r) : 0.0f;
          } else {
            if constexpr (kComputeEnergy) {
              e_c = vc ? (qq * inv_r) : 0.0f;
            }
            neg_de_c_r = vc ? (qq * inv_r2 * inv_r) : 0.0f;
          }
        }

        if (!eval_elec) {
          e_c = 0.0f;
          neg_de_c_r = 0.0f;
        }

        if (act) {
          const float f_sc = (has_lj ? neg_de_lj_r : 0.0f) + neg_de_c_r;
          const float fx = f_sc * dx;
          const float fy = f_sc * dy;
          const float fz = f_sc * dz;
          fxi += fx;
          fyi += fy;
          fzi += fz;
          qfxj -= fx;
          qfyj -= fy;
          qfzj -= fz;
          if constexpr (kComputeEnergy) {
            e_acc += (has_lj ? e_lj : 0.0f) + e_c;
          }
        }
        q_dirty = true;
      }

      if (q_dirty) {
        qfxj = __shfl_sync(kFullMask, qfxj, next_in_8);
        qfyj = __shfl_sync(kFullMask, qfyj, next_in_8);
        qfzj = __shfl_sync(kFullMask, qfzj, next_in_8);
      }
    }

    if (q_dirty) {
      qfxj += __shfl_xor_sync(kFullMask, qfxj, 16);
      qfyj += __shfl_xor_sync(kFullMask, qfyj, 16);
      qfzj += __shfl_xor_sync(kFullMask, qfzj, 16);
      qfxj += __shfl_xor_sync(kFullMask, qfxj, 8);
      qfyj += __shfl_xor_sync(kFullMask, qfyj, 8);
      qfzj += __shfl_xor_sync(kFullMask, qfzj, 8);
      if (my_q == q) {
        fxj = qfxj;
        fyj = qfyj;
        fzj = qfzj;
      }
    }
  }
}

template <ElecMode kElecMode, bool kComputeEnergy, bool kIncludeExclErf, bool kIsGeom>
__global__ void __launch_bounds__(128, 8)
WarpNonbondedTilePairsKernel(
    const float* __restrict__ px_m,
    const float* __restrict__ py_m,
    const float* __restrict__ pz_m,
    const float* __restrict__ q_m,
    const float* __restrict__ sig_m,
    const float* __restrict__ eps_m,
    const int32_t* __restrict__ mask_m,
    const int32_t* __restrict__ pair_ti,
    const int32_t* __restrict__ pair_tj,
    const int32_t* __restrict__ ef_bits,
    const int32_t* __restrict__ e14_bits,
    const int32_t* __restrict__ n_valid,
    const float* __restrict__ box_flat,
    const int32_t* __restrict__ cmask_ptr,
    int32_t B,
    int32_t n_act_pad,
    int32_t n_act_blocks,
    int32_t max_pairs,
    int32_t tp_group,
    int32_t s_q,
    int32_t s_sig,
    int32_t s_eps,
    int32_t s_msk,
    int32_t s_box,
    bool has_chunk_mask,
    float pme_alpha,
    float cut_sq,
    float cut_elec_sq,
    float coulomb_constant,
    float scale_14_vdw,
    float scale_14_elec,
    float k_rf,
    float c_rf,
    float inv_rc,
    float inv_cut_sq,
    float two_inv_rc3,
    float a_twopi,
    float* __restrict__ e_out,
    float* __restrict__ fx_out,
    float* __restrict__ fy_out,
    float* __restrict__ fz_out) {
  // 6 floats * 32 atoms = 768 B/warp, 4 warps/CTA = 3072 B (3 KB/CTA).
  __shared__ float s_pxj[kWarpsPerCta][kTileSize];
  __shared__ float s_pyj[kWarpsPerCta][kTileSize];
  __shared__ float s_pzj[kWarpsPerCta][kTileSize];
  __shared__ float s_cqj[kWarpsPerCta][kTileSize];
  __shared__ float s_sigj[kWarpsPerCta][kTileSize];
  __shared__ float s_sqej[kWarpsPerCta][kTileSize];

  const int32_t b_id = static_cast<int32_t>(blockIdx.y);
  if (b_id >= B) {
    return;
  }

  const int32_t warp_in_cta = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t t = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t warp_id = static_cast<int32_t>(blockIdx.x) * kWarpsPerCta + warp_in_cta;
  const int32_t p0 = warp_id * tp_group;
  const int32_t raw_n_val = n_valid[b_id];
  const int32_t n_val_b = (raw_n_val < max_pairs) ? raw_n_val : max_pairs;
  if (p0 >= n_val_b) {
    return;
  }

  const int32_t box_base = b_id * s_box;
  const float bx = box_flat[box_base + 0];
  const float by = box_flat[box_base + 1];
  const float bz = box_flat[box_base + 2];
  const float inv_bx = 1.0f / fmaxf(bx, 1e-4f);
  const float inv_by = 1.0f / fmaxf(by, 1e-4f);
  const float inv_bz = 1.0f / fmaxf(bz, 1e-4f);

  const int32_t pos_base = b_id * n_act_pad;
  const int32_t f_base = b_id * n_act_pad;
  const int32_t q_base = b_id * s_q;
  const int32_t sig_base = b_id * s_sig;
  const int32_t eps_base = b_id * s_eps;
  const int32_t msk_base = b_id * s_msk;
  const int32_t base_tp = b_id * max_pairs;
  const int32_t base_ef = b_id * max_pairs * kTileSize;

  int32_t cti = -1;
  float pxi = 0.0f;
  float pyi = 0.0f;
  float pzi = 0.0f;
  float cqi = 0.0f;
  float sigi = 0.0f;
  float sq_ei = 0.0f;
  int32_t mi = 0;
  uint32_t mi_mask = 0u;
  float min_xi = 0.0f;
  float max_xi = 0.0f;
  float min_yi = 0.0f;
  float max_yi = 0.0f;
  float min_zi = 0.0f;
  float max_zi = 0.0f;
  float fxi = 0.0f;
  float fyi = 0.0f;
  float fzi = 0.0f;
  float e_acc = 0.0f;

  for (int32_t step_k = 0; step_k < tp_group; ++step_k) {
    const int32_t p_idx = p0 + step_k;
    if (p_idx >= n_val_b) {
      break;
    }

    const int32_t sti = pair_ti[base_tp + p_idx];
    const int32_t stj = pair_tj[base_tp + p_idx];
    if (sti < 0 || stj < 0 || sti >= n_act_blocks || stj >= n_act_blocks) {
      continue;
    }

    int32_t cmask_raw = kChunkMaskQuarterBits | kChunkMaskHasExcl;
    if (has_chunk_mask) {
      cmask_raw = cmask_ptr[base_tp + p_idx];
    }
    const int32_t cmask_val = cmask_raw & kChunkMaskQuarterBits;
    if (cmask_val == 0) {
      continue;
    }
    const bool has_excl = ((cmask_raw & kChunkMaskHasExcl) != 0) || (!has_chunk_mask);
    const bool pair_has_lj = (!has_chunk_mask) || ((cmask_raw & kChunkMaskHasLj) != 0);
    if (!pair_has_lj) {
      continue;
    }

    if (sti != cti) {
      if (cti >= 0 && mi != 0 && (fxi != 0.0f || fyi != 0.0f || fzi != 0.0f)) {
        const int32_t oi_prev = cti * kTileSize + t;
        atomicAdd(&fx_out[f_base + oi_prev], fxi);
        atomicAdd(&fy_out[f_base + oi_prev], fyi);
        atomicAdd(&fz_out[f_base + oi_prev], fzi);
      }
      cti = sti;
      const int32_t oi = sti * kTileSize + t;
      pxi = px_m[pos_base + oi];
      pyi = py_m[pos_base + oi];
      pzi = pz_m[pos_base + oi];
      cqi = coulomb_constant * q_m[q_base + oi];
      sigi = sig_m[sig_base + oi];
      sq_ei = eps_m[eps_base + oi];
      mi = (mask_m[msk_base + oi] > 0) ? 1 : 0;
      mi_mask = __ballot_sync(kFullMask, mi != 0);
      if (mi_mask != 0u) {
        WarpMinMaxActive(pxi, mi != 0, min_xi, max_xi);
        WarpMinMaxActive(pyi, mi != 0, min_yi, max_yi);
        WarpMinMaxActive(pzi, mi != 0, min_zi, max_zi);
      }
      fxi = 0.0f;
      fyi = 0.0f;
      fzi = 0.0f;
    }

    if (mi_mask == 0u) {
      continue;
    }

    const int32_t oj = stj * kTileSize + t;
    const int32_t mj = (mask_m[msk_base + oj] > 0) ? 1 : 0;
    const uint32_t mj_mask = __ballot_sync(kFullMask, mj != 0);
    const bool mj_active = (mj != 0) && (((cmask_val >> (t >> 3)) & 1) != 0);
    const uint32_t mj_active_mask = __ballot_sync(kFullMask, mj_active);
    if (mj_active_mask == 0u) {
      continue;
    }

    const float pxj = px_m[pos_base + oj];
    const float pyj = py_m[pos_base + oj];
    const float pzj = pz_m[pos_base + oj];
    const float cqj = q_m[q_base + oj];
    const float sigj = sig_m[sig_base + oj];
    const float sq_ej = eps_m[eps_base + oj];

    const bool is_diag = (sti == stj);

    // Per-tile-pair integer MIC pre-shift: only take the MIC-free branch when
    // max(|dx|, |dy|, |dz|) < 0.499 * box is guaranteed for every active (i, j) pair.
    float min_xj = 0.0f;
    float max_xj = 0.0f;
    float min_yj = 0.0f;
    float max_yj = 0.0f;
    float min_zj = 0.0f;
    float max_zj = 0.0f;
    if (is_diag) {
      min_xj = min_xi;
      max_xj = max_xi;
      min_yj = min_yi;
      max_yj = max_yi;
      min_zj = min_zi;
      max_zj = max_zi;
    } else {
      WarpMinMaxActive(pxj, mj_active, min_xj, max_xj);
      WarpMinMaxActive(pyj, mj_active, min_yj, max_yj);
      WarpMinMaxActive(pzj, mj_active, min_zj, max_zj);
    }

    const float nx = nearbyintf(0.5f * ((min_xi - min_xj) + (max_xi - max_xj)) * inv_bx);
    const float ny = nearbyintf(0.5f * ((min_yi - min_yj) + (max_yi - max_yj)) * inv_by);
    const float nz = nearbyintf(0.5f * ((min_zi - min_zj) + (max_zi - max_zj)) * inv_bz);
    const float shift_x = bx * nx;
    const float shift_y = by * ny;
    const float shift_z = bz * nz;
    const bool no_mic =
        (fabsf(nx) < 1024.0f) && (fabsf(ny) < 1024.0f) && (fabsf(nz) < 1024.0f) &&
        (fmaxf(fabsf(min_xi - (max_xj + shift_x)), fabsf(max_xi - (min_xj + shift_x))) <
         0.499f * bx) &&
        (fmaxf(fabsf(min_yi - (max_yj + shift_y)), fabsf(max_yi - (min_yj + shift_y))) <
         0.499f * by) &&
        (fmaxf(fabsf(min_zi - (max_zj + shift_z)), fabsf(max_zi - (min_zj + shift_z))) <
         0.499f * bz);

    __syncwarp(kFullMask);
    s_pxj[warp_in_cta][t] = no_mic ? (pxj + shift_x) : pxj;
    s_pyj[warp_in_cta][t] = no_mic ? (pyj + shift_y) : pyj;
    s_pzj[warp_in_cta][t] = no_mic ? (pzj + shift_z) : pzj;
    s_cqj[warp_in_cta][t] = cqj;
    s_sigj[warp_in_cta][t] = sigj;
    s_sqej[warp_in_cta][t] = sq_ej;
    __syncwarp(kFullMask);

    float fxj = 0.0f;
    float fyj = 0.0f;
    float fzj = 0.0f;

    if (!has_excl && no_mic) {
      EvalTilePairQuarters<kElecMode, kComputeEnergy, kIncludeExclErf, kIsGeom, false, true>(
          s_pxj[warp_in_cta], s_pyj[warp_in_cta], s_pzj[warp_in_cta], s_cqj[warp_in_cta],
          s_sigj[warp_in_cta], s_sqej[warp_in_cta], t, cmask_val, mj_mask, is_diag, pxi, pyi, pzi,
          cqi, sigi, sq_ei, mi, 0u, 0u, bx, by, bz, inv_bx, inv_by, inv_bz, pme_alpha, cut_sq,
          cut_elec_sq, scale_14_vdw, scale_14_elec, k_rf, c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi, fxi,
          fyi, fzi, fxj, fyj, fzj, e_acc);
    } else if (no_mic) {
      const uint32_t ef_mask = static_cast<uint32_t>(ef_bits[base_ef + p_idx * kTileSize + t]);
      const uint32_t e14_mask = static_cast<uint32_t>(e14_bits[base_ef + p_idx * kTileSize + t]);
      EvalTilePairQuarters<kElecMode, kComputeEnergy, kIncludeExclErf, kIsGeom, true, true>(
          s_pxj[warp_in_cta], s_pyj[warp_in_cta], s_pzj[warp_in_cta], s_cqj[warp_in_cta],
          s_sigj[warp_in_cta], s_sqej[warp_in_cta], t, cmask_val, mj_mask, is_diag, pxi, pyi, pzi,
          cqi, sigi, sq_ei, mi, ef_mask, e14_mask, bx, by, bz, inv_bx, inv_by, inv_bz, pme_alpha,
          cut_sq, cut_elec_sq, scale_14_vdw, scale_14_elec, k_rf, c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi,
          fxi, fyi, fzi, fxj, fyj, fzj, e_acc);
    } else {
      const uint32_t ef_mask =
          has_excl ? static_cast<uint32_t>(ef_bits[base_ef + p_idx * kTileSize + t]) : 0u;
      const uint32_t e14_mask =
          has_excl ? static_cast<uint32_t>(e14_bits[base_ef + p_idx * kTileSize + t]) : 0u;
      EvalTilePairQuarters<kElecMode, kComputeEnergy, kIncludeExclErf, kIsGeom, true, false>(
          s_pxj[warp_in_cta], s_pyj[warp_in_cta], s_pzj[warp_in_cta], s_cqj[warp_in_cta],
          s_sigj[warp_in_cta], s_sqej[warp_in_cta], t, cmask_val, mj_mask, is_diag, pxi, pyi, pzi,
          cqi, sigi, sq_ei, mi, ef_mask, e14_mask, bx, by, bz, inv_bx, inv_by, inv_bz, pme_alpha,
          cut_sq, cut_elec_sq, scale_14_vdw, scale_14_elec, k_rf, c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi,
          fxi, fyi, fzi, fxj, fyj, fzj, e_acc);
    }

    if (is_diag) {
      fxi += fxj;
      fyi += fyj;
      fzi += fzj;
    } else if (mj != 0 && (fxj != 0.0f || fyj != 0.0f || fzj != 0.0f)) {
      atomicAdd(&fx_out[f_base + oj], fxj);
      atomicAdd(&fy_out[f_base + oj], fyj);
      atomicAdd(&fz_out[f_base + oj], fzj);
    }
  }

  if (cti >= 0 && mi != 0 && (fxi != 0.0f || fyi != 0.0f || fzi != 0.0f)) {
    const int32_t oi_last = cti * kTileSize + t;
    atomicAdd(&fx_out[f_base + oi_last], fxi);
    atomicAdd(&fy_out[f_base + oi_last], fyi);
    atomicAdd(&fz_out[f_base + oi_last], fzi);
  }

  if constexpr (kComputeEnergy) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      e_acc += __shfl_xor_sync(kFullMask, e_acc, offset);
    }
    if (t == 0 && e_acc != 0.0f) {
      atomicAdd(&e_out[b_id], e_acc);
    }
  }
}

template <
    ElecMode kElecMode,
    bool kComputeEnergy,
    bool kIncludeExclErf,
    bool kHasExcl,
    bool kNoMic>
__device__ __forceinline__ void EvalCoulombOnlyQuarters(
    const float (&w_pxj)[kTileSize],
    const float (&w_pyj)[kTileSize],
    const float (&w_pzj)[kTileSize],
    const float (&w_cqj)[kTileSize],
    int32_t t,
    int32_t cmask_val,
    uint32_t mj_mask,
    bool is_diag,
    float pxi,
    float pyi,
    float pzi,
    float cqi,
    int32_t mi,
    uint32_t ef_mask,
    uint32_t e14_mask,
    float bx,
    float by,
    float bz,
    float inv_bx,
    float inv_by,
    float inv_bz,
    float pme_alpha,
    float cut_lj_sq,
    float cut_elec_sq,
    float scale_14_elec,
    float k_rf,
    float c_rf,
    float inv_rc,
    float inv_cut_sq,
    float two_inv_rc3,
    float a_twopi,
    float& fxi,
    float& fyi,
    float& fzi,
    float& fxj,
    float& fyj,
    float& fzj,
    float& e_acc) {
  constexpr bool kKeepExcl =
      kIncludeExclErf && (kElecMode == ElecMode::kEwald || kElecMode == ElecMode::kProlateP1);
  const int lane_in_8 = t & 7;
  const int subwarp_base = t & 24;
  const int next_in_8 = subwarp_base | ((lane_in_8 + 1) & 7);
  const int my_q = t >> 3;

#pragma unroll 1
  for (int q = 0; q < 4; ++q) {
    if (((cmask_val >> q) & 1) == 0) {
      continue;
    }
    const int j_base = q << 3;
    if (((mj_mask >> j_base) & 0xFFu) == 0u) {
      continue;
    }

    float qfxj = 0.0f;
    float qfyj = 0.0f;
    float qfzj = 0.0f;
    bool q_dirty = false;

#pragma unroll 1
    for (int k = 0; k < 8; ++k) {
      const int j_lane = j_base + ((lane_in_8 + k) & 7);
      const bool mj_ok = ((mj_mask >> j_lane) & 1u) != 0u;
      const bool geom_ok = (!is_diag) || (t < j_lane);

      bool is_full = false;
      bool is_14 = false;
      bool vp = (mi != 0) && mj_ok && geom_ok;
      if constexpr (kHasExcl) {
        is_full = ((ef_mask >> j_lane) & 1u) != 0u;
        is_14 = ((e14_mask >> j_lane) & 1u) != 0u;
        if constexpr (!kKeepExcl) {
          vp = vp && (!is_full);
        }
      }

      float dx = pxi - w_pxj[j_lane];
      float dy = pyi - w_pyj[j_lane];
      float dz = pzi - w_pzj[j_lane];
      if constexpr (!kNoMic) {
        dx -= bx * nearbyintf(dx * inv_bx);
        dy -= by * nearbyintf(dy * inv_by);
        dz -= bz * nearbyintf(dz * inv_bz);
      }
      const float r2_raw = dx * dx + dy * dy + dz * dz;
      const bool act_elec = vp && (r2_raw < cut_elec_sq);
      const bool eval_elec =
          act_elec || (kKeepExcl && (is_full || is_14) && vp && (r2_raw < cut_lj_sq));

      if (__any_sync(kFullMask, eval_elec)) {
        const float cqj = w_cqj[j_lane];
        const float r2 = r2_raw + 1e-12f;
        const float inv_r = rsqrtf(r2);
        const float inv_r2 = inv_r * inv_r;
        const float qq = cqi * cqj;
        float e_c = 0.0f;
        float neg_de_c_r = 0.0f;

        if constexpr (kElecMode == ElecMode::kEwald) {
          const float dist = r2 * inv_r;
          const float ar = pme_alpha * dist;
          const float ex_t = __expf(-ar * ar);
          const float t_erfc = 1.0f / (1.0f + 0.3275911f * ar);
          float poly = 1.061405429f;
          poly = fmaf(t_erfc, poly, -1.453152027f);
          poly = fmaf(t_erfc, poly, 1.421413741f);
          poly = fmaf(t_erfc, poly, -0.284496736f);
          poly = fmaf(t_erfc, poly, 0.254829592f);
          const float erfc_v = t_erfc * poly * ex_t;
          if constexpr (kHasExcl) {
            const float w_e = is_full ? 0.0f : (is_14 ? scale_14_elec : 1.0f);
            if constexpr (kIncludeExclErf) {
              const float ew = (w_e - 1.0f) + erfc_v;
              const float ec_tmp = qq * ew * inv_r;
              if constexpr (kComputeEnergy) {
                e_c = ec_tmp;
              }
              neg_de_c_r = (ec_tmp + qq * a_twopi * ex_t) * inv_r2;
            } else {
              const float ec_tmp = qq * w_e * erfc_v * inv_r;
              if constexpr (kComputeEnergy) {
                e_c = ec_tmp;
              }
              neg_de_c_r = (ec_tmp + qq * w_e * a_twopi * ex_t) * inv_r2;
            }
          } else {
            const float ec_tmp = qq * erfc_v * inv_r;
            if constexpr (kComputeEnergy) {
              e_c = ec_tmp;
            }
            neg_de_c_r = (ec_tmp + qq * a_twopi * ex_t) * inv_r2;
          }
        } else if constexpr (kElecMode == ElecMode::kProlateP1) {
          const float y = fmaxf(1.0f - r2_raw * inv_cut_sq, 0.0f);
          float p_val = 0.0f;
          if constexpr (kComputeEnergy) {
            p_val = kProlateB6;
            p_val = fmaf(y, p_val, kProlateB5);
            p_val = fmaf(y, p_val, kProlateB4);
            p_val = fmaf(y, p_val, kProlateB3);
            p_val = fmaf(y, p_val, kProlateB2);
            p_val = fmaf(y, p_val, kProlateB1);
            p_val = fmaf(y, p_val, kProlateB0);
          }
          float dp_dy = 6.0f * kProlateB6;
          dp_dy = fmaf(y, dp_dy, 5.0f * kProlateB5);
          dp_dy = fmaf(y, dp_dy, 4.0f * kProlateB4);
          dp_dy = fmaf(y, dp_dy, 3.0f * kProlateB3);
          dp_dy = fmaf(y, dp_dy, 2.0f * kProlateB2);
          dp_dy = fmaf(y, dp_dy, 1.0f * kProlateB1);
          const float inv_r3 = inv_r * inv_r2;
          if constexpr (kHasExcl) {
            const float w_e = is_full ? 0.0f : (is_14 ? scale_14_elec : 1.0f);
            if constexpr (kIncludeExclErf) {
              if constexpr (kComputeEnergy) {
                e_c = qq * (w_e * inv_r - inv_rc * p_val);
              }
              neg_de_c_r = qq * (w_e * inv_r3 - two_inv_rc3 * dp_dy);
            } else {
              if constexpr (kComputeEnergy) {
                e_c = qq * w_e * (inv_r - inv_rc * p_val);
              }
              neg_de_c_r = qq * w_e * (inv_r3 - two_inv_rc3 * dp_dy);
            }
          } else {
            if constexpr (kComputeEnergy) {
              e_c = qq * (inv_r - inv_rc * p_val);
            }
            neg_de_c_r = qq * (inv_r3 - two_inv_rc3 * dp_dy);
          }
        } else if constexpr (kElecMode == ElecMode::kReactionField) {
          const float dist = r2 * inv_r;
          const bool vc = dist >= 1e-4f;
          if constexpr (kHasExcl) {
            const float w_e = is_full ? 0.0f : (is_14 ? scale_14_elec : 1.0f);
            if constexpr (kComputeEnergy) {
              e_c = vc ? (qq * w_e * (inv_r + k_rf * r2_raw - c_rf)) : 0.0f;
            }
            const float de_c = vc ? (qq * w_e * (2.0f * k_rf * dist - inv_r2)) : 0.0f;
            neg_de_c_r = -de_c * inv_r;
          } else {
            if constexpr (kComputeEnergy) {
              e_c = vc ? (qq * (inv_r + k_rf * r2_raw - c_rf)) : 0.0f;
            }
            const float de_c = vc ? (qq * (2.0f * k_rf * dist - inv_r2)) : 0.0f;
            neg_de_c_r = -de_c * inv_r;
          }
        } else {
          const float dist = r2 * inv_r;
          const bool vc = dist >= 1e-4f;
          if constexpr (kHasExcl) {
            const float w_e = is_full ? 0.0f : (is_14 ? scale_14_elec : 1.0f);
            if constexpr (kComputeEnergy) {
              e_c = vc ? (qq * w_e * inv_r) : 0.0f;
            }
            neg_de_c_r = vc ? (qq * w_e * inv_r2 * inv_r) : 0.0f;
          } else {
            if constexpr (kComputeEnergy) {
              e_c = vc ? (qq * inv_r) : 0.0f;
            }
            neg_de_c_r = vc ? (qq * inv_r2 * inv_r) : 0.0f;
          }
        }

        if (!eval_elec) {
          e_c = 0.0f;
          neg_de_c_r = 0.0f;
        }
        if (eval_elec) {
          const float fx = neg_de_c_r * dx;
          const float fy = neg_de_c_r * dy;
          const float fz = neg_de_c_r * dz;
          fxi += fx;
          fyi += fy;
          fzi += fz;
          qfxj -= fx;
          qfyj -= fy;
          qfzj -= fz;
          if constexpr (kComputeEnergy) {
            e_acc += e_c;
          }
        }
        q_dirty = true;
      }

      if (q_dirty) {
        qfxj = __shfl_sync(kFullMask, qfxj, next_in_8);
        qfyj = __shfl_sync(kFullMask, qfyj, next_in_8);
        qfzj = __shfl_sync(kFullMask, qfzj, next_in_8);
      }
    }

    if (q_dirty) {
      qfxj += __shfl_xor_sync(kFullMask, qfxj, 16);
      qfyj += __shfl_xor_sync(kFullMask, qfyj, 16);
      qfzj += __shfl_xor_sync(kFullMask, qfzj, 16);
      qfxj += __shfl_xor_sync(kFullMask, qfxj, 8);
      qfyj += __shfl_xor_sync(kFullMask, qfyj, 8);
      qfzj += __shfl_xor_sync(kFullMask, qfzj, 8);
      if (my_q == q) {
        fxj = qfxj;
        fyj = qfyj;
        fzj = qfzj;
      }
    }
  }
}

template <ElecMode kElecMode, bool kComputeEnergy, bool kIncludeExclErf>
__global__ void __launch_bounds__(128, 8)
WarpCoulombOnlyTilePairsKernel(
    const float* __restrict__ px_m,
    const float* __restrict__ py_m,
    const float* __restrict__ pz_m,
    const float* __restrict__ q_m,
    const int32_t* __restrict__ mask_m,
    const int32_t* __restrict__ pair_ti,
    const int32_t* __restrict__ pair_tj,
    const int32_t* __restrict__ ef_bits,
    const int32_t* __restrict__ e14_bits,
    const int32_t* __restrict__ n_valid,
    const float* __restrict__ box_flat,
    const int32_t* __restrict__ cmask_ptr,
    int32_t B,
    int32_t n_act_pad,
    int32_t n_act_blocks,
    int32_t max_pairs,
    int32_t tp_group,
    int32_t s_q,
    int32_t s_msk,
    int32_t s_box,
    bool has_chunk_mask,
    float pme_alpha,
    float cut_lj_sq,
    float cut_elec_sq,
    float coulomb_constant,
    float scale_14_elec,
    float k_rf,
    float c_rf,
    float inv_rc,
    float inv_cut_sq,
    float two_inv_rc3,
    float a_twopi,
    float* __restrict__ e_out,
    float* __restrict__ fx_out,
    float* __restrict__ fy_out,
    float* __restrict__ fz_out) {
  if (!has_chunk_mask) {
    return;
  }
  __shared__ float s_pxj[kWarpsPerCta][kTileSize];
  __shared__ float s_pyj[kWarpsPerCta][kTileSize];
  __shared__ float s_pzj[kWarpsPerCta][kTileSize];
  __shared__ float s_cqj[kWarpsPerCta][kTileSize];

  const int32_t b_id = static_cast<int32_t>(blockIdx.y);
  if (b_id >= B) {
    return;
  }

  const int32_t warp_in_cta = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t t = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t warp_id = static_cast<int32_t>(blockIdx.x) * kWarpsPerCta + warp_in_cta;
  const int32_t p0 = warp_id * tp_group;
  const int32_t raw_n_val = n_valid[b_id];
  const int32_t n_val_b = (raw_n_val < max_pairs) ? raw_n_val : max_pairs;
  if (p0 >= n_val_b) {
    return;
  }

  const int32_t box_base = b_id * s_box;
  const float bx = box_flat[box_base + 0];
  const float by = box_flat[box_base + 1];
  const float bz = box_flat[box_base + 2];
  const float inv_bx = 1.0f / fmaxf(bx, 1e-4f);
  const float inv_by = 1.0f / fmaxf(by, 1e-4f);
  const float inv_bz = 1.0f / fmaxf(bz, 1e-4f);

  const int32_t pos_base = b_id * n_act_pad;
  const int32_t f_base = b_id * n_act_pad;
  const int32_t q_base = b_id * s_q;
  const int32_t msk_base = b_id * s_msk;
  const int32_t base_tp = b_id * max_pairs;
  const int32_t base_ef = b_id * max_pairs * kTileSize;

  int32_t cti = -1;
  float pxi = 0.0f;
  float pyi = 0.0f;
  float pzi = 0.0f;
  float cqi = 0.0f;
  int32_t mi = 0;
  uint32_t mi_mask = 0u;
  float min_xi = 0.0f;
  float max_xi = 0.0f;
  float min_yi = 0.0f;
  float max_yi = 0.0f;
  float min_zi = 0.0f;
  float max_zi = 0.0f;
  float fxi = 0.0f;
  float fyi = 0.0f;
  float fzi = 0.0f;
  float e_acc = 0.0f;

  for (int32_t step_k = 0; step_k < tp_group; ++step_k) {
    const int32_t p_idx = p0 + step_k;
    if (p_idx >= n_val_b) {
      break;
    }

    const int32_t sti = pair_ti[base_tp + p_idx];
    const int32_t stj = pair_tj[base_tp + p_idx];
    if (sti < 0 || stj < 0 || sti >= n_act_blocks || stj >= n_act_blocks) {
      continue;
    }

    const int32_t cmask_raw = cmask_ptr[base_tp + p_idx];
    const int32_t cmask_val = cmask_raw & kChunkMaskQuarterBits;
    if (cmask_val == 0) {
      continue;
    }
    if ((cmask_raw & kChunkMaskHasLj) != 0) {
      continue;
    }
    const bool has_excl = (cmask_raw & kChunkMaskHasExcl) != 0;

    if (sti != cti) {
      if (cti >= 0 && mi != 0 && (fxi != 0.0f || fyi != 0.0f || fzi != 0.0f)) {
        const int32_t oi_prev = cti * kTileSize + t;
        atomicAdd(&fx_out[f_base + oi_prev], fxi);
        atomicAdd(&fy_out[f_base + oi_prev], fyi);
        atomicAdd(&fz_out[f_base + oi_prev], fzi);
      }
      cti = sti;
      const int32_t oi = sti * kTileSize + t;
      pxi = px_m[pos_base + oi];
      pyi = py_m[pos_base + oi];
      pzi = pz_m[pos_base + oi];
      cqi = coulomb_constant * q_m[q_base + oi];
      mi = (mask_m[msk_base + oi] > 0) ? 1 : 0;
      mi_mask = __ballot_sync(kFullMask, mi != 0);
      if (mi_mask != 0u) {
        WarpMinMaxActive(pxi, mi != 0, min_xi, max_xi);
        WarpMinMaxActive(pyi, mi != 0, min_yi, max_yi);
        WarpMinMaxActive(pzi, mi != 0, min_zi, max_zi);
      }
      fxi = 0.0f;
      fyi = 0.0f;
      fzi = 0.0f;
    }

    if (mi_mask == 0u) {
      continue;
    }

    const int32_t oj = stj * kTileSize + t;
    const int32_t mj = (mask_m[msk_base + oj] > 0) ? 1 : 0;
    const uint32_t mj_mask = __ballot_sync(kFullMask, mj != 0);
    const bool mj_active = (mj != 0) && (((cmask_val >> (t >> 3)) & 1) != 0);
    const uint32_t mj_active_mask = __ballot_sync(kFullMask, mj_active);
    if (mj_active_mask == 0u) {
      continue;
    }

    const float pxj = px_m[pos_base + oj];
    const float pyj = py_m[pos_base + oj];
    const float pzj = pz_m[pos_base + oj];
    const float cqj = q_m[q_base + oj];
    const bool is_diag = (sti == stj);

    float min_xj = 0.0f;
    float max_xj = 0.0f;
    float min_yj = 0.0f;
    float max_yj = 0.0f;
    float min_zj = 0.0f;
    float max_zj = 0.0f;
    if (is_diag) {
      min_xj = min_xi;
      max_xj = max_xi;
      min_yj = min_yi;
      max_yj = max_yi;
      min_zj = min_zi;
      max_zj = max_zi;
    } else {
      WarpMinMaxActive(pxj, mj_active, min_xj, max_xj);
      WarpMinMaxActive(pyj, mj_active, min_yj, max_yj);
      WarpMinMaxActive(pzj, mj_active, min_zj, max_zj);
    }

    const float nx = nearbyintf(0.5f * ((min_xi - min_xj) + (max_xi - max_xj)) * inv_bx);
    const float ny = nearbyintf(0.5f * ((min_yi - min_yj) + (max_yi - max_yj)) * inv_by);
    const float nz = nearbyintf(0.5f * ((min_zi - min_zj) + (max_zi - max_zj)) * inv_bz);
    const float shift_x = bx * nx;
    const float shift_y = by * ny;
    const float shift_z = bz * nz;
    const bool no_mic =
        (fabsf(nx) < 1024.0f) && (fabsf(ny) < 1024.0f) && (fabsf(nz) < 1024.0f) &&
        (fmaxf(fabsf(min_xi - (max_xj + shift_x)), fabsf(max_xi - (min_xj + shift_x))) <
         0.499f * bx) &&
        (fmaxf(fabsf(min_yi - (max_yj + shift_y)), fabsf(max_yi - (min_yj + shift_y))) <
         0.499f * by) &&
        (fmaxf(fabsf(min_zi - (max_zj + shift_z)), fabsf(max_zi - (min_zj + shift_z))) <
         0.499f * bz);

    __syncwarp(kFullMask);
    s_pxj[warp_in_cta][t] = no_mic ? (pxj + shift_x) : pxj;
    s_pyj[warp_in_cta][t] = no_mic ? (pyj + shift_y) : pyj;
    s_pzj[warp_in_cta][t] = no_mic ? (pzj + shift_z) : pzj;
    s_cqj[warp_in_cta][t] = cqj;
    __syncwarp(kFullMask);

    float fxj = 0.0f;
    float fyj = 0.0f;
    float fzj = 0.0f;

    if (!has_excl && no_mic) {
      EvalCoulombOnlyQuarters<kElecMode, kComputeEnergy, kIncludeExclErf, false, true>(
          s_pxj[warp_in_cta], s_pyj[warp_in_cta], s_pzj[warp_in_cta], s_cqj[warp_in_cta], t,
          cmask_val, mj_mask, is_diag, pxi, pyi, pzi, cqi, mi, 0u, 0u, bx, by, bz, inv_bx, inv_by,
          inv_bz, pme_alpha, cut_lj_sq, cut_elec_sq, scale_14_elec, k_rf, c_rf, inv_rc, inv_cut_sq,
          two_inv_rc3, a_twopi, fxi, fyi, fzi, fxj, fyj, fzj, e_acc);
    } else if (no_mic) {
      const uint32_t ef_mask = static_cast<uint32_t>(ef_bits[base_ef + p_idx * kTileSize + t]);
      const uint32_t e14_mask = static_cast<uint32_t>(e14_bits[base_ef + p_idx * kTileSize + t]);
      EvalCoulombOnlyQuarters<kElecMode, kComputeEnergy, kIncludeExclErf, true, true>(
          s_pxj[warp_in_cta], s_pyj[warp_in_cta], s_pzj[warp_in_cta], s_cqj[warp_in_cta], t,
          cmask_val, mj_mask, is_diag, pxi, pyi, pzi, cqi, mi, ef_mask, e14_mask, bx, by, bz,
          inv_bx, inv_by, inv_bz, pme_alpha, cut_lj_sq, cut_elec_sq, scale_14_elec, k_rf, c_rf,
          inv_rc, inv_cut_sq, two_inv_rc3, a_twopi, fxi, fyi, fzi, fxj, fyj, fzj, e_acc);
    } else {
      const uint32_t ef_mask =
          has_excl ? static_cast<uint32_t>(ef_bits[base_ef + p_idx * kTileSize + t]) : 0u;
      const uint32_t e14_mask =
          has_excl ? static_cast<uint32_t>(e14_bits[base_ef + p_idx * kTileSize + t]) : 0u;
      EvalCoulombOnlyQuarters<kElecMode, kComputeEnergy, kIncludeExclErf, true, false>(
          s_pxj[warp_in_cta], s_pyj[warp_in_cta], s_pzj[warp_in_cta], s_cqj[warp_in_cta], t,
          cmask_val, mj_mask, is_diag, pxi, pyi, pzi, cqi, mi, ef_mask, e14_mask, bx, by, bz,
          inv_bx, inv_by, inv_bz, pme_alpha, cut_lj_sq, cut_elec_sq, scale_14_elec, k_rf, c_rf,
          inv_rc, inv_cut_sq, two_inv_rc3, a_twopi, fxi, fyi, fzi, fxj, fyj, fzj, e_acc);
    }

    if (is_diag) {
      fxi += fxj;
      fyi += fyj;
      fzi += fzj;
    } else if (mj != 0 && (fxj != 0.0f || fyj != 0.0f || fzj != 0.0f)) {
      atomicAdd(&fx_out[f_base + oj], fxj);
      atomicAdd(&fy_out[f_base + oj], fyj);
      atomicAdd(&fz_out[f_base + oj], fzj);
    }
  }

  if (cti >= 0 && mi != 0 && (fxi != 0.0f || fyi != 0.0f || fzi != 0.0f)) {
    const int32_t oi_last = cti * kTileSize + t;
    atomicAdd(&fx_out[f_base + oi_last], fxi);
    atomicAdd(&fy_out[f_base + oi_last], fyi);
    atomicAdd(&fz_out[f_base + oi_last], fzi);
  }

  if constexpr (kComputeEnergy) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      e_acc += __shfl_xor_sync(kFullMask, e_acc, offset);
    }
    if (t == 0 && e_acc != 0.0f) {
      atomicAdd(&e_out[b_id], e_acc);
    }
  }
}

template <ElecMode kElecMode, bool kComputeEnergy, bool kIncludeExclErf>
void LaunchCoulombOnlyKernel(
    cudaStream_t stream,
    dim3 grid,
    const float* px_m,
    const float* py_m,
    const float* pz_m,
    const float* q_m,
    const int32_t* mask_m,
    const int32_t* pair_ti,
    const int32_t* pair_tj,
    const int32_t* ef_bits,
    const int32_t* e14_bits,
    const int32_t* n_valid,
    const float* box_flat,
    const int32_t* cmask_ptr,
    int32_t B,
    int32_t n_act_pad,
    int32_t n_act_blocks,
    int32_t max_pairs,
    int32_t tp_group,
    int32_t s_q,
    int32_t s_msk,
    int32_t s_box,
    bool has_chunk_mask,
    float pme_alpha,
    float cut_lj_sq,
    float cut_elec_sq,
    float coulomb_constant,
    float scale_14_elec,
    float k_rf,
    float c_rf,
    float inv_rc,
    float inv_cut_sq,
    float two_inv_rc3,
    float a_twopi,
    float* e_out,
    float* fx_out,
    float* fy_out,
    float* fz_out) {
  WarpCoulombOnlyTilePairsKernel<kElecMode, kComputeEnergy, kIncludeExclErf>
      <<<grid, dim3(kThreadsPerCta, 1, 1), 0, stream>>>(
          px_m, py_m, pz_m, q_m, mask_m, pair_ti, pair_tj, ef_bits, e14_bits, n_valid, box_flat,
          cmask_ptr, B, n_act_pad, n_act_blocks, max_pairs, tp_group, s_q, s_msk, s_box,
          has_chunk_mask, pme_alpha, cut_lj_sq, cut_elec_sq, coulomb_constant, scale_14_elec, k_rf,
          c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi, e_out, fx_out, fy_out, fz_out);
}

template <ElecMode kElecMode>
void DispatchCoulombOnlyKernel(
    cudaStream_t stream,
    dim3 grid,
    bool compute_energy,
    bool include_excl_erf,
    const float* px_m,
    const float* py_m,
    const float* pz_m,
    const float* q_m,
    const int32_t* mask_m,
    const int32_t* pair_ti,
    const int32_t* pair_tj,
    const int32_t* ef_bits,
    const int32_t* e14_bits,
    const int32_t* n_valid,
    const float* box_flat,
    const int32_t* cmask_ptr,
    int32_t B,
    int32_t n_act_pad,
    int32_t n_act_blocks,
    int32_t max_pairs,
    int32_t tp_group,
    int32_t s_q,
    int32_t s_msk,
    int32_t s_box,
    bool has_chunk_mask,
    float pme_alpha,
    float cut_lj_sq,
    float cut_elec_sq,
    float coulomb_constant,
    float scale_14_elec,
    float k_rf,
    float c_rf,
    float inv_rc,
    float inv_cut_sq,
    float two_inv_rc3,
    float a_twopi,
    float* e_out,
    float* fx_out,
    float* fy_out,
    float* fz_out) {
  const bool eff_excl_erf =
      include_excl_erf && (kElecMode == ElecMode::kEwald || kElecMode == ElecMode::kProlateP1);
  if (compute_energy && eff_excl_erf) {
    LaunchCoulombOnlyKernel<kElecMode, true, true>(
        stream, grid, px_m, py_m, pz_m, q_m, mask_m, pair_ti, pair_tj, ef_bits, e14_bits, n_valid,
        box_flat, cmask_ptr, B, n_act_pad, n_act_blocks, max_pairs, tp_group, s_q, s_msk, s_box,
        has_chunk_mask, pme_alpha, cut_lj_sq, cut_elec_sq, coulomb_constant, scale_14_elec, k_rf,
        c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi, e_out, fx_out, fy_out, fz_out);
  } else if (compute_energy) {
    LaunchCoulombOnlyKernel<kElecMode, true, false>(
        stream, grid, px_m, py_m, pz_m, q_m, mask_m, pair_ti, pair_tj, ef_bits, e14_bits, n_valid,
        box_flat, cmask_ptr, B, n_act_pad, n_act_blocks, max_pairs, tp_group, s_q, s_msk, s_box,
        has_chunk_mask, pme_alpha, cut_lj_sq, cut_elec_sq, coulomb_constant, scale_14_elec, k_rf,
        c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi, e_out, fx_out, fy_out, fz_out);
  } else if (eff_excl_erf) {
    LaunchCoulombOnlyKernel<kElecMode, false, true>(
        stream, grid, px_m, py_m, pz_m, q_m, mask_m, pair_ti, pair_tj, ef_bits, e14_bits, n_valid,
        box_flat, cmask_ptr, B, n_act_pad, n_act_blocks, max_pairs, tp_group, s_q, s_msk, s_box,
        has_chunk_mask, pme_alpha, cut_lj_sq, cut_elec_sq, coulomb_constant, scale_14_elec, k_rf,
        c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi, e_out, fx_out, fy_out, fz_out);
  } else {
    LaunchCoulombOnlyKernel<kElecMode, false, false>(
        stream, grid, px_m, py_m, pz_m, q_m, mask_m, pair_ti, pair_tj, ef_bits, e14_bits, n_valid,
        box_flat, cmask_ptr, B, n_act_pad, n_act_blocks, max_pairs, tp_group, s_q, s_msk, s_box,
        has_chunk_mask, pme_alpha, cut_lj_sq, cut_elec_sq, coulomb_constant, scale_14_elec, k_rf,
        c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi, e_out, fx_out, fy_out, fz_out);
  }
}

template <ElecMode kElecMode, bool kComputeEnergy, bool kIncludeExclErf, bool kIsGeom>
void LaunchSpecializedKernel(
    cudaStream_t stream,
    dim3 grid,
    const float* px_m,
    const float* py_m,
    const float* pz_m,
    const float* q_m,
    const float* sig_m,
    const float* eps_m,
    const int32_t* mask_m,
    const int32_t* pair_ti,
    const int32_t* pair_tj,
    const int32_t* ef_bits,
    const int32_t* e14_bits,
    const int32_t* n_valid,
    const float* box_flat,
    const int32_t* cmask_ptr,
    int32_t B,
    int32_t n_act_pad,
    int32_t n_act_blocks,
    int32_t max_pairs,
    int32_t tp_group,
    int32_t s_q,
    int32_t s_sig,
    int32_t s_eps,
    int32_t s_msk,
    int32_t s_box,
    bool has_chunk_mask,
    float pme_alpha,
    float cut_sq,
    float cut_elec_sq,
    float coulomb_constant,
    float scale_14_vdw,
    float scale_14_elec,
    float k_rf,
    float c_rf,
    float inv_rc,
    float inv_cut_sq,
    float two_inv_rc3,
    float a_twopi,
    float* e_out,
    float* fx_out,
    float* fy_out,
    float* fz_out) {
  WarpNonbondedTilePairsKernel<kElecMode, kComputeEnergy, kIncludeExclErf, kIsGeom>
      <<<grid, dim3(kThreadsPerCta, 1, 1), 0, stream>>>(
          px_m, py_m, pz_m, q_m, sig_m, eps_m, mask_m, pair_ti, pair_tj, ef_bits, e14_bits,
          n_valid, box_flat, cmask_ptr, B, n_act_pad, n_act_blocks, max_pairs, tp_group, s_q,
          s_sig, s_eps, s_msk, s_box, has_chunk_mask, pme_alpha, cut_sq, cut_elec_sq, coulomb_constant,
          scale_14_vdw, scale_14_elec, k_rf, c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi,
          e_out, fx_out, fy_out, fz_out);
}

template <ElecMode kElecMode>
void DispatchElecKernel(
    cudaStream_t stream,
    dim3 grid,
    bool compute_energy,
    bool include_excl_erf,
    bool is_geom,
    const float* px_m,
    const float* py_m,
    const float* pz_m,
    const float* q_m,
    const float* sig_m,
    const float* eps_m,
    const int32_t* mask_m,
    const int32_t* pair_ti,
    const int32_t* pair_tj,
    const int32_t* ef_bits,
    const int32_t* e14_bits,
    const int32_t* n_valid,
    const float* box_flat,
    const int32_t* cmask_ptr,
    int32_t B,
    int32_t n_act_pad,
    int32_t n_act_blocks,
    int32_t max_pairs,
    int32_t tp_group,
    int32_t s_q,
    int32_t s_sig,
    int32_t s_eps,
    int32_t s_msk,
    int32_t s_box,
    bool has_chunk_mask,
    float pme_alpha,
    float cut_sq,
    float cut_elec_sq,
    float coulomb_constant,
    float scale_14_vdw,
    float scale_14_elec,
    float k_rf,
    float c_rf,
    float inv_rc,
    float inv_cut_sq,
    float two_inv_rc3,
    float a_twopi,
    float* e_out,
    float* fx_out,
    float* fy_out,
    float* fz_out) {
  const bool eff_excl_erf =
      include_excl_erf && (kElecMode == ElecMode::kEwald || kElecMode == ElecMode::kProlateP1);
  const int key = (compute_energy ? 4 : 0) | (eff_excl_erf ? 2 : 0) | (is_geom ? 1 : 0);
  switch (key) {
    case 0:
      LaunchSpecializedKernel<kElecMode, false, false, false>(
          stream, grid, px_m, py_m, pz_m, q_m, sig_m, eps_m, mask_m, pair_ti, pair_tj, ef_bits,
          e14_bits, n_valid, box_flat, cmask_ptr, B, n_act_pad, n_act_blocks, max_pairs, tp_group,
          s_q, s_sig, s_eps, s_msk, s_box, has_chunk_mask, pme_alpha, cut_sq, cut_elec_sq, coulomb_constant,
          scale_14_vdw, scale_14_elec, k_rf, c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi,
          e_out, fx_out, fy_out, fz_out);
      break;
    case 1:
      LaunchSpecializedKernel<kElecMode, false, false, true>(
          stream, grid, px_m, py_m, pz_m, q_m, sig_m, eps_m, mask_m, pair_ti, pair_tj, ef_bits,
          e14_bits, n_valid, box_flat, cmask_ptr, B, n_act_pad, n_act_blocks, max_pairs, tp_group,
          s_q, s_sig, s_eps, s_msk, s_box, has_chunk_mask, pme_alpha, cut_sq, cut_elec_sq, coulomb_constant,
          scale_14_vdw, scale_14_elec, k_rf, c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi,
          e_out, fx_out, fy_out, fz_out);
      break;
    case 2:
      LaunchSpecializedKernel<kElecMode, false, true, false>(
          stream, grid, px_m, py_m, pz_m, q_m, sig_m, eps_m, mask_m, pair_ti, pair_tj, ef_bits,
          e14_bits, n_valid, box_flat, cmask_ptr, B, n_act_pad, n_act_blocks, max_pairs, tp_group,
          s_q, s_sig, s_eps, s_msk, s_box, has_chunk_mask, pme_alpha, cut_sq, cut_elec_sq, coulomb_constant,
          scale_14_vdw, scale_14_elec, k_rf, c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi,
          e_out, fx_out, fy_out, fz_out);
      break;
    case 3:
      LaunchSpecializedKernel<kElecMode, false, true, true>(
          stream, grid, px_m, py_m, pz_m, q_m, sig_m, eps_m, mask_m, pair_ti, pair_tj, ef_bits,
          e14_bits, n_valid, box_flat, cmask_ptr, B, n_act_pad, n_act_blocks, max_pairs, tp_group,
          s_q, s_sig, s_eps, s_msk, s_box, has_chunk_mask, pme_alpha, cut_sq, cut_elec_sq, coulomb_constant,
          scale_14_vdw, scale_14_elec, k_rf, c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi,
          e_out, fx_out, fy_out, fz_out);
      break;
    case 4:
      LaunchSpecializedKernel<kElecMode, true, false, false>(
          stream, grid, px_m, py_m, pz_m, q_m, sig_m, eps_m, mask_m, pair_ti, pair_tj, ef_bits,
          e14_bits, n_valid, box_flat, cmask_ptr, B, n_act_pad, n_act_blocks, max_pairs, tp_group,
          s_q, s_sig, s_eps, s_msk, s_box, has_chunk_mask, pme_alpha, cut_sq, cut_elec_sq, coulomb_constant,
          scale_14_vdw, scale_14_elec, k_rf, c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi,
          e_out, fx_out, fy_out, fz_out);
      break;
    case 5:
      LaunchSpecializedKernel<kElecMode, true, false, true>(
          stream, grid, px_m, py_m, pz_m, q_m, sig_m, eps_m, mask_m, pair_ti, pair_tj, ef_bits,
          e14_bits, n_valid, box_flat, cmask_ptr, B, n_act_pad, n_act_blocks, max_pairs, tp_group,
          s_q, s_sig, s_eps, s_msk, s_box, has_chunk_mask, pme_alpha, cut_sq, cut_elec_sq, coulomb_constant,
          scale_14_vdw, scale_14_elec, k_rf, c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi,
          e_out, fx_out, fy_out, fz_out);
      break;
    case 6:
      LaunchSpecializedKernel<kElecMode, true, true, false>(
          stream, grid, px_m, py_m, pz_m, q_m, sig_m, eps_m, mask_m, pair_ti, pair_tj, ef_bits,
          e14_bits, n_valid, box_flat, cmask_ptr, B, n_act_pad, n_act_blocks, max_pairs, tp_group,
          s_q, s_sig, s_eps, s_msk, s_box, has_chunk_mask, pme_alpha, cut_sq, cut_elec_sq, coulomb_constant,
          scale_14_vdw, scale_14_elec, k_rf, c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi,
          e_out, fx_out, fy_out, fz_out);
      break;
    default:
      LaunchSpecializedKernel<kElecMode, true, true, true>(
          stream, grid, px_m, py_m, pz_m, q_m, sig_m, eps_m, mask_m, pair_ti, pair_tj, ef_bits,
          e14_bits, n_valid, box_flat, cmask_ptr, B, n_act_pad, n_act_blocks, max_pairs, tp_group,
          s_q, s_sig, s_eps, s_msk, s_box, has_chunk_mask, pme_alpha, cut_sq, cut_elec_sq, coulomb_constant,
          scale_14_vdw, scale_14_elec, k_rf, c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi,
          e_out, fx_out, fy_out, fz_out);
      break;
  }
}

ffi::Error WarpNonbondedFwdImpl(
    cudaStream_t stream,
    ffi::BufferR1<ffi::F32> px_m,
    ffi::BufferR1<ffi::F32> py_m,
    ffi::BufferR1<ffi::F32> pz_m,
    ffi::BufferR1<ffi::F32> q_m,
    ffi::BufferR1<ffi::F32> sig_m,
    ffi::BufferR1<ffi::F32> eps_m,
    ffi::BufferR1<ffi::S32> mask_m,
    ffi::BufferR1<ffi::S32> pair_ti,
    ffi::BufferR1<ffi::S32> pair_tj,
    ffi::BufferR1<ffi::S32> ef_bits,
    ffi::BufferR1<ffi::S32> e14_bits,
    ffi::BufferR1<ffi::S32> n_valid,
    ffi::BufferR1<ffi::F32> box_flat,
    ffi::BufferR1<ffi::F32> lam_flat,
    ffi::BufferR1<ffi::S32> cmask,
    int32_t B,
    int32_t n_act_pad,
    int32_t n_act_blocks,
    int32_t max_pairs,
    int32_t tp_group,
    int32_t s_q,
    int32_t s_sig,
    int32_t s_eps,
    int32_t s_msk,
    int32_t s_box,
    int32_t s_lam,
    int32_t elec_mode,
    int32_t flags,
    float pme_alpha,
    float cutoff,
    float cutoff_elec,
    float coulomb_constant,
    float lj_switch_width,
    float softcore_alpha,
    int32_t softcore_exponent,
    float lj_pme_alpha,
    float scale_14_vdw,
    float scale_14_elec,
    float k_rf,
    float c_rf,
    ffi::ResultBufferR1<ffi::F32> e_out,
    ffi::ResultBufferR1<ffi::F32> fx_out,
    ffi::ResultBufferR1<ffi::F32> fy_out,
    ffi::ResultBufferR1<ffi::F32> fz_out) {
  (void)lam_flat;
  (void)s_lam;
  (void)softcore_alpha;
  (void)softcore_exponent;
  (void)lj_pme_alpha;

  if (B <= 0 || B > 65535) {
    return ffi::Error::InvalidArgument("B must be in [1, 65535]");
  }
  if (n_act_blocks <= 0 || n_act_pad != n_act_blocks * kTileSize) {
    return ffi::Error::InvalidArgument("n_act_pad must equal n_act_blocks * 32");
  }
  if (max_pairs < 0 || tp_group <= 0) {
    return ffi::Error::InvalidArgument("max_pairs >= 0 and tp_group > 0 required");
  }
  if ((flags & kFlagIsTriclinic) != 0) {
    return ffi::Error::InvalidArgument("Triclinic boxes are not supported in Phase 1 FFI");
  }
  if ((flags & kFlagUnitLam) == 0) {
    return ffi::Error::InvalidArgument("Softcore non-unit lambda is not supported in Phase 1 FFI");
  }
  if ((flags & kFlagHasLjPme) != 0) {
    return ffi::Error::InvalidArgument("LJ-PME is not supported in Phase 1 FFI");
  }
  if (lj_switch_width > 0.0f) {
    return ffi::Error::InvalidArgument("LJ switch is not supported in Phase 1 FFI");
  }
  if (elec_mode < 0 || elec_mode > 3) {
    return ffi::Error::InvalidArgument("Unsupported elec_mode");
  }
  if (elec_mode == static_cast<int32_t>(ElecMode::kEwald) && pme_alpha <= 0.0f) {
    return ffi::Error::InvalidArgument("Ewald mode requires pme_alpha > 0");
  }
  const float cut_elec_eff =
      (cutoff_elec > 0.0f && cutoff_elec < cutoff) ? cutoff_elec : cutoff;
  if (elec_mode == static_cast<int32_t>(ElecMode::kProlateP1) && cut_elec_eff <= 0.0f) {
    return ffi::Error::InvalidArgument("Prolate P1 mode requires cutoff > 0");
  }

  const size_t n_pos = static_cast<size_t>(B) * static_cast<size_t>(n_act_pad);
  const size_t n_pairs_tot = static_cast<size_t>(B) * static_cast<size_t>(max_pairs);
  const size_t n_ef_tot = n_pairs_tot * static_cast<size_t>(kTileSize);
  const size_t need_q = static_cast<size_t>((B - 1) * s_q + n_act_pad);
  const size_t need_sig = static_cast<size_t>((B - 1) * s_sig + n_act_pad);
  const size_t need_eps = static_cast<size_t>((B - 1) * s_eps + n_act_pad);
  const size_t need_msk = static_cast<size_t>((B - 1) * s_msk + n_act_pad);
  const size_t need_box = static_cast<size_t>((B - 1) * s_box + 3);

  if (px_m.element_count() < n_pos || py_m.element_count() < n_pos ||
      pz_m.element_count() < n_pos || q_m.element_count() < need_q ||
      sig_m.element_count() < need_sig || eps_m.element_count() < need_eps ||
      mask_m.element_count() < need_msk || pair_ti.element_count() < n_pairs_tot ||
      pair_tj.element_count() < n_pairs_tot || ef_bits.element_count() < n_ef_tot ||
      e14_bits.element_count() < n_ef_tot || n_valid.element_count() < static_cast<size_t>(B) ||
      box_flat.element_count() < need_box || e_out->element_count() < static_cast<size_t>(B) ||
      fx_out->element_count() < n_pos || fy_out->element_count() < n_pos ||
      fz_out->element_count() < n_pos) {
    return ffi::Error::InvalidArgument("Buffer element count smaller than expected shape");
  }

  const bool has_chunk_mask = (flags & kFlagHasChunkMask) != 0;
  if (has_chunk_mask && cmask.element_count() < n_pairs_tot) {
    return ffi::Error::InvalidArgument("pair_chunk_mask buffer smaller than B * max_pairs");
  }

  // Single-launch stream-ordered zeroing (CUDA Graph / Command-Buffer compatible).
  const int64_t n_pos_i64 = static_cast<int64_t>(n_pos);
  const uint32_t zero_grid_x = static_cast<uint32_t>((n_pos_i64 + 255) / 256);
  ZeroNonbondedOutputsKernel<<<dim3(zero_grid_x, 1u, 1u), dim3(256u, 1u, 1u), 0, stream>>>(
      n_pos_i64,
      B,
      e_out->typed_data(),
      fx_out->typed_data(),
      fy_out->typed_data(),
      fz_out->typed_data());
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    return ffi::Error::Internal(std::string("ZeroNonbondedOutputsKernel launch failed: ") +
                                cudaGetErrorString(err));
  }

  if (max_pairs == 0) {
    return ffi::Error::Success();
  }

  const int32_t n_tp_warps = std::max(1, (max_pairs + tp_group - 1) / tp_group);
  const int32_t grid_x = std::max(1, (n_tp_warps + kWarpsPerCta - 1) / kWarpsPerCta);
  const dim3 grid(static_cast<uint32_t>(grid_x), static_cast<uint32_t>(B), 1u);

  const bool compute_energy = (flags & kFlagComputeEnergy) != 0;
  const bool include_excl_erf = (flags & kFlagIncludeExclErf) != 0;
  const bool is_geom = (flags & kFlagIsGeom) != 0;

  const float cut_sq = cutoff * cutoff;
  const float cut_elec_sq = cut_elec_eff * cut_elec_eff;
  const float inv_rc = (elec_mode == static_cast<int32_t>(ElecMode::kProlateP1))
                           ? (1.0f / cut_elec_eff)
                           : 0.0f;
  const float inv_cut_sq = inv_rc * inv_rc;
  const float two_inv_rc3 = 2.0f * inv_rc * inv_cut_sq;
  const float a_twopi = pme_alpha * 1.1283791670955126f;

  const auto* px_ptr = px_m.typed_data();
  const auto* py_ptr = py_m.typed_data();
  const auto* pz_ptr = pz_m.typed_data();
  const auto* q_ptr = q_m.typed_data();
  const auto* sig_ptr = sig_m.typed_data();
  const auto* eps_ptr = eps_m.typed_data();
  const auto* msk_ptr = mask_m.typed_data();
  const auto* ti_ptr = pair_ti.typed_data();
  const auto* tj_ptr = pair_tj.typed_data();
  const auto* ef_ptr = ef_bits.typed_data();
  const auto* e14_ptr = e14_bits.typed_data();
  const auto* nv_ptr = n_valid.typed_data();
  const auto* box_ptr = box_flat.typed_data();
  const auto* cm_ptr = cmask.typed_data();

  auto* eo_ptr = e_out->typed_data();
  auto* fxo_ptr = fx_out->typed_data();
  auto* fyo_ptr = fy_out->typed_data();
  auto* fzo_ptr = fz_out->typed_data();

  switch (static_cast<ElecMode>(elec_mode)) {
    case ElecMode::kEwald:
      DispatchElecKernel<ElecMode::kEwald>(
          stream, grid, compute_energy, include_excl_erf, is_geom, px_ptr, py_ptr, pz_ptr, q_ptr,
          sig_ptr, eps_ptr, msk_ptr, ti_ptr, tj_ptr, ef_ptr, e14_ptr, nv_ptr, box_ptr, cm_ptr, B,
          n_act_pad, n_act_blocks, max_pairs, tp_group, s_q, s_sig, s_eps, s_msk, s_box,
          has_chunk_mask, pme_alpha, cut_sq, cut_elec_sq, coulomb_constant, scale_14_vdw, scale_14_elec, k_rf,
          c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi, eo_ptr, fxo_ptr, fyo_ptr, fzo_ptr);
      break;
    case ElecMode::kProlateP1:
      DispatchElecKernel<ElecMode::kProlateP1>(
          stream, grid, compute_energy, include_excl_erf, is_geom, px_ptr, py_ptr, pz_ptr, q_ptr,
          sig_ptr, eps_ptr, msk_ptr, ti_ptr, tj_ptr, ef_ptr, e14_ptr, nv_ptr, box_ptr, cm_ptr, B,
          n_act_pad, n_act_blocks, max_pairs, tp_group, s_q, s_sig, s_eps, s_msk, s_box,
          has_chunk_mask, pme_alpha, cut_sq, cut_elec_sq, coulomb_constant, scale_14_vdw, scale_14_elec, k_rf,
          c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi, eo_ptr, fxo_ptr, fyo_ptr, fzo_ptr);
      break;
    case ElecMode::kReactionField:
      DispatchElecKernel<ElecMode::kReactionField>(
          stream, grid, compute_energy, false, is_geom, px_ptr, py_ptr, pz_ptr, q_ptr, sig_ptr,
          eps_ptr, msk_ptr, ti_ptr, tj_ptr, ef_ptr, e14_ptr, nv_ptr, box_ptr, cm_ptr, B,
          n_act_pad, n_act_blocks, max_pairs, tp_group, s_q, s_sig, s_eps, s_msk, s_box,
          has_chunk_mask, pme_alpha, cut_sq, cut_elec_sq, coulomb_constant, scale_14_vdw, scale_14_elec, k_rf,
          c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi, eo_ptr, fxo_ptr, fyo_ptr, fzo_ptr);
      break;
    case ElecMode::kCoulomb:
      DispatchElecKernel<ElecMode::kCoulomb>(
          stream, grid, compute_energy, false, is_geom, px_ptr, py_ptr, pz_ptr, q_ptr, sig_ptr,
          eps_ptr, msk_ptr, ti_ptr, tj_ptr, ef_ptr, e14_ptr, nv_ptr, box_ptr, cm_ptr, B,
          n_act_pad, n_act_blocks, max_pairs, tp_group, s_q, s_sig, s_eps, s_msk, s_box,
          has_chunk_mask, pme_alpha, cut_sq, cut_elec_sq, coulomb_constant, scale_14_vdw, scale_14_elec, k_rf,
          c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi, eo_ptr, fxo_ptr, fyo_ptr, fzo_ptr);
      break;
  }

  if (has_chunk_mask) {
    switch (static_cast<ElecMode>(elec_mode)) {
      case ElecMode::kEwald:
        DispatchCoulombOnlyKernel<ElecMode::kEwald>(
            stream, grid, compute_energy, include_excl_erf, px_ptr, py_ptr, pz_ptr, q_ptr, msk_ptr,
            ti_ptr, tj_ptr, ef_ptr, e14_ptr, nv_ptr, box_ptr, cm_ptr, B, n_act_pad, n_act_blocks,
            max_pairs, tp_group, s_q, s_msk, s_box, has_chunk_mask, pme_alpha, cut_sq, cut_elec_sq,
            coulomb_constant, scale_14_elec, k_rf, c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi,
            eo_ptr, fxo_ptr, fyo_ptr, fzo_ptr);
        break;
      case ElecMode::kProlateP1:
        DispatchCoulombOnlyKernel<ElecMode::kProlateP1>(
            stream, grid, compute_energy, include_excl_erf, px_ptr, py_ptr, pz_ptr, q_ptr, msk_ptr,
            ti_ptr, tj_ptr, ef_ptr, e14_ptr, nv_ptr, box_ptr, cm_ptr, B, n_act_pad, n_act_blocks,
            max_pairs, tp_group, s_q, s_msk, s_box, has_chunk_mask, pme_alpha, cut_sq, cut_elec_sq,
            coulomb_constant, scale_14_elec, k_rf, c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi,
            eo_ptr, fxo_ptr, fyo_ptr, fzo_ptr);
        break;
      case ElecMode::kReactionField:
        DispatchCoulombOnlyKernel<ElecMode::kReactionField>(
            stream, grid, compute_energy, false, px_ptr, py_ptr, pz_ptr, q_ptr, msk_ptr, ti_ptr,
            tj_ptr, ef_ptr, e14_ptr, nv_ptr, box_ptr, cm_ptr, B, n_act_pad, n_act_blocks, max_pairs,
            tp_group, s_q, s_msk, s_box, has_chunk_mask, pme_alpha, cut_sq, cut_elec_sq,
            coulomb_constant, scale_14_elec, k_rf, c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi,
            eo_ptr, fxo_ptr, fyo_ptr, fzo_ptr);
        break;
      case ElecMode::kCoulomb:
        DispatchCoulombOnlyKernel<ElecMode::kCoulomb>(
            stream, grid, compute_energy, false, px_ptr, py_ptr, pz_ptr, q_ptr, msk_ptr, ti_ptr,
            tj_ptr, ef_ptr, e14_ptr, nv_ptr, box_ptr, cm_ptr, B, n_act_pad, n_act_blocks, max_pairs,
            tp_group, s_q, s_msk, s_box, has_chunk_mask, pme_alpha, cut_sq, cut_elec_sq,
            coulomb_constant, scale_14_elec, k_rf, c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi,
            eo_ptr, fxo_ptr, fyo_ptr, fzo_ptr);
        break;
    }
  }

  err = cudaGetLastError();
  if (err != cudaSuccess) {
    return ffi::Error::Internal(std::string("WarpNonbondedTilePairsKernel launch failed: ") +
                                cudaGetErrorString(err));
  }
  return ffi::Error::Success();
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    ProlixWarpNonbondedFwdF32,
    WarpNonbondedFwdImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::BufferR1<ffi::F32>>()
        .Arg<ffi::BufferR1<ffi::F32>>()
        .Arg<ffi::BufferR1<ffi::F32>>()
        .Arg<ffi::BufferR1<ffi::F32>>()
        .Arg<ffi::BufferR1<ffi::F32>>()
        .Arg<ffi::BufferR1<ffi::F32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::F32>>()
        .Arg<ffi::BufferR1<ffi::F32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Attr<int32_t>("B")
        .Attr<int32_t>("n_act_pad")
        .Attr<int32_t>("n_act_blocks")
        .Attr<int32_t>("max_pairs")
        .Attr<int32_t>("tp_group")
        .Attr<int32_t>("s_q")
        .Attr<int32_t>("s_sig")
        .Attr<int32_t>("s_eps")
        .Attr<int32_t>("s_msk")
        .Attr<int32_t>("s_box")
        .Attr<int32_t>("s_lam")
        .Attr<int32_t>("elec_mode")
        .Attr<int32_t>("flags")
        .Attr<float>("pme_alpha")
        .Attr<float>("cutoff")
        .Attr<float>("cutoff_elec")
        .Attr<float>("coulomb_constant")
        .Attr<float>("lj_switch_width")
        .Attr<float>("softcore_alpha")
        .Attr<int32_t>("softcore_exponent")
        .Attr<float>("lj_pme_alpha")
        .Attr<float>("scale_14_vdw")
        .Attr<float>("scale_14_elec")
        .Attr<float>("k_rf")
        .Attr<float>("c_rf")
        .Ret<ffi::BufferR1<ffi::F32>>()
        .Ret<ffi::BufferR1<ffi::F32>>()
        .Ret<ffi::BufferR1<ffi::F32>>()
        .Ret<ffi::BufferR1<ffi::F32>>(),
    {ffi::Traits::kCmdBufferCompatible});
