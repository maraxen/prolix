// Clean-room 1-atom-per-lane __shfl_sync 32x32 Morton tile-pair direct nonbonded CUDA kernel
// for JAX XLA FFI (Lever 2 Phase 2: cmask octant skip, butterfly Newton reduction, 1-launch zero).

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
  float fxi = 0.0f;
  float fyi = 0.0f;
  float fzi = 0.0f;
  float e_acc = 0.0f;

  constexpr bool kKeepExcl =
      kIncludeExclErf && (kElecMode == ElecMode::kEwald || kElecMode == ElecMode::kProlateP1);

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

    int32_t cmask_val = 0xF;
    if (has_chunk_mask) {
      cmask_val = cmask_ptr[base_tp + p_idx] & 0xF;
      if (cmask_val == 0) {
        continue;
      }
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
      fxi = 0.0f;
      fyi = 0.0f;
      fzi = 0.0f;
    }

    const int32_t oj = stj * kTileSize + t;
    const float pxj_self = px_m[pos_base + oj];
    const float pyj_self = py_m[pos_base + oj];
    const float pzj_self = pz_m[pos_base + oj];
    const float cqj_self = q_m[q_base + oj];
    const float sigj_self = sig_m[sig_base + oj];
    const float sq_ej_self = eps_m[eps_base + oj];
    const int32_t mj_self = (mask_m[msk_base + oj] > 0) ? 1 : 0;
    float fxj = 0.0f;
    float fyj = 0.0f;
    float fzj = 0.0f;

    const uint32_t ef_mask = static_cast<uint32_t>(ef_bits[base_ef + p_idx * kTileSize + t]);
    const uint32_t e14_mask = static_cast<uint32_t>(e14_bits[base_ef + p_idx * kTileSize + t]);
    const bool is_diag = (sti == stj);

#pragma unroll 1
    for (int ck = 0; ck < 4; ++ck) {
      if (has_chunk_mask && (((cmask_val >> ck) & 1) == 0)) {
        continue;
      }
      for (int s = 0; s < 8; ++s) {
        const int j_lane = (ck << 3) + s;
        const int32_t mj = __shfl_sync(kFullMask, mj_self, j_lane);
        if (mj == 0) {
          continue;
        }
        const float pxj = __shfl_sync(kFullMask, pxj_self, j_lane);
        const float pyj = __shfl_sync(kFullMask, pyj_self, j_lane);
        const float pzj = __shfl_sync(kFullMask, pzj_self, j_lane);
        const float cqj = __shfl_sync(kFullMask, cqj_self, j_lane);
        const float sigj = __shfl_sync(kFullMask, sigj_self, j_lane);
        const float sq_ej = __shfl_sync(kFullMask, sq_ej_self, j_lane);

        float dx = pxi - pxj;
        float dy = pyi - pyj;
        float dz = pzi - pzj;
        dx -= bx * nearbyintf(dx * inv_bx);
        dy -= by * nearbyintf(dy * inv_by);
        dz -= bz * nearbyintf(dz * inv_bz);
        const float r2_raw = dx * dx + dy * dy + dz * dz;

        // Preserves _stamp_excl_bitmasks_gpu upper-triangular self-tile invariant (i < j)
        // and gates all interactions (including excluded erf terms) by r2_raw < cut_sq.
        const bool geom_ok = (!is_diag) || (t < j_lane);
        const bool is_full = ((ef_mask >> j_lane) & 1u) != 0u;
        const bool is_14 = ((e14_mask >> j_lane) & 1u) != 0u;
        const bool in_cut = r2_raw < cut_sq;
        const bool active_pair = (mi != 0) && geom_ok && in_cut && (kKeepExcl || !is_full);

        if (__ballot_sync(kFullMask, active_pair) == 0u) {
          continue;
        }

        float dfx = 0.0f;
        float dfy = 0.0f;
        float dfz = 0.0f;
        if (active_pair) {
          const float w_v = is_full ? 0.0f : (is_14 ? scale_14_vdw : 1.0f);
          const float w_e = is_full ? 0.0f : (is_14 ? scale_14_elec : 1.0f);

          const float r2 = r2_raw + 1e-12f;
          const float inv_r = rsqrtf(r2);
          const float dist = r2 * inv_r;
          const float inv_r2 = inv_r * inv_r;

          const float sig_ij = kIsGeom ? (sigi * sigj) : (sigi + sigj);
          const float eps_ij = sq_ei * sq_ej;
          const bool has_lj = (sig_ij > 0.0f) && (eps_ij > 0.0f);
          const float sr = has_lj ? fminf(sig_ij * inv_r, 10.0f) : 0.0f;
          const float sr2 = sr * sr;
          const float xi6 = sr2 * sr2 * sr2;
          const float xi6_2 = xi6 * xi6;
          float e_lj = 0.0f;
          if constexpr (kComputeEnergy) {
            e_lj = has_lj ? (w_v * 4.0f * eps_ij * (xi6_2 - xi6)) : 0.0f;
          }
          const float neg_de_lj_r =
              has_lj ? (w_v * 24.0f * eps_ij * (2.0f * xi6_2 - xi6) * inv_r2) : 0.0f;

          const float qq = cqi * cqj;
          float e_c = 0.0f;
          float neg_de_c_r = 0.0f;

          if constexpr (kElecMode == ElecMode::kEwald) {
            const float ar = pme_alpha * dist;
            const float ex_t = __expf(-ar * ar);
            const float t_erfc = 1.0f / (1.0f + 0.3275911f * ar);
            float poly = 1.061405429f;
            poly = fmaf(t_erfc, poly, -1.453152027f);
            poly = fmaf(t_erfc, poly, 1.421413741f);
            poly = fmaf(t_erfc, poly, -0.284496736f);
            poly = fmaf(t_erfc, poly, 0.254829592f);
            const float erfc_v = t_erfc * poly * ex_t;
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
          } else if constexpr (kElecMode == ElecMode::kProlateP1) {
            const float y = fmaxf(1.0f - r2_raw * inv_cut_sq, 0.0f);
            float p_val = kProlateB6;
            p_val = fmaf(y, p_val, kProlateB5);
            p_val = fmaf(y, p_val, kProlateB4);
            p_val = fmaf(y, p_val, kProlateB3);
            p_val = fmaf(y, p_val, kProlateB2);
            p_val = fmaf(y, p_val, kProlateB1);
            p_val = fmaf(y, p_val, kProlateB0);

            float dp_dy = 6.0f * kProlateB6;
            dp_dy = fmaf(y, dp_dy, 5.0f * kProlateB5);
            dp_dy = fmaf(y, dp_dy, 4.0f * kProlateB4);
            dp_dy = fmaf(y, dp_dy, 3.0f * kProlateB3);
            dp_dy = fmaf(y, dp_dy, 2.0f * kProlateB2);
            dp_dy = fmaf(y, dp_dy, 1.0f * kProlateB1);

            const float inv_r3 = inv_r * inv_r2;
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
          } else if constexpr (kElecMode == ElecMode::kReactionField) {
            const bool vc = dist >= 1e-4f;
            if constexpr (kComputeEnergy) {
              e_c = vc ? (qq * w_e * (inv_r + k_rf * r2_raw - c_rf)) : 0.0f;
            }
            const float de_c = vc ? (qq * w_e * (2.0f * k_rf * dist - inv_r2)) : 0.0f;
            neg_de_c_r = -de_c * inv_r;
          } else {
            const bool vc = dist >= 1e-4f;
            if constexpr (kComputeEnergy) {
              e_c = vc ? (qq * w_e * inv_r) : 0.0f;
            }
            neg_de_c_r = vc ? (qq * w_e * inv_r2 * inv_r) : 0.0f;
          }

          const float f_sc = neg_de_lj_r + neg_de_c_r;
          dfx = f_sc * dx;
          dfy = f_sc * dy;
          dfz = f_sc * dz;
          fxi += dfx;
          fyi += dfy;
          fzi += dfz;
          if constexpr (kComputeEnergy) {
            e_acc += e_lj + e_c;
          }
        }

        float sfx = dfx;
        float sfy = dfy;
        float sfz = dfz;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          sfx += __shfl_xor_sync(kFullMask, sfx, offset);
          sfy += __shfl_xor_sync(kFullMask, sfy, offset);
          sfz += __shfl_xor_sync(kFullMask, sfz, offset);
        }
        if (t == j_lane) {
          fxj -= sfx;
          fyj -= sfy;
          fzj -= sfz;
        }
      }
    }

    if (is_diag) {
      fxi += fxj;
      fyi += fyj;
      fzi += fzj;
    } else if (mj_self != 0 && (fxj != 0.0f || fyj != 0.0f || fzj != 0.0f)) {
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
          s_sig, s_eps, s_msk, s_box, has_chunk_mask, pme_alpha, cut_sq, coulomb_constant,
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
          s_q, s_sig, s_eps, s_msk, s_box, has_chunk_mask, pme_alpha, cut_sq, coulomb_constant,
          scale_14_vdw, scale_14_elec, k_rf, c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi,
          e_out, fx_out, fy_out, fz_out);
      break;
    case 1:
      LaunchSpecializedKernel<kElecMode, false, false, true>(
          stream, grid, px_m, py_m, pz_m, q_m, sig_m, eps_m, mask_m, pair_ti, pair_tj, ef_bits,
          e14_bits, n_valid, box_flat, cmask_ptr, B, n_act_pad, n_act_blocks, max_pairs, tp_group,
          s_q, s_sig, s_eps, s_msk, s_box, has_chunk_mask, pme_alpha, cut_sq, coulomb_constant,
          scale_14_vdw, scale_14_elec, k_rf, c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi,
          e_out, fx_out, fy_out, fz_out);
      break;
    case 2:
      LaunchSpecializedKernel<kElecMode, false, true, false>(
          stream, grid, px_m, py_m, pz_m, q_m, sig_m, eps_m, mask_m, pair_ti, pair_tj, ef_bits,
          e14_bits, n_valid, box_flat, cmask_ptr, B, n_act_pad, n_act_blocks, max_pairs, tp_group,
          s_q, s_sig, s_eps, s_msk, s_box, has_chunk_mask, pme_alpha, cut_sq, coulomb_constant,
          scale_14_vdw, scale_14_elec, k_rf, c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi,
          e_out, fx_out, fy_out, fz_out);
      break;
    case 3:
      LaunchSpecializedKernel<kElecMode, false, true, true>(
          stream, grid, px_m, py_m, pz_m, q_m, sig_m, eps_m, mask_m, pair_ti, pair_tj, ef_bits,
          e14_bits, n_valid, box_flat, cmask_ptr, B, n_act_pad, n_act_blocks, max_pairs, tp_group,
          s_q, s_sig, s_eps, s_msk, s_box, has_chunk_mask, pme_alpha, cut_sq, coulomb_constant,
          scale_14_vdw, scale_14_elec, k_rf, c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi,
          e_out, fx_out, fy_out, fz_out);
      break;
    case 4:
      LaunchSpecializedKernel<kElecMode, true, false, false>(
          stream, grid, px_m, py_m, pz_m, q_m, sig_m, eps_m, mask_m, pair_ti, pair_tj, ef_bits,
          e14_bits, n_valid, box_flat, cmask_ptr, B, n_act_pad, n_act_blocks, max_pairs, tp_group,
          s_q, s_sig, s_eps, s_msk, s_box, has_chunk_mask, pme_alpha, cut_sq, coulomb_constant,
          scale_14_vdw, scale_14_elec, k_rf, c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi,
          e_out, fx_out, fy_out, fz_out);
      break;
    case 5:
      LaunchSpecializedKernel<kElecMode, true, false, true>(
          stream, grid, px_m, py_m, pz_m, q_m, sig_m, eps_m, mask_m, pair_ti, pair_tj, ef_bits,
          e14_bits, n_valid, box_flat, cmask_ptr, B, n_act_pad, n_act_blocks, max_pairs, tp_group,
          s_q, s_sig, s_eps, s_msk, s_box, has_chunk_mask, pme_alpha, cut_sq, coulomb_constant,
          scale_14_vdw, scale_14_elec, k_rf, c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi,
          e_out, fx_out, fy_out, fz_out);
      break;
    case 6:
      LaunchSpecializedKernel<kElecMode, true, true, false>(
          stream, grid, px_m, py_m, pz_m, q_m, sig_m, eps_m, mask_m, pair_ti, pair_tj, ef_bits,
          e14_bits, n_valid, box_flat, cmask_ptr, B, n_act_pad, n_act_blocks, max_pairs, tp_group,
          s_q, s_sig, s_eps, s_msk, s_box, has_chunk_mask, pme_alpha, cut_sq, coulomb_constant,
          scale_14_vdw, scale_14_elec, k_rf, c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi,
          e_out, fx_out, fy_out, fz_out);
      break;
    default:
      LaunchSpecializedKernel<kElecMode, true, true, true>(
          stream, grid, px_m, py_m, pz_m, q_m, sig_m, eps_m, mask_m, pair_ti, pair_tj, ef_bits,
          e14_bits, n_valid, box_flat, cmask_ptr, B, n_act_pad, n_act_blocks, max_pairs, tp_group,
          s_q, s_sig, s_eps, s_msk, s_box, has_chunk_mask, pme_alpha, cut_sq, coulomb_constant,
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
  if (elec_mode == static_cast<int32_t>(ElecMode::kProlateP1) && cutoff <= 0.0f) {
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
  const float inv_rc = (elec_mode == static_cast<int32_t>(ElecMode::kProlateP1))
                           ? (1.0f / cutoff)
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
          has_chunk_mask, pme_alpha, cut_sq, coulomb_constant, scale_14_vdw, scale_14_elec, k_rf,
          c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi, eo_ptr, fxo_ptr, fyo_ptr, fzo_ptr);
      break;
    case ElecMode::kProlateP1:
      DispatchElecKernel<ElecMode::kProlateP1>(
          stream, grid, compute_energy, include_excl_erf, is_geom, px_ptr, py_ptr, pz_ptr, q_ptr,
          sig_ptr, eps_ptr, msk_ptr, ti_ptr, tj_ptr, ef_ptr, e14_ptr, nv_ptr, box_ptr, cm_ptr, B,
          n_act_pad, n_act_blocks, max_pairs, tp_group, s_q, s_sig, s_eps, s_msk, s_box,
          has_chunk_mask, pme_alpha, cut_sq, coulomb_constant, scale_14_vdw, scale_14_elec, k_rf,
          c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi, eo_ptr, fxo_ptr, fyo_ptr, fzo_ptr);
      break;
    case ElecMode::kReactionField:
      DispatchElecKernel<ElecMode::kReactionField>(
          stream, grid, compute_energy, false, is_geom, px_ptr, py_ptr, pz_ptr, q_ptr, sig_ptr,
          eps_ptr, msk_ptr, ti_ptr, tj_ptr, ef_ptr, e14_ptr, nv_ptr, box_ptr, cm_ptr, B,
          n_act_pad, n_act_blocks, max_pairs, tp_group, s_q, s_sig, s_eps, s_msk, s_box,
          has_chunk_mask, pme_alpha, cut_sq, coulomb_constant, scale_14_vdw, scale_14_elec, k_rf,
          c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi, eo_ptr, fxo_ptr, fyo_ptr, fzo_ptr);
      break;
    case ElecMode::kCoulomb:
      DispatchElecKernel<ElecMode::kCoulomb>(
          stream, grid, compute_energy, false, is_geom, px_ptr, py_ptr, pz_ptr, q_ptr, sig_ptr,
          eps_ptr, msk_ptr, ti_ptr, tj_ptr, ef_ptr, e14_ptr, nv_ptr, box_ptr, cm_ptr, B,
          n_act_pad, n_act_blocks, max_pairs, tp_group, s_q, s_sig, s_eps, s_msk, s_box,
          has_chunk_mask, pme_alpha, cut_sq, coulomb_constant, scale_14_vdw, scale_14_elec, k_rf,
          c_rf, inv_rc, inv_cut_sq, two_inv_rc3, a_twopi, eo_ptr, fxo_ptr, fyo_ptr, fzo_ptr);
      break;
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
