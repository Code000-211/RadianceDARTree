// exl3i_moe.hip.h -- the routed-expert GEMMs (moe_exl3_gate_up, moe_exl3_down; include/exl3i_moe_abi.h) over exl3i
// experts on gfx1201's f16 matrix cores, with the trellis decode a template parameter R, a rate policy
// (exl3i_rate.hip.h) -- THE CODEBOOK HOOK: nothing in this file knows a codebook. Included by a codebook's translation
// unit (exl3i_moe_mad.hip), which instantiates it and exports the launch.
//
// LINEAGE. radiance-exl3's exl3r4d MoE library (Dylan Johnston, Apache-2.0; skeleton tcclaviger's libr4d fork), as this
// fork carried it until 9ddc84aa cut it to the dense linear, and as mikoskinen/r9700-exact-serving and
// Dad_Vibes/radiance-ds4.1-vibes (exl3/kernels/exl3r4d) continued it. Kept, function for function, through the device
// code that survived the cut (exl3r4d_common.hip.h): rotate128, the transposed wmma(weight, activation) with decode in
// registers, the 128-point output rotation (had16_lane, had_tiles), EPI 1 (h = f16(silu(gate) * up), and its h_rot
// rotation by down's suh), EPI 2 (bf16 y), WTAB addressing (planes_of: a pointer an expert a plane, two parity
// classes), a workgroup owning one expert's run. moe_pass below is that library's moe_pass in the form the dense
// linear's nt_pass kept (buffer loads, PF stages, MT tiles a workgroup).
//
// WHAT IS DIFFERENT FROM THAT LIBRARY:
//   * the weight is the exl3i record at any rate (R), not an integer-K uK plane with K a template int and three
//     codebooks; the mad-only shortcuts of the dense decode form (DQ: grid indices into the WMMA) are NOT used here,
//     so a codebook is exactly R::decode;
//   * UNITS instead of find_run: a small kernel (exl3i_moe_units_kernel) turns expert_offset into a table of units
//     (expert, row range of at most rw rows) once a launch, and zeroes the rows no expert owns; the GEMM's workgroup
//     (column block, unit) reads its unit. That library scanned expert_offset in every workgroup (find_run) and later
//     ran persistent launches with counters; neither is here (one more small dispatch instead, no cross-launch state);
//   * two forms only: DECODE (a pass of <= 16 tokens: one 16-row tile a workgroup, the workgroup rotates its own rows
//     into the shared region -- no prep dispatch) and PREFILL (EXL3I_MOE_MT tiles a workgroup, the rows rotated once by
//     exl3i_moe_prep_kernel). Not ported: the fused gate_up_down, prep_gu / a_rot, the _mod4 (four-class) builds, the
//     staged / stream K loops, the persistent (WGB / WGQ / PDN) launches, SwiGLU limit, classes of different width.
//
// THE ARITHMETIC of a row is the dense linear's (exl3i_nt.hip.h nt_pass): the same rotate128, the same decode, one
// WMMA a 16 k in ascending order from zero, epilogue_block. gate_up: EPI 1 (MATS 2); down: EPI 2 with EPIC.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "exl3r4d_common.hip.h"
#include "exl3i_rate.hip.h"
#include "exl3i_moe_dev.h"

#ifndef EXL3I_MOE_NPW     // column tiles a wave: gate_up 16 waves a workgroup (two matrices), down 4
#define EXL3I_MOE_NPW 2
#endif
#ifndef EXL3I_MOE_PF      // load stages of the K loop
#define EXL3I_MOE_PF 2
#endif

// ----------------------------------------------------------------------------- the unit table, and the zero rows
// Workgroup 0: units from expert_offset -- each thread counts its experts' units, an LDS prefix gives its first slot,
// it writes them. Workgroups 1..: rows [8 (b - 1), 8 b) zeroed when no expert owns them (i < off[0] or i >=
// off[n_expert]); a dropped row inside a run is the GEMM epilogue's (live = false).
__global__ void __launch_bounds__(256) exl3i_moe_units_kernel(Exl3iMoe q) {
  const Exl3r4dGemm& p = q.q.g;
  const int tid = (int)threadIdx.x;
  const int ne = p.n_expert, rw = q.rw;
  if (blockIdx.x > 0) {
    const int row = ((int)blockIdx.x - 1) * 8 + tid / WAVE32, l = tid % WAVE32;
    if (row >= p.T) return;
    const int o0 = p.off[0], o1 = p.off[ne];
    if (row >= o0 && row < o1) return;
    unsigned short* yr = (unsigned short*)p.y + (size_t)row * p.y_pitch;
    for (int c = 0; c < p.y_cols; c += 128) *(v2u*)(yr + c + 4 * l) = (v2u)(0u);
    return;
  }
  __shared__ int s_sum[256];
  const int C = (ne + 255) / 256;
  int sum = 0;
  for (int i = 0; i < C; i++) {
    const int e = tid * C + i;
    if (e < ne) {
      const int len = p.off[e + 1] - p.off[e];
      if (len > 0) sum += (len + rw - 1) / rw;
    }
  }
  s_sum[tid] = sum;
  __syncthreads();
  int base = 0;
  for (int t = 0; t < 256; t++) base += t < tid ? s_sum[t] : 0;
  if (tid == 255) q.units[0] = min(base + sum, q.max_units);
  for (int i = 0; i < C; i++) {
    const int e = tid * C + i;
    if (e >= ne) break;
    const int o = p.off[e], o1 = p.off[e + 1];
    for (int r = o; r < o1; r += rw) {
      if (base >= q.max_units) break;   // a malformed offset table: never past the scratch
      int* u = q.units + EXL3I_MOE_UNIT_HEAD + 4 * base;
      u[0] = e;
      u[1] = r;
      u[2] = min(r + rw, o1);
      u[3] = 0;
      base++;
    }
  }
}

// ----------------------------------------------------------------------------- the input rotation of a unit's rows
// rows [rc, rc + nrows) of expert planes w into the region xr[row][mat * cols + k]: one wave a (row, matrix, 128-feature
// block) task, a batch of NB with every load of the batch first. gate_up (MATS 2) gathers token sorted[row] / top_k and
// rotates with suh (matrix 0) and suh.1 (matrix 1); down (MATS 1) reads sorted row `row` of h. A dropped row is zeros.
// rotate128_math is the dense linear's (exl3r4d_common.hip.h): every device path's bits are the same function's.
template <int MATS>
static __device__ __forceinline__ void moe_rotate(const Exl3r4dGemm& p, const Planes& w, int rc, int nrows, int wave,
                                                  int nwaves, int lane) {
  constexpr int NB = 4;
  typedef const __attribute__((address_space(1))) v2u* gv2;
  const int blocks = w.cols / 128, per_row = MATS * blocks, tasks = nrows * per_row;
  const gu8 xb = (gu8)(const unsigned char*)p.x;
  _Float16* xo = (_Float16*)p.xr;
  for (int t0 = wave; t0 < tasks; t0 += NB * nwaves) {
    int bi[NB], bm[NB], bk[NB], bt[NB];
    v2u bx[NB], bs[NB];
#pragma unroll
    for (int b = 0; b < NB; b++) {
      const int t1 = t0 + b * nwaves, tsk = t1 < tasks ? t1 : t0;
      bi[b] = tsk / per_row;
      const int rem = tsk - bi[b] * per_row;
      bm[b] = rem / blocks;
      bk[b] = rem - bm[b] * blocks;
      bt[b] = p.sorted[rc + bi[b]];
    }
#pragma unroll
    for (int b = 0; b < NB; b++) {
      const int xrow = MATS == 2 ? min(bt[b] / p.top_k, p.n_tok - 1) : rc + bi[b];
      bx[b] = *(gv2)(xb + ((size_t)(bt[b] >= 0 ? xrow : 0) * p.x_pitch + bk[b] * 128 + 4 * lane) * 2);
      bs[b] = *(gv2)((gu8)(const unsigned char*)(bm[b] ? w.suh1 : w.suh) + (size_t)(bk[b] * 128 + 4 * lane) * 2);
    }
#pragma unroll
    for (int b = 0; b < NB; b++)
      if (t0 + b * nwaves < tasks) {   // wave-uniform
        const v2u o = bt[b] >= 0 ? rotate128_math(bx[b], bs[b], p.x_bf16 == 0, lane) : (v2u)(0u);
        *(v2u*)(xo + (size_t)(rc + bi[b]) * p.xr_pitch + bm[b] * w.cols + bk[b] * 128 + 4 * lane) = o;
      }
  }
}

// The prefill form's rotation: one workgroup a unit, before the GEMM (stream-ordered).
template <int MATS>
__global__ void __launch_bounds__(256) exl3i_moe_prep_kernel(Exl3iMoe q) {
  const Exl3r4dGemm& p = q.q.g;
  const int u = (int)blockIdx.x;
  if (u >= __builtin_amdgcn_readfirstlane(q.units[0])) return;
  const int* un = q.units + EXL3I_MOE_UNIT_HEAD + 4 * u;
  const int e = __builtin_amdgcn_readfirstlane(un[0]), rc = __builtin_amdgcn_readfirstlane(un[1]);
  const int r1 = __builtin_amdgcn_readfirstlane(un[2]);
  const Planes w = planes_of(p, e);
  const int lane = (int)threadIdx.x % WAVE32;
  const int wave = __builtin_amdgcn_readfirstlane((int)threadIdx.x / WAVE32);
  moe_rotate<MATS>(p, w, rc, r1 - rc, wave, 256 / WAVE32, lane);
}

// ----------------------------------------------------------------------------- one unit x one 128-column block
// The workgroup: 8 MATS / NPW waves, wave c holding local tiles c NPW .. c NPW + NPW - 1 of the block's 8 MATS (gate's
// 8, then up's 8); MT 16-row tiles of the unit's rows [rc, r1). ROT: the workgroup rotates its rows first (decode form).
template <class R, int NPW, int MATS, int MT, bool ROT>
static __device__ __forceinline__ void moe_pass(const Exl3r4dGemm& p, const Planes& w, int cb, int rc, int r1, float* lds,
                                                int m) {
  constexpr int NW = R::NW;
  const int WORDS = R::words(m);
  constexpr int PF = EXL3I_MOE_PF;
  constexpr int WV = 8 * MATS / NPW;
  const int tid = (int)threadIdx.x, lane = tid % WAVE32;
  const int wave = __builtin_amdgcn_readfirstlane(tid / WAVE32);
  const int col_local = wave;
  const int h = lane >> 4, nl = lane & 15;
  const int width = MATS == 2 ? w.rows / 2 : w.rows;   // the output's columns
  const int ntiles = w.rows / 16, ksteps = w.cols / 16;   // the record's tiles along n (both matrices), k steps
  const int vl = col_local * NPW;
  const int mat = vl / 8;
  const int nt0 = mat * (width / 16) + cb * 8 + vl % 8;

  if constexpr (ROT) {
    moe_rotate<MATS>(p, w, rc, min(EXL3_BLOCK * MT, r1 - rc), wave, WV, lane);
    __syncthreads();   // the workgroup's release / acquire on global: its rows are visible to its reads
  }

  const R plan(lane, m);
  unsigned wvo[2][NW];
#pragma unroll
  for (int r = 0; r < 2; r++)
#pragma unroll
    for (int x = 0; x < NW; x++) wvo[r][x] = 4u * (unsigned)plan.woff[r][x];
  const unsigned* wexp = w.codes;
  const int kps = ksteps;
  const size_t kbytes = (size_t)ntiles * WORDS * 4;

  // Tile t's rows: rc + 16 t + nl; a row past the run reads the run's first row (valid memory) and is not stored.
  int row[MT];
  bool in_run[MT], live[MT];
  unsigned avo[MT];
#pragma unroll
  for (int t = 0; t < MT; t++) {
    row[t] = rc + EXL3_BLOCK * t + nl;
    in_run[t] = row[t] < r1;
    live[t] = in_run[t] && p.sorted[in_run[t] ? row[t] : rc] >= 0;
    avo[t] = (unsigned)((size_t)(in_run[t] ? row[t] : rc) * p.xr_pitch + 4 * h) * 2;
  }
  const gu8 abase = (gu8)(const unsigned char*)((const _Float16*)p.xr + (size_t)mat * w.cols);

  v8f acc[MT][NPW];
#pragma unroll
  for (int t = 0; t < MT; t++)
#pragma unroll
    for (int j = 0; j < NPW; j++) acc[t][j] = (v8f)(0.f);

  const __amdgpu_buffer_rsrc_t wrs = __builtin_amdgcn_make_buffer_rsrc((void*)wexp, (short)0, 0x7fffffff, 0x31004000);
  const __amdgpu_buffer_rsrc_t ars = __builtin_amdgcn_make_buffer_rsrc((void*)abase, (short)0, 0x7fffffff, 0x31004000);
  const unsigned bso = (unsigned)((size_t)nt0 * WORDS * 4);

#define MOE_LOAD(ks, W_, A_)                                                       \
  do {                                                                               \
    const unsigned so_ = bso + (unsigned)(ks) * (unsigned)kbytes;                    \
    _Pragma("unroll") for (int j = 0; j < NPW; j++)                                  \
      _Pragma("unroll") for (int r = 0; r < 2; r++)                                  \
        _Pragma("unroll") for (int x = 0; x < NW; x++)                               \
          W_[j][r][x] = __builtin_amdgcn_raw_buffer_load_b32(wrs, wvo[r][x] + j * WORDS * 4, so_, 0); \
    _Pragma("unroll") for (int t = 0; t < MT; t++) {                                 \
      union { v2u w[2]; v8h f; } x_;                                                 \
      x_.w[0] = __builtin_amdgcn_raw_buffer_load_b64(ars, avo[t], (unsigned)(ks) * 32u, 0);       \
      x_.w[1] = __builtin_amdgcn_raw_buffer_load_b64(ars, avo[t] + 16u, (unsigned)(ks) * 32u, 0);  \
      A_[t] = x_.f;                                                                  \
    }                                                                                \
  } while (0)
#define MOE_COMPUTE(W_, A_)                                                        \
  do {                                                                               \
    _Pragma("unroll") for (int j = 0; j < NPW; j++) {                                \
      const v8h wf = plan.decode(W_[j]);   /* THE CODEBOOK HOOK */                   \
      _Pragma("unroll") for (int t = 0; t < MT; t++) acc[t][j] = mma(wf, A_[t], acc[t][j]); \
    }                                                                                \
  } while (0)

  // The loads are unconditional (the step index clamps to the last one).
  unsigned wb[PF][NPW][2][NW];
  v8h ab[PF][MT];
#pragma unroll
  for (int u = 0; u < PF - 1; u++) MOE_LOAD(u < kps ? u : kps - 1, wb[u], ab[u]);
  int ks = 0;
  for (; ks + PF <= kps; ks += PF) {
#pragma unroll
    for (int u = 0; u < PF; u++) {
      const int ls = ks + u + PF - 1 < kps ? ks + u + PF - 1 : kps - 1;
      MOE_LOAD(ls, wb[(u + PF - 1) % PF], ab[(u + PF - 1) % PF]);
      MOE_COMPUTE(wb[u], ab[u]);
    }
  }
#pragma unroll
  for (int u = 0; u < PF - 1; u++)
    if (ks + u < kps) MOE_COMPUTE(wb[u], ab[u]);
#undef MOE_LOAD
#undef MOE_COMPUTE

#pragma unroll
  for (int t = 0; t < MT; t++)
    epilogue_block<NPW, MATS, false, false, true>(p, w, acc[t], col_local, 0, lane, cb, row[t], in_run[t], live[t], lds);
}

template <class R, int NPW, int MATS, int MT, bool ROT>
__global__ void __launch_bounds__(8 * MATS / NPW * WAVE32) exl3i_moe_gemm_kernel(Exl3iMoe q) {
  extern __shared__ float lds[];
  const Exl3r4dGemm& p = q.q.g;
  const int u = (int)blockIdx.y;
  if (u >= __builtin_amdgcn_readfirstlane(q.units[0])) return;
  const int* un = q.units + EXL3I_MOE_UNIT_HEAD + 4 * u;
  const int e = __builtin_amdgcn_readfirstlane(un[0]), rc = __builtin_amdgcn_readfirstlane(un[1]);
  const int r1 = __builtin_amdgcn_readfirstlane(un[2]);
  const Planes w = planes_of(p, e);
  moe_pass<R, NPW, MATS, MT, ROT>(p, w, (int)blockIdx.x, rc, r1, lds, q.q.m);
}

template <class R>
static const void* moe_fn(bool gate_up, bool decode, bool rot) {
  constexpr int NPW = EXL3I_MOE_NPW, MT = EXL3I_MOE_MT;
  if (gate_up) return decode ? (const void*)exl3i_moe_gemm_kernel<R, NPW, 2, 1, true>
                             : (const void*)exl3i_moe_gemm_kernel<R, NPW, 2, MT, false>;
  if (!rot) return decode ? (const void*)exl3i_moe_gemm_kernel<R, NPW, 1, 1, false>
                          : (const void*)exl3i_moe_gemm_kernel<R, NPW, 1, MT, false>;
  return decode ? (const void*)exl3i_moe_gemm_kernel<R, NPW, 1, 1, true>
                : (const void*)exl3i_moe_gemm_kernel<R, NPW, 1, MT, false>;
}

// One op at rate policy R: the units kernel, the prep kernel (prefill form, when the op rotates), the GEMM.
template <class R>
static int exl3i_moe_launch_t(const Exl3iMoe* a, void* stream) {
  const Exl3r4dGemm& g = a->q.g;
  const bool gate_up = a->gate_up != 0, decode = a->rw == 16, rot = a->rot != 0;
  const int mats = gate_up ? 2 : 1;
  if (a->rw != 16 && a->rw != 16 * EXL3I_MOE_MT) return RAD_E_INVAL;
  if (g.T < 1 || a->max_units < 1 || a->max_units > 65535) return RAD_E_UNSUPPORTED;
  if (g.cls[0].cols % 128 || g.y_cols % 128 || !a->units || !g.xr) return RAD_E_SHAPE;
  Exl3iMoe q = *a;
  void* args[] = {&q};
  const hipStream_t st = (hipStream_t)stream;
  if (hipLaunchKernel((const void*)exl3i_moe_units_kernel, dim3(1u + (unsigned)((g.T + 7) / 8)), dim3(256), args, 0, st) !=
      hipSuccess)
    return RAD_E_DEVICE;
  if (!decode && rot) {
    const void* pf = gate_up ? (const void*)exl3i_moe_prep_kernel<2> : (const void*)exl3i_moe_prep_kernel<1>;
    if (hipLaunchKernel(pf, dim3((unsigned)a->max_units), dim3(256), args, 0, st) != hipSuccess) return RAD_E_DEVICE;
  }
  // the epilogue's tiles: 8 MATS x 1 KB, and EPI 1's h stage past them (kHrotStage + 4 KB)
  const size_t smem = gate_up ? (size_t)kHrotStage + 4096 : (size_t)8 * 256 * 4;
  const dim3 grid((unsigned)(g.y_cols / 128), (unsigned)a->max_units);
  const dim3 block((unsigned)(8 * mats / EXL3I_MOE_NPW * WAVE32));
  if (hipLaunchKernel(moe_fn<R>(gate_up, decode, rot), grid, block, args, smem, st) != hipSuccess) return RAD_E_DEVICE;
  return RAD_OK;
}

// Every rate of codebook CB (exl3i_nt.hip.h's exl3i_launch_cb, for these ops).
template <int CB>
static int exl3i_moe_launch_cb(const Exl3iMoe* a, void* stream) {
  const int m = a->q.m;
  if (m < 2 || m > 128 || m % 2) return RAD_E_DTYPE;
  if (m % 16 == 0) switch (m / 16) {
    case 1: return exl3i_moe_launch_t<RateInt<1, CB>>(a, stream);
    case 2: return exl3i_moe_launch_t<RateInt<2, CB>>(a, stream);
    case 3: return exl3i_moe_launch_t<RateInt<3, CB>>(a, stream);
    case 4: return exl3i_moe_launch_t<RateInt<4, CB>>(a, stream);
    case 5: return exl3i_moe_launch_t<RateInt<5, CB>>(a, stream);
    case 6: return exl3i_moe_launch_t<RateInt<6, CB>>(a, stream);
    case 7: return exl3i_moe_launch_t<RateInt<7, CB>>(a, stream);
    default: return exl3i_moe_launch_t<RateInt<8, CB>>(a, stream);
  }
  if (m < 16) return exl3i_moe_launch_t<RateFrac<CB, 1>>(a, stream);
  if (m < 80) return exl3i_moe_launch_t<RateFrac<CB, 0>>(a, stream);
  return exl3i_moe_launch_t<RateFrac<CB, 2>>(a, stream);
}
