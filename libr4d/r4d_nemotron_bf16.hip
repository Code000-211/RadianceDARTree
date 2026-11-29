// Model-local BF16 seams. Attention recomputes QK in three bounded passes: maximum, f32
// denominator, then BF16 probabilities times V. Online rescaling would round unnormalised P
// and change this op's eager contract. No quadratic score buffer, allocation or host barrier.
#include "r4d.h"
#include "r4d_args.h"
#include "r4d_common.h"
#include "r4d_dt16.h"
#include "r4d_rounded_rope.h"

namespace {
using rounded_rope::NT;
using rounded_rope::finish;
using rounded_rope::indices;
using rounded_rope::matrix;
using rounded_rope::prepare;
__device__ float bf2f(uint16_t x) {
  return __builtin_bit_cast(float, (uint32_t)x << 16);
}
__device__ float narrow(float x) {
  return bf2f(f32_to_bf16(x));
}

__global__ void pooled_mean(const uint16_t* x, int64_t xl, int64_t xs, const int* cu, int64_t cs,
                            uint16_t* y, int64_t yl, int64_t ys, int S, int N, const int* valid) {
  if (*valid != 1)
    return;
  const int64_t c = (int64_t)blockIdx.x * NT + threadIdx.x;
  if (c >= N)
    return;
  for (int64_t s = blockIdx.y; s < S; s += gridDim.y) {
    const int begin = cu[s * cs], end = cu[(s + 1) * cs];
    float sum = 0;
    for (int r = begin; r < end; ++r)
      sum += bf2f(x[(int64_t)r * xl + c * xs]);
    y[s * yl + c * ys] = f32_to_bf16(narrow(sum) / (float)(end - begin));
  }
}

__global__ void scale(uint16_t* x, int64_t ld, int64_t cs, const int* pos, int64_t ps, int M, int n,
                      int original, float beta, const int* valid) {
  if (*valid != 1) return;
  for (int64_t r = blockIdx.y; r < M; r += gridDim.y) {
    const int64_t c = (int64_t)blockIdx.x * NT + threadIdx.x;
    if (c < n) {
      const float g = narrow(1.f + beta * logf(1.f + (float)(pos[r * ps] / original)));
      x[r * ld + c * cs] = f32_to_bf16(bf2f(x[r * ld + c * cs]) * g);
    }
  }
}

__global__ void merge(const uint16_t* x, int64_t ld, int64_t cs, const int* rc, int64_t rs,
                      int64_t ps, uint16_t* y, int64_t yl, int64_t ys, int M, int N, int K,
                      const int* valid) {
  if (*valid != 1) return;
  for (int64_t p = blockIdx.y; p < M; p += gridDim.y) {
    const int row = rc[p * ps], col = rc[rs + p * ps], w = rc[3 * rs + p * ps];
    if (row % K || col % K) continue;
    const int64_t base = p - (int64_t)row * w - col;
    const int64_t dst = base / (K * K) + (row / K) * (w / K) + col / K;
    for (int64_t n = (int64_t)blockIdx.x * NT + threadIdx.x; n < N; n += (int64_t)gridDim.x * NT)
      for (int dy = 0; dy < K; ++dy)
        for (int dx = 0; dx < K; ++dx)
          y[dst * yl + ((int64_t)n * K * K + dy * K + dx) * ys] =
            x[(p + (int64_t)dy * w + dx) * ld + (int64_t)n * cs];
  }
}

template <int D>
__global__ __launch_bounds__(32) void attention(const uint16_t* q, const uint16_t* k,
                                                const uint16_t* v, uint16_t* out, const int* cu,
                                                int64_t cus, int M, int H, int G, int64_t ql,
                                                int64_t kl, int64_t vl, int64_t ol, float scale,
                                                const int* valid) {
  if (*valid != 1) return;
  using BF = DT16<0>;
  const int lane = threadIdx.x, c = lane & 15, h = lane >> 4;
  const int begin = cu[(int64_t)blockIdx.z * cus], end = cu[(int64_t)(blockIdx.z + 1) * cus];
  const int qi = blockIdx.x * 16 + c, head = blockIdx.y, kh = head / G;
  if ((int)blockIdx.x * 16 >= end - begin) return;
  const int qr = begin + min(qi, end - begin - 1);
  typename BF::frag qf[D / 16];
  for (int t = 0; t < D / 16; ++t) {
    typename BF::frag f;
    for (int e = 0; e < 8; ++e)
      f[e] = __builtin_bit_cast(__bf16, q[(int64_t)qr * ql + head * D + t * 16 + h * 8 + e]);
    qf[t] = f;
  }
  __shared__ uint16_t sv[D][24];
  __shared__ float sp[16][16];
  v8f acc[D / 16];
  for (int t = 0; t < D / 16; ++t)
    acc[t] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
  float mx = -INFINITY, denom = 0;
  for (int pass = 0; pass < 3; ++pass) {
    for (int kb = begin; kb < end; kb += 16) {
      v8f s = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
      if constexpr (D == 64) {
        // Pixtral's small heads: preserve the reference dot order, including very small
        // components beside the learned large coordinates. BF16 midpoint crossings
        // otherwise compound over the vision tower before the text encoder sees it.
        for (int e = 0; e < 8; ++e) {
          const int kr = min(kb + h * 8 + e, end - 1);
          float dot = 0;
          for (int d = 0; d < D; ++d)
            dot +=
              bf2f(q[(int64_t)qr * ql + head * D + d]) * bf2f(k[(int64_t)kr * kl + kh * D + d]);
          s[e] = dot;
        }
      } else {
        for (int t = 0; t < D / 16; ++t) {
          typename BF::frag f;
          const int kr = min(kb + c, end - 1);
          for (int e = 0; e < 8; ++e)
            f[e] = __builtin_bit_cast(__bf16, k[(int64_t)kr * kl + kh * D + t * 16 + h * 8 + e]);
          s = BF::wmma(f, qf[t], s);
        }
      }
      float p[8];
      for (int e = 0; e < 8; ++e) {
        const float score = narrow(narrow(s[e]) * scale);
        p[e] = kb + h * 8 + e < end ? score : -INFINITY;
        if (pass == 0)
          mx = fmaxf(mx, p[e]);
        else
          p[e] = expf(p[e] - mx);
        if (pass == 1 && D != 64) denom += p[e];
      }
      if constexpr (D == 64) {
        if (pass == 1) {
          for (int e = 0; e < 8; ++e)
            denom += __shfl(p[e], c);
          for (int e = 0; e < 8; ++e)
            denom += __shfl(p[e], c + 16);
        }
      }
      if (pass != 2) continue;
      if constexpr (D == 64) {
        for (int e = 0; e < 8; ++e)
          sp[c][h * 8 + e] = narrow(p[e] / denom);
        __syncthreads();
        for (int j = 0; j < 16 && kb + j < end; ++j)
          for (int t = 0; t < D / 16; ++t)
            for (int e = 0; e < 8; ++e)
              acc[t][e] += sp[c][j] * bf2f(v[(int64_t)(kb + j) * vl + kh * D + t * 16 + h * 8 + e]);
        __syncthreads();
        continue;
      }
      for (int z = lane; z < D * 16; z += 32) {
        const int d = z / 16, key = z % 16;
        sv[d][key] = kb + key < end ? v[(int64_t)(kb + key) * vl + kh * D + d] : 0;
      }
      __syncthreads();
      typename BF::frag pf;
      for (int e = 0; e < 8; ++e)
        pf[e] = __builtin_bit_cast(__bf16, f32_to_bf16(p[e] / denom));
      for (int t = 0; t < D / 16; ++t) {
        typename BF::frag vf;
        for (int e = 0; e < 8; ++e)
          vf[e] = __builtin_bit_cast(__bf16, sv[t * 16 + c][h * 8 + e]);
        acc[t] = BF::wmma(vf, pf, acc[t]);
      }
      __syncthreads();
    }
    if (pass == 0) mx = fmaxf(mx, __shfl_xor(mx, 16));
    if (pass == 1 && D != 64) denom += __shfl_xor(denom, 16);
  }
  if (qi >= end - begin) return;
  for (int t = 0; t < D / 16; ++t)
    for (int e = 0; e < 8; ++e)
      out[(int64_t)(begin + qi) * ol + head * D + t * 16 + h * 8 + e] = f32_to_bf16(acc[t][e]);
}

// Pixtral's RGB 14x14 patch projection has K=588; Muse Glimmer's temporal-2 stem is 1176.
// Both sit outside the existing K%16 GEMMs. Keep the oracle's ordered f32 dot for this small
// stem: a WMMA reduction can cross a BF16 rounding midpoint.
template <int K>
__global__ __launch_bounds__(NT) void patch_projection(const uint16_t* a, const uint16_t* w,
                                                       uint16_t* y, int M, int N, int64_t al,
                                                       int64_t wl, int64_t yl) {
  const int n = blockIdx.x * NT + threadIdx.x;
  if (n >= N) return;
  for (int64_t r = blockIdx.y; r < M; r += gridDim.y) {
    float sum = 0;
    for (int d = 0; d < K; ++d)
      sum += bf2f(a[r * al + d]) * bf2f(w[(int64_t)n * wl + d]);
    y[r * yl + n] = f32_to_bf16(sum);
  }
}
}

extern "C" int r4d_ministral_init(const RadParam* p, int n, int, int, void** out) {
  RadArgs a{};
  a.p = p;
  a.n_p = n;
  return rounded_rope::rotary_init(p, n, out, false, r4d_getf(&a, "theta", 0));
}
extern "C" int r4d_pixtral_init(const RadParam* p, int n, int, int, void** out) {
  RadArgs a{};
  a.p = p;
  a.n_p = n;
  return rounded_rope::rotary_init(p, n, out, true, r4d_getf(&a, "theta", 0));
}
extern "C" void r4d_rotary_fini(void* p) {
  delete (rounded_rope::RotaryFrequency*)p;
}
extern "C" int64_t r4d_nemotron_scratch(const RadArgs*) {
  return 4;
}
extern "C" int r4d_rad_seg_mean_bf16_sum(const RadArgs* a, RadStream stream) {
  if (!rad_args_have(a, 3))
    return RAD_E_INVAL;
  const auto &x = a->t[0], &cu = a->t[1], &y = a->t[2];
  const int64_t M = x.rank == 2 ? x.shape[0] : 0, N = r4d_geti_or(a, "n", 0),
                S = cu.rank == 1 && cu.shape[0] > 1 ? cu.shape[0] - 1 : 0;
  if (M <= 0 || M > INT_MAX || M > r4d_geti_or(a, "M", 0) || N <= 0 || N > INT_MAX || S <= 0 ||
      S > INT_MAX || !matrix(x, M, N) || !matrix(y, S, N) || !indices(cu, S + 1))
    return RAD_E_SHAPE;
  int rc = prepare(a, stream, cu, (int)M, 2, (int)S, INT_MAX);
  if (rc < 0)
    return rc;
  hipLaunchKernelGGL(pooled_mean, dim3((N + NT - 1) / NT, std::min<int64_t>(S, 65535)), dim3(NT), 0,
                     (hipStream_t)stream, (const uint16_t*)x.data, x.stride[0], x.stride[1],
                     (const int*)cu.data, cu.stride[0], (uint16_t*)y.data, y.stride[0], y.stride[1],
                     (int)S, (int)N, (const int*)a->scratch);
  return finish();
}
extern "C" int r4d_rad_position_scale(const RadArgs* a, RadStream stream) {
  if (!rad_args_have(a, 2)) return RAD_E_INVAL;
  const auto &x = a->t[0], &p = a->t[1];
  const int64_t M = x.rank == 2 ? x.shape[0] : 0, n = r4d_geti_or(a, "n", 0),
                orig = r4d_geti_or(a, "original", 0);
  const float beta = r4d_getf(a, "beta", -1);
  if (M <= 0 || M > INT_MAX || M > r4d_geti_or(a, "M", 0) || n <= 0 || n > INT_MAX || orig <= 0 ||
      orig > INT_MAX || !std::isfinite(beta) || beta < 0 || !matrix(x, M, n) || !indices(p, M))
    return RAD_E_SHAPE;
  int rc = prepare(a, stream, p, (int)M, 0);
  if (rc < 0) return rc;
  hipLaunchKernelGGL(scale, dim3((n + NT - 1) / NT, std::min<int64_t>(M, 65535)), dim3(NT), 0,
                     (hipStream_t)stream, (uint16_t*)x.data, x.stride[0], x.stride[1],
                     (const int*)p.data, p.stride[0], (int)M, (int)n, (int)orig, beta,
                     (const int*)a->scratch);
  return finish();
}
extern "C" int r4d_rad_ministral_rope(const RadArgs* a, RadStream s) {
  return rounded_rope::rotary(a, s, false, r4d_getf(a, "theta", 0));
}
extern "C" int r4d_rad_pixtral_rope(const RadArgs* a, RadStream s) {
  return rounded_rope::rotary(a, s, true, r4d_getf(a, "theta", 0));
}
extern "C" int r4d_rad_pixtral_merge(const RadArgs* a, RadStream stream) {
  if (!rad_args_have(a, 3)) return RAD_E_INVAL;
  const auto &x = a->t[0], &p = a->t[1], &y = a->t[2];
  const int64_t M = x.rank == 2 ? x.shape[0] : 0, N = r4d_geti_or(a, "n", 0),
                K = r4d_geti_or(a, "merge", 0);
  if (M <= 0 || M > INT_MAX || M > r4d_geti_or(a, "M", 0) || N <= 0 || N > INT_MAX || K != 2 ||
      M % 4 || !matrix(x, M, N) || !indices(p, M, 4) || !matrix(y, M / 4, N * 4))
    return RAD_E_SHAPE;
  int rc = prepare(a, stream, p, (int)M, 3, 2);
  if (rc < 0) return rc;
  hipLaunchKernelGGL(merge, dim3((N + NT - 1) / NT, std::min<int64_t>(M, 65535)), dim3(NT), 0,
                     (hipStream_t)stream, (const uint16_t*)x.data, x.stride[0], x.stride[1],
                     (const int*)p.data, p.stride[0], p.stride[1], (uint16_t*)y.data, y.stride[0],
                     y.stride[1], (int)M, (int)N, (int)K, (const int*)a->scratch);
  return finish();
}
extern "C" int r4d_rad_embed_attn(const RadArgs* a, RadStream stream) {
  if (!rad_args_have(a, 5)) return RAD_E_INVAL;
  const auto &q = a->t[0], &k = a->t[1], &v = a->t[2], &cu = a->t[3], &o = a->t[4];
  const int64_t M = q.rank == 2 ? q.shape[0] : 0, D = r4d_geti_or(a, "head_dim", 0),
                G = r4d_geti_or(a, "gqa", 0), H = D > 0 ? q.shape[1] / D : 0,
                S = cu.rank == 1 ? cu.shape[0] - 1 : 0;
  if (M <= 0 || M > INT_MAX || M > r4d_geti_or(a, "M", 0) || (D != 64 && D != 128) || G <= 0 ||
      H <= 0 || H > 65535 || H % G || S <= 0 || S > 65535 || r4d_geti_or(a, "causal", 0) != 0 ||
      !matrix(q, M, H * D) || !matrix(k, M, H / G * D) || !matrix(v, M, H / G * D) ||
      !matrix(o, M, H * D) || !indices(cu, S + 1) || q.stride[1] != 1 || k.stride[1] != 1 ||
      v.stride[1] != 1 || o.stride[1] != 1)
    return RAD_E_SHAPE;
  const float sc = r4d_getf(a, "scale", 1.0 / std::sqrt((float)D));
  if (!std::isfinite(sc) || sc <= 0) return RAD_E_INVAL;
  const int64_t limit = std::min<int64_t>({M, 32768, r4d_geti_or(a, "max_seqlen", 32768)});
  if (limit <= 0) return RAD_E_SHAPE;
  int rc = prepare(a, stream, cu, (int)M, 2, (int)S, (int)limit);
  if (rc < 0) return rc;
  // Each segment is at most 32768; combined M may exceed that. The grid uses a bounded
  // per-segment extent without carving a request into independent attention states.
  dim3 grid((limit + 15) / 16, H, S);
#define LAUNCH(DIM)                                                                                \
  hipLaunchKernelGGL((attention<DIM>), grid, dim3(32), 0, (hipStream_t)stream,                     \
                     (const uint16_t*)q.data, (const uint16_t*)k.data, (const uint16_t*)v.data,    \
                     (uint16_t*)o.data, (const int*)cu.data, cu.stride[0], (int)M, (int)H, (int)G, \
                     q.stride[0], k.stride[0], v.stride[0], o.stride[0], sc,                       \
                     (const int*)a->scratch)
  if (D == 64) {
    LAUNCH(64);
  } else {
    LAUNCH(128);
  }
#undef LAUNCH
  return finish();
}

extern "C" int r4d_rad_pixtral_patch(const RadArgs* a, RadStream stream) {
  if (!rad_args_have(a, 3)) return RAD_E_INVAL;
  const auto &x = a->t[0], &w = a->t[1], &y = a->t[2];
  const int64_t M = x.rank == 2 ? x.shape[0] : 0, N = r4d_geti_or(a, "N", 0);
  const int64_t K = r4d_geti_or(a, "K", 0);
  if (M <= 0 || M > INT_MAX || M > r4d_geti_or(a, "M", 0) || N <= 0 || N > INT_MAX ||
      (K != 588 && K != 1176) || !matrix(x, M, K) || !matrix(w, N, K) || !matrix(y, M, N) ||
      x.stride[1] != 1 || w.stride[1] != 1 || y.stride[1] != 1)
    return RAD_E_SHAPE;
  const dim3 grid((unsigned)((N + NT - 1) / NT), (unsigned)std::min<int64_t>(M, 65535));
  if (K == 588)
    hipLaunchKernelGGL((patch_projection<588>), grid, dim3(NT), 0, (hipStream_t)stream,
                       (const uint16_t*)x.data, (const uint16_t*)w.data, (uint16_t*)y.data,
                       (int)M, (int)N, x.stride[0], w.stride[0], y.stride[0]);
  else
    hipLaunchKernelGGL((patch_projection<1176>), grid, dim3(NT), 0, (hipStream_t)stream,
                       (const uint16_t*)x.data, (const uint16_t*)w.data, (uint16_t*)y.data,
                       (int)M, (int)N, x.stride[0], w.stride[0], y.stride[0]);
  return finish();
}
