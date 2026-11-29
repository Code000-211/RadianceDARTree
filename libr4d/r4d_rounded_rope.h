/* Device helpers for rounded rotary and the derived encoder kernels.
 * Include after the backend's BF16 conversion helpers. */
#pragma once

#include "rad_yarn.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <climits>
#include <new>

namespace {
namespace rounded_rope {
constexpr int NT = 256;
struct RotaryFrequency {
  float f[64] = {};
};
// Metadata is device resident. Validate on the same queue before any data writes. A malformed
// index faults the pass (asynchronously), rather than returning a successful partial embedding.
__global__ void validate(const int* x, int64_t stride, int64_t plane, int M, int mode, int extra,
                         int limit, int* valid) {
  if (threadIdx.x || blockIdx.x) return;
  *valid = 0;
  bool ok = true;
  if (mode == 0 || mode == 1) {
    for (int r = 0; r < M; ++r) {
      ok = ok && x[(int64_t)r * stride] >= 0;
      if (mode == 1) ok = ok && x[plane + (int64_t)r * stride] >= 0;
    }
  } else if (mode == 2) {
    ok = x[0] == 0 && x[(int64_t)extra * stride] == M;
    for (int s = 0; s < extra; ++s) {
      const int64_t b = x[(int64_t)s * stride], e = x[(int64_t)(s + 1) * stride];
      ok = ok && b >= 0 && e > b && e <= M && e - b <= limit;
    }
  } else {
    for (int64_t p = 0; ok && p < M;) {
      const int64_t h = x[2 * plane + p * stride], w = x[3 * plane + p * stride];
      ok = h > 0 && w > 0 && h % extra == 0 && w % extra == 0 && h <= (M - p) / w;
      for (int64_t j = 0; ok && j < h * w; ++j)
        ok = x[(p + j) * stride] == j / w && x[plane + (p + j) * stride] == j % w &&
             x[2 * plane + (p + j) * stride] == h && x[3 * plane + (p + j) * stride] == w;
      if (ok) p += h * w;
    }
  }
  if (!ok) __builtin_trap();
  *valid = 1;
}

__device__ float round_bf16(float x) {
  return bf16_to_f32(f32_to_bf16(x));
}

__global__ void rope(uint16_t* x, int64_t ld, int64_t cs, const int* pos, int64_t ps, int64_t plane,
                     int M, int D, int H, int K, RotaryFrequency frequency, float magnitude,
                     bool pixtral, const int* valid) {
  if (*valid != 1) return;
  const int i = threadIdx.x % (D / 2), h = threadIdx.x / (D / 2) + blockIdx.x * (NT / (D / 2));
  if (h >= H + K) return;
  for (int64_t r = blockIdx.y; r < M; r += gridDim.y) {
    const int axis = pixtral ? i / (D / 4) : 0;
    const float angle = (float)pos[axis * plane + r * ps] * frequency.f[i];
    const float c = round_bf16(cosf(angle) * magnitude), s = round_bf16(sinf(angle) * magnitude);
    const int64_t u = r * ld + (h * D + i) * cs, v = u + (D / 2) * cs;
    const float a = bf16_to_f32(x[u]), b = bf16_to_f32(x[v]);
    x[u] = f32_to_bf16(round_bf16(a * c) - round_bf16(b * s));
    x[v] = f32_to_bf16(round_bf16(b * c) + round_bf16(a * s));
  }
}

bool matrix(const RadTensor& t, int64_t m, int64_t n) {
  constexpr int64_t max_elements = INT64_MAX / 2;
  if (!t.data || t.dtype != RAD_BF16 || t.rank != 2 || t.shape[0] != m || t.shape[1] != n ||
      m <= 0 || n <= 0 || t.stride[1] <= 0 || t.stride[0] <= 0 || n > max_elements / t.stride[1])
    return false;
  const int64_t columns = (n - 1) * t.stride[1];
  return t.stride[0] >= columns + 1 && (m - 1) <= (max_elements - columns) / t.stride[0];
}
bool indices(const RadTensor& t, int64_t n, int planes = 1) {
  constexpr int64_t max_elements = INT64_MAX / 4;
  if (!t.data || t.dtype != RAD_I32 || t.rank != (planes == 1 ? 1u : 2u) || n <= 0 ||
      t.stride[t.rank - 1] <= 0 || n > max_elements / t.stride[t.rank - 1])
    return false;
  if (planes == 1) return t.shape[0] == n;
  const int64_t columns = (n - 1) * t.stride[1];
  return t.shape[0] == planes && t.shape[1] == n && t.stride[0] >= columns + 1 &&
         t.stride[0] <= (max_elements - columns) / (planes - 1);
}
int prepare(const RadArgs* a, RadStream stream, const RadTensor& idx, int M, int mode,
            int extra = 0, int limit = 32768) {
  if (!a->scratch || a->scratch_bytes < 4) return RAD_E_SCRATCH;
  hipLaunchKernelGGL(validate, dim3(1), dim3(1), 0, (hipStream_t)stream, (const int*)idx.data,
                     idx.stride[idx.rank - 1], idx.rank == 2 ? idx.stride[0] : 0, M, mode, extra,
                     limit, (int*)a->scratch);
  return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
int finish() {
  return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

// Frequencies are shape constants. Resolve them once with the host oracle's powf, rather than
// let a device pow approximation perturb long-position phases before BF16 narrowing.
static int rotary_init(const RadParam* p, int np, void** out, bool pix, float theta) {
  if (!out) return RAD_E_INVAL;
  RadArgs a{};
  a.p = p;
  a.n_p = np;
  const int64_t D = rad_args_geti_or(&a, "head_dim", 0);
  const RadYarn yarn = rad_yarn_args(&a);
  if ((D != 64 && D != 128) || !std::isfinite(theta) || theta <= 0 || !rad_yarn_valid(yarn))
    return RAD_E_SHAPE;
  auto* f = new (std::nothrow) RotaryFrequency;
  if (!f) return RAD_E_NOMEM;
  for (int i = 0; i < D / 2; ++i) {
    const int axis = pix ? i / (D / 4) : 0, j = pix ? i % (D / 4) : i;
    const float inv = 1.f / std::pow(theta, (float)(pix ? 4 * j + 2 * axis : 2 * i) / (float)D);
    f->f[i] = pix ? inv : yarn.frequency(inv, i);
  }
  *out = f;
  return RAD_OK;
}
static int rotary(const RadArgs* a, RadStream stream, bool pix, float theta) {
  if (!rad_args_have(a, 2)) return RAD_E_INVAL;
  const auto &x = a->t[0], &p = a->t[1];
  const int64_t M = x.rank == 2 ? x.shape[0] : 0, D = rad_args_geti_or(a, "head_dim", 0),
                H = rad_args_geti_or(a, "n_head", 0), K = pix ? H : rad_args_geti_or(a, "n_head_kv", 0);
  const RadYarn yarn = rad_yarn_args(a);
  if (M <= 0 || M > INT_MAX || M > rad_args_geti_or(a, "M", 0) || (D != 64 && D != 128) || H <= 0 ||
      H > 1024 || K <= 0 || K > H || H % K || !std::isfinite(theta) || theta <= 0 ||
      !rad_yarn_valid(yarn) || !matrix(x, M, (H + 2 * K) * D) || !indices(p, M, pix ? 2 : 1))
    return RAD_E_SHAPE;
  if (!a->instance) return RAD_E_STATE;
  int rc = prepare(a, stream, p, (int)M, pix ? 1 : 0);
  if (rc < 0) return rc;
  hipLaunchKernelGGL(rope, dim3(((H + K) * (D / 2) + NT - 1) / NT, std::min<int64_t>(M, 65535)),
                     dim3(NT), 0, (hipStream_t)stream, (uint16_t*)x.data, x.stride[0], x.stride[1],
                     (const int*)p.data, p.stride[p.rank - 1], pix ? p.stride[0] : 0, (int)M,
                     (int)D, (int)H, (int)K, *(const RotaryFrequency*)a->instance, yarn.magnitude,
                     pix, (const int*)a->scratch);
  return finish();
}
} // namespace rounded_rope
} // namespace
