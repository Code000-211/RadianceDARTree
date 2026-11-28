/* moe_ref.c -- the host reference of moe_exl3_gate_up / moe_exl3_down over exl3i experts (include/exl3i_moe_abi.h is the
 * contract, step for step). Written to be read: one row at a time, an expert's weight decoded once a launch by the
 * oracle (common/exl3i_decode.h -- the ONE host codebook hook: exl3i_decode_what_rows), f32 sums in ascending index
 * order, a product and a sum two roundings (build with -ffp-contract=off).
 *
 * After radiance-exl3's kernels/exl3ref/ref.c (Dylan Johnston, Apache-2.0), with the exl3i record in place of the uK
 * codes plane. The tables are the container's planes: record u32 [N / 16, row words] (16-row groups, tiles in k order),
 * the scale vectors f16 by element count; a table is the engine's pointer table (stride[0] == 0) or the stacked form. */
#include "exl3i_moe.h"
#include "exl3i_decode.h"
#include "exl3_decode.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static float    h2f(uint16_t h) { return rad_f16_to_f32(h); }
static uint16_t f2h(float f)    { return rad_f32_to_f16(f); }
static uint16_t f2bf(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

/* xr = f16(had(f16(x * s))) over cols values: the input side of every projection */
static void prologue(const float* x, const uint16_t* s, int64_t cols, float* xr) {
    for (int64_t k = 0; k < cols; ++k) xr[k] = h2f(f2h(x[k] * h2f(s[k])));
    exl3_had128(xr, cols);
    for (int64_t k = 0; k < cols; ++k) xr[k] = h2f(f2h(xr[k]));
}

static void gemv(const float* xr, const float* what, int64_t rows, int64_t cols, float* acc) {
    for (int64_t n = 0; n < rows; ++n) {
        const float* w = what + n * cols;
        float s = 0.0f;
        for (int64_t k = 0; k < cols; ++k) s = s + xr[k] * w[k];
        acc[n] = s;
    }
}

static float silu(float g) { return g * (1.0f / (1.0f + expf(-g))); }
/* libref's act_gelu_tanh (PyTorch's gelu_tanh, Gemma's gelu_pytorch_tanh), the same products in the same order */
static float gelu_tanh(float g) {
    return 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g)));
}

/* swiglu_clamped's clip (libref's ref_swiglu_clamped): the gate above only, the up side on both sides. A limit of
 * 0 clips nothing and hands both values back as they came. */
static float clip_gate(float g, float limit) { return limit > 0.0f ? fminf(g, limit) : g; }
static float clip_up(float u, float limit) { return limit > 0.0f ? fminf(fmaxf(u, -limit), limit) : u; }

static const void* entry(const RadTensor* t, int64_t j) {
    if (t->stride[0] == 0) return ((const void* const*)t->data)[j];
    return (const uint8_t*)t->data + j * t->stride[0] * rad_dtype_bits(t->dtype) / 8;
}

/* A table of plane p of an [N, K] weight at rate m / 16: `need` entries, each dense. */
static int check_table(const RadTensor* t, int p, int64_t N, int64_t K, int m, int64_t need) {
    int64_t numel = 1, acc = 1;
    if (t->rank < 2 || t->shape[0] < need) return RAD_E_SHAPE;
    for (uint32_t r = 1; r < t->rank; ++r) numel *= t->shape[r];
    if (p == EXL3I_MP_RECORD) {
        if (t->dtype != RAD_U32) return RAD_E_DTYPE;
        if (t->rank != 3 || t->shape[1] != N / 16 || t->shape[2] != exl3i_row_words(K, m)) return RAD_E_SHAPE;
    } else {
        if (t->dtype != RAD_F16) return RAD_E_DTYPE;
        if (numel != (p == EXL3I_MP_SVH ? N : p == EXL3I_MP_DN_SUH ? N / 2 : K)) return RAD_E_SHAPE;
    }
    for (int r = (int)t->rank - 1; r >= 1; --r) {
        if (t->shape[r] != 1 && t->stride[r] != acc) return RAD_E_STRIDE;
        acc *= t->shape[r];
    }
    if (t->stride[0] != 0 && t->stride[0] < numel) return RAD_E_STRIDE;
    for (int64_t j = 0; j < need; ++j)
        if (!entry(t, j) || !rad_ptr_aligned(entry(t, j), p == EXL3I_MP_RECORD ? 4 : 2)) return RAD_E_ALIGN;
    return RAD_OK;
}

int exl3i_moe_ref_launch(const RadArgs* a, int op) {
    Exl3iMoeGeom g;
    const Exl3iMoePos* at = exl3i_moe_positions(op);
    int rc = exl3i_moe_geom_parse(op, a->p, a->n_p, &g);
    if (rc != RAD_OK) return rc;
    if (a->n_t < at->n_opd) return RAD_E_INVAL;
    const RadTensor* x = rad_arg_in(a, at->x);
    const RadTensor* y = rad_arg_in(a, at->y);
    const RadTensor* ts = rad_arg_in(a, at->sorted);
    const RadTensor* to = rad_arg_in(a, at->offset);
    const RadTensor* tab[2][EXL3I_MP_N];
    if (!x || !y || !ts || !to) return RAD_E_INVAL;
    const int gate_up = op == EXL3I_MOE_GATE_UP;
    int n_odd = 0, n_want = 0;
    for (int c = 0; c < 2; ++c)
        for (int p = 0; p < EXL3I_MP_N; ++p) {
            tab[c][p] = at->plane[c][p] >= 0 ? rad_arg_in(a, at->plane[c][p]) : 0;
            if (at->plane[c][p] < 0 || p == EXL3I_MP_DN_SUH) continue;
            if (c == 0 && !tab[c][p]) return RAD_E_INVAL;
            if (c == 1) { ++n_want; n_odd += tab[c][p] != 0; }
        }
    if (n_odd != 0 && n_odd != n_want) return RAD_E_INVAL;   /* the odd tables: all or none */
    const int n_class = n_odd ? 2 : 1;
    if (gate_up && g.h_rot)
        for (int c = 0; c < n_class; ++c)
            if (!tab[c][EXL3I_MP_DN_SUH]) return RAD_E_INVAL;
    if (gate_up ? x->dtype != RAD_F16 && x->dtype != RAD_BF16 : x->dtype != RAD_F16) return RAD_E_DTYPE;
    if (y->dtype != (gate_up ? (uint32_t)RAD_F16 : (uint32_t)RAD_BF16)) return RAD_E_DTYPE;
    if (ts->dtype != RAD_I32 || to->dtype != RAD_I32) return RAD_E_DTYPE;
    if (!rad_tensor_is_contiguous(ts) || !rad_tensor_is_contiguous(to)) return RAD_E_STRIDE;
    if (x->rank < 2 || y->rank < 2) return RAD_E_SHAPE;
    if (x->stride[x->rank - 1] != 1 || y->stride[y->rank - 1] != 1) return RAD_E_STRIDE;
    const int64_t T = rad_tensor_rows(y), xrows = rad_tensor_rows(x);
    const int64_t xp = rad_tensor_row_pitch(x), yp = rad_tensor_row_pitch(y);
    if (rad_tensor_lastdim(y) != g.y_cols || rad_tensor_lastdim(x) < g.K) return RAD_E_SHAPE;
    if (rad_tensor_numel(ts) < T || rad_tensor_numel(to) < g.n_expert + 1) return RAD_E_SHAPE;
    if (!gate_up && xrows < T) return RAD_E_SHAPE;
    const int32_t* tok = (const int32_t*)ts->data;
    const int32_t* off = (const int32_t*)to->data;
    for (int c = 0; c < n_class; ++c)
        for (int p = 0; p < EXL3I_MP_N; ++p) {
            if (!tab[c][p] || (p == EXL3I_MP_DN_SUH && !g.h_rot)) continue;
            if (exl3i_moe_class_entries(g.n_expert, n_class, c) == 0) continue;   /* a class of no experts: never read */
            rc = check_table(tab[c][p], p, g.N, g.K, g.m, exl3i_moe_class_entries(g.n_expert, n_class, c));
            if (rc != RAD_OK) return rc;
        }
    if (off[0] < 0 || off[g.n_expert] > T) return RAD_E_SHAPE;
    for (int64_t e = 0; e < g.n_expert; ++e)
        if (off[e + 1] < off[e]) return RAD_E_SHAPE;
    if (gate_up)
        for (int64_t i = off[0]; i < off[g.n_expert]; ++i)
            if (tok[i] >= 0 && tok[i] / g.top_k >= xrows) return RAD_E_SHAPE;

    const int64_t N = g.N, K = g.K, W = g.y_cols;
    float* what = (float*)malloc((size_t)N * K * 4);
    float* xf = (float*)malloc((size_t)K * 4);
    float* xr = (float*)malloc((size_t)K * 4);
    float* acc = (float*)malloc((size_t)N * 4);
    float* hv = (float*)malloc((size_t)W * 4);
    if (!what || !xf || !xr || !acc || !hv) { free(what); free(xf); free(xr); free(acc); free(hv); return RAD_E_NOMEM; }
    const size_t ob = gate_up ? 2 : 2;   /* f16 h, bf16 y: two bytes either way */
    /* rows no expert owns */
    for (int64_t i = 0; i < T; ++i)
        if (i < off[0] || i >= off[g.n_expert] || tok[i] < 0) memset((uint16_t*)y->data + i * yp, 0, (size_t)W * ob);
    rc = RAD_OK;
    for (int64_t e = 0; e < g.n_expert && rc == RAD_OK; ++e) {
        if (off[e + 1] == off[e]) continue;
        const int c = (int)(e % n_class);
        const int64_t j = e / n_class;
        Exl3iView v;
        memset(&v, 0, sizeof v);
        v.rows = N;
        v.cols = K;
        v.m = g.m;
        v.cb = g.cb;
        v.record = (const uint32_t*)entry(tab[c][EXL3I_MP_RECORD], j);
        v.suh = (const uint16_t*)entry(tab[c][EXL3I_MP_SUH], j);
        v.svh = (const uint16_t*)entry(tab[c][EXL3I_MP_SVH], j);
        const uint16_t* suh1 = gate_up ? (const uint16_t*)entry(tab[c][EXL3I_MP_SUH1], j) : 0;
        const uint16_t* dn = gate_up && g.h_rot ? (const uint16_t*)entry(tab[c][EXL3I_MP_DN_SUH], j) : 0;
        if (exl3i_decode_what_rows(&v, 0, N, what) != 0) { rc = RAD_E_INVAL; break; }   /* the codebook hook */
        for (int64_t i = off[e]; i < off[e + 1]; ++i) {
            if (tok[i] < 0) continue;   /* zeroed above */
            const uint16_t* xrow = (const uint16_t*)x->data + (gate_up ? tok[i] / g.top_k : i) * xp;
            for (int64_t k = 0; k < K; ++k) xf[k] = x->dtype == RAD_BF16 ? rad_bf16_to_f32(xrow[k]) : h2f(xrow[k]);
            if (gate_up) {
                for (int p = 0; p < 2; ++p) {
                    prologue(xf, p ? suh1 : v.suh, K, xr);
                    gemv(xr, what + (size_t)p * W * K, W, K, acc + p * W);
                    exl3_had128(acc + p * W, W);
                    for (int64_t n = 0; n < W; ++n) acc[p * W + n] = acc[p * W + n] * h2f(v.svh[p * W + n]);
                }
                for (int64_t n = 0; n < W; ++n) {
                    const float gc = clip_gate(acc[n], g.limit), uc = clip_up(acc[W + n], g.limit);
                    hv[n] = h2f(f2h((g.glu ? gelu_tanh(gc) : silu(gc)) * uc));
                }
                uint16_t* out = (uint16_t*)y->data + i * yp;
                if (dn) {
                    float* t2 = acc;   /* acc is free now */
                    prologue(hv, dn, W, t2);
                    for (int64_t n = 0; n < W; ++n) out[n] = f2h(t2[n]);
                } else {
                    for (int64_t n = 0; n < W; ++n) out[n] = f2h(hv[n]);
                }
            } else {
                if (g.h_rot) memcpy(xr, xf, (size_t)K * 4);
                else prologue(xf, v.suh, K, xr);
                gemv(xr, what, N, K, acc);
                exl3_had128(acc, N);
                uint16_t* out = (uint16_t*)y->data + i * yp;
                for (int64_t n = 0; n < N; ++n) out[n] = f2bf(acc[n] * h2f(v.svh[n]));
            }
        }
    }
    free(what); free(xf); free(xr); free(acc); free(hv);
    return rc;
}

int exl3i_moe_ref_gate_up(const RadArgs* a, RadStream s) { (void)s; return exl3i_moe_ref_launch(a, EXL3I_MOE_GATE_UP); }
int exl3i_moe_ref_down(const RadArgs* a, RadStream s) { (void)s; return exl3i_moe_ref_launch(a, EXL3I_MOE_DOWN); }
