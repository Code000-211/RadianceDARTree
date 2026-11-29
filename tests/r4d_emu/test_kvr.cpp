/* tests/r4d_emu: the rotated KV caches' device codec (libr4d/r4d_kv_i4r.h, r4d_dt16.h) on the host
 * SIMT emulator, held to the host codec (abi/rad_kv_i4r.h) bit for bit.
 *
 * libr4d's stores (kv_store_i4r / _i6r, their streamed forms and the folded prologue stores) all
 * write a head through r4d_i4r::store_head, and the attention kernels read the cache through
 * rq_x8_to_f16x4w_mr and transform their query and output through rot256_frag_pk, unrot_wave and
 * unrot256_frag. Those are the pieces a GPU-less build can run, so they are run here:
 *
 *   - store_head<HD, BITS> at head_dim 64, 128 and 256, 4 and 6 bits, rotated and not, over random
 *     heads, heads with large channels, a constant head and a zero head: every byte of the row
 *     (nibbles, high pairs, scale) equal to rad_kvr_put_rot's, into both of the rows it is given,
 *     and no other byte touched;
 *   - rq_x8_to_f16x4w_mr<4 / 6> over random rows: each f16 equal to the host level
 *     (c + 0.5) * scale rounded once to f16, in the attention's lane map (dims 16 t + 8 h + e);
 *   - the query's rotation in the fragment map, in f32 (rot256_frag) and packed f16
 *     (rot256_frag_pk), against rad_kv_i4r_fwd; the output's un-rotation in the fragment map
 *     (unrot256_frag) and lane-major (unrot_wave<256>) against rad_kv_i4r_inv.
 *
 * What this does not reach is the attention kernels' staging around these pieces (the row offsets,
 * the V octets' high-pair words): r4d_selftest holds those to its oracle on the card. */
#include <hip/hip_runtime.h>
#include "rad_abi.h"
#include "rad_plugin.h"
#include "rad_kv_i4r.h"
#include "r4d_common.h"
#include "r4d_dt16.h"
#include "r4d_kv_i4r.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_fail = 0, g_pass = 0;
void check(bool ok, const char* what) {
    if (ok) { ++g_pass; return; }
    ++g_fail;
    std::printf("FAIL %s\n", what);
}

/* ---- the store ------------------------------------------------------------------------------ */
struct StoreArgs {
    const float* x;     /* the head's values, model basis */
    uint8_t* r0;
    uint8_t* r1;
    int half, rot;
    float nrm;
};
template <int HD, int BITS>
__global__ void store_kernel(StoreArgs a) {
    constexpr int VPL = HD / 32;
    const int lane = (int)threadIdx.x & 31;
    float v[VPL];
    for (int j = 0; j < VPL; ++j) v[j] = a.x[lane * VPL + j];
    r4d_i4r::store_head<HD, BITS>(v, lane, a.half, a.nrm, a.rot, a.r0, a.r1);
}

template <int HD, int BITS>
void store_case(const std::vector<float>& x, int half, int rot, const char* kind) {
    const int64_t rb = rad_kvr_row_bytes(HD, BITS);
    std::vector<uint8_t> want((size_t)rb, 0x5A), got0((size_t)rb, 0x5A), got1((size_t)rb, 0xC3);
    rad_kvr_put_rot(want.data(), HD, BITS, half, x.data(), rot);
    StoreArgs a{ x.data(), got0.data(), got1.data(), half, rot, 1.0f / std::sqrt((float)HD) };
    emu_launch(&store_kernel<HD, BITS>, dim3(1), dim3(32), a);
    /* The bytes the half owns equal the host's; the rest of the row is untouched. */
    std::vector<uint8_t> own((size_t)rb, 0);
    for (int64_t i = rad_kvr_lo_off(HD, half); i < rad_kvr_lo_off(HD, half) + HD / 2; ++i) own[(size_t)i] = 1;
    if (BITS == 6)
        for (int64_t i = rad_kvr_hi_off(HD, half); i < rad_kvr_hi_off(HD, half) + HD / 4; ++i) own[(size_t)i] = 1;
    own[(size_t)rad_kvr_scale_off(HD, BITS, half)] = own[(size_t)rad_kvr_scale_off(HD, BITS, half) + 1] = 1;
    int bad = 0;
    for (int64_t i = 0; i < rb; ++i) {
        const uint8_t w = own[(size_t)i] ? want[(size_t)i] : 0x5A;
        if (got0[(size_t)i] != w) ++bad;
        if (got1[(size_t)i] != (own[(size_t)i] ? want[(size_t)i] : 0xC3)) ++bad;
    }
    char what[160];
    std::snprintf(what, sizeof what, "store_head<%d, %d> %s half %d rot %d: %d bytes differ", HD, BITS,
                  kind, half, rot, bad);
    check(bad == 0, what);
}

template <int HD, int BITS>
void store_cases(std::mt19937& g) {
    std::normal_distribution<float> N(0.0f, 1.0f);
    for (int rot = 0; rot < 2; ++rot)
        for (int half = 0; half < 2; ++half) {
            for (int t = 0; t < 6; ++t) {
                std::vector<float> x(HD);
                for (auto& v : x) v = N(g) * (t + 1) * 0.7f;
                if (t >= 3) { x[3] = x[3] * 20.0f + 8.0f; x[HD / 2 + 1] *= 15.0f; }
                /* bf16 inputs, as the stores read them */
                for (auto& v : x) v = rad_bf16_to_f32(rad_f32_to_bf16(v));
                store_case<HD, BITS>(x, half, rot, t >= 3 ? "outlier head" : "random head");
            }
            store_case<HD, BITS>(std::vector<float>(HD, 1.25f), half, rot, "constant head");
            store_case<HD, BITS>(std::vector<float>(HD, 0.0f), half, rot, "zero head");
            std::vector<float> big(HD);
            for (auto& v : big) v = rad_bf16_to_f32(rad_f32_to_bf16(N(g) * 40000.0f));
            store_case<HD, BITS>(big, half, rot, "huge head (clamped scale)");
        }
}

/* ---- the widening --------------------------------------------------------------------------- */
struct WidenArgs {
    const uint8_t* row;     /* one token's row, head_dim 256 */
    uint32_t* out;          /* [lane][t][4] f16 dwords */
};
template <int BITS>
__global__ void widen_kernel(WidenArgs a) {
    const int lane = (int)threadIdx.x & 31, h = lane >> 4;
    const uint16_t ks = *(const uint16_t*)(a.row + 256 * BITS / 4);
    for (int t = 0; t < 16; ++t) {
        uint32_t w4[4];
        rq_x8_to_f16x4w_mr<BITS>(*(const uint32_t*)(a.row + 8 * t + 4 * h),
                                 BITS == 6 ? *(const uint32_t*)(a.row + 256 + 4 * t) : 0u, h,
                                 (uint32_t)ks | ((uint32_t)ks << 16), w4);
        for (int b = 0; b < 4; ++b) a.out[(lane * 16 + t) * 4 + b] = w4[b];
    }
}

template <int BITS>
void widen_cases(std::mt19937& g) {
    const int64_t rb = rad_kvr_row_bytes(256, BITS);
    int bad = 0, n = 0;
    for (int r = 0; r < 24; ++r) {
        std::vector<uint8_t> row((size_t)rb);
        for (auto& b : row) b = (uint8_t)(g() & 0xFF);
        /* K's scale: f16 from 2^-10 to 2^6, never inf or nan */
        const float s = std::ldexp(1.0f + (float)(g() % 1024) / 1024.0f, (int)(g() % 17) - 10);
        const uint16_t sh = rad_f32_to_f16(s);
        std::memcpy(&row[(size_t)rad_kvr_scale_off(256, BITS, 0)], &sh, 2);
        std::vector<uint32_t> out(32 * 16 * 4, 0);
        WidenArgs a{ row.data(), out.data() };
        emu_launch(&widen_kernel<BITS>, dim3(1), dim3(32), a);
        const float sf = rad_f16_to_f32(sh);
        for (int lane = 0; lane < 32; ++lane)
            for (int t = 0; t < 16; ++t)
                for (int e = 0; e < 8; ++e) {
                    const int d = 16 * t + 8 * (lane >> 4) + e;
                    const int c = rad_kvr_code(row.data(), 256, BITS, 0, d);
                    const uint16_t want = rad_f32_to_f16(((float)c + 0.5f) * sf);
                    const uint32_t w = out[(size_t)((lane * 16 + t) * 4 + e / 2)];
                    const uint16_t got = (uint16_t)(e & 1 ? w >> 16 : w & 0xFFFF);
                    ++n;
                    if (got != want) ++bad;
                }
    }
    char what[128];
    std::snprintf(what, sizeof what, "rq_x8_to_f16x4w_mr<%d>: %d of %d levels differ", BITS, bad, n);
    check(bad == 0, what);
}

/* ---- the query's rotation and the output's un-rotation ------------------------------------- */
struct FragArgs {
    const float* x;         /* 16 rows of 256 */
    const uint16_t* xb;     /* the same rows, bf16 */
    float* out;             /* 16 rows of 256 */
    int mode;               /* 0 rot256_frag, 1 unrot256_frag, 2 rot256_frag_pk, 3 unrot_wave */
};
__global__ void frag_kernel(FragArgs a) {
    const int lane = (int)threadIdx.x & 31, c = lane & 15, h = lane >> 4;
    if (a.mode == 3) {
        /* lane-major, one row (row 0) a wave: VPL 8 contiguous dims a lane */
        float v[8];
        for (int j = 0; j < 8; ++j) v[j] = a.x[lane * 8 + j];
        r4d_i4r::unrot_wave<256>(v, lane);
        for (int j = 0; j < 8; ++j) a.out[lane * 8 + j] = v[j];
        return;
    }
    if (a.mode == 2) {
        uint32_t w[16][4];
        r4d_i4r::rot256_frag_pk(a.xb + 256 * c, lane, 1.0f, w);
        for (int t = 0; t < 16; ++t)
            for (int k = 0; k < 4; ++k) {
                _Float16 p[2];
                std::memcpy(p, &w[t][k], 4);
                a.out[256 * c + 16 * t + 8 * h + 2 * k]     = (float)p[0];
                a.out[256 * c + 16 * t + 8 * h + 2 * k + 1] = (float)p[1];
            }
        return;
    }
    float v[128];
    for (int t = 0; t < 16; ++t)
        for (int e = 0; e < 8; ++e) v[8 * t + e] = a.x[256 * c + 16 * t + 8 * h + e];
    if (a.mode == 0) r4d_i4r::rot256_frag(v, lane);
    else             r4d_i4r::unrot256_frag(v, lane);
    for (int t = 0; t < 16; ++t)
        for (int e = 0; e < 8; ++e) a.out[256 * c + 16 * t + 8 * h + e] = v[8 * t + e];
}

void frag_cases(std::mt19937& g) {
    std::normal_distribution<float> N(0.0f, 1.0f);
    std::vector<float> x(16 * 256);
    for (auto& v : x) v = rad_bf16_to_f32(rad_f32_to_bf16(N(g) * 3.0f));
    for (int c = 0; c < 16; ++c) x[(size_t)(256 * c + 5)] *= 30.0f;   /* an outlier channel */
    std::vector<uint16_t> xb(x.size());
    for (size_t i = 0; i < x.size(); ++i) xb[i] = rad_f32_to_bf16(x[i]);
    const char* names[4] = { "rot256_frag vs rad_kv_i4r_fwd", "unrot256_frag vs rad_kv_i4r_inv",
                             "rot256_frag_pk (f16) vs rad_kv_i4r_fwd", "unrot_wave<256> vs rad_kv_i4r_inv" };
    for (int mode = 0; mode < 4; ++mode) {
        std::vector<float> out(x.size(), 0.0f);
        FragArgs a{ x.data(), xb.data(), out.data(), mode };
        emu_launch(&frag_kernel, dim3(1), dim3(32), a);
        double emax = 0.0;
        const int rows = mode == 3 ? 1 : 16;
        for (int c = 0; c < rows; ++c) {
            std::vector<float> w(x.begin() + 256 * c, x.begin() + 256 * (c + 1));
            if (mode == 0 || mode == 2) rad_kv_i4r_fwd(w.data(), 256);
            else                        rad_kv_i4r_inv(w.data(), 256);
            double nrm = 0.0;
            for (float v : w) nrm = std::fmax(nrm, std::fabs((double)v));
            for (int d = 0; d < 256; ++d)
                emax = std::fmax(emax, std::fabs((double)out[(size_t)(256 * c + d)] - w[(size_t)d]) / nrm);
        }
        /* f32: the same butterflies in the same order, so equal but for the order of the last
         * multiply (none: both scale after the transform), i.e. exactly; f16: four f16 sums. */
        const double tol = mode == 2 ? 4e-3 : 1e-6;
        char what[160];
        std::snprintf(what, sizeof what, "%s: max error %.2e of the row's max (bound %.0e)", names[mode],
                      emax, tol);
        check(emax <= tol, what);
    }
}

}  // namespace

int main() {
    std::mt19937 g(20261124);
    store_cases<64, 4>(g);
    store_cases<128, 4>(g);
    store_cases<256, 4>(g);
    store_cases<64, 6>(g);
    store_cases<128, 6>(g);
    store_cases<256, 6>(g);
    widen_cases<4>(g);
    widen_cases<6>(g);
    frag_cases(g);
    std::printf("r4d_emu_kvr: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
