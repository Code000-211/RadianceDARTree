/* Ported from libhalo/r3dh_fp8_layout.cpp (the int8 block hooks: IQ8R and i8a8 weights in the fragment
 * order with tile-major bf16 scale planes, their relayout and its inverse), verbatim but for the
 * halo -> r3dh rename, so libr3d builds and loads on its own. Host-only C++. */
#include "r3dh_args.h"
#include "r3dh_fp8_frag.h"
#include "r3dh_enc.h"

#include <cmath>
#include <cstdint>
#include <cstring>

/* Operand indices of `gemm_nt_q`. The schema is positional, so these must follow its order in
 * r3dh_rows.cpp. */
enum { FL_A = 0, FL_ASCALE = 1, FL_B = 2, FL_BSCALE = 3, FL_Y = 4 };

/* K span of one fragment-order tile, compiled into libhalo. */
enum { R3DH_FP8_SUPER_K = r3dh_fp8::kSuperK };
namespace {

/* Walks the fragment-order plane front to back, eight bytes at a time, passing each word's
 * row-major offset in the [N][K] weight; used in both directions. A fragment is eight consecutive
 * k of one row (r3dh_fp8_frag.h frag_src over j = 0..7), so it moves as one word. Placing each byte
 * separately would dominate the CPU cost of loading a block-FP8 model. */
template <typename Move>
void frag_walk(long long N, long long K, Move move) {
    constexpr int kLanes = r3dh_fp8::kTileBytes / r3dh_fp8::kLaneBytes;
    constexpr int kFrags = r3dh_fp8::kLaneBytes / 8;
    const long long ksuper = K / r3dh_fp8::kSuperK;
    int64_t at = 0;
    for (long long rt = 0; rt < N / r3dh_fp8::kFragRows; ++rt)
        for (long long ks = 0; ks < ksuper; ++ks)
            for (int lane = 0; lane < kLanes; ++lane)
                for (int t = 0; t < kFrags; ++t, at += 8) {
                    int64_t row, k;
                    r3dh_fp8::frag_src(rt, ks, lane, t, 0, &row, &k);
                    move(at, row * K + k);
                }
}

struct FGeom { long long N, K, sn, sk; };

int fgeom(const RadParam* p, int n_p, FGeom* g) {
    g->N = r3dh_pgeti_or(p, n_p, "N", 0);
    g->K = r3dh_pgeti_or(p, n_p, "K", 0);
    if (g->N <= 0 || g->K <= 0) return RAD_E_SHAPE;
    /* The block is compiled into the kernels as `>> 7`. The constraint table already refuses
     * other groups; this catches a caller that invokes the hook without selection. */
    if (r3dh_pgeti_or(p, n_p, "group", R3DH_FP8_BLOCK) != R3DH_FP8_BLOCK) return RAD_E_SHAPE;
    g->sn = (g->N + R3DH_FP8_BLOCK - 1) / R3DH_FP8_BLOCK;
    g->sk = (g->K + R3DH_FP8_BLOCK - 1) / R3DH_FP8_BLOCK;
    return RAD_OK;
}

void ffill(RadLayout* out, const char* tag, uint32_t dt, long long d0, long long d1,
           long long bytes) {
    std::memset(out, 0, sizeof(*out));
    out->tag = tag;
    out->dtype = dt;
    out->rank = 2;
    out->shape[0] = d0;
    out->shape[1] = d1;
    out->align = 16;   /* 16-byte loads; see the padding note in r3dh_fp8_lm.h */
    out->bytes = bytes;
}

}  /* namespace */

/* ---- the int8 twin: i8 codes in the same fragment order as E4M3, with a bf16 scale per row per
 * 128 K.
 *
 * The scale plane is tile-major, [N/16][K/128][16]: the sixteen rows of a fragment tile side by
 * side for one 128-K block. On the narrow path a lane's eight accumulator rows are eight
 * consecutive rows of one tile, so their scales are one 16-byte load. A row-major plane needs
 * eight scattered loads, which if-converted into every k step cost the decode kernel 70% at
 * M = 4. The prefill tile reads one row's scale per lane and works with either form.
 *
 * `i8a8h` is the same planes holding a weight rotated by the unnormalised 128-wide Hadamard along
 * K, the 1/128 in its scale (libquant's `transform=fwht128`), to be met by had_quant_act_i8g's
 * activation. The bytes cannot tell the two apart, so each dtype accepts only its own transform
 * and the rotated codes carry a tag of their own. */
namespace {
bool i8_rotated(const RadParam* p, int n_p) {
    const char* d = r3dh_pgets(p, n_p, "dtype");
    return d && std::strcmp(d, "i8a8h") == 0;
}

/* int8 codes with a bf16 scale per (row, 128), at transform `tr`. */
bool i8_codes(const RadEncoding* enc, const char* tr) {
    return r3dh_enc::affine(enc, RAD_I8, RAD_BF16, 1, R3DH_FP8_BLOCK, RAD_DT_INVALID, tr);
}

/* IQ8R: int8 codes rotated 128 wide, a u8 scale per (row, 256) under one bf16 scale a row
 * (libquant's `codes=i8 group=256 scale=u8 scale2=bf16 block2=1x* transform=fwht128`). A weight
 * element is code * scale * scale.1. libr4d's test, by the rename transform. */
bool iq8r_codes(const RadEncoding* enc) {
    if (!enc || !rad_enc_is(enc, "affine") || enc->n_planes != 3 ||
        std::strncmp(enc->transform, "fwht128", RAD_ENC_STR) != 0)
        return false;
    if (enc->plane[0].dtype != RAD_I8 || enc->plane[0].block[1] != 1) return false;
    const int s = rad_enc_find(enc, "scale"), s2 = rad_enc_find(enc, "scale.1");
    return s >= 0 && enc->plane[s].dtype == RAD_U8 && enc->plane[s].kind == RAD_PLANE_TILED &&
           enc->plane[s].block[0] == 1 && enc->plane[s].block[1] == R3DH_I8_GROUP_WIDE &&
           s2 >= 0 && enc->plane[s2].dtype == RAD_BF16 && enc->plane[s2].kind == RAD_PLANE_TILED &&
           enc->plane[s2].block[0] == 1 && enc->plane[s2].block[1] == 0;
}

/* The scale group is 128, or 256 for IQ8R (the rotation stays 128 wide). Either way the kernels
 * read one bf16 scale per (row, group), tile-major: IQ8R's is the product of its two stored
 * levels, rounded once (libr4d's `r4d.iq8r.s.t16`, the same bytes). */
int i8_enc_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                  const RadTensor* pl, int n, RadLayout* out) {
    if (!out || !pl) return RAD_E_INVAL;
    FGeom g;
    g.N = r3dh_pgeti_or(p, n_p, "N", 0);
    g.K = r3dh_pgeti_or(p, n_p, "K", 0);
    const long long group = r3dh_pgeti_or(p, n_p, "group", R3DH_FP8_BLOCK);
    if (g.N <= 0 || g.K <= 0 || (group != R3DH_FP8_BLOCK && group != R3DH_I8_GROUP_WIDE))
        return RAD_E_SHAPE;
    g.sn = (g.N + R3DH_FP8_BLOCK - 1) / R3DH_FP8_BLOCK;
    g.sk = (g.K + group - 1) / group;
    if (operand != FL_B && operand != FL_BSCALE) return RAD_E_UNSUPPORTED;
    const bool rot = i8_rotated(p, n_p);
    const bool wide = group == R3DH_I8_GROUP_WIDE;
    if (wide ? !(rot && iq8r_codes(enc)) : !i8_codes(enc, rot ? "fwht128" : "")) return RAD_E_DTYPE;
    if (operand == FL_BSCALE) {
        if (wide) {
            if (!r3dh_enc::selects(enc, sel, n, "scale", "scale.1") ||
                !r3dh_enc::dims(pl[0], g.N, g.sk) || !r3dh_enc::dims(pl[1], g.N, 1))
                return RAD_E_SHAPE;
        } else if (!r3dh_enc::selects(enc, sel, n, "scale") || !r3dh_enc::dims(pl[0], g.N, g.sk)) {
            return RAD_E_SHAPE;
        }
        if (g.N % r3dh_fp8::kFragRows) return RAD_E_SHAPE;
        ffill(out, wide ? "r4d.iq8r.s.t16" : "r4d.i8.s.t16", RAD_BF16, g.N, g.sk, g.N * g.sk * 2);
        return RAD_OK;
    }
    if (!r3dh_enc::selects(enc, sel, n, "codes") || !r3dh_enc::dims(pl[0], g.N, g.K))
        return RAD_E_SHAPE;
    if (g.K % R3DH_FP8_SUPER_K || g.N % r3dh_fp8::kFragRows) return RAD_E_SHAPE;
    ffill(out, rot ? "r4d.i8h.w.frag64" : "r4d.i8.w.frag64", RAD_I8, g.N, g.K,
          r3dh_fp8::frag_bytes(g.N, g.K));
    return RAD_OK;
}
}  /* namespace */

extern "C" int r3dh_rad_layout_i8_block(const RadParam* p, int n_p, int operand,
                                       const RadEncoding* enc, const int* sel,
                                       const RadTensor* pl, int n, RadLayout* out) {
    return i8_enc_layout(p, n_p, operand, enc, sel, pl, n, out);
}

/* The same int8 weight at one scale per (row, 128 of K), both planes row-major as stored: what
 * the grouped expert GEMM reads, which stages a run's rows through LDS and gains nothing from a
 * permutation. An expert then goes from the container or a host pool to the kernel unchanged.
 * libr4d's hook, by the rename transform. */
extern "C" int r3dh_rad_layout_i8_rowmajor(const RadParam* p, int n_p, int operand,
                                          const RadEncoding* enc, const int* sel,
                                          const RadTensor* pl, int n, RadLayout*) {
    if (!pl) return RAD_E_INVAL;
    FGeom g;
    const int rc = fgeom(p, n_p, &g);
    if (rc != RAD_OK) return rc;
    if (operand != FL_B && operand != FL_BSCALE) return RAD_E_UNSUPPORTED;
    if (!i8_codes(enc, i8_rotated(p, n_p) ? "fwht128" : "")) return RAD_E_DTYPE;
    if (operand == FL_BSCALE
            ? !r3dh_enc::selects(enc, sel, n, "scale") || !r3dh_enc::dims(pl[0], g.N, g.sk)
            : !r3dh_enc::selects(enc, sel, n, "codes") || !r3dh_enc::dims(pl[0], g.N, g.K))
        return RAD_E_SHAPE;
    return RAD_E_UNSUPPORTED;                          /* the stored plane, as it is */
}

extern "C" int r3dh_rad_relayout_i8_block(const RadParam* p, int n_p, int operand,
                                         const RadEncoding* enc, const int* sel,
                                         const RadTensor* pl, int n, void* dst,
                                         int64_t dst_bytes) {
    RadLayout L;
    const int rc = i8_enc_layout(p, n_p, operand, enc, sel, pl, n, &L);
    if (rc != RAD_OK) return rc;
    if (dst_bytes != L.bytes || !pl[0].data) return RAD_E_SHAPE;
    if (operand == FL_BSCALE) {
        const long long N = pl[0].shape[0], nkb = pl[0].shape[1];
        uint16_t* d = (uint16_t*)dst;
        if (n == 2) {
            /* IQ8R: the two levels' product, the one bf16 the fold multiplies by. */
            if (!pl[1].data) return RAD_E_SHAPE;
            for (long long r = 0; r < N; ++r) {
                const uint8_t* s1 = r3dh_enc::row(pl[0], r);
                const float s2 = rad_load_f32(pl[1].data, RAD_BF16, r);
                for (long long kb = 0; kb < nkb; ++kb)
                    rad_store_f32(d, RAD_BF16, ((r / 16) * nkb + kb) * 16 + r % 16,
                                  (float)s1[kb] * s2);
            }
            return RAD_OK;
        }
        const uint16_t* s = (const uint16_t*)pl[0].data;
        for (long long r = 0; r < N; ++r)
            for (long long kb = 0; kb < nkb; ++kb)
                d[((r / 16) * nkb + kb) * 16 + r % 16] = s[r * nkb + kb];
        return RAD_OK;
    }
    const uint8_t* s = (const uint8_t*)pl[0].data;
    uint8_t* d = (uint8_t*)dst;
    frag_walk(pl[0].shape[0], pl[0].shape[1],
              [&](int64_t at, int64_t from) { std::memcpy(d + at, s + from, 8); });
    return RAD_OK;
}

extern "C" int r3dh_rad_unrelayout_i8_block(const RadParam* p, int n_p, int operand,
                                           const RadEncoding* enc, const int* sel,
                                           const void* src, int64_t src_bytes,
                                           const RadTensor* pl, int n) {
    RadLayout L;
    const int rc = i8_enc_layout(p, n_p, operand, enc, sel, pl, n, &L);
    if (rc != RAD_OK) return rc;
    if (src_bytes != L.bytes || !pl[0].data) return RAD_E_SHAPE;
    if (operand == FL_BSCALE) {
        /* IQ8R's product does not come apart into its two stored levels. */
        if (n == 2) return RAD_E_UNSUPPORTED;
        const long long N = pl[0].shape[0], nkb = pl[0].shape[1];
        const uint16_t* s = (const uint16_t*)src;
        uint16_t* d = (uint16_t*)pl[0].data;
        for (long long r = 0; r < N; ++r)
            for (long long kb = 0; kb < nkb; ++kb)
                d[r * nkb + kb] = s[((r / 16) * nkb + kb) * 16 + r % 16];
        return RAD_OK;
    }
    const uint8_t* s = (const uint8_t*)src;
    uint8_t* d = (uint8_t*)pl[0].data;
    frag_walk(pl[0].shape[0], pl[0].shape[1],
              [&](int64_t at, int64_t from) { std::memcpy(d + from, s + at, 8); });
    return RAD_OK;
}

