/* Ported from libhalo/halo_quant_act_fp8.hip: the halo_ -> r3dh_ rename, a declaration of r3dh_gemm_fp8a8_block (r3dh_fp8_args.h calls it; r3dh_gemm_i8a8.hip defines it), and the loop -> single pass edit (DPP in a loop miscompiles on gfx1102). */
/* Derived from libr4d/r4d_quant_act_fp8.hip by the libhalo rename transform (2026-10-26),
 * then ported to gfx1151; see libhalo/README.md. */
// Per-(row, 128-column) symmetric E4M3 quantisation of a bf16 activation, the input to the fp8a8
// GEMMs. The checkpoint's activation_scheme is "dynamic" (no stored activation scale), and a GEMM
// cannot compute one without a reduction across every M block.
//
// Output is plain row-major, unlike r3dh_quant_act_i8 (which writes gemm_w4a8_nt_m64's register
// fragment order): the fp8a8 GEMMs stage both operands through the same `stage8` copy and fragment
// read, and row-major lets the activation be the B operand of the narrow instantiation.
//
// The group is fixed at 128, the checkpoint's weight-scale block width (unlike
// R3DH_GEMM_W4A8_GROUP); another group would make the GEMM's fold read the wrong scale. No LDS: the
// input is already row-major per token.
//
// Not obvious:
//   - The scale is `amax / 448` (E4M3's largest finite value), a dequant multiplier like the
//     checkpoint's `weight_scale_inv`, so the GEMM's fold only multiplies.
//   - A zero block gets scale 1 and quantises to zeros.
//   - The clamp is required: `amax * (1/scale)` can land an ulp above 448, and v_cvt_pk_fp8_f32
//     returns NaN for out-of-range input instead of saturating, so every block's maximum would
//     become NaN.
//
// Returns a negative code rather than throwing, for the reason given in r3dh_gemm_fp8a8.hip.

#include "r3dh.h"
#include "r3dh_emit.h"
int r3dh_gemm_fp8a8_block(void);   /* defined in r3dh_gemm_i8a8.hip; r3dh_fp8_args.h calls it */
#include "r3dh_fp8_args.h"
#include "r3dh_fp8_wmma.h"
#include "r3dh_fwht.h"
#include "r3dh_chain.h"

namespace {

constexpr uint32_t kWave = 32;
constexpr uint32_t kThreads = 256;
constexpr uint32_t kWaves = kThreads / kWave;
constexpr uint32_t kGroup = 128;

// One block per (row, group chunk); a wave owns one 128-column group, a lane four consecutive
// columns (one dword store, 128 contiguous bytes per wave, two software fp8 packs). Groups are
// independent -- scale and codes both come from the group itself -- so the launcher splits a row
// over several blocks when M alone would leave the card idle: at decode heights one block per row
// is one workgroup walking every group serially (21 us at M=1, K=25600 before the split).
//
// ROT applies r3dh_fwht_wave<128> in registers between the load and the absmax; the mapping (four
// values per lane) is the one it expects, so no LDS or barrier is needed, and the absmax sees the
// rotated values. The sqrt(128) factor of the unnormalised transform is not removed here:
// <Hw, Ha> = 128 <w, a>, and r3dh_layout.cpp folds that into the stored weight scale at convert.
//
// I8 is the same quantiser at int8 codes (quant_act_i8g, had_quant_act_i8g): scale amax/127,
// round-to-nearest-even into -127..127, same row-major layout and per-(row, 128) scales.
//
// CHAIN brackets the body with the chained launch's wait and add (r3dh_chain.h); no block returns
// early. quant_act_fp8_kernel and r3dh_r4dchain_quant_act_fp8 below are the plain and chained forms.
//
// SUB is the 128-column blocks one scale covers: 1, or 2 for IQ8R's 256-wide group (int8 only,
// had_quant_act_iq8r), where a wave owns both blocks of a group, rotates each on its own (the
// rotation stays 128 wide) and takes the amax over the pair. `nkb` counts scale groups. libr4d's
// form, by the rename transform, inside this file's group-chunk grid.
template <bool ROT, bool I8 = false, bool CHAIN = false, uint32_t SUB = 1>
__device__ __forceinline__ void quant_act_fp8_body(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ s,
    uint32_t K, uint32_t nkb, uint32_t x_ld, uint32_t q_ld, uint32_t s_ld) {
    static_assert(SUB == 1 || (SUB == 2 && I8), "a 256 group is the int8 quantiser's");
    if (CHAIN) r3dh_chain_wait();
    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    const size_t xrow = (size_t)row * x_ld;
    const size_t qrow = (size_t)row * q_ld;

    /* libr3d: one pass, the launcher gives grid.y the whole row; a DPP exchange in a loop body miscompiles on gfx1102 (r3dh_gated_quant.hip). */
    if (const uint32_t kb = blockIdx.y * kWaves + wave; kb < nkb) {
        float v[SUB][4];
        float m = 0.0f;
#pragma unroll
        for (uint32_t h = 0; h < SUB; ++h) {
            const uint32_t c0 = (kb * SUB + h) * kGroup + lane * 4u;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t c = c0 + (uint32_t)j;
                v[h][j] = c < K ? __uint_as_float((uint32_t)x[xrow + c] << 16) : 0.0f;
            }
            // The rotated launcher requires K % 128 == 0: a partial block would rotate real values
            // with padding zeros, and the weight has no matching block.
            if constexpr (ROT) r3dh_fwht_wave<(int)kGroup>(v[h], (int)lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[h][j]));
        }
        m = r3dh_wave_max(m);
        constexpr float kTop = I8 ? 127.0f : 448.0f;
        const float sc = m > 0.0f ? m * (1.0f / kTop) : 1.0f;
        if (lane == 0) s[(size_t)row * s_ld + kb] = sc;
        const float inv = 1.0f / sc;
#pragma unroll
        for (uint32_t h = 0; h < SUB; ++h) {
            const uint32_t c0 = (kb * SUB + h) * kGroup + lane * 4u;
            int pk = 0;
            if constexpr (I8) {
                uint32_t b = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = (int)rintf(fminf(fmaxf(v[h][j] * inv, -127.0f), 127.0f));
                    b |= ((uint32_t)c & 0xFFu) << (8 * j);
                }
                pk = (int)b;
            } else {
                pk = r3dh_fp8::cvt_pk_fp8_f32(fminf(fmaxf(v[h][0] * inv, -448.0f), 448.0f),
                                              fminf(fmaxf(v[h][1] * inv, -448.0f), 448.0f), pk,
                                              false);
                pk = r3dh_fp8::cvt_pk_fp8_f32(fminf(fmaxf(v[h][2] * inv, -448.0f), 448.0f),
                                              fminf(fmaxf(v[h][3] * inv, -448.0f), 448.0f), pk,
                                              true);
            }
            // A ragged last group is written zero-padded; the GEMM's bounds guard keeps the
            // padding out of the accumulators. The caller must own K rounded up to 4 bytes of `q`.
            if (c0 < K) *(uint32_t*)(q + qrow + c0) = (uint32_t)pk;
        }
    }
    if (CHAIN) r3dh_chain_done();
}

#define R3DH_QAF_PARAMS const uint16_t* __restrict__ x, uint8_t* __restrict__ q,                  \
    float* __restrict__ s, uint32_t K, uint32_t nkb, uint32_t x_ld, uint32_t q_ld, uint32_t s_ld
template <bool ROT, bool I8 = false, uint32_t SUB = 1>
__global__ __launch_bounds__(kThreads) void quant_act_fp8_kernel(R3DH_QAF_PARAMS) {
    quant_act_fp8_body<ROT, I8, false, SUB>(x, q, s, K, nkb, x_ld, q_ld, s_ld);
}
template <bool ROT, bool I8 = false, uint32_t SUB = 1>
__global__ __launch_bounds__(kThreads) void r3dh_r4dchain_quant_act_fp8(R3DH_QAF_PARAMS) {
    quant_act_fp8_body<ROT, I8, true, SUB>(x, q, s, K, nkb, x_ld, q_ld, s_ld);
}
#undef R3DH_QAF_PARAMS

}  // namespace

extern "C" int r3dh_quant_act_fp8_group(void) { return (int)kGroup; }

//   a  [M][K]                bf16, `x_ld` elements a row (0 = K)
//   q  [M][K]                E4M3, `q_ld` bytes a row (0 = K), rounded up to 4
//   s  [M][ceil(K/128)]      f32,  `s_ld` elements a row (0 = ceil(K/128))
//
// `rot` runs the 128-wide Hadamard first and additionally requires K % 128 == 0 (see the kernel).
// `wide` (int8 only): one scale per 256 columns (IQ8R), K a multiple of 256, `s` [M][K/256].
static int quant_act_fp8_launch(long a, long q, long s, int M, int K,
                                int x_ld, int q_ld, int s_ld, RadStream stream, bool rot,
                                bool i8 = false, bool chain = false, bool wide = false) {
    int emit_rc = RAD_OK;
    if (!a || !q || !s) return -1;
    if (M <= 0 || K <= 0) return -2;
    if (K % 4) return -3;              // a lane owns four columns; see the kernel
    if (rot && (K % (int)kGroup)) return -5;
    if (wide && (!i8 || K % (2 * (int)kGroup))) return -5;
    if (!x_ld) x_ld = K;
    if (!q_ld) q_ld = K;
    const int grp = wide ? 2 * (int)kGroup : (int)kGroup;
    const int nkb = (K + grp - 1) / grp;
    if (!s_ld) s_ld = nkb;
    /* The chained form at decode heights, where the row resolved with `chain`. */
    const bool ch = chain && M <= 64;
    /* Split each row into enough group chunks to put ~two resident rounds of workgroups on the
     * card (40 CUs hold 160 of these 8-wave blocks); at large M the rows already do that and the
     * split stays 1, the libr4d grid. */
    const int max_chunks = (nkb + (int)kWaves - 1) / (int)kWaves;
    int chunks = (320 + M - 1) / M;
    if (chunks > max_chunks) chunks = max_chunks;
    if (chunks < 1) chunks = 1;
    chunks = max_chunks < 1 ? 1 : max_chunks;   /* libr3d: every group of a row has its own wave, so the kernel needs no loop */
    const dim3 grid((uint32_t)M, (uint32_t)chunks);
#define R3DH_QA(ROT_, I8_, SUB_)                                                               \
    (ch ? R3DH_EMIT(stream, (r3dh_r4dchain_quant_act_fp8<ROT_, I8_, SUB_>), grid,              \
                   dim3(kThreads), 0, (const uint16_t*)a, (uint8_t*)q, (float*)s, (uint32_t)K, \
                   (uint32_t)nkb, (uint32_t)x_ld, (uint32_t)q_ld, (uint32_t)s_ld)               \
        : R3DH_EMIT(stream, (quant_act_fp8_kernel<ROT_, I8_, SUB_>), grid,                      \
                   dim3(kThreads), 0, (const uint16_t*)a, (uint8_t*)q, (float*)s, (uint32_t)K, \
                   (uint32_t)nkb, (uint32_t)x_ld, (uint32_t)q_ld, (uint32_t)s_ld))
    if (wide)    emit_rc = rot ? R3DH_QA(true, true, 2u) : R3DH_QA(false, true, 2u);
    else if (i8) emit_rc = rot ? R3DH_QA(true, true, 1u) : R3DH_QA(false, true, 1u);
    else         emit_rc = rot ? R3DH_QA(true, false, 1u) : R3DH_QA(false, false, 1u);
#undef R3DH_QA
    if (emit_rc != RAD_OK) return -4;
    return (hipGetLastError() != hipSuccess) ? -4 : 0;
}

// ============================================================== the plugin ABI entry points
//
// The shared operand reader is r3dh_fp8_args.h; see libhalo/r3dh_args.h.
/* ================================================================== the fp8 activation quantiser */

static int rad_quant_act_fp8(const RadArgs* a, RadStream stream, bool rot, bool i8 = false) {
    const RadTensor* x  = r3dh_opt(a, QF_X);
    const RadTensor* q  = r3dh_opt(a, QF_Q);
    const RadTensor* sc = r3dh_opt(a, QF_S);
    if (!x || !q || !sc) return R3DH_NO(RAD_E_INVAL);
    /* Rows are dim 0 and everything after is the row, as r3dh_row_pitch reads it. A GDN block's
     * out-projection input is [tokens, heads, width] (the scan kernels require that rank) and its
     * K is heads*width; one row per head would put scales on a grid the GEMM does not read.
     * `q` and `sc` are written for the GEMM and stay rank 2. */
    if (x->rank < 2 || q->rank != 2 || sc->rank != 2) return R3DH_NO(RAD_E_SHAPE);
    const long long M = x->shape[0], K = r3dh_numel(x) / (x->shape[0] > 0 ? x->shape[0] : 1);
    /* The group is fixed by the weight's scale grid: 128, or 256 for the int8 quantisers (IQ8R).
     * Any other declared group is refused. */
    const long long g0 = r3dh_quant_act_fp8_group();
    const long long grp = r3dh_geti_or(a, "group", g0);
    const bool wide = i8 && grp == R3DH_I8_GROUP_WIDE;
    if (grp != g0 && !wide) return R3DH_NO(RAD_E_SHAPE);
    const long long nkb = (K + grp - 1) / grp;
    if (q->shape[0] != M || q->shape[1] != K) return R3DH_NO(RAD_E_SHAPE);
    if (sc->shape[0] != M || sc->shape[1] != nkb) return R3DH_NO(RAD_E_SHAPE);
    const long long xp = r3dh_row_pitch(x), qp = r3dh_row_pitch(q), sp = r3dh_row_pitch(sc);
    if (xp < 0 || qp < 0 || sp < 0) return R3DH_NO(RAD_E_STRIDE);
    const int e = quant_act_fp8_launch(r3dh_addr(x), r3dh_addr(q), r3dh_addr(sc), (int)M, (int)K,
                                       (int)xp, (int)qp, (int)sp, stream, rot, i8,
                                       r3dh_geti_or(a, "chain", 0) != 0, wide);
    return e == 0 ? RAD_OK : RAD_E_SHAPE;
}

extern "C" int r3dh_rad_had_quant_act_i8g(const RadArgs* a, RadStream stream) {
    return rad_quant_act_fp8(a, stream, true, true);
}
