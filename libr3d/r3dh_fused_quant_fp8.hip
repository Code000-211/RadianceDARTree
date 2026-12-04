/* Ported from libhalo/halo_fused_quant_fp8.hip, verbatim but for the halo_ -> r3dh_ rename. */
/* Derived from libr4d/r4d_fused_quant_fp8.hip by the libhalo rename transform (2026-10-26),
 * then ported to gfx1151; see libhalo/README.md. */
// r3dh_fused_quant_fp8.hip - producers that already hold an activation row in registers, fused with
// r3dh_quant_act_fp8's per-(row, 128) E4M3 quantisation.
//
// The fp8a8 GEMMs need a quantised activation before every linear (`activation_scheme: dynamic`,
// so no shipped scale). A decode step issues ~300 quantisers; each costs a launch, a grid fill and
// a second pass over a row another kernel just had in registers, not bandwidth. Fused producers:
//
//   rmsnorm -> quant   the input of every attention, GDN and MLP linear
//   silu_mul -> quant  down_proj's input
//
// A GEMM output feeding the next linear stays a separate launch. The int8 path has the same fusion
// (r3dh_rmsnorm_had_quant_i8, r3dh_gated_had_quant_i8), where the rotation is required to survive one
// scale per row; a 128-wide block scale does not need it.
//
// Bit-identical to the unfused pair it replaces (generated text is compared byte for byte across
// builds). The pair writes a bf16 norm output and the quantiser reads it back, so amax and codes
// are taken over bf16-rounded values; these kernels round to bf16 first and quantise the
// round-tripped float.
//
// The norm re-reads its row for the second pass, with or without the residual. Unlike
// r3dh_rmsnorm_had_quant_i8 (which normalises the f32 sum), the sum is rounded to bf16 and stored
// first, matching `add` writing a bf16 residual that `rmsnorm` reads back; the re-read is L1-hot.
//
// The residual may alias `out_bf16`, and every caller here does so: a block reads the previous
// block's delta from the shared `h` buffer and writes its norm output back into it. Pass one reads
// every `x` element before the block_sum barrier and pass two writes `y` after it, so they never
// race.
//
// `wadd` is added to every gain in f32 (see r3dh_rmsnorm_had_quant_i8): Qwen3.5's GemmaRMSNorm uses
// a zero-centred gamma, and forming `1 + w` in bf16 is a systematic 0.3% error. Pass 0 for a plain
// RMS norm.
//
// Returns a negative code rather than throwing, for the reason given in r3dh_gemm_fp8a8.hip.

#include "r3dh.h"
#include "r3dh_ar_seq.h"   // the all-reduce sequence step the fused all-reduce + norm takes
#include "r3dh_fp8_args.h"
#include "r3dh_emit.h"
#include "r3dh_chain.h"    // the chained forms of the rotated int8 producers
#include "r3dh_common.h"   // r3dh_act_threads: the workgroup width, shared with the int8 path
#include "r3dh_fwht.h"     // the in-register rotation the `_had_` forms put before the absmax
#include "r3dh_q8.h"       // the 8-bit codes: E4M3, or int8 for an int8 trunk linear

namespace {

constexpr uint32_t kWave = 32;
constexpr uint32_t kGroup = 128;

__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }

// Round-to-nearest-even, as every bf16 store in this library rounds.
__device__ __forceinline__ uint16_t f2bf(float f) {
    const uint32_t u = __float_as_uint(f);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// Both reductions use DPP and permlanex16 (r3dh_xor_lane, r3dh_wave_sum) rather than `__shfl_xor`,
// which gfx1201 lowers to ds_bpermute_b32, an LDS round trip per stage. Same partners in the same
// order, so the same bits.
__device__ __forceinline__ float wave_max(float v) {
    v = fmaxf(v, r3dh_xor_lane<16>(v));
    v = fmaxf(v, r3dh_xor_lane<8>(v));
    v = fmaxf(v, r3dh_xor_lane<4>(v));
    v = fmaxf(v, r3dh_xor_lane<2>(v));
    v = fmaxf(v, r3dh_xor_lane<1>(v));
    return v;
}

template <uint32_t NW>
__device__ __forceinline__ float block_sum(float v, float* lds) {
    v = r3dh_wave_sum(v);
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    if (lane == 0) lds[wave] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < NW; ++w) s += lds[w];
    return s;
}

// Quantise one 128-column group from the four bf16-rounded values a lane owns. The clamp in
// q8_pack4 is required (see r3dh_q8.h): v_cvt_pk_fp8_f32 returns NaN out of range, and
// `amax * (1/scale)` can land an ulp above 448.
//
// I8 writes int8 codes at amax / 127 instead (r3dh_q8.h), the same codes quant_act_i8g produces.
template <bool I8 = false>
__device__ __forceinline__ void quant_group(const float v[4], float* __restrict__ s,
                                            uint8_t* __restrict__ q, size_t s_at, uint32_t c0,
                                            uint32_t n, uint32_t lane) {
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    m = wave_max(m);
    const float sc = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
    if (lane == 0) s[s_at] = sc;
    const float inv = 1.0f / sc;
    const uint32_t pk = q8_pack4<I8>(v[0], v[1], v[2], v[3], inv);
    // A ragged last group is written zero-padded, as in r3dh_quant_act_fp8; the caller owns `n`
    // rounded up to 4 bytes of `q`.
    if (c0 < n) *(uint32_t*)(q + c0) = pk;
}

// One scale group of SUB 128-column blocks (SUB 2: IQ8R's 256-wide group, int8 only): `v[h]` are
// the lane's four values of block h, already rotated where the form rotates (the rotation stays 128
// wide). One amax over the whole group, one scale, then each block's codes at its own `c0[h]`.
// libr4d's helper, by the rename transform.
template <bool I8, uint32_t SUB>
__device__ __forceinline__ void quant_groups(const float (&v)[SUB][4], float* __restrict__ s,
                                             uint8_t* __restrict__ q, size_t s_at,
                                             const uint32_t (&c0)[SUB], uint32_t n, uint32_t lane) {
    static_assert(SUB == 1 || (SUB == 2 && I8), "a 256 group is the int8 quantiser's");
    if constexpr (SUB == 1) {
        quant_group<I8>(v[0], s, q, s_at, c0[0], n, lane);
    } else {
        float m = 0.0f;
#pragma unroll
        for (uint32_t h = 0; h < SUB; ++h)
            m = fmaxf(m, fmaxf(fmaxf(fabsf(v[h][0]), fabsf(v[h][1])),
                               fmaxf(fabsf(v[h][2]), fabsf(v[h][3]))));
        m = wave_max(m);
        const float sc = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
        if (lane == 0) s[s_at] = sc;
        const float inv = 1.0f / sc;
#pragma unroll
        for (uint32_t h = 0; h < SUB; ++h) {
            const uint32_t pk = q8_pack4<I8>(v[h][0], v[h][1], v[h][2], v[h][3], inv);
            if (c0[h] < n) *(uint32_t*)(q + c0[h]) = pk;
        }
    }
}

// Pass two of every norm kernel here: each wave takes a 128-column group and each lane four
// consecutive columns, so the group's amax is a wave reduction and the store a single dword. `nr`
// is the row the norm is taken of, already in memory (see the bit-identity note above). Shared so
// the fused all-reduce cannot drift from the standalone norm.
//
// HI8 is had_quant_act_i8g's form (the `_had_quant_i8g` ops): the width-128 Hadamard between the
// bf16-rounded norm output and the absmax, then int8 codes, as gated_quant_fp8_kernel's ROT and I8
// together. r3dh_quant_act_fp8's kernel has the same mapping, rotation and rounding, so the codes
// are the norm + had_quant_act_i8g pair's bytes. `y` still receives the unrotated norm output.
// The launchers require n % 128 == 0, so no rotated group contains padding.
// SUB 2 (with HI8) is IQ8R's group: a wave takes both 128-column blocks of a 256-wide group and
// `nkb` counts groups.
template <bool WF32, uint32_t THR, bool HI8 = false, uint32_t SUB = 1>
__device__ __forceinline__ void norm_quant_row(
    const uint16_t* __restrict__ nr, const void* __restrict__ w, uint16_t* __restrict__ yr,
    uint8_t* __restrict__ qr, float* __restrict__ s, size_t s_row, uint32_t n, uint32_t nkb,
    float rs, float wadd) {
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    for (uint32_t kb = wave; kb < nkb; kb += THR / kWave) {
        float v[SUB][4];
        uint32_t c0[SUB];
#pragma unroll
        for (uint32_t b = 0; b < SUB; ++b) {
            c0[b] = (kb * SUB + b) * kGroup + lane * 4u;
#pragma unroll
            for (int j = 0; j < 4; ++j) v[b][j] = 0.0f;
            // One branch for all four columns: every launcher requires n % 4 == 0, so a lane's
            // columns are all in or all out. Per-column guards would serialise the loads.
            if (c0[b] < n) {
                float g[4];
                uint16_t x[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    g[j] = WF32 ? ((const float*)w)[c0[b] + j]
                                : bf2f(((const uint16_t*)w)[c0[b] + j]);
                    x[j] = nr[c0[b] + j];
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    // The bf16 round trip is deliberate: the unfused quantiser reads these bytes.
                    const uint16_t h = f2bf(bf2f(x[j]) * rs * (g[j] + wadd));
                    if (yr) yr[c0[b] + j] = h;
                    v[b][j] = bf2f(h);
                }
            }
            if constexpr (HI8) r3dh_fwht_wave<(int)kGroup>(v[b], (int)lane);
        }
        quant_groups<HI8, SUB>(v, s, qr, s_row + kb, c0, n, lane);
    }
}


// -------------------------------------------------------- all-reduce -> rmsnorm -> quant
//
// The same norm with the tensor-parallel all-reduce that always precedes it folded in (o_proj,
// out_proj and down_proj outputs are all-reduced, then normalised). Saves a launch, a dispatch gap
// and a round trip through memory. The int8 path has the same fusion (r3dh_ar_ln_had_quant_i8).
//
// Partitioned by row: r3dh_ar_oneshot_2rank_exact gives block b a contiguous range of 16B words with
// its own flag and no grid barrier, but a sum of squares needs whole rows. Rows are contiguous, so a
// row range is a word range; both ranks derive it from (M, gridDim.x), keeping the handshake
// per block.
//
// Bit-identical to the pair it replaces. Pass two is norm_quant_row. Pass one reproduces the
// all-reduce's arithmetic (an f32 sum stored as bf16, as in r3dh_ar_oneshot_2rank_exact's vadd) and
// stores it back into `x`, as the replaced kernel did, so other readers of `x` see the same bytes.
// Both sum the squares in r3dh_act_threads' `i = tid; i += THR` order.
//
// Both wires are served. Above --tp-wire-min-kb the message is sent 6-bit rotated; a step carries
// n_seq * (1 + n_spec) rows, so it crosses that floor from the second concurrent sequence on, and
// an exact-wire-only fusion would rarely apply.
//
// The compressed wire is r3dh_ar_oneshot_2rank_wht6's format (orthonormal Walsh-Hadamard over 64,
// amax-scaled, 6 uniform bits plus a bf16 scale) packed in chunks of 512 elements instead of 2048.
// Rotation and amax close over a 64-element group, so the bytes are identical; the chunk size only
// sets ownership. A chunk may not straddle a row (both ranks must agree on a block's bytes), and a
// wave owns a whole chunk, so a smaller chunk employs more waves (see r3dh_ar_ln_had_quant_i8.hip).
//
// The reduced row goes back to global `x`, not LDS: unlike the int8 twin this norm needs no
// in-place rotation, and pass two re-reads the row L1-hot as the standalone norm does.
//
// This rank's own packed half also goes to global, in the standalone kernel's side buffer
// (`loc_pack`). LDS (64 KiB) holds only ~15 rows of ~4 KiB packed halves at n = 5120, while one op
// serves M = 8 through a 2048-row prefill chunk; a refused launch would abort the step. The side
// buffer costs 0.75 bytes per element, written and read back from L2.
#define R3DH_ARQ_SPIN_MAX 4000000000ULL

#define ARQ_GROUP 64
#define ARQ_BITS 6
#define ARQ_EPL 8
#define ARQ_LPG (ARQ_GROUP / ARQ_EPL)                    /* 8 lanes span one group */
#define ARQ_WV 32
#define ARQ_GPW (ARQ_WV * ARQ_EPL / ARQ_GROUP)           /* 4 groups a wave-iteration */
#define ARQ_CG 8                                         /* groups a chunk */
#define ARQ_CE (ARQ_CG * ARQ_GROUP)                      /* 512 elements a chunk */
#define ARQ_ITERS (ARQ_CE / (ARQ_WV * ARQ_EPL))          /* 2 iterations to cover a chunk */
#define ARQ_NWORD (ARQ_ITERS * ARQ_EPL * ARQ_BITS / 32)  /* 3 dwords a lane holds for a chunk */
#define ARQ_CBYTES (ARQ_CE * ARQ_BITS / 8)               /* 384 wire bytes a chunk */
#define ARQ_QMAX ((1 << (ARQ_BITS - 1)) - 1)
#define ARQ_QMIN (-(1 << (ARQ_BITS - 1)))
#define ARQ_MASK ((1u << ARQ_BITS) - 1u)

// `lo ? (v + o) : (o - v)` written as `o + (lo ? v : -v)`: the sign flip is one XOR with a mask
// uniform over the stage, removing the select. Bit-identical, since IEEE negation is exact.
template <int M>
__device__ __forceinline__ void arq_xstage(float* v, int lig) {
    const unsigned int sm = (lig & M) ? 0x80000000u : 0u;
#pragma unroll
    for (int i = 0; i < ARQ_EPL; ++i) {
        const float o = r3dh_xor_lane<M>(v[i]);
        v[i] = __int_as_float(__float_as_int(v[i]) ^ sm) + o;
    }
}

// Orthonormal Walsh-Hadamard over one group; its own inverse, so this also undoes it.
__device__ __forceinline__ void arq_wht(float* v, int lig) {
    static_assert(ARQ_LPG == 8, "the cross-lane stages are unrolled for a group of 8 lanes");
#pragma unroll
    for (int h = 1; h < ARQ_EPL; h <<= 1)
#pragma unroll
        for (int i = 0; i < ARQ_EPL; ++i)
            if ((i & h) == 0) { const float a = v[i], c = v[i ^ h]; v[i] = a + c; v[i ^ h] = a - c; }
    arq_xstage<1>(v, lig);
    arq_xstage<2>(v, lig);
    arq_xstage<4>(v, lig);
    const float nrm = rsqrtf((float)ARQ_GROUP);
#pragma unroll
    for (int i = 0; i < ARQ_EPL; ++i) v[i] *= nrm;
}

__device__ __forceinline__ void arq_store_rel(unsigned int* p, unsigned int v) {
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ unsigned int arq_load_acq(const unsigned int* p) {
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// POST: a sandwich-norm junction (Gemma 3): the reduced sum is post-normed against `wp` before the
// residual add, `v = bf16(sum * s1 * (wp + wadd))` with s1 the sum's own rms, as rmsnorm_quant_i8's
// POST computes it. `x` still receives the reduced sum. Exact wire and a residual only.
//
// HI8: ar_rmsnorm_had_quant_i8g, pass two in norm_quant_row's rotated int8 form. The reduction and
// the norm are untouched, so `x`, the residual and `y` are ar_rmsnorm_quant_fp8's bytes. SUB 2
// (with HI8) is IQ8R's 256-wide scale group, as norm_quant_row's; `nkb` then counts groups.
template <bool WF32, bool RES, uint32_t THR, int WIRE, bool POST = false, bool HI8 = false,
          uint32_t SUB = 1>
__global__ __launch_bounds__(THR) void ar_rmsnorm_quant_fp8_kernel(
    uint16_t* __restrict__ x, uint16_t* __restrict__ res, const void* __restrict__ w,
    const void* __restrict__ wp,
    uint16_t* __restrict__ y, uint8_t* __restrict__ q, float* __restrict__ s,
    int4* peer_base, const int4* my_base, unsigned int* peer_flags, unsigned int* my_flags,
    unsigned int* seq_ctrs, char* loc_pack, long loc_scale_off, int M, uint32_t n, uint32_t nkb,
    float eps, float wadd, uint32_t r_ld, uint32_t y_ld, uint32_t q_ld, uint32_t s_ld,
    int slot_stride16, int drain, int acq, unsigned int nbw) {
    __shared__ float lds[THR / kWave];
    __shared__ unsigned int s_seq, s_slot;
    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x;
    /* Integer arithmetic only, so both ranks land on the same split. */
    const int r0 = (int)(((long)b * M) / nb), r1 = (int)(((long)(b + 1) * M) / nb);
    /* Chunks per row and this block's window into the global chunk numbering, derived identically
     * on both ranks from (M, nb, n). */
    const int cpr = WIRE ? (int)(n / ARQ_CE) : 0;
    const int c00 = r0 * cpr, cpb = (r1 - r0) * cpr;
    const uint32_t lane = tid & (ARQ_WV - 1), wave = tid / ARQ_WV;
    const int lig = (int)(lane & (ARQ_LPG - 1)), gw = (int)(lane / ARQ_LPG);

    r3dh_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);   /* device-resident, replay-safe */
    const unsigned int sq = s_seq;
    int4* const ps = peer_base + (size_t)s_slot * slot_stride16;
    const int4* const ms = my_base + (size_t)s_slot * slot_stride16;
    /* The slot is split as in the standalone compressed all-reduce: packed symbols from the base,
     * bf16 group scales from half way up. Group indices are global over the [M][n] message. */
    char* const p_pay = (char*)ps;
    const char* const m_pay = (const char*)ms;
    unsigned short* const p_sc =
        (unsigned short*)((char*)ps + (size_t)(slot_stride16 >> 1) * 16);
    const unsigned short* const m_sc =
        (const unsigned short*)((const char*)ms + (size_t)(slot_stride16 >> 1) * 16);
    /* This rank's own packed half, laid out like the peer slot (symbols from the base, scales from
     * `loc_scale_off`) and indexed by global chunk and group, so blocks never overlap. */
    unsigned int* const Lpk = (unsigned int*)loc_pack;
    float* const Lsc = (float*)(loc_pack + loc_scale_off);

    unsigned int hck = 0u;   // the push check (r3dh_ar_seq.h)
    if constexpr (WIRE == 0) {
        /* Push my rows into the peer's slot. `x` is a tight [M][n] of bf16 (the launcher refuses a
         * pitched one), so a row range is a 16B-word range. */
        const int wpr = (int)(n >> 3);
        const int wend = r1 * wpr;
        const int4* const in4 = (const int4*)x;
        for (int k = r0 * wpr + (int)tid; k < wend; k += (int)THR) {
            const int4 v = in4[k];
            ps[k] = v;
            hck += r3dh_archk_u4(v, 4u * (unsigned)k);
        }
    } else {
        /* Rotate, amax, quantise and pack straight into the peer's slot. A wave owns whole chunks,
         * so every lane emits ARQ_NWORD dwords per chunk and the flush is lane-uniform. No group is
         * partial (n is whole chunks, a block owns whole rows), so the standalone kernel's `live`
         * guard is unnecessary and every cross-lane stage is fully active. */
        for (int ci = (int)wave; ci < cpb; ci += (int)(THR / ARQ_WV)) {
            const int c = c00 + ci;
            unsigned int acc[ARQ_NWORD];
#pragma unroll
            for (int wi = 0; wi < ARQ_NWORD; ++wi) acc[wi] = 0u;
#pragma unroll
            for (int t = 0; t < ARQ_ITERS; ++t) {
                const int g = c * ARQ_CG + t * ARQ_GPW + gw;
                const long off = (long)g * ARQ_GROUP + (long)lig * ARQ_EPL;
                float v[ARQ_EPL];
#pragma unroll
                for (int i = 0; i < ARQ_EPL; ++i) v[i] = bf2f(x[off + i]);
                arq_wht(v, lig);
                float a = 0.0f;
#pragma unroll
                for (int i = 0; i < ARQ_EPL; ++i) a = fmaxf(a, fabsf(v[i]));
                a = fmaxf(a, r3dh_xor_lane<1>(a));
                a = fmaxf(a, r3dh_xor_lane<2>(a));
                a = fmaxf(a, r3dh_xor_lane<4>(a));
                float sc = (a > 0.0f) ? bf2f(f2bf(a * (1.0f / (float)ARQ_QMAX))) : 1.0f;
                if (!(sc > 0.0f)) sc = 1.0f;
                if (lig == 0) {
                    const unsigned short sc16 = (unsigned short)(__float_as_uint(sc) >> 16);
                    p_sc[g] = sc16;
                    Lsc[g] = sc;
                    hck += r3dh_archk_mix(sc16, R3DH_ARCHK_U16 + (unsigned)g);
                }
                const float inv = 1.0f / sc;
#pragma unroll
                for (int i = 0; i < ARQ_EPL; ++i) {
                    const unsigned int sym = (unsigned int)(
                        min(max((int)rintf(v[i] * inv), ARQ_QMIN), ARQ_QMAX) - ARQ_QMIN);
                    const int bit = (t * ARQ_EPL + i) * ARQ_BITS, wi = bit >> 5, bo = bit & 31;
                    acc[wi] |= sym << bo;
                    if (bo + ARQ_BITS > 32) acc[wi + 1] |= sym >> (32 - bo);
                }
            }
            /* Flush lane-contiguously, widest region first, so each is one coalesced store. */
            char* const pb = p_pay + (size_t)c * ARQ_CBYTES;
            const unsigned int cd = (unsigned)c * (ARQ_CBYTES / 4);   // the chunk's first dword
#pragma unroll
            for (int w4 = 0; w4 + 4 <= ARQ_NWORD; w4 += 4) {
                *(uint4*)(pb + w4 * 4 * ARQ_WV + lane * 16) =
                    make_uint4(acc[w4], acc[w4 + 1], acc[w4 + 2], acc[w4 + 3]);
                hck += r3dh_archk_u4(make_uint4(acc[w4], acc[w4 + 1], acc[w4 + 2], acc[w4 + 3]),
                                    cd + (unsigned)(w4 * ARQ_WV) + lane * 4u);
            }
            if constexpr (ARQ_NWORD % 4 >= 2) {
                *(uint2*)(pb + (ARQ_NWORD & ~3) * 4 * ARQ_WV + lane * 8) =
                    make_uint2(acc[ARQ_NWORD & ~3], acc[(ARQ_NWORD & ~3) + 1]);
                const unsigned int e = cd + (unsigned)((ARQ_NWORD & ~3) * ARQ_WV) + lane * 2u;
                hck += r3dh_archk_mix(acc[ARQ_NWORD & ~3], e) +
                       r3dh_archk_mix(acc[(ARQ_NWORD & ~3) + 1], e + 1u);
            }
            if constexpr (ARQ_NWORD % 2 == 1) {
                *(unsigned int*)(pb + (ARQ_NWORD - 1) * 4 * ARQ_WV + lane * 4) =
                    acc[ARQ_NWORD - 1];
                hck += r3dh_archk_mix(acc[ARQ_NWORD - 1],
                                     cd + (unsigned)((ARQ_NWORD - 1) * ARQ_WV) + lane);
            }
#pragma unroll
            for (int wi = 0; wi < ARQ_NWORD; ++wi)
                Lpk[((size_t)c * ARQ_NWORD + wi) * ARQ_WV + lane] = acc[wi];
        }
    }
    r3dh_archk_put(hck, peer_flags, nbw, s_slot, (unsigned)b, sq);
    /* The drain modes are r3dh_ar_oneshot_2rank_exact's, selected by the same variant table. */
    if (drain == 1) __threadfence_system();
    else if (drain == 3) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");  // pre-gfx12 store wait
    __syncthreads();
    if (tid == 0) {
        if (drain == 2) __threadfence_system();
        arq_store_rel(&peer_flags[b], sq);
        unsigned long long z = 0;
        /* A handshake that cannot complete is a lockstep violation; trap rather than sum a slot the
         * peer never filled. */
        while (r3dh_ar_seq_behind(arq_load_acq(&my_flags[b]), sq)) {
            if (++z > R3DH_ARQ_SPIN_MAX) __builtin_trap();
        }
    }
    __syncthreads();
    if (acq) __threadfence_system();
    r3dh_archk_wait(my_flags, nbw, s_slot, (unsigned)b, sq, [&](unsigned int& h) {
        if constexpr (WIRE == 0) {
            const int wpr = (int)(n >> 3);
            const int4* const m4 = (const int4*)ms;
            for (int k = r0 * wpr + (int)tid; k < r1 * wpr; k += (int)THR)
                h += r3dh_archk_u4(m4[k], 4u * (unsigned)k);
        } else {
            for (int ci = (int)wave; ci < cpb; ci += (int)(THR / ARQ_WV)) {
                const int c = c00 + ci;
                const char* const pb = m_pay + (size_t)c * ARQ_CBYTES;
                const unsigned int cd = (unsigned)c * (ARQ_CBYTES / 4);
#pragma unroll
                for (int w4 = 0; w4 + 4 <= ARQ_NWORD; w4 += 4)
                    h += r3dh_archk_u4(*(const uint4*)(pb + w4 * 4 * ARQ_WV + lane * 16),
                                      cd + (unsigned)(w4 * ARQ_WV) + lane * 4u);
                if constexpr (ARQ_NWORD % 4 >= 2) {
                    const uint2 u = *(const uint2*)(pb + (ARQ_NWORD & ~3) * 4 * ARQ_WV + lane * 8);
                    const unsigned int e = cd + (unsigned)((ARQ_NWORD & ~3) * ARQ_WV) + lane * 2u;
                    h += r3dh_archk_mix(u.x, e) + r3dh_archk_mix(u.y, e + 1u);
                }
                if constexpr (ARQ_NWORD % 2 == 1)
                    h += r3dh_archk_mix(*(const unsigned int*)(pb + (ARQ_NWORD - 1) * 4 * ARQ_WV + lane * 4),
                                       cd + (unsigned)((ARQ_NWORD - 1) * ARQ_WV) + lane);
#pragma unroll
                for (int t = 0; t < ARQ_ITERS; ++t) {
                    const int g = c * ARQ_CG + t * ARQ_GPW + gw;
                    if (lig == 0) h += r3dh_archk_mix(m_sc[g], R3DH_ARCHK_U16 + (unsigned)g);
                }
            }
        }
    });

    if constexpr (WIRE == 6) {
        /* Reduce: unpack both halves of every chunk this block owns, add in fp32, inverse-rotate,
         * and store the bf16 sum into `x`, as the standalone compressed all-reduce does. */
        for (int ci = (int)wave; ci < cpb; ci += (int)(THR / ARQ_WV)) {
            const int c = c00 + ci;
            const char* const pb = m_pay + (size_t)c * ARQ_CBYTES;
            unsigned int pac[ARQ_NWORD], lac[ARQ_NWORD];
#pragma unroll
            for (int w4 = 0; w4 + 4 <= ARQ_NWORD; w4 += 4) {
                const uint4 pq = *(const uint4*)(pb + w4 * 4 * ARQ_WV + lane * 16);
                pac[w4] = pq.x; pac[w4 + 1] = pq.y; pac[w4 + 2] = pq.z; pac[w4 + 3] = pq.w;
            }
            if constexpr (ARQ_NWORD % 4 >= 2) {
                const uint2 pu = *(const uint2*)(pb + (ARQ_NWORD & ~3) * 4 * ARQ_WV + lane * 8);
                pac[ARQ_NWORD & ~3] = pu.x; pac[(ARQ_NWORD & ~3) + 1] = pu.y;
            }
            if constexpr (ARQ_NWORD % 2 == 1)
                pac[ARQ_NWORD - 1] =
                    *(const unsigned int*)(pb + (ARQ_NWORD - 1) * 4 * ARQ_WV + lane * 4);
#pragma unroll
            for (int wi = 0; wi < ARQ_NWORD; ++wi)
                lac[wi] = Lpk[((size_t)c * ARQ_NWORD + wi) * ARQ_WV + lane];
#pragma unroll
            for (int t = 0; t < ARQ_ITERS; ++t) {
                const int gl = t * ARQ_GPW + gw;
                const int g = c * ARQ_CG + gl;
                const float psc = __uint_as_float((unsigned int)m_sc[g] << 16);
                const float lsc = Lsc[g];
                float v[ARQ_EPL];
#pragma unroll
                for (int i = 0; i < ARQ_EPL; ++i) {
                    const int bit = (t * ARQ_EPL + i) * ARQ_BITS, wi = bit >> 5, bo = bit & 31;
                    unsigned int psy = pac[wi] >> bo, lsy = lac[wi] >> bo;
                    if (bo + ARQ_BITS > 32) {
                        psy |= pac[wi + 1] << (32 - bo);
                        lsy |= lac[wi + 1] << (32 - bo);
                    }
                    /* The two ranks add the pair in opposite order; fp32 add commutes exactly, so
                     * they agree bit for bit as long as neither product is contracted into an FMA
                     * (libhalo/CMakeLists.txt passes -ffp-contract=off for this). */
                    v[i] = (float)((int)(psy & ARQ_MASK) + ARQ_QMIN) * psc
                         + (float)((int)(lsy & ARQ_MASK) + ARQ_QMIN) * lsc;
                }
                arq_wht(v, lig);
                const long off = (long)g * ARQ_GROUP + (long)lig * ARQ_EPL;
#pragma unroll
                for (int i = 0; i < ARQ_EPL; ++i) x[off + i] = f2bf(v[i]);
            }
        }
        /* Pass two reads all of `x`'s row; each wave wrote only its own chunks. */
        __syncthreads();
    }

    /* WIRE == 0: the peer's rows are now in this rank's scratch, in x's [M][n] layout. */
    const uint16_t* __restrict__ P = (const uint16_t*)ms;

    for (int row = r0; row < r1; ++row) {
        uint16_t* __restrict__ xr = x + (size_t)row * n;
        const uint16_t* __restrict__ pr = P + (size_t)row * n;
        uint16_t* __restrict__ rr = RES ? res + (size_t)row * r_ld : nullptr;
        const uint16_t* __restrict__ nr = RES ? rr : xr;

        (void)pr;
        float ss = 0.0f;
        if constexpr (POST && WIRE == 0 && RES) {
            /* Pass one reduces and takes the sum's sum of squares; pass two post-norms it, adds it
             * into the stream and takes the stream's. Each thread reads back only its own columns. */
            float s1s = 0.0f;
            for (uint32_t i = tid; i < n; i += THR) {
                const uint16_t a = f2bf(bf2f(xr[i]) + bf2f(pr[i]));
                xr[i] = a;
                const float av = bf2f(a);
                s1s += av * av;
            }
            const float s1 = rsqrtf(block_sum<THR / kWave>(s1s, lds) / (float)n + eps);
            __syncthreads();   // lds is reused by the second sum
            for (uint32_t i = tid; i < n; i += THR) {
                const float g = WF32 ? ((const float*)wp)[i] : bf2f(((const uint16_t*)wp)[i]);
                const uint16_t pv = f2bf(bf2f(xr[i]) * s1 * (g + wadd));
                const uint16_t h = f2bf(bf2f(rr[i]) + bf2f(pv));
                rr[i] = h;
                const float v = bf2f(h);
                ss += v * v;
            }
        } else
        for (uint32_t i = tid; i < n; i += THR) {
            /* The exact wire reduces here, in the norm's first pass; the compressed one already
             * reduced into `x`. */
            uint16_t a;
            if constexpr (WIRE == 0) { a = f2bf(bf2f(xr[i]) + bf2f(pr[i])); xr[i] = a; }
            else                     { a = xr[i]; }
            float v;
            if (RES) { const uint16_t h = f2bf(bf2f(rr[i]) + bf2f(a)); rr[i] = h; v = bf2f(h); }
            else     { v = bf2f(a); }
            ss += v * v;
        }
        /* block_sum's barrier is also what publishes pass one's stores to pass two's reads. */
        const float rs = rsqrtf(block_sum<THR / kWave>(ss, lds) / (float)n + eps);
        norm_quant_row<WF32, THR, HI8, SUB>(nr, w, y ? y + (size_t)row * y_ld : nullptr,
                                            q + (size_t)row * q_ld, s, (size_t)row * s_ld, n, nkb,
                                            rs, wadd);
        /* lds is reused by this block's next row; without the barrier a thread still reading it
         * would race the next row's write. */
        __syncthreads();
    }
}

}  // namespace


// The fused all-reduce. The IPC arguments are r3dh_ar_oneshot_2rank_exact's (double-buffered
// scratch, per-block flags, device-resident sequence counters); the rest are r3dh_rmsnorm_quant_fp8's,
// except:
//
//   * `x` has no pitch: it is also the all-reduce message, pushed as a range of 16B words, and a
//     pitch would make the ranks disagree about a block's bytes.
//   * `nblocks` is clamped to M, since a block owns whole rows.
//
// `res` behaves as in r3dh_rmsnorm_quant_fp8. Returns 0, or a negative code for an unserved shape.
extern "C" int r3dh_ar_rmsnorm_quant_fp8_chunk_elems(void) { return ARQ_CE; }

// `hi8` is the rotated int8 form (ar_rmsnorm_had_quant_i8g): `q` is int8, n % 128 == 0, and there
// is no post-norm.
static int ar_rmsnorm_quant_launch(long peer_scratch, long my_scratch, long peer_flags,
                                   long my_flags, long seq_ctrs, long slot_stride16,
                                   long x, long res, long w, long y, long q, long s,
                                   int M, int n, float eps, float wadd, int w_f32,
                                   int r_ld, int y_ld, int q_ld, int s_ld, long stream,
                                   int nblocks, int nthreads, int drain, int acq, int wire,
                                   long loc_pack, long loc_scale_off, long wp, bool hi8,
                                   bool wide = false) {
    if (!x || !w || !q || !s) return -1;
    if (wp && (!res || wire != 0)) return -10;   // a post-norm needs the stream and the exact wire
    if (hi8 && wp) return -11;
    if (hi8 && (n % (int)kGroup)) return -12;
    if (wide && (!hi8 || n % (2 * (int)kGroup))) return -12;
    if (!peer_scratch || !my_scratch || !peer_flags || !my_flags || !seq_ctrs) return -1;
    if (M <= 0 || n <= 0) return -2;
    // n % 8: n bf16 is a whole number of 16B words (see the push), which also gives every lane its
    // four columns (see norm_quant_row).
    if (n % 8) return -5;
    if (wire != 0 && wire != 6) return -7;
    // A chunk may not straddle a row, or the ranks would disagree about a block's bytes.
    if (wire == 6 && (n % ARQ_CE)) return -8;
    if (wire == 6 && (!loc_pack || loc_scale_off <= 0)) return -9;
    if (!r_ld) r_ld = n;
    if (!y_ld) y_ld = n;
    if (!q_ld) q_ld = n;
    const int grp = wide ? 2 * (int)kGroup : (int)kGroup;
    const int nkb = (n + grp - 1) / grp;
    if (!s_ld) s_ld = nkb;

    int nb = nblocks < 1 ? 1 : nblocks;
    if (nb > M) nb = M;
    const int nbw = r3dh_ar_max_blocks();       // the counter capacity; see r3dh_ar_seq.h
    if (nb > nbw) nb = nbw;
    // The width must be r3dh_act_threads', as for the standalone norm (it fixes the summation order).
    const int thr = nthreads ? nthreads : r3dh_act_threads(M, n);
    if (thr != 256 && thr != 512 && thr != 1024) return -6;
#define R3DH_ARQ_H(wf, rs, T, W, PO, H) R3DH_ARQ_HS(wf, rs, T, W, PO, H, 1u)
#define R3DH_ARQ_HS(wf, rs, T, W, PO, H, SUB)                                                    \
    hipLaunchKernelGGL((ar_rmsnorm_quant_fp8_kernel<wf, rs, T, W, PO, H, SUB>),                  \
                       dim3((uint32_t)nb), \
                       dim3(T), 0,                                                               \
                       (hipStream_t)stream, (uint16_t*)x, (uint16_t*)res, (const void*)w,        \
                       (const void*)wp,                                                          \
                       (uint16_t*)y, (uint8_t*)q, (float*)s, (int4*)peer_scratch,                \
                       (const int4*)my_scratch, (unsigned int*)peer_flags,                       \
                       (unsigned int*)my_flags, (unsigned int*)seq_ctrs, (char*)loc_pack,        \
                       (long)loc_scale_off, M, (uint32_t)n,                                      \
                       (uint32_t)nkb, eps, wadd, (uint32_t)r_ld, (uint32_t)y_ld, (uint32_t)q_ld, \
                       (uint32_t)s_ld, (int)slot_stride16, drain, acq, (unsigned)nbw)
#define R3DH_ARQ_P(wf, rs, T, W, PO) R3DH_ARQ_H(wf, rs, T, W, PO, false)
#define R3DH_ARQ_T(wf, rs, T, W)                                                                  \
    do { if (wide) R3DH_ARQ_HS(wf, rs, T, W, false, true, 2u);                                    \
         else if (hi8) R3DH_ARQ_H(wf, rs, T, W, false, true);                                     \
         else R3DH_ARQ_P(wf, rs, T, W, false); } while (0)
#define R3DH_ARQ_W(wf, rs, T)                                                                     \
    do { if (wire == 6) R3DH_ARQ_T(wf, rs, T, 6);                                                 \
         else if (rs && wp) R3DH_ARQ_P(wf, rs, T, 0, true);                                       \
         else R3DH_ARQ_T(wf, rs, T, 0); } while (0)
#define R3DH_ARQ(wf, rs)                                                                          \
    do { if (thr == 1024)     R3DH_ARQ_W(wf, rs, 1024);                                           \
         else if (thr == 512) R3DH_ARQ_W(wf, rs, 512);                                            \
         else                 R3DH_ARQ_W(wf, rs, 256); } while (0)
    if (w_f32) { if (res) R3DH_ARQ(true, true);  else R3DH_ARQ(true, false); }
    else       { if (res) R3DH_ARQ(false, true); else R3DH_ARQ(false, false); }
#undef R3DH_ARQ
#undef R3DH_ARQ_W
#undef R3DH_ARQ_T
#undef R3DH_ARQ_P
#undef R3DH_ARQ_H
#undef R3DH_ARQ_HS
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

extern "C" int r3dh_ar_rmsnorm_quant_fp8(long peer_scratch, long my_scratch, long peer_flags,
                                        long my_flags, long seq_ctrs, long slot_stride16,
                                        long x, long res, long w, long y, long q, long s,
                                        int M, int n, float eps, float wadd, int w_f32,
                                        int r_ld, int y_ld, int q_ld, int s_ld, long stream,
                                        int nblocks, int nthreads, int drain, int acq, int wire,
                                        long loc_pack, long loc_scale_off, long wp) {
    return ar_rmsnorm_quant_launch(peer_scratch, my_scratch, peer_flags, my_flags, seq_ctrs,
                                   slot_stride16, x, res, w, y, q, s, M, n, eps, wadd, w_f32,
                                   r_ld, y_ld, q_ld, s_ld, stream, nblocks, nthreads, drain, acq,
                                   wire, loc_pack, loc_scale_off, wp, false);
}

// The same with had_quant_act_i8g's quantiser on the norm's pass (no post-norm).
extern "C" int r3dh_ar_rmsnorm_had_quant_i8g(long peer_scratch, long my_scratch, long peer_flags,
                                            long my_flags, long seq_ctrs, long slot_stride16,
                                            long x, long res, long w, long y, long q, long s,
                                            int M, int n, float eps, float wadd, int w_f32,
                                            int r_ld, int y_ld, int q_ld, int s_ld, long stream,
                                            int nblocks, int nthreads, int drain, int acq,
                                            int wire, long loc_pack, long loc_scale_off,
                                            int group) {
    if (group != (int)kGroup && group != 2 * (int)kGroup) return -12;
    return ar_rmsnorm_quant_launch(peer_scratch, my_scratch, peer_flags, my_flags, seq_ctrs,
                                   slot_stride16, x, res, w, y, q, s, M, n, eps, wadd, w_f32,
                                   r_ld, y_ld, q_ld, s_ld, stream, nblocks, nthreads, drain, acq,
                                   wire, loc_pack, loc_scale_off, 0, true,
                                   group == 2 * (int)kGroup);
}

