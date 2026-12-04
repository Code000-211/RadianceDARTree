/* Drives windowed attn_paged entry points (r4d_attn_paged_window.hip or
 * halo_attn_paged_window.hip) through the SIMT emulator and checks every output element against a
 * port of libref's ref_attn_paged (same mask predicates, f64 accumulation). On libr4d, the
 * attn_paged_sink and attn_paged_ahead entries too. */
#include "emu_backend.h"
#include "attn_test_harness.h"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

using attn_test::Case;
using attn_test::Fn;
using attn_test::KvFmt;

static std::mt19937 rng(1234);

#if defined(RAD_EMU_BACKEND_HALO)
static constexpr KvFmt kQuantFmt = KvFmt::FP8;
#  define QTAG "fp8"
static Fn pick(int hd, int gqa, KvFmt kv, bool /*ahead*/) {
    const bool fp8 = kv == KvFmt::FP8;
#define P(H, G) if (hd == H && gqa == G) return fp8 ? halo_rad_attn_window_h##H##_gqa##G##_fp8 : halo_rad_attn_window_h##H##_gqa##G##_bf16;
    P(128, 1) P(128, 4) P(256, 1) P(256, 2) P(256, 4) P(256, 8) P(512, 1) P(512, 2) P(512, 4) P(512, 8)
#undef P
    return nullptr;
}
static Fn pick_sink(int, int, KvFmt) { return nullptr; }
#else
static constexpr KvFmt kQuantFmt = KvFmt::I8;
#  define QTAG "i8"
static Fn pick(int hd, int gqa, KvFmt kv, bool ahead) {
    const bool i8 = kv == KvFmt::I8;
    if (ahead) {
#define A(G) if (hd == 256 && gqa == G) return i8 ? r4d_rad_attn_window_ahead_h256_gqa##G##_i8 : r4d_rad_attn_window_ahead_h256_gqa##G##_bf16;
        A(1) A(2) A(4) A(8)
#undef A
        return nullptr;
    }
#define P(H, G) if (hd == H && gqa == G) return i8 ? r4d_rad_attn_window_h##H##_gqa##G##_i8 : r4d_rad_attn_window_h##H##_gqa##G##_bf16;
    P(128, 1) P(128, 4) P(256, 1) P(256, 2) P(256, 4) P(256, 8) P(512, 1) P(512, 2) P(512, 4) P(512, 8)
    P(512, 16)
#undef P
    return nullptr;
}
static Fn pick_sink(int hd, int gqa, KvFmt kv) {
    const bool i8 = kv == KvFmt::I8;
    if (hd == 128 && gqa == 8)
        return i8 ? r4d_rad_attn_window_sink_h128_gqa8_i8 : r4d_rad_attn_window_sink_h128_gqa8_bf16;
    if (hd == 128 && gqa == 16)
        return i8 ? r4d_rad_attn_window_sink_h128_gqa16_i8 : r4d_rad_attn_window_sink_h128_gqa16_bf16;
    return nullptr;
}
#endif

static int run_case(const Case& c) {
    Fn fn = c.sink ? pick_sink(c.hd, c.gqa, c.kv_fmt) : pick(c.hd, c.gqa, c.kv_fmt, c.ahead);
    return attn_test::run(c, fn, rng);
}

int main(int argc, char** argv) {
    const int64_t s128 = EMU_RAD(attn_window_h128_scratch)(nullptr);
    const int64_t s256 = EMU_RAD(attn_window_h256_scratch)(nullptr);
    const int64_t s512 = EMU_RAD(attn_window_h512_scratch)(nullptr);
    constexpr KvFmt B = KvFmt::BF16, Q = kQuantFmt;
    std::vector<Case> cases = {
        /* Unlimited-OCR's decoder: h128 MHA, the fused q|k|v plane read at its pitch */
        {"h128 gqa1 decode split", 128, 1, 1, B, true, false, false, 0, {1}, {700}, -1, 0, s128},
        {"h128 gqa1 swa w64 verify16", 128, 1, 1, B, true, false, false, 64, {16}, {1100}},
        {"h128 gqa1 noncausal full", 128, 1, 1, B, false, false, false, 0, {3}, {77}},
        {"wmma h128 gqa1 prefill 200 of 900", 128, 1, 1, B, true, false, false, 0, {200}, {900},
         -1, 0, 0, 0, 1},
        {"wmma h128 gqa1 q-pitch slice", 128, 1, 1, B, true, false, false, 0, {96}, {150}, -1,
         0, 0, 512, 1},
        {"wmma h128 gqa1 swa w1024 ragged", 128, 1, 1, B, true, true, false, 1024, {150, 70},
         {300, 70}, -1, 0, 0, 0, 1},
        /* LFM3: h128, 16 query heads over 4 KV heads; full layers and a 256-token sliding window.
         * Prefill and chunked prefill past the decode leg's band, ragged steps with decode rows, a
         * query whose window starts inside the context, quantized cache */
        {"h128 gqa4 kvh4 full verify17 split", 128, 4, 4, B, true, false, false, 0, {17}, {300}, -1, 262144, s128},
        {"h128 gqa4 kvh4 swa w256 ragged", 128, 4, 4, B, true, true, false, 256, {1, 5, 40}, {600, 77, 300}},
        {"h128 gqa4 kvh2 swa w256 " QTAG "+descale split", 128, 4, 2, Q, true, false, true, 256, {20}, {700}, -1, 4096, s128},
        {"h128 gqa4 kvh4 noncausal missing-block", 128, 4, 4, B, false, true, false, 0, {4, 2}, {37, 20}, 1},
        {"wmma h128 gqa4 kvh4 full prefill 200 of 900", 128, 4, 4, B, true, false, false, 0, {200}, {900},
         -1, 0, 0, 0, 1},
        {"wmma h128 gqa4 kvh4 swa w256 prefill 300 of 900", 128, 4, 4, B, true, false, false, 256, {300},
         {900}, -1, 0, 0, 0, 1},
        {"wmma h128 gqa4 kvh4 swa w256 ragged + decode rows", 128, 4, 4, B, true, true, false, 256,
         {150, 1, 70}, {500, 50, 70}, -1, 0, 0, 0, 1},
        {"wmma h128 gqa4 kvh2 swa w256 " QTAG "+descale", 128, 4, 2, Q, true, true, true, 256, {100, 90},
         {400, 90}, -1, 0, 0, 0, 1},
        /* Gemma 4 sliding: h256 gqa2, causal, windowed; a ragged mixed step */
        {"h256 gqa2 swa w64 ragged bf16", 256, 2, 2, B, true, true, false, 64, {1, 5, 40}, {200, 77, 140}},
        {"h256 gqa2 swa w64 ragged " QTAG "+descale", 256, 2, 2, Q, true, true, true, 64, {1, 5, 40}, {200, 77, 140}},
        /* the real window, a context past it, a verify-sized query */
        {"h256 gqa2 swa w1024 verify16", 256, 2, 1, B, true, false, false, 1024, {16}, {1100}},
        /* split-KV decode: one row a sequence, long context, scratch present */
        {"h256 gqa2 swa w1024 decode split", 256, 2, 2, B, true, true, false, 1024, {1, 1}, {1300, 40}, -1, 0, s256},
        /* Gemma 4 full: h512, causal, no window, at the three TP ratios */
        {"h512 gqa8 full ragged bf16", 512, 8, 1, B, true, true, false, 0, {2, 7}, {90, 33}},
        {"h512 gqa8 full decode split " QTAG, 512, 8, 1, Q, true, false, true, 0, {1}, {700}, -1, 4096, s512},
        {"h512 gqa4 full verify16 split", 512, 4, 1, B, true, false, false, 0, {16}, {300}, -1, 1024, s512},
        /* the serving case: max_ctx 262144 gives a decode step 64 splits, most of them empty */
        {"h512 gqa4 full decode, 64 splits, short ctx", 512, 4, 1, B, true, false, false, 0, {4}, {37}, -1, 262144, s512},
        {"h256 gqa2 swa w1024 verify, ragged, splits", 256, 2, 2, Q, true, true, true, 1024, {3, 5}, {20, 900}, -1, 262144, s256},
        {"h512 gqa2 full ragged", 512, 2, 2, B, true, true, false, 0, {3, 1, 9}, {50, 64, 9}},
#if !defined(RAD_EMU_BACKEND_HALO)
        /* Gemma 4 12B full at TP1: 16 q heads over its one kv head, one position a tile; the
         * assistant's full layer is the same geometry at one row a sequence */
        {"h512 gqa16 full ragged bf16", 512, 16, 1, B, true, true, false, 0, {3, 1, 9}, {50, 64, 9}},
        {"h512 gqa16 full decode split i8", 512, 16, 1, Q, true, false, true, 0, {1}, {700}, -1, 4096, s512},
        {"h512 gqa16 full verify16 split", 512, 16, 1, B, true, false, false, 0, {16}, {300}, -1, 1024, s512},
        {"h512 gqa16 full decode, 3 seqs, 64 splits", 512, 16, 1, B, true, true, false, 0, {1, 1, 1}, {40, 90, 300}, -1, 262144, s512},
        {"h512 gqa16 kvh2 noncausal missing-block", 512, 16, 2, B, false, true, false, 0, {4, 2}, {37, 20}, 1},
#endif
        /* the coverage the rows claim beyond Gemma: non-causal, two-sided window, a missing block */
        {"h256 gqa4 noncausal w20 missing-block", 256, 4, 1, B, false, true, false, 20, {6, 2}, {70, 30}, 2},
        {"h512 gqa1 noncausal full", 512, 1, 1, B, false, false, false, 0, {4}, {37}},
        {"h256 gqa8 causal q-pitch slice", 256, 8, 1, B, true, false, false, 0, {5}, {21}, -1, 0, 0, 512},
        /* no scratch where a split was wanted: falls back to the unsplit kernel */
        {"h256 gqa2 decode, split wanted, no scratch", 256, 2, 1, B, true, false, false, 0, {1}, {500}},
        /* Prefill-shaped: the WMMA kernel (a 64-row query, or longer) */
        {"wmma h512 gqa4 prefill 200 of 900", 512, 4, 1, B, true, false, false, 0, {200}, {900}, -1, 262144, s512, 0, 1},
        {"wmma h512 gqa8 prefill " QTAG "+descale", 512, 8, 1, Q, true, false, true, 0, {130}, {130}, -1, 0, 0, 0, 1},
        {"wmma h512 gqa2 kvh2 ragged + decode rows", 512, 2, 2, B, true, true, false, 0, {150, 1, 70}, {300, 50, 70}, -1, 0, 0, 0, 1},
        {"wmma h512 gqa1 noncausal", 512, 1, 1, B, false, false, false, 0, {64}, {100}, -1, 0, 0, 0, 1},
#if !defined(RAD_EMU_BACKEND_HALO)
        {"wmma h512 gqa16 prefill 200 of 900", 512, 16, 1, B, true, false, false, 0, {200}, {900}, -1, 262144, s512, 0, 1},
        {"wmma h512 gqa16 ragged + decode rows i8+descale", 512, 16, 1, Q, true, true, true, 0, {150, 1, 70}, {300, 50, 70}, -1, 0, 0, 0, 1},
#endif
        {"wmma h256 gqa2 swa w1024 prefill 300 of 1500", 256, 2, 2, B, true, false, false, 1024, {300}, {1500}, -1, 0, 0, 0, 1},
        {"wmma h256 gqa2 swa w64 ragged " QTAG "+descale", 256, 2, 2, Q, true, true, true, 64, {100, 90}, {250, 90}, -1, 0, 0, 0, 1},
        {"wmma h256 gqa4 noncausal w20 missing-block", 256, 4, 1, B, false, true, false, 20, {80, 70}, {200, 70}, 3, 0, 0, 0, 1},
        {"wmma h256 gqa8 causal q-pitch slice", 256, 8, 1, B, true, false, false, 0, {64}, {64}, -1, 0, 0, 512, 1},
        {"wmma h256 gqa1 causal w5 " QTAG, 256, 1, 1, Q, true, false, false, 5, {96}, {150}, -1, 0, 0, 0, 1},
#if !defined(RAD_EMU_BACKEND_HALO)
        /* Gemma 4's picture runs, read again non-causally up to the run's end: 280 rows after a short
         * prefix, after one the window cuts, q at the fused plane's pitch, a run's tail after a prefix hit */
        {"wmma h256 gqa2 picture 280 of 300", 256, 2, 2, B, false, false, false, 1024, {280}, {300}, -1, 0, 0, 0, 1},
        {"wmma h256 gqa2 picture 280 of 1500 i8", 256, 2, 2, Q, false, false, true, 1024, {280}, {1500}, -1, 0, 0, 0, 1},
        {"wmma h256 gqa2 picture q-pitch slice", 256, 2, 2, B, false, false, false, 1024, {96}, {120}, -1, 0, 0, 512, 1},
        {"h256 gqa2 picture tail split", 256, 2, 2, B, false, false, false, 1024, {10}, {1300}, -1, 0, s256, 0, 0},
        /* a picture longer than the window, whose rows read every later key (attn_paged_ahead): the
         * window is 20 here, the rows 70 to 100, and the scalar, split and WMMA kernels all take it */
        {"h256 gqa2 ahead w20 verify-like", 256, 2, 2, B, false, false, false, 20, {6}, {70}, -1, 0, 0, 0, 0, true},
        {"h256 gqa2 ahead w20 ragged i8", 256, 2, 2, Q, false, true, true, 20, {3, 1, 9}, {50, 64, 40}, -1, 0, 0, 0, 0, true},
        {"h256 gqa1 ahead w5 missing-block", 256, 1, 1, B, false, true, false, 5, {4, 2}, {37, 20}, 1, 0, 0, 0, 0, true},
        {"h256 gqa4 ahead w20 split", 256, 4, 1, B, false, false, false, 20, {5}, {300}, -1, 4096, s256, 0, 0, true},
        {"wmma h256 gqa2 ahead w20 picture 100 of 100", 256, 2, 2, B, false, false, false, 20, {100}, {100}, -1, 0, 0, 0, 1, true},
        {"wmma h256 gqa2 ahead w20 picture 90 of 300 i8", 256, 2, 2, Q, false, false, true, 20, {90}, {300}, -1, 0, 0, 0, 1, true},
        /* the int8 cache (kv_store_i8's slots) at Gemma 4 26B-A4B's two geometries: decode with the
         * split, a ragged verify, prefill on the WMMA kernel with a missing block, the sliding
         * window, a picture's non-causal rows and the open-ended window */
        {"h512 gqa8 i8 decode split", 512, 8, 1, Q, true, false, false, 0, {1}, {700}, -1, 4096, s512, 0, -1, false},
        {"h512 gqa8 i8 verify ragged", 512, 8, 1, Q, true, true, false, 0, {16, 3}, {300, 70}, -1, 0, 0, 0, 0, false},
        {"wmma h512 gqa8 i8 prefill 130", 512, 8, 1, Q, true, false, false, 0, {130}, {130}, -1, 0, 0, 0, 1, false},
        {"wmma h512 gqa8 i8 ragged missing-block", 512, 8, 1, Q, true, true, false, 0, {200, 70}, {900, 70}, 3, 0, 0, 0, 1, false},
        {"h256 gqa2 i8 swa w64 ragged", 256, 2, 2, Q, true, true, false, 64, {1, 5, 40}, {200, 77, 140}, -1, 0, 0, 0, -1, false},
        {"h256 gqa2 i8 decode split", 256, 2, 2, Q, true, false, false, 1024, {1}, {1300}, -1, 4096, s256, 0, -1, false},
        {"wmma h256 gqa2 i8 swa w1024 prefill 300 of 1500", 256, 2, 2, Q, true, false, false, 1024, {300}, {1500}, -1, 0, 0, 0, 1, false},
        {"wmma h256 gqa2 i8 picture 280 of 1500", 256, 2, 2, Q, false, false, false, 1024, {280}, {1500}, -1, 0, 0, 0, 1, false},
        {"h256 gqa2 i8 ahead w20 ragged", 256, 2, 2, Q, false, true, false, 20, {3, 1, 9}, {50, 64, 40}, -1, 0, 0, 0, 0, true},
        {"wmma h256 gqa2 i8 ahead w20 picture 90 of 300", 256, 2, 2, Q, false, false, false, 20, {90}, {300}, -1, 0, 0, 0, 1, true},
        /* LiLiCorr's drafter (attn_paged_sink): 32 query heads over 2 KV heads at h128 (16 over 1 at
         * TP 2), a block of 8 non-causal rows past the context, a 1024-token window; one sequence
         * and a batch, unsplit and split, a bf16 and an int8 cache, and a prefill-shaped launch
         * that takes the WMMA kernel (with and without int8 descales) */
        {"sink h128 gqa16 kvh2 block8 w1024", 128, 16, 2, B, false, false, false, 1024, {8}, {1500},
         -1, 0, 0, 0, -1, false, true},
        {"sink h128 gqa16 kvh1 block8 x3 split", 128, 16, 1, B, false, true, false, 1024, {8, 8, 8},
         {900, 40, 2100}, -1, 262144, s128, 0, -1, false, true},
        {"sink h128 gqa16 kvh2 i8+descale split", 128, 16, 2, Q, false, false, true, 1024, {8}, {1300},
         -1, 262144, s128, 0, -1, false, true},
        {"sink h128 gqa16 prefill-shaped takes WMMA", 128, 16, 1, B, false, false, false, 1024, {96},
         {400}, -1, 0, 0, 0, 1, false, true},
        {"sink h128 gqa16 missing-block", 128, 16, 1, B, false, false, false, 1024, {8}, {70}, 1,
         0, 0, 0, -1, false, true},
        /* and at TP 4, 8 query heads over the rank's replicated KV head */
        {"sink h128 gqa8 kvh1 block8 w1024", 128, 8, 1, B, false, false, false, 1024, {8}, {1500},
         -1, 0, 0, 0, -1, false, true},
        {"sink h128 gqa8 kvh1 block8 x3 split", 128, 8, 1, B, false, true, false, 1024, {8, 8, 8},
         {900, 40, 2100}, -1, 262144, s128, 0, -1, false, true},
        {"sink h128 gqa8 kvh1 i8+descale split", 128, 8, 1, Q, false, false, true, 1024, {8}, {1300},
         -1, 262144, s128, 0, -1, false, true},
        {"sink h128 gqa8 prefill-shaped takes WMMA", 128, 8, 1, B, false, false, false, 1024, {96},
         {400}, -1, 0, 0, 0, 1, false, true},
        {"sink h128 gqa8 prefill-shaped WMMA i8+descale", 128, 8, 1, Q, false, false, true, 1024,
         {96}, {400}, -1, 0, 0, 0, 1, false, true},
        {"sink h128 gqa16 prefill-shaped WMMA i8+descale", 128, 16, 1, Q, false, false, true, 1024,
         {96}, {400}, -1, 0, 0, 0, 1, false, true},
        /* Recursive Flint (arch/flint): 32 query heads over 4 KV heads at h128 (gqa 8 at TP 1 and
         * 2), causal, a sink on every layer; the sliding layers' 513-token window and the full
         * layers' none. Prefill on the WMMA kernel, ragged with decode rows beside it and with a
         * missing block, and decode on the scalar kernel's split, at both caches. */
        {"sink h128 gqa8 kvh4 causal w513 prefill 300 of 1200", 128, 8, 4, B, true, false, false,
         513, {300}, {1200}, -1, 0, 0, 0, 1, false, true},
        {"sink h128 gqa8 kvh4 causal w513 prefill 300 of 1200 i8", 128, 8, 4, Q, true, false, false,
         513, {300}, {1200}, -1, 0, 0, 0, 1, false, true},
        {"sink h128 gqa8 kvh2 causal full prefill 200 of 900 i8", 128, 8, 2, Q, true, false, false,
         0, {200}, {900}, -1, 0, 0, 0, 1, false, true},
        {"sink h128 gqa8 kvh2 causal full ragged + decode rows", 128, 8, 2, B, true, true, false,
         0, {150, 1, 70}, {300, 50, 70}, -1, 0, 0, 0, 1, false, true},
        {"sink h128 gqa8 kvh2 causal w513 ragged missing-block i8", 128, 8, 2, Q, true, true, false,
         513, {130, 70}, {700, 70}, 3, 0, 0, 0, 1, false, true},
        {"sink h128 gqa8 kvh4 causal w513 decode split i8", 128, 8, 4, Q, true, true, false, 513,
         {1, 1}, {1300, 40}, -1, 262144, s128, 0, -1, false, true},
        {"sink h128 gqa8 kvh4 causal full decode split", 128, 8, 4, B, true, true, false, 0,
         {1, 1}, {1300, 40}, -1, 262144, s128, 0, -1, false, true},
#endif
        /* and what must stay scalar: a verify batch, many sequences, a few rows each */
        {"scalar: 8 x verify16, ragged", 512, 4, 1, B, true, true, false, 0, {16, 16, 16, 16, 16, 16, 16, 16},
         {40, 50, 60, 70, 80, 90, 100, 110}, -1, 262144, s512, 0, 0},
    };
    if (argc > 1 && std::string(argv[1]) == "sweep") {
        const int n = argc > 2 ? std::atoi(argv[2]) : 200;
        int fails = 0, splits = 0, wmmas = 0;
        const int hds[2] = {256, 512}, gqas[4] = {1, 2, 4, 8};
        for (int it = 0; it < n; ++it) {
            Case c;
            c.hd = hds[rng() % 2]; c.gqa = gqas[rng() % 4]; c.kvh = 1 + rng() % 3;
            c.kv_fmt = (rng() % 2) ? Q : B;
            c.causal = rng() % 4 != 0; c.ragged = rng() % 2; c.descale = rng() % 2;
            c.window = rng() % 3 == 0 ? 0 : 1 + rng() % 200;
            const int ns = 1 + rng() % 4;
            const bool pre = rng() % 3 == 0;         /* prefill-shaped: the WMMA kernel */
            const int qspan = pre ? 160 : 40, qmin = pre ? 64 : 1;
            const int ql = qmin + rng() % qspan;
            for (int s = 0; s < ns; ++s) {
                int q = c.ragged ? (int)(rng() % 3 == 0 ? 0 : qmin + rng() % qspan) : ql;
                if (c.ragged && s == 0 && q == 0) q = 1;
                c.qlen.push_back(q);
                c.ctx.push_back(q + (int)(rng() % 400));
            }
            if (rng() % 2) c.scratch = c.hd == 256 ? s256 : s512;
            if (rng() % 2) c.max_ctx = 512;
            if (rng() % 5 == 0) c.missing_block = (int)(rng() % ((c.ctx[0] + 15) / 16));
            c.name = "sweep " + std::to_string(it) + " h" + std::to_string(c.hd) + " g" + std::to_string(c.gqa) +
                     " kvh" + std::to_string(c.kvh) + (c.kv_fmt == Q ? " " QTAG : " bf16") + (c.causal ? " c" : " nc") +
                     " w" + std::to_string(c.window) + (c.ragged ? " rag" : "");
            const int g0 = emu_grids;
            fails += run_case(c);
            splits += emu_grids - g0 > 1;
            wmmas += emu_last_block == 512;
        }
        std::printf("sweep: %d cases, %d took the split path, %d the WMMA kernel, %d failure(s)\n", n, splits,
                    wmmas, fails);
        return fails ? 1 : 0;
    }
    /* [--shard k/n] [name filter]: --shard runs every n-th case from the k-th, so ctest can split
     * the run into parallel entries. */
    int shard = 0, shards = 1;
    const char* filter = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--shard" && i + 1 < argc) {
            if (std::sscanf(argv[++i], "%d/%d", &shard, &shards) != 2 || shards < 1 || shard < 0 ||
                shard >= shards) {
                std::fprintf(stderr, "--shard takes k/n with 0 <= k < n\n");
                return 2;
            }
        } else {
            filter = argv[i];
        }
    }
    int fails = 0;
    for (size_t i = 0; i < cases.size(); ++i) {
        const Case& c = cases[i];
        if ((int)(i % (size_t)shards) != shard) continue;
        if (filter && c.name.find(filter) == std::string::npos) continue;
        fails += run_case(c);
    }
    std::printf("%d failure(s)\n", fails);
    return fails ? 1 : 0;
}
