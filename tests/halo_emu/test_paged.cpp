/* tests/halo_emu: libhalo's paged attention rows (attn_paged: the decode and prefill bodies,
 * halo_attn_decode_h256_gqa6.hip and halo_attn_prefill_h256_gqa6.hip, through every unit that owns a
 * geometry) on the host SIMT emulator, against attn_test_harness.h's port of libref's ref_attn_paged.
 * The rows come from the row table (paged_rows.inc: every block-size-16 decode and prefill row, its
 * launch, its scratch hook and the q_len / window / causal its constraints allow). Decode at one
 * token and at verify heights, short and split-KV contexts, ragged batches, windows where a row
 * takes one, fp8 caches with and without per-head descales; prefill over ragged causal batches. */

#include "halo_plugin.h"
#include "attn_test_harness.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static std::mt19937 rng(1234);

using attn_test::Case;
using attn_test::Fn;
using attn_test::KvFmt;

struct Row {
    const char* name;
    Fn fn;
    int64_t (*scratch)(const RadArgs*);
    int hd, gqa;
    bool fp8;
    int qmax;        /* the row's q_len bound */
    int win;         /* 0: window EQ 0, 1: window GE 0, 2: window GE 1 */
    int causal1;     /* the row requires causal */
};
#include "paged_rows.inc"

int main(int argc, char** argv) {
    const char* only = argc > 1 ? argv[1] : nullptr;
    int fails = 0, cases = 0;
    for (const Row& r : kRows) {
        if (only && !std::strstr(r.name, only)) continue;
        const bool decode = std::strncmp(r.name, "attn_decode", 11) == 0;
        std::vector<Case> cs;
        auto add = [&](const char* tag, std::vector<int> ql, std::vector<int> ctx, bool causal, int window, bool descale) {
            Case c;
            c.name = std::string(r.name) + " " + tag;
            c.hd = r.hd; c.gqa = r.gqa; c.kvh = 2;
            c.kv_fmt = r.fp8 ? KvFmt::FP8 : KvFmt::BF16;
            c.causal = r.causal1 ? true : causal;
            c.ragged = ql.size() > 1 || ql[0] > 1;
            c.descale = descale && r.fp8;
            c.window = window;
            c.qlen = ql; c.ctx = ctx;
            c.q_len_cap = r.qmax;
            c.always_pass_max_ctx = true;
            /* The absolute floor scales with V: an fp8 cache is drawn at 4x a bf16 one's magnitude. */
            c.vscale = r.fp8 ? 4.0 : 1.0;
            cs.push_back(c);
        };
        const int win = r.win == 2 ? 40 : 0;
        if (decode) {
            add("1 tok ctx 1", { 1 }, { 1 }, true, win, false);
            add("1 tok ctx 17", { 1 }, { 17 }, true, win, true);
            add("1 tok ctx 300", { 1 }, { 300 }, true, win, false);
            add("1 tok ctx 2049 (split)", { 1 }, { 2049 }, true, win, true);
            add("3 seqs ragged ctx", { 1, 1, 1 }, { 5, 64, 129 }, true, win, false);
            const int v = std::min(r.qmax, 4);
            add("verify", { v, 1 }, { 90, 33 }, true, win, true);
            if (r.win == 1) add("window 24", { 1, 2 }, { 200, 61 }, true, 24, false);
            if (!r.causal1) add("non-causal", { 1 }, { 77 }, false, 0, false);
        } else {
            add("prefill 37", { 37 }, { 37 }, true, win, false);
            add("prefill ragged", { 20, 1, 45 }, { 20, 9, 100 }, true, win, true);
            /* a short chunk over a long context: split-KV where the row has a scratch hook */
            add("prefill 11 ctx 2049", { 11 }, { 2049 }, true, win, true);
            add("prefill ragged ctx 1500", { 20, 1, 45 }, { 700, 9, 1500 }, true, win, false);
            if (r.win == 1) add("prefill window 16", { 30 }, { 50 }, true, 16, false);
        }
        for (const Case& c : cs) {
            if (std::getenv("HALO_EMU_TRACE")) { std::printf("-> %s\n", c.name.c_str()); std::fflush(stdout); }
            ++cases; fails += attn_test::run(c, r.fn, rng, r.scratch);
        }
    }
    std::printf("paged attention: %d case(s), %d failure(s)\n", cases, fails);
    return fails ? 1 : 0;
}
