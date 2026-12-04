/* tests/r4d_emu: kda_update (r4d_kda.hip) on the host SIMT emulator, held to libref's kda_update
 * (from $RADIANCE_HOME, which ctest sets) over the output and the whole state buffer, in all four
 * modes: prefill per candidate and anchored, verify per candidate and anchored (after the replay
 * of the accepted prefix). Cold starts, an unseated sequence, an empty sequence and an unwritten
 * slot are mixed in, so a byte the reference leaves alone must stay as it was. The kernel's lane
 * reductions sum in another order than libref's loops: f32 state within 2e-5 + 2e-5 |x|, bf16
 * output within one rounding step. */
#include "rad_abi.h"
#include "gen_plugin.h"
#include "rad_plugin.h"
#include "emu_backend.h"
#include "emu_test_util.h"
#include "../plugin_loader.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using emu_test::tens;
static uint16_t f2b(float f) { return rad_f32_to_bf16(f); }

/* libref's kda_update, through the plugin's own exports, or null. */
static RadLaunchFn load_libref() {
    const char* home = std::getenv("RADIANCE_HOME");
    if (!home || !*home) return nullptr;
    static KernelPlugin plug;
    if (!plug.handle && !plug.open_named("libref", false)) return nullptr;
    auto open = plug.sym<int (*)(void)>("rad_plugin_open"); /* as the loader does */
    if (open && open() < 0) return nullptr;
    const RadKernelInfo* k = plug.find_if([](const RadKernelInfo* r) {
        return r->op && !std::strcmp(r->op, "kda_update");
    });
    return k ? k->launch : nullptr;
}

static float bf16_value(uint16_t b) { return rad_bf16_to_f32(b); }

struct Case {
    const char* name;
    const char* mode;
    bool anchor;
    int64_t width;
    std::vector<int> cu, idx, accepted, init;
    std::vector<std::pair<int64_t, float>> counts;
};

int main() {
    const RadLaunchFn reference = load_libref();
    if (!reference) {
        std::printf("FAIL libref's kda_update not loadable (set RADIANCE_HOME)\n");
        return 1;
    }
    std::mt19937 rng(41);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    const int64_t H = 2, D = 128, slots = 16, tokens = 9;
    std::vector<float> state0((size_t)(slots * H * D * D)), alog((size_t)H), bias((size_t)(H * D));
    for (auto& v : state0) v = u(rng);
    for (auto& v : alog) v = 0.5f * u(rng);
    for (auto& v : bias) v = u(rng);
    std::vector<uint16_t> in[5];
    for (int i = 0; i < 5; ++i) {
        in[i].resize((size_t)(tokens * H * (i == 4 ? 1 : D)));
        for (auto& v : in[i]) v = f2b((i >= 3 ? 2.f : 1.f) * u(rng));
    }
    const std::vector<Case> cases = {
        { "prefill, per candidate",
          "prefill",
          false,
          1,
          { 0, 4, 4, 9 },
          { 3, 4, -1 },
          { 1, 1, 1 },
          { 0, 1, 1 },
          {} },
        { "prefill, anchored",
          "prefill",
          true,
          2,
          { 0, 5, 9 },
          { 1, 2, 3, 4 },
          { 1, 1 },
          { 1, 0 },
          {} },
        { "verify, per candidate",
          "verify",
          false,
          4,
          { 0, 4, 7, 9 },
          { 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, -1 },
          { 3, 2, 1 },
          { 1, 0, 1 },
          {} },
        { "verify, anchored",
          "verify",
          true,
          4,
          { 0, 4, 7, 9 },
          { 1, 9, 5, 9, 2, 9, 6, 9, 3, 9, 7, 9 },
          { 3, 2, 1 },
          { 1, 1, 0 },
          { { 5, 4.f }, { 6, 3.f }, { 7, 0.f } } },
    };
    int fails = 0, checks = 0;
    for (const Case& c : cases) {
        std::vector<float> start = state0;
        for (const auto& sc : c.counts)
            for (int64_t h = 0; h < H; ++h) start[(size_t)((sc.first * H + h) * D * D)] = sc.second;
        const int64_t seqs = (int64_t)c.cu.size() - 1;
        std::vector<int> idx = c.idx, cu = c.cu, acc = c.accepted, init = c.init;
        auto run = [&](RadLaunchFn launch, std::vector<uint16_t>& out, std::vector<float>& state) {
            out.assign((size_t)(tokens * H * D), 0x7777);
            state = start;
            RadTensor t[13] = { tens(in[0].data(), RAD_BF16, { tokens, H, D }),
                                tens(in[1].data(), RAD_BF16, { tokens, H, D }),
                                tens(in[2].data(), RAD_BF16, { tokens, H, D }),
                                tens(in[3].data(), RAD_BF16, { tokens, H, D }),
                                tens(in[4].data(), RAD_BF16, { tokens, H }),
                                tens(alog.data(), RAD_F32, { H }),
                                tens(bias.data(), RAD_F32, { H * D }),
                                tens(state.data(), RAD_F32, { slots, H, D, D }),
                                tens(idx.data(), RAD_I32, { seqs, c.width }),
                                tens(cu.data(), RAD_I32, { seqs + 1 }),
                                tens(acc.data(), RAD_I32, { seqs }),
                                tens(init.data(), RAD_I32, { seqs }),
                                tens(out.data(), RAD_BF16, { tokens, H, D }) };
            RadParam p[10]{};
            p[0] = { "heads", RAD_P_INT, H };
            p[1] = { "head_k", RAD_P_INT, D };
            p[2] = { "head_v", RAD_P_INT, D };
            p[3].key = "lower_bound";
            p[3].kind = RAD_P_F64;
            p[3].dval = -5;
            p[4].key = "scale";
            p[4].kind = RAD_P_F64;
            p[4].dval = 1.0 / std::sqrt(128.0);
            p[5].key = "l2_eps";
            p[5].kind = RAD_P_F64;
            p[5].dval = 1e-6;
            p[6].key = "mode";
            p[6].kind = RAD_P_STR;
            p[6].sval = c.mode;
            p[7].key = "state_form";
            p[7].kind = RAD_P_STR;
            p[7].sval = c.anchor ? "anchor" : "per_candidate";
            p[8].key = "dtype";
            p[8].kind = RAD_P_STR;
            p[8].sval = "bf16";
            RadArgs a{};
            a.t = t;
            a.n_t = 13;
            a.p = p;
            a.n_p = 9;
            return launch(&a, nullptr);
        };
        std::vector<uint16_t> ref_out, out;
        std::vector<float> ref_state, state;
        ++checks;
        if (run(reference, ref_out, ref_state) != RAD_OK ||
            run(gen_rad_kda_update, out, state) != RAD_OK) {
            std::printf("FAIL %s: refused\n", c.name);
            ++fails;
            continue;
        }
        bool written = false;
        for (size_t i = 0; i < ref_out.size(); ++i) written = written || ref_out[i] != 0x7777;
        size_t bad = 0;
        double out_err = 0, state_err = 0;
        for (size_t i = 0; i < out.size(); ++i) {
            if (out[i] == ref_out[i]) continue;
            const float x = bf16_value(out[i]), y = bf16_value(ref_out[i]);
            const double e = std::fabs((double)x - y);
            out_err = std::max(out_err, e);
            if (!std::isfinite(x) || ref_out[i] == 0x7777 || out[i] == 0x7777 ||
                e > 1e-6 + 0.008 * std::fabs(y))
                ++bad;
        }
        for (size_t i = 0; i < state.size(); ++i) {
            if (state[i] == ref_state[i]) continue;
            const double e = std::fabs((double)state[i] - ref_state[i]);
            state_err = std::max(state_err, e);
            if (!std::isfinite(state[i]) || e > 2e-5 + 2e-5 * std::fabs(ref_state[i])) ++bad;
        }
        std::printf("%-24s output max %.3g, state max %.3g%s\n", c.name, out_err, state_err,
                    !written ? "  NO OUTPUT" : bad ? "  FAIL" : "");
        if (!written || bad) ++fails;
    }
    std::printf("kda_update against libref: %d of %d within bounds\n", checks - fails, checks);
    return fails ? 1 : 0;
}
