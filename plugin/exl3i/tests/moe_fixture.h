// moe_fixture.h -- synthetic routed-expert cases for the moe_exl3_* tests (tests/exl3i_moe_host_test.cpp, tests/test_moe.hip):
// experts with random records (any words are a valid trellis) and quantiser-like scales, a routing made the way
// radiance's moe_scatter makes one (distinct experts a token, runs grouped by expert, dropped slots, protected rows,
// empty experts), and the operands as RadTensors over HOST memory in the container's form (pointer tables or stacked).
#pragma once
#include "exl3i_moe.h"
#include "exl3i_decode.h"
#include "exl3_decode.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace moefx {

static uint64_t RNG = 0x9E3779B97F4A7C15ull;
static inline uint32_t rnd() { RNG ^= RNG << 13; RNG ^= RNG >> 7; RNG ^= RNG << 17; return (uint32_t)(RNG >> 16); }
static inline float rndn() { float s = 0; for (int i = 0; i < 4; ++i) s += (rnd() & 0xFFFF) / 65536.0f; return (s - 2.0f) * 1.7320508f; }
static inline uint16_t f2h(float f) { return rad_f32_to_f16(f); }
static inline float h2f(uint16_t u) { return rad_f16_to_f32(u); }
static inline uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7FFF + ((u >> 16) & 1); return (uint16_t)(u >> 16); }
static inline float bf2f(uint16_t b) { return rad_bf16_to_f32(b); }

struct Expert {   // one projection of one expert, the container's planes
    std::vector<uint32_t> rec;
    std::vector<uint16_t> suh, suh1, svh;
};

static inline Expert make_expert(int m, int64_t N, int64_t K, bool stacked, float out_scale) {
    Expert w;
    w.rec.resize((size_t)(N / 16) * exl3i_row_words(K, m));
    for (auto& x : w.rec) x = rnd() ^ (rnd() << 16);
    auto scales = [](std::vector<uint16_t>& v, int64_t n, float s) {
        v.resize((size_t)n);
        for (auto& x : v) x = f2h((rnd() & 1 ? -1.f : 1.f) * (0.5f + (rnd() & 1023) / 1024.f) * s);
    };
    scales(w.suh, K, 1.f);
    scales(w.svh, N, out_scale);
    if (stacked) scales(w.suh1, K, 1.f);
    return w;
}

struct Routing {
    int64_t n_tok, top_k, n_expert, T;
    std::vector<int32_t> sorted, off;
};

// Each token picks top_k distinct experts among the `live` first-eligible ones (every `stride`-th expert, so the rest
// are EMPTY); `protect` leading rows no expert owns (off[0] = protect); each slot dropped with probability drop / 256
// to the tail (-1 past the live count); `holes`: that many in-run rows set to -1 too.
static inline Routing make_routing(int64_t n_tok, int64_t top_k, int64_t n_expert, int stride, int protect, int drop, int holes) {
    Routing r{n_tok, top_k, n_expert, n_tok * top_k, {}, {}};
    std::vector<std::vector<int32_t>> by((size_t)n_expert);
    std::vector<int> pool;
    for (int e = 0; e < n_expert; e += stride) pool.push_back(e);
    int budget = (int)r.T - protect;
    for (int64_t t = 0; t < n_tok; ++t) {
        std::vector<int> pick = pool;
        for (int64_t s = 0; s < top_k; ++s) {
            if (budget <= 0) break;
            if ((int)(rnd() & 255) < drop || (int64_t)pick.size() == 0) continue;
            const size_t i = rnd() % pick.size();
            by[(size_t)pick[i]].push_back((int32_t)(t * top_k + s));
            pick.erase(pick.begin() + (long)i);
            --budget;
        }
    }
    r.sorted.assign((size_t)r.T, -1);
    r.off.resize((size_t)n_expert + 1);
    int64_t pos = protect;
    for (int i = 0; i < protect; ++i) r.sorted[(size_t)i] = (int32_t)(rnd() % (uint32_t)r.T);   /* another GEMM's rows */
    for (int64_t e = 0; e < n_expert; ++e) {
        r.off[(size_t)e] = (int32_t)pos;
        for (int32_t v : by[(size_t)e]) r.sorted[(size_t)pos++] = v;
    }
    r.off[(size_t)n_expert] = (int32_t)pos;
    for (int i = 0; i < holes && pos > protect; ++i) r.sorted[(size_t)(protect + rnd() % (uint32_t)(pos - protect))] = -1;
    return r;
}

struct Case {
    int m, h_rot;
    const char* glu;       // gate_up activation (null omits key)
    double limit;          // gate_up's clip of the gated product, read only when has_limit is set
    int has_limit;         // 1: pass the `limit` key with that value (0: the key absent)
    int64_t W, D;          // expert width, hidden: gate_up [2 W, D], down [D, W]
    bool a_bf16, stacked_tabs, one_class;
    Routing rt;
    std::vector<Expert> gu, dn;
    std::vector<uint16_t> a;   // [n_tok][D]
    char rate[16];
};

static inline Case make_case(int m, int64_t W, int64_t D, int64_t n_expert, int64_t top_k, int64_t n_tok, int h_rot,
                             int stride = 1, int protect = 0, int drop = 0, int holes = 0, bool a_bf16 = true) {
    Case c{};
    c.m = m; c.h_rot = h_rot; c.W = W; c.D = D; c.a_bf16 = a_bf16;
    exl3i_rate_str(m, c.rate);
    c.rt = make_routing(n_tok, top_k, n_expert, stride, protect, drop, holes);
    // scales that keep the gate's pre-activation O(1) (so silu is exercised) and h, y O(1)
    const float gs = 12.f / std::sqrt((float)D), ds = 12.f / std::sqrt((float)W);
    for (int64_t e = 0; e < n_expert; ++e) {
        const bool used = c.rt.off[(size_t)e + 1] > c.rt.off[(size_t)e];
        (void)used;
        c.gu.push_back(make_expert(m, 2 * W, D, true, gs));
        c.dn.push_back(make_expert(m, D, W, false, ds));
    }
    c.a.resize((size_t)(n_tok * D));
    for (auto& x : c.a) { const float v = rndn(); x = a_bf16 ? f2bf(v) : f2h(v); }
    return c;
}

// The operands of one op over host memory. Tables: the pointer form (stride[0] = 0) or stacked, one class or two.
struct HostOp {
    std::vector<RadTensor> t;
    std::vector<RadParam> p;
    std::vector<std::vector<const void*>> ptrs;       // pointer tables
    std::vector<std::vector<uint8_t>> stack;          // stacked tables
    char cbn[8];
};

static inline RadTensor vec_t(void* d, uint32_t dt, int64_t n) {
    RadTensor t{};
    t.data = d; t.dtype = dt; t.rank = 1; t.shape[0] = n; t.stride[0] = 1;
    return t;
}
static inline RadTensor mat_t(void* d, uint32_t dt, int64_t r, int64_t cdim, int64_t pitch = -1) {
    RadTensor t{};
    t.data = d; t.dtype = dt; t.rank = 2; t.shape[0] = r; t.shape[1] = cdim; t.stride[0] = pitch < 0 ? cdim : pitch; t.stride[1] = 1;
    return t;
}

// plane p of expert e of projection `gate_up`: its bytes and the entry's [rows, cols]
static inline const std::vector<uint16_t>* scale_of(const Case& c, bool gate_up, int p, int64_t e) {
    const Expert& g = c.gu[(size_t)e];
    const Expert& d = c.dn[(size_t)e];
    if (p == EXL3I_MP_DN_SUH) return &d.suh;
    const Expert& w = gate_up ? g : d;
    return p == EXL3I_MP_SUH ? &w.suh : p == EXL3I_MP_SUH1 ? &w.suh1 : &w.svh;
}

// in / out: the caller's x and y tensors (host). M: the pass's tokens.
static inline void build_op(const Case& c, int op, bool stacked, bool one_class, const RadTensor& x, const RadTensor& y,
                            HostOp* o) {
    const bool gate_up = op == EXL3I_MOE_GATE_UP;
    const Exl3iMoePos* at = exl3i_moe_positions(op);
    const int64_t N = gate_up ? 2 * c.W : c.D, K = gate_up ? c.D : c.W, ne = c.rt.n_expert;
    std::snprintf(o->cbn, sizeof o->cbn, "mad");
    o->p = { RAD_INT("M", c.rt.n_tok), RAD_INT("N", N), RAD_INT("K", K), RAD_INT("n_expert", ne),
             RAD_INT("top_k", c.rt.top_k), RAD_STR("dtype", c.rate), RAD_STR("codebook", o->cbn), RAD_INT("h_rot", c.h_rot) };
    if (gate_up) o->p.push_back(RAD_INT("a_rot", 0));
    if (gate_up && c.has_limit) o->p.push_back(RAD_F64("limit", c.limit));
    if (gate_up && c.glu) o->p.push_back(RAD_STR("glu", c.glu));
    o->t.assign((size_t)at->n_opd, RadTensor{});
    o->t[(size_t)at->x] = x;
    o->t[(size_t)at->y] = y;
    o->t[(size_t)at->sorted] = vec_t((void*)c.rt.sorted.data(), RAD_I32, c.rt.T);
    o->t[(size_t)at->offset] = vec_t((void*)c.rt.off.data(), RAD_I32, ne + 1);
    o->ptrs.clear(); o->stack.clear();
    o->ptrs.reserve(16); o->stack.reserve(16);
    const int n_class = one_class ? 1 : 2;
    for (int cl = 0; cl < n_class; ++cl)
        for (int p = 0; p < EXL3I_MP_N; ++p) {
            if (at->plane[cl][p] < 0) continue;
            if (p == EXL3I_MP_DN_SUH && !c.h_rot) continue;   /* absent: not read */
            const int64_t ent = exl3i_moe_class_entries(ne, n_class, cl);
            const bool rec = p == EXL3I_MP_RECORD;
            const int64_t words = exl3i_row_words(K, c.m);
            const int64_t numel = rec ? N / 16 * words : (int64_t)scale_of(c, gate_up, p, 0)->size();
            const size_t eb = (size_t)numel * (rec ? 4 : 2);
            RadTensor t{};
            t.dtype = rec ? RAD_U32 : RAD_F16;
            t.rank = rec ? 3 : 2;
            t.shape[0] = ent;
            if (rec) { t.shape[1] = N / 16; t.shape[2] = words; t.stride[1] = words; t.stride[2] = 1; }
            else { t.shape[1] = numel; t.stride[1] = 1; }
            if (stacked) {
                o->stack.emplace_back((size_t)ent * eb + 8);
                for (int64_t j = 0; j < ent; ++j) {
                    const int64_t e = j * n_class + cl;
                    const void* src = rec ? (const void*)(gate_up ? c.gu : c.dn)[(size_t)e].rec.data()
                                          : (const void*)scale_of(c, gate_up, p, e)->data();
                    std::memcpy(o->stack.back().data() + (size_t)j * eb, src, eb);
                }
                t.data = o->stack.back().data();
                t.stride[0] = numel;
            } else {
                o->ptrs.emplace_back();
                for (int64_t j = 0; j < ent; ++j) {
                    const int64_t e = j * n_class + cl;
                    o->ptrs.back().push_back(rec ? (const void*)(gate_up ? c.gu : c.dn)[(size_t)e].rec.data()
                                                 : (const void*)scale_of(c, gate_up, p, e)->data());
                }
                t.data = (void*)o->ptrs.back().data();
                t.stride[0] = 0;
            }
            o->t[(size_t)at->plane[cl][p]] = t;
        }
}

static inline RadArgs args_of(const HostOp& o) {
    RadArgs a{};
    a.t = o.t.data(); a.n_t = (int)o.t.size(); a.p = o.p.data(); a.n_p = (int)o.p.size();
    a.world_size = 1;
    return a;
}

// The host reference of the pair: h [T][W] f16 and y [T][D] bf16. 0 or the failing rc.
static inline int ref_pair(const Case& c, bool stacked, bool one_class, std::vector<uint16_t>* h, std::vector<uint16_t>* y) {
    const int64_t T = c.rt.T;
    h->assign((size_t)(T * c.W), 0x7E00);   /* NaN: a row the op forgets shows */
    y->assign((size_t)(T * c.D), 0x7FC0);
    HostOp gu, dn;
    build_op(c, EXL3I_MOE_GATE_UP, stacked, one_class,
             mat_t((void*)c.a.data(), c.a_bf16 ? RAD_BF16 : RAD_F16, c.rt.n_tok, c.D), mat_t(h->data(), RAD_F16, T, c.W), &gu);
    RadArgs a = args_of(gu);
    int rc = exl3i_moe_ref_launch(&a, EXL3I_MOE_GATE_UP);
    if (rc != RAD_OK) return rc;
    build_op(c, EXL3I_MOE_DOWN, stacked, one_class, mat_t(h->data(), RAD_F16, T, c.W), mat_t(y->data(), RAD_BF16, T, c.D), &dn);
    a = args_of(dn);
    return exl3i_moe_ref_launch(&a, EXL3I_MOE_DOWN);
}

}  // namespace moefx
