// exl3i_moe_host_test.cpp -- the routed-expert ops' host reference (moe_ref.c) against an independent computation and
// its own invariants. No device.
//   A  the reference vs the weight decoded whole by the oracle (exl3i_decode_rows: diag(svh) H What H diag(suh)) applied
//      in double: h = silu(W_gate a) * (W_up a), y = W_down h. Tolerance: the contract rounds x * suh and the rotated
//      input to fp16 (two roundings of ~2^-11 relative each, over K terms) and the double oracle does not, so the bound
//      is max |err| <= max |ref| / 64; the measured maximum is printed.
//   B  bit-exact invariants: the stacked tables == the pointer tables; one class == two classes; the h_rot = 1 pair's y
//      == the h_rot = 0 pair's y, and h_rot = 1's h == down's step 1 of h_rot = 0's h; rows no expert owns (protected,
//      past the live count, dropped in a run) are zero and every other row is written.
//   C  refusals.
//   D  the M axis (#35): the same token's rows at M = 1 and inside M = 2 -- the reference's per-row
//      order is fixed, so the routed-expert pair is pass-invariant; bit-identical expected.
//   E  the gated activation (glu, interface version 2): a call without the key is version 1's call, its h and y
//      pinned bit for bit (FNV-1a of the bytes, measured on the version 1 code at the same seeds); glu silu equals
//      the absent key; gelu_tanh moves h (control). gelu_tanh's values are checked in A against the oracle.
//   F  the clip of the gated product (`limit`, interface version 3): one case per glu value, each run without the key
//      and with a limit, both against the same double oracle; the limit clips the gate above and the up side on both
//      sides before the activation, as `swiglu_clamped` does.
//   G  the four MoE families' op shapes (notes/moe-593-on-230.md section 6): the n_expert / top_k extremes and each
//      family's glu and limit, against the same double oracle (the 1/64 bound).
#include "moe_fixture.h"

using namespace moefx;

static int FAILS = 0;
static void fail(const char* what) { ++FAILS; std::fprintf(stderr, "FAIL: %s\n", what); }

static std::vector<float> full_weight(const Expert& w, int m, int64_t N, int64_t K, bool stacked) {
    std::vector<float> W((size_t)(N * K));
    Exl3iView v{};
    v.rows = N; v.cols = K; v.m = m; v.cb = EXL3I_CB_MAD; v.record = w.rec.data(); v.suh = w.suh.data();
    v.suh1 = stacked ? w.suh1.data() : nullptr; v.svh = w.svh.data();
    if (exl3i_decode_rows(&v, 0, N, W.data()) != 0) { std::fprintf(stderr, "oracle decode failed\n"); std::exit(2); }
    return W;
}

static double gelu_tanh(double g) { return 0.5 * g * (1.0 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g))); }

static void test_values(int m, int64_t W, int64_t D, int64_t ne, int64_t k, int64_t ntok, double* worst,
                        const char* glu = nullptr) {
    Case c = make_case(m, W, D, ne, k, ntok, 0, 1, 2, 16, 2);
    c.glu = glu;
    const bool gelu = glu && !std::strcmp(glu, "gelu_tanh");
    std::vector<uint16_t> h, y;
    if (ref_pair(c, false, false, &h, &y) != RAD_OK) { fail("A: the reference refused a valid case"); return; }
    double eh = 0, mh = 0, ey = 0, my = 0, ea = 0;   /* ea: h against the OTHER activation */
    for (int64_t e = 0; e < ne; ++e) {
        if (c.rt.off[e + 1] == c.rt.off[e]) continue;
        const std::vector<float> G = full_weight(c.gu[e], m, 2 * W, D, true), Dn = full_weight(c.dn[e], m, D, W, false);
        for (int64_t i = c.rt.off[e]; i < c.rt.off[e + 1]; ++i) {
            if (c.rt.sorted[i] < 0) continue;
            const uint16_t* a = &c.a[(size_t)(c.rt.sorted[i] / k * D)];
            for (int64_t n = 0; n < W; ++n) {
                double g = 0, u = 0;
                for (int64_t kk = 0; kk < D; ++kk) {
                    const double x = bf2f(a[kk]);
                    g += (double)G[(size_t)(n * D + kk)] * x;
                    u += (double)G[(size_t)((W + n) * D + kk)] * x;
                }
                const double sl = g / (1.0 + std::exp(-g)), gt = gelu_tanh(g), got = h2f(h[(size_t)(i * W + n)]);
                const double want = (gelu ? gt : sl) * u, other = (gelu ? sl : gt) * u;
                eh = std::max(eh, std::fabs(want - got)); mh = std::max(mh, std::fabs(got));
                ea = std::max(ea, std::fabs(other - got));
            }
            for (int64_t n = 0; n < D; ++n) {
                double s = 0;
                for (int64_t kk = 0; kk < W; ++kk) s += (double)Dn[(size_t)(n * W + kk)] * h2f(h[(size_t)(i * W + kk)]);
                const double got = bf2f(y[(size_t)(i * D + n)]);
                ey = std::max(ey, std::fabs(s - got)); my = std::max(my, std::fabs(got));
            }
        }
    }
    char s[160];
    /* which function ran: h is at least 4x nearer the requested activation than the other one */
    if (!(eh <= mh / 64) || !(ey <= my / 64) || mh == 0 || my == 0 || !(ea >= 4 * eh)) {
        std::snprintf(s, sizeof s, "A m %d %s: h err %.3g (other activation %.3g) of max %.3g, y err %.3g of max %.3g", m,
                      glu ? glu : "-", eh, ea, mh, ey, my);
        fail(s);
    }
    worst[0] = std::max(worst[0], eh / mh);
    worst[1] = std::max(worst[1], ey / my);
}

static void test_invariants(int m) {
    const int64_t W = 128, D = 256, ne = 9, k = 3, ntok = 7;   /* odd expert count: the classes hold 5 and 4 */
    Case c = make_case(m, W, D, ne, k, ntok, 0, 2, 3, 40, 2);   /* every second expert empty, protect 3, drops, holes */
    std::vector<uint16_t> h0, y0, h1, y1;
    if (ref_pair(c, false, false, &h0, &y0) != RAD_OK) { fail("B: refused"); return; }
    if (ref_pair(c, true, false, &h1, &y1) != RAD_OK || h1 != h0 || y1 != y0) fail("B: stacked tables != pointer tables");
    if (ref_pair(c, false, true, &h1, &y1) != RAD_OK || h1 != h0 || y1 != y0) fail("B: one class != two classes");
    c.h_rot = 1;
    if (ref_pair(c, false, false, &h1, &y1) != RAD_OK) { fail("B: h_rot refused"); return; }
    if (y1 != y0) fail("B: the h_rot = 1 pair's y != the h_rot = 0 pair's");
    if (h1 == h0) fail("B: h_rot did not move gate_up's output (control)");
    /* the zero rule, and every owned row written */
    const int64_t T = c.rt.T;
    long zbad = 0, wbad = 0, zrows = 0;
    for (int64_t i = 0; i < T; ++i) {
        const bool zero = i < c.rt.off[0] || i >= c.rt.off[ne] || c.rt.sorted[i] < 0;
        zrows += zero;
        for (int64_t n = 0; n < W; ++n) (zero ? zbad : wbad) += zero ? h0[(size_t)(i * W + n)] != 0 : h0[(size_t)(i * W + n)] == 0x7E00;
        for (int64_t n = 0; n < D; ++n) (zero ? zbad : wbad) += zero ? y0[(size_t)(i * D + n)] != 0 : y0[(size_t)(i * D + n)] == 0x7FC0;
    }
    if (zbad || wbad || zrows < 4) fail("B: the zero rule (rows no expert owns zero, the rest written)");
}

static void test_refusals() {
    Case c = make_case(64, 128, 128, 4, 2, 3, 1);
    std::vector<uint16_t> h((size_t)(c.rt.T * c.W)), y((size_t)(c.rt.T * c.D));
    const RadTensor xa = mat_t((void*)c.a.data(), RAD_BF16, c.rt.n_tok, c.D), th = mat_t(h.data(), RAD_F16, c.rt.T, c.W);
    auto run = [&](HostOp& o, int op) { RadArgs a = args_of(o); return exl3i_moe_ref_launch(&a, op); };
    HostOp o;
    build_op(c, EXL3I_MOE_GATE_UP, false, false, xa, th, &o);
    if (run(o, EXL3I_MOE_GATE_UP) != RAD_OK) fail("C: the base case");
    { HostOp q = o; q.p.pop_back(); if (run(q, EXL3I_MOE_GATE_UP) != RAD_E_SCHEMA) fail("C: h_rot absent -> SCHEMA"); }
    { HostOp q = o; q.p.back() = RAD_INT("h_rot", 2); if (run(q, EXL3I_MOE_GATE_UP) != RAD_E_INVAL) fail("C: h_rot 2 -> INVAL"); }
    { HostOp q = o; q.p[6] = RAD_STR("codebook", "mul1"); if (run(q, EXL3I_MOE_GATE_UP) != RAD_E_DTYPE) fail("C: codebook mul1 -> DTYPE"); }
    { HostOp q = o; q.p[5] = RAD_STR("rate", "2.3"); if (run(q, EXL3I_MOE_GATE_UP) != RAD_E_DTYPE) fail("C: rate 2.3 -> DTYPE"); }
    { HostOp q = o; q.p.push_back(RAD_STR("act", "a8g128")); if (run(q, EXL3I_MOE_GATE_UP) != RAD_E_DTYPE) fail("C: act a8g128 -> DTYPE"); }
    { HostOp q = o; q.p.push_back(RAD_INT("N_odd", 128)); if (run(q, EXL3I_MOE_GATE_UP) != RAD_E_UNSUPPORTED) fail("C: N_odd != N -> UNSUPPORTED"); }
    { HostOp q = o; q.p[1] = RAD_INT("N", (int64_t)0x100000100);
      /* 2^32 + 256: N and its half keep the 128s. The parse is asked alone, past every
       * table check, so nothing but the int32 bound can refuse. */
      RadArgs a = args_of(q);
      Exl3iMoeGeom g;
      if (exl3i_moe_geom_parse(EXL3I_MOE_GATE_UP, a.p, a.n_p, &g) != RAD_E_SHAPE)
          fail("C: N past int32 -> SHAPE"); }
    { HostOp q = o; q.p.push_back(RAD_STR("glu", "relu")); if (run(q, EXL3I_MOE_GATE_UP) != RAD_E_DTYPE) fail("C: glu relu -> DTYPE"); }
    { HostOp q = o; q.p.push_back(RAD_STR("glu", "gelu_tanh")); if (run(q, EXL3I_MOE_GATE_UP) != RAD_OK) fail("C: glu gelu_tanh -> OK"); }
    { HostOp q = o; q.p.push_back(RAD_F64("limit", 10.0));
      if (run(q, EXL3I_MOE_GATE_UP) != RAD_OK) fail("C: limit 10 -> OK"); }
    { HostOp q = o; q.p.push_back(RAD_F64("limit", 0.0));
      if (run(q, EXL3I_MOE_GATE_UP) != RAD_OK) fail("C: limit 0 -> OK"); }
    { HostOp q = o; q.p.push_back(RAD_F64("limit", -1.0));
      if (run(q, EXL3I_MOE_GATE_UP) != RAD_E_INVAL) fail("C: limit -1 -> INVAL"); }
    { HostOp q = o; q.p.push_back(RAD_F64("limit", INFINITY));
      if (run(q, EXL3I_MOE_GATE_UP) != RAD_E_INVAL) fail("C: limit inf -> INVAL"); }
    { HostOp q = o; q.p.push_back(RAD_F64("limit", std::nan("")));
      if (run(q, EXL3I_MOE_GATE_UP) != RAD_E_INVAL) fail("C: limit nan -> INVAL"); }
    { HostOp q = o; q.t[EXL3I_GU_SUH_ODD].data = nullptr; if (run(q, EXL3I_MOE_GATE_UP) != RAD_E_INVAL) fail("C: odd tables partly absent -> INVAL"); }
    { HostOp q = o; q.t[EXL3I_GU_DN_SUH].data = nullptr; if (run(q, EXL3I_MOE_GATE_UP) != RAD_E_INVAL) fail("C: h_rot without dn_suh -> INVAL"); }
    { HostOp q = o; q.t[EXL3I_GU_H].shape[1] = c.W + 16; if (run(q, EXL3I_MOE_GATE_UP) != RAD_E_SHAPE) fail("C: h width -> SHAPE"); }
    { HostOp q = o; q.t[EXL3I_GU_H].dtype = RAD_BF16; if (run(q, EXL3I_MOE_GATE_UP) != RAD_E_DTYPE) fail("C: h bf16 -> DTYPE"); }
    { HostOp q = o; q.t[EXL3I_GU_RECORD].shape[2] += 1; if (run(q, EXL3I_MOE_GATE_UP) != RAD_E_SHAPE) fail("C: record words -> SHAPE"); }
    { Case d = c; std::swap(d.rt.off[1], d.rt.off[2]); d.rt.off[1] += 1; HostOp q; build_op(d, EXL3I_MOE_GATE_UP, false, false, xa, th, &q);
      if (d.rt.off[2] < d.rt.off[1] && run(q, EXL3I_MOE_GATE_UP) != RAD_E_SHAPE) fail("C: offsets not monotone -> SHAPE"); }
    { HostOp q = o; q.p[0] = RAD_INT("M", 0); if (run(q, EXL3I_MOE_GATE_UP) != RAD_E_SHAPE) fail("C: M 0 -> SHAPE"); }
    { HostOp q = o; q.p[3] = RAD_INT("n_expert", 0); if (run(q, EXL3I_MOE_GATE_UP) != RAD_E_SHAPE) fail("C: n_expert 0 -> SHAPE"); }
    { HostOp q = o; q.p[4] = RAD_INT("top_k", 0); if (run(q, EXL3I_MOE_GATE_UP) != RAD_E_SHAPE) fail("C: top_k 0 -> SHAPE"); }
    build_op(c, EXL3I_MOE_DOWN, false, false, th, mat_t(y.data(), RAD_BF16, c.rt.T, c.D), &o);
    if (run(o, EXL3I_MOE_DOWN) != RAD_OK) fail("C: the down base case");
    { HostOp q = o; q.t[EXL3I_DN_H].dtype = RAD_BF16; if (run(q, EXL3I_MOE_DOWN) != RAD_E_DTYPE) fail("C: down h bf16 -> DTYPE"); }
    { HostOp q = o; q.p.push_back(RAD_STR("glu", "silu")); if (run(q, EXL3I_MOE_DOWN) != RAD_E_INVAL) fail("C: glu on down -> INVAL"); }
    { HostOp q = o; q.p.push_back(RAD_F64("limit", 10.0));
      if (run(q, EXL3I_MOE_DOWN) != RAD_E_INVAL) fail("C: limit on down -> INVAL"); }
    { HostOp q = o; q.t[EXL3I_DN_H].shape[0] = c.rt.T - 1; if (run(q, EXL3I_MOE_DOWN) != RAD_E_SHAPE) fail("C: down h rows -> SHAPE"); }
}

// D  the M axis of the host reference (#35's task 2, the routed MoE half): one row's value must not
//    depend on how many other rows share the pass. The same experts, the same token-0 input row and
//    the same token-0 picks run a) as the pass's only token (M = 1) and b) inside a two-token pass
//    whose second token picks the same expert once and its slot is placed FIRST in that expert's run
//    (so token 0's sorted[] position moves within the run; a position-sensitive order would show).
//    The reference computes a row from its own operands in a fixed order: every token-0 slot's h and
//    y are bit-identical between the two passes (max |d| = 0). The dense op has no host row to check
//    -- its rows are RAD_DOMAIN_DEVICE (plugin/exl3i/rows.c:142-165) -- so the dense half of the task
//    is decided on the card: EXL3I_DEC_DOT=0 pins T = 1 to the WMMA form, EXL3I_MAD_GEMV=0 to nt_pass.
static void test_m_axis(int m) {
    const int64_t ne = 5, k = 2, W = 128, D = 256;
    RNG = 0xF00D1234u;                          /* the shared experts, once */
    const float gs = 12.f / std::sqrt((float)D), ds = 12.f / std::sqrt((float)W);
    std::vector<Expert> gu, dn;
    for (int64_t e = 0; e < ne; ++e) {
        gu.push_back(make_expert(m, 2 * W, D, true, gs));
        dn.push_back(make_expert(m, D, W, false, ds));
    }
    std::vector<uint16_t> a0((size_t)D), a1((size_t)D);
    for (auto& x : a0) x = f2bf(rndn());
    for (auto& x : a1) x = f2bf(rndn());
    const std::vector<int32_t> pick0 = {1, 3}, pick1 = {0, 1};   /* expert 1 shared */

    auto m_case = [&](int64_t n_tok, bool t1_first) {
        Case c{};
        c.m = m; c.h_rot = 1; c.W = W; c.D = D; c.a_bf16 = true;
        exl3i_rate_str(m, c.rate);
        c.rt.n_tok = n_tok; c.rt.top_k = k; c.rt.n_expert = ne; c.rt.T = n_tok * k;
        std::vector<std::vector<int32_t>> run((size_t)ne);
        for (int s = 0; s < k; ++s) run[(size_t)pick0[(size_t)s]].push_back(0 * (int32_t)k + s);
        if (n_tok == 2)
            for (int s = 0; s < k; ++s) {                 /* token 1's slot first in its run */
                auto& r = run[(size_t)pick1[(size_t)s]];
                r.insert(r.begin(), 1 * (int32_t)k + s);
            }
        c.rt.sorted.clear(); c.rt.off.assign((size_t)ne + 1, 0);
        for (int64_t e = 0; e < ne; ++e) {
            c.rt.off[(size_t)e] = (int32_t)c.rt.sorted.size();
            for (int32_t v : run[(size_t)e]) c.rt.sorted.push_back(v);
        }
        c.rt.off[(size_t)ne] = (int32_t)c.rt.sorted.size();
        c.gu = gu; c.dn = dn;
        c.a.assign((size_t)(n_tok * D), 0);
        std::copy(a0.begin(), a0.end(), c.a.begin());
        if (n_tok == 2) std::copy(a1.begin(), a1.end(), c.a.begin() + D);
        return c;
    };

    Case c1 = m_case(1, false), c2 = m_case(2, true);
    std::vector<uint16_t> h1, y1, h2, y2;
    if (ref_pair(c1, false, false, &h1, &y1) != RAD_OK) { fail("D: the M 1 reference refused a valid case"); return; }
    if (ref_pair(c2, false, false, &h2, &y2) != RAD_OK) { fail("D: the M 2 reference refused a valid case"); return; }
    const int32_t want[] = {0, 1};              /* token 0's slot ids */
    double dh = 0, dy = 0;
    for (int32_t id : want) {
        int64_t p1 = -1, p2 = -1;
        for (int64_t i = 0; i < c1.rt.T && p1 < 0; ++i) if (c1.rt.sorted[(size_t)i] == id) p1 = i;
        for (int64_t i = 0; i < c2.rt.T && p2 < 0; ++i) if (c2.rt.sorted[(size_t)i] == id) p2 = i;
        if (p1 < 0 || p2 < 0) { fail("D: a token-0 slot lost between the passes"); return; }
        if (std::memcmp(&h1[(size_t)(p1 * W)], &h2[(size_t)(p2 * W)], (size_t)W * 2) != 0 ||
            std::memcmp(&y1[(size_t)(p1 * D)], &y2[(size_t)(p2 * D)], (size_t)D * 2) != 0)
            { fail("D: the reference's row changed with the pass's M"); return; }
        for (int64_t n = 0; n < W; ++n)
            dh = std::max(dh, std::fabs((double)h2f(h1[(size_t)(p1 * W + n)]) - h2f(h2[(size_t)(p2 * W + n)])));
        for (int64_t n = 0; n < D; ++n)
            dy = std::max(dy, std::fabs((double)bf2f(y1[(size_t)(p1 * D + n)]) - bf2f(y2[(size_t)(p2 * D + n)])));
    }
    std::printf("D the M axis: rate %s, token 0's slots identical (max |d| h %.3g, y %.3g)\n", c1.rate, dh, dy);
}


static uint64_t fnv(const std::vector<uint16_t>& v) {
    uint64_t s = 0xcbf29ce484222325ull;
    for (uint16_t x : v) for (int b = 0; b < 2; ++b) { s ^= (x >> (8 * b)) & 0xFF; s *= 0x100000001b3ull; }
    return s;
}

static void test_glu() {
    static const struct { int m, h_rot; uint64_t h, y; } pin[] = {
        { 64, 0, 0xb1c2170bd5629042ull, 0x9a7fa2792d5a0138ull },
        { 40, 1, 0xba2ad470f134825cull, 0xed2a8322a6101b84ull },
    };
    for (const auto& q : pin) {
        RNG = 0x5EED0000ull + (uint64_t)q.m;
        Case c = make_case(q.m, 128, 256, 6, 2, 5, q.h_rot, 1, 2, 16, 2);
        std::vector<uint16_t> h0, y0, h1, y1;
        if (ref_pair(c, false, false, &h0, &y0) != RAD_OK) { fail("E: the reference refused"); continue; }
        if (fnv(h0) != q.h || fnv(y0) != q.y) {
            std::fprintf(stderr, "E m %d h_rot %d: h %016llx y %016llx\n", q.m, q.h_rot,
                         (unsigned long long)fnv(h0), (unsigned long long)fnv(y0));
            fail("E: a call without glu is not version 1's, bit for bit");
        }
        c.glu = "silu";
        if (ref_pair(c, false, false, &h1, &y1) != RAD_OK || h1 != h0 || y1 != y0) fail("E: glu silu != the absent key");
        c.glu = "gelu_tanh";
        if (ref_pair(c, false, false, &h1, &y1) != RAD_OK || h1 == h0) fail("E: gelu_tanh did not move h (control)");
    }
}

// F  the clip of the gated product (`limit`, interface version 3). The gate is clipped above and the up side on both
//    sides BEFORE the activation, as `swiglu_clamped` does (docs/OPS.md:267-270, libref/ref_glm.cpp:157-175). One case
//    per `glu` value runs three times: without the key (version 2's call), with a limit, and with the key at 0, which
//    must give the first one's bits. The limit is half the largest |gate| the oracle measured in that case, so the
//    clip bites in every case: measured here max |gate| is 56.4 at rate 4 and 47.8 at rate 2.5 (the printed line
//    carries the number), so Hy4's own value of 10 would bite here too -- a fixed constant would be a guess a changed
//    fixture can stop satisfying. The clipped run must move h and y and must clip at least one column: a limit that
//    bites nothing tests nothing.
static void test_limit(int m, const char* glu) {
    const int64_t W = 128, D = 256, ne = 6, k = 2, ntok = 5;
    RNG = 0xC1A0DE00ull + (uint64_t)m * 31u + (glu ? 7u : 1u);
    Case c = make_case(m, W, D, ne, k, ntok, 0, 1, 2, 16, 2);
    c.glu = glu;
    const bool gelu = glu && !std::strcmp(glu, "gelu_tanh");
    const int64_t T = c.rt.T;

    // the oracle: the gate and the up pre-activation of every owned column, in double
    std::vector<double> gv((size_t)(T * W)), uv((size_t)(T * W));
    std::vector<char> own((size_t)(T * W), 0);
    double gmax = 0;
    for (int64_t e = 0; e < ne; ++e) {
        if (c.rt.off[e + 1] == c.rt.off[e]) continue;
        const std::vector<float> G = full_weight(c.gu[e], m, 2 * W, D, true);
        for (int64_t i = c.rt.off[e]; i < c.rt.off[e + 1]; ++i) {
            if (c.rt.sorted[i] < 0) continue;
            const uint16_t* a = &c.a[(size_t)(c.rt.sorted[i] / k * D)];
            for (int64_t n = 0; n < W; ++n) {
                double g = 0, u = 0;
                for (int64_t kk = 0; kk < D; ++kk) {
                    const double x = bf2f(a[kk]);
                    g += (double)G[(size_t)(n * D + kk)] * x;
                    u += (double)G[(size_t)((W + n) * D + kk)] * x;
                }
                gv[(size_t)(i * W + n)] = g; uv[(size_t)(i * W + n)] = u; own[(size_t)(i * W + n)] = 1;
                gmax = std::max(gmax, std::fabs(g));
            }
        }
    }
    const double lim = gmax / 2.0;

    std::vector<uint16_t> h0, y0, h1, y1, h2, y2;
    if (ref_pair(c, false, false, &h0, &y0) != RAD_OK) { fail("F: the reference refused the case without a limit"); return; }
    c.has_limit = 1; c.limit = lim;
    if (ref_pair(c, false, false, &h1, &y1) != RAD_OK) { fail("F: the reference refused the case with a limit"); return; }
    c.limit = 0.0;
    if (ref_pair(c, false, false, &h2, &y2) != RAD_OK || h2 != h0 || y2 != y0) fail("F: a limit of 0 is not the absent key");

    double eh0 = 0, mh0 = 0, eh1 = 0, mh1 = 0;
    long nclip = 0;
    for (int64_t i = 0; i < T; ++i)
        for (int64_t n = 0; n < W; ++n) {
            if (!own[(size_t)(i * W + n)]) continue;
            const double g = gv[(size_t)(i * W + n)], u = uv[(size_t)(i * W + n)];
            const double gc = std::min(g, lim), uc = std::min(std::max(u, -lim), lim);
            nclip += (gc != g) + (uc != u);
            const double a0 = gelu ? gelu_tanh(g) : g / (1.0 + std::exp(-g));
            const double a1 = gelu ? gelu_tanh(gc) : gc / (1.0 + std::exp(-gc));
            const double r0 = h2f(h0[(size_t)(i * W + n)]), r1 = h2f(h1[(size_t)(i * W + n)]);
            eh0 = std::max(eh0, std::fabs(a0 * u - r0)); mh0 = std::max(mh0, std::fabs(r0));
            eh1 = std::max(eh1, std::fabs(a1 * uc - r1)); mh1 = std::max(mh1, std::fabs(r1));
        }
    char s[220];
    if (!(eh0 <= mh0 / 64) || !(eh1 <= mh1 / 64) || mh0 == 0 || mh1 == 0) {
        std::snprintf(s, sizeof s, "F m %d %s: h err %.3g of %.3g open, %.3g of %.3g clipped (bound 1/64)", m,
                      glu ? glu : "-", eh0, mh0, eh1, mh1);
        fail(s);
    }
    if (h1 == h0) fail("F: the limit did not move h (control)");
    if (y1 == y0) fail("F: the limit did not move y (control)");
    if (nclip < 1) {
        std::snprintf(s, sizeof s, "F m %d: the limit %.4g clipped no column (max |gate| %.4g)", m, lim, gmax);
        fail(s);
    }
    std::printf("F m %d %s: max |gate| %.4g, limit %.4g clips %ld columns, clipped h err %.3g of %.3g\n",
                m, glu ? glu : "-", gmax, lim, nclip, eh1, mh1);
}

// G  the four MoE families' op shapes (notes/moe-593-on-230.md section 6): the n_expert / top_k extremes
//    (256 / 8 Ornith, 128 / 8 Gemma 4 26B, 512 / 16 Hy4-flash, 512 / 8 Ling) and each family's glu and limit.
//    W is an expert width the rows admit; D stays 256: the op's K is any multiple of 128, and the family's
//    hidden (3072 Hy4, 2816 Gemma) is the block's K, not a different op shape. Ling runs once with its limit
//    and once without (the per-layer list reaches the op as one scalar a launch).
struct Family {
    const char* name;
    int64_t ne, k, W;
    const char* glu;
    double limit;   // 0: the key absent
};

static void test_families() {
    const Family fams[] = {
        { "qwen35moe (Ornith 1.5 35B-A3B)", 256, 8, 256, nullptr, 0.0 },
        { "gemma4 26B-A4B",                  128, 8, 768, "gelu_tanh", 0.0 },
        { "hy4-flash",                       512, 16, 128, nullptr, 10.0 },
        { "ling 3.0 flash, limit 10",        512, 8, 128, nullptr, 10.0 },
        { "ling 3.0 flash, no limit",        512, 8, 128, nullptr, 0.0 },
    };
    for (const Family& f : fams) {
        RNG = 0xFA4E0000ull + (uint64_t)f.ne * 131u + (uint64_t)f.k * 7u + (uint64_t)f.W + (f.limit > 0);
        const int64_t D = 256, ntok = 2;
        const int m = 64;
        Case c = make_case(m, f.W, D, f.ne, f.k, ntok, 0, 1, 2, 32, 2);
        c.glu = f.glu;
        if (f.limit > 0) { c.has_limit = 1; c.limit = f.limit; }
        const bool gelu = f.glu && !std::strcmp(f.glu, "gelu_tanh");
        const int64_t T = c.rt.T;
        std::vector<uint16_t> h, y;
        if (ref_pair(c, false, false, &h, &y) != RAD_OK) { fail("G: the reference refused a family shape"); continue; }
        double eh = 0, mh = 0, ey = 0, my = 0;
        long zbad = 0;
        for (int64_t e = 0; e < f.ne; ++e) {
            if (c.rt.off[e + 1] == c.rt.off[e]) continue;
            const std::vector<float> G = full_weight(c.gu[e], m, 2 * f.W, D, true), Dn = full_weight(c.dn[e], m, D, f.W, false);
            for (int64_t i = c.rt.off[e]; i < c.rt.off[e + 1]; ++i) {
                if (c.rt.sorted[i] < 0) continue;
                const uint16_t* a = &c.a[(size_t)(c.rt.sorted[i] / f.k * D)];
                for (int64_t n = 0; n < f.W; ++n) {
                    double g = 0, u = 0;
                    for (int64_t kk = 0; kk < D; ++kk) {
                        const double x = bf2f(a[kk]);
                        g += (double)G[(size_t)(n * D + kk)] * x;
                        u += (double)G[(size_t)((f.W + n) * D + kk)] * x;
                    }
                    const double gc = f.limit > 0 ? std::min(g, f.limit) : g;
                    const double uc = f.limit > 0 ? std::min(std::max(u, -f.limit), f.limit) : u;
                    const double want = (gelu ? gelu_tanh(gc) : gc / (1.0 + std::exp(-gc))) * uc;
                    const double got = h2f(h[(size_t)(i * f.W + n)]);
                    eh = std::max(eh, std::fabs(want - got)); mh = std::max(mh, std::fabs(got));
                }
                for (int64_t n = 0; n < D; ++n) {
                    double s = 0;
                    for (int64_t kk = 0; kk < f.W; ++kk) s += (double)Dn[(size_t)(n * f.W + kk)] * h2f(h[(size_t)(i * f.W + kk)]);
                    const double got = bf2f(y[(size_t)(i * D + n)]);
                    ey = std::max(ey, std::fabs(s - got)); my = std::max(my, std::fabs(got));
                }
            }
        }
        for (int64_t i = 0; i < T; ++i) {
            const bool zero = i < c.rt.off[0] || i >= c.rt.off[f.ne] || c.rt.sorted[i] < 0;
            for (int64_t n = 0; n < f.W; ++n) zbad += zero && h[(size_t)(i * f.W + n)] != 0;
            for (int64_t n = 0; n < D; ++n) zbad += zero && y[(size_t)(i * D + n)] != 0;
        }
        char s[160];
        char lmbuf[16];
        if (f.limit > 0) std::snprintf(lmbuf, sizeof lmbuf, "%.4g", f.limit); else std::snprintf(lmbuf, sizeof lmbuf, "absent");
        if (zbad) { std::snprintf(s, sizeof s, "G %s: a row no expert owns is not zero", f.name); fail(s); }
        if (!(eh <= mh / 64) || !(ey <= my / 64) || mh == 0 || my == 0) {
            std::snprintf(s, sizeof s, "G %s: h err %.3g of %.3g, y err %.3g of %.3g", f.name, eh, mh, ey, my);
            fail(s);
        }
        std::printf("G %s: n_expert %lld top_k %lld W %lld glu %s limit %s -- h err %.3g of %.3g, y err %.3g of %.3g\n",
                    f.name, (long long)f.ne, (long long)f.k, (long long)f.W, f.glu ? f.glu : "silu", lmbuf, eh, mh, ey, my);
    }
}

int main() {
    double worst[2] = {0, 0};
    const int rates[] = {32, 48, 64, 80, 96, 40, 66, 8, 122};   /* K 2, 3, 4, 5, 6, 2.5, 4.125, 0.5, 7.625 */
    int n = 0;
    for (int m : rates) {
        test_values(m, 128, 256, 6, 2, 5, worst); ++n;
        test_invariants(m);
    }
    test_m_axis(64); test_m_axis(40);   /* the M axis at an integer and a fractional rate */
    test_values(64, 256, 128, 4, 4, 3, worst); ++n;      /* W > D, every token to every expert */
    test_values(48, 128, 128, 16, 1, 9, worst); ++n;     /* top_k 1 */
    for (int m : {64, 40, 122}) { test_values(m, 128, 256, 6, 2, 5, worst, "gelu_tanh"); ++n; }
    std::printf("A values: %d cases, max |err| / max |ref|: h %.3g, y %.3g (bound 1/64 = 0.0156)\n", n, worst[0], worst[1]);
    std::printf("B invariants: %zu rates (stacked == pointer, one class == two, the h_rot pair, the zero rule)\n",
                sizeof rates / sizeof rates[0]);
    test_refusals();
    std::printf("C refusals: 27\n");
    test_glu();
    std::printf("E glu: 2 pinned version 1 calls, silu == absent, gelu_tanh moves h\n");
    for (int m : {64, 40}) { test_limit(m, nullptr); test_limit(m, "gelu_tanh"); }
    std::printf("F limit: 4 cases (both glu values, each open and clipped), limit 0 == absent, 6 refusals\n");
    test_families();
    std::printf("G families: 5 op shapes (256 / 8, 128 / 8 gelu_tanh, 512 / 16 with the limit, 512 / 8 with and without it)\n");
    std::printf(FAILS ? "FAIL (%d)\n" : "PASS\n", FAILS);
    return FAILS ? 1 : 0;
}
