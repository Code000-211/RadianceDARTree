// test_moe.hip -- the routed-expert rows (exl3i_moe_gate_up / exl3i_moe_down) on the device against the host reference
// (moe_ref.c), through the plugin ABI: the tables through the rows' layout / relayout hooks (unrelayout gives the plane
// back), the scratch hook, launch. Usage:
//   test_moe EXL3I.so            the oracle tests (the last line is PASS or FAIL with the count)
//   test_moe EXL3I.so --bench    timing beside exl3i_dense at the same shape and rate (not a test)
// Sections:
//   A  values, device vs reference, per case: gate_up's h (h_rot 0), down's y fed the REFERENCE's h (down alone), and
//      the device pair's y (h_rot 1: gate_up -> down on the device), for both silu and gelu_tanh (`glu`). TOLERANCE, not bytes: the device's input rotation
//      rounds once where the reference rounds twice (rotate128, exl3r4d_common.hip.h: ~4e-5 of elements differ by one
//      fp16 ulp), its sums are the WMMA's order and the output rotation's tile order, not ascending k. Bounds, a case:
//      h (f16, 11 bits): max |err| <= max |ref| / 256; y (bf16, 8 bits: ONE ulp at the top of a binade is 1/256 .. 1/128
//      of the value, and a sum that lands on a rounding boundary flips it): max |err| <= max |ref| / 128, i.e. one bf16
//      ulp of the largest output. The measured maxima are printed. Rows no expert owns must be exactly zero, and every row is prefilled with NaN before the launch.
//      experts, protected rows, dropped slots, holes; a f16 and bf16.
//   B  bit-exact device invariants: pointer tables == stacked tables; one class == two classes; the h_rot 1 pair's y ==
//      the h_rot 0 pair's y; the decode form == the prefill form on the same rows (EXL3I_MOE_FORM); a launch repeated.
//   C  refusals at launch.
#include <hip/hip_runtime.h>
#include "moe_fixture.h"
#include "exl3i_moe_dev.h"

#include <chrono>
#include <cstdlib>
#include <dlfcn.h>
#include <string>

using namespace moefx;

#define HIPCHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

static int FAILS = 0;
static void fail(const std::string& what) { ++FAILS; std::fprintf(stderr, "FAIL: %s\n", what.c_str()); }

struct Plugin {
    void* h = nullptr;
    const RadKernelInfo *gu = nullptr, *dn = nullptr, *dense = nullptr;
    const RadPluginInfo* info = nullptr;
};
static Plugin PI;

static void open_plugin(const char* path) {
    PI.h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!PI.h) { std::fprintf(stderr, "dlopen %s: %s\n", path, dlerror()); std::exit(2); }
    auto ver = (uint32_t (*)())dlsym(PI.h, "rad_plugin_abi_version");
    auto inf = (const RadPluginInfo* (*)())dlsym(PI.h, "rad_plugin_info");
    auto cnt = (int (*)())dlsym(PI.h, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(PI.h, "rad_kernel_at");
    if (!ver || !inf || !cnt || !at || ver() != RAD_ABI_VERSION) { std::fprintf(stderr, "%s: not an ABI %d plugin\n", path, RAD_ABI_VERSION); std::exit(2); }
    PI.info = inf();
    for (int i = 0; i < cnt(); ++i) {
        const RadKernelInfo* r = at(i);
        if (r->domain != RAD_DOMAIN_DEVICE) continue;
        if (!std::strcmp(r->op, EXL3I_OP_MOE_GU) && !PI.gu) PI.gu = r;
        if (!std::strcmp(r->op, EXL3I_OP_MOE_DN) && !PI.dn) PI.dn = r;
        if (!std::strcmp(r->op, EXL3I_OP_NT) && !PI.dense) PI.dense = r;
    }
    if (!PI.gu || !PI.dn || !PI.dense) { std::fprintf(stderr, "%s: the routed-expert rows are missing\n", path); std::exit(2); }
}

// device memory owned by a case
struct Arena {
    std::vector<void*> a;
    void* get(size_t n) { void* d; HIPCHECK(hipMalloc(&d, n ? n : 16)); a.push_back(d); return d; }
    void* up(const void* h, size_t n) { void* d = get(n); HIPCHECK(hipMemcpy(d, h, n, hipMemcpyHostToDevice)); return d; }
    ~Arena() { for (void* p : a) (void)hipFree(p); }
};

// One op's device operands: every table entry through the row's layout hooks, then a device pointer table or a stack.
struct DevOp {
    std::vector<RadTensor> t;
    std::vector<RadParam> p;
    void* scratch = nullptr;
    int64_t scratch_bytes = 0;
};

static int build_dev(const Case& c, int op, bool stacked, bool one_class, const RadTensor& x, const RadTensor& y, Arena& ar,
                     DevOp* d, const HostOp& ho) {
    const bool gate_up = op == EXL3I_MOE_GATE_UP;
    const RadKernelInfo* row = gate_up ? PI.gu : PI.dn;
    const Exl3iMoePos* at = exl3i_moe_positions(op);
    const int64_t N = gate_up ? 2 * c.W : c.D, K = gate_up ? c.D : c.W, ne = c.rt.n_expert;
    d->p = ho.p;
    d->t.assign((size_t)at->n_opd, RadTensor{});
    d->t[(size_t)at->x] = x;
    d->t[(size_t)at->y] = y;
    d->t[(size_t)at->sorted] = vec_t(ar.up(c.rt.sorted.data(), (size_t)c.rt.T * 4), RAD_I32, c.rt.T);
    d->t[(size_t)at->offset] = vec_t(ar.up(c.rt.off.data(), (size_t)(ne + 1) * 4), RAD_I32, ne + 1);
    RadEncoding enc_gu, enc_dn;
    if (exl3i_encoding_make(c.m, EXL3I_CB_MAD, 1, 2 * c.W, c.D, &enc_gu) != RAD_OK ||
        exl3i_encoding_make(c.m, EXL3I_CB_MAD, 0, c.D, c.W, &enc_dn) != RAD_OK)
        return RAD_E_INVAL;
    const int n_class = one_class ? 1 : 2;
    for (int cl = 0; cl < n_class; ++cl)
        for (int p = 0; p < EXL3I_MP_N; ++p) {
            const int opd = at->plane[cl][p];
            if (opd < 0 || (p == EXL3I_MP_DN_SUH && !c.h_rot)) continue;
            const int64_t ent = exl3i_moe_class_entries(ne, n_class, cl);
            const bool rec = p == EXL3I_MP_RECORD;
            const RadEncoding* enc = (gate_up && p != EXL3I_MP_DN_SUH) ? &enc_gu : &enc_dn;
            const int plane = rec ? EXL3I_PLANE_RECORD : p == EXL3I_MP_SVH ? EXL3I_PLANE_SVH
                              : p == EXL3I_MP_SUH1 ? EXL3I_PLANE_SUH1 : EXL3I_PLANE_SUH;
            std::vector<std::vector<char>> stored((size_t)ent);
            RadLayout L{};
            for (int64_t j = 0; j < ent; ++j) {
                const int64_t e = j * n_class + cl;
                const void* src = rec ? (const void*)(gate_up ? c.gu : c.dn)[(size_t)e].rec.data()
                                      : (const void*)scale_of(c, gate_up, p, e)->data();
                const int64_t numel = rec ? 0 : (int64_t)scale_of(c, gate_up, p, e)->size();
                RadTensor pl = rec ? mat_t((void*)src, RAD_U32, N / 16, exl3i_row_words(K, c.m))
                                   : p == EXL3I_MP_SVH ? mat_t((void*)src, RAD_F16, numel, 1) : mat_t((void*)src, RAD_F16, 1, numel);
                int sel = plane;
                int rc = row->layout(d->p.data(), (int)d->p.size(), opd, enc, &sel, &pl, 1, &L);
                if (rc != RAD_OK) return rc;
                stored[(size_t)j].resize((size_t)L.bytes);
                rc = row->relayout(d->p.data(), (int)d->p.size(), opd, enc, &sel, &pl, 1, stored[(size_t)j].data(), L.bytes);
                if (rc != RAD_OK) return rc;
                const size_t pb = rec ? (size_t)(N / 16 * exl3i_row_words(K, c.m)) * 4 : (size_t)numel * 2;
                std::vector<char> back(pb);
                RadTensor pbk = pl; pbk.data = back.data();
                rc = row->unrelayout(d->p.data(), (int)d->p.size(), opd, enc, &sel, stored[(size_t)j].data(), L.bytes, &pbk, 1);
                if (rc != RAD_OK || std::memcmp(back.data(), src, pb)) fail("unrelayout does not give the plane back");
            }
            RadTensor t{};
            t.dtype = L.dtype;
            t.rank = 1 + L.rank;
            t.shape[0] = ent;
            int64_t numel = 1;
            for (uint32_t r = 0; r < L.rank; ++r) { t.shape[1 + r] = L.shape[r]; numel *= L.shape[r]; }
            for (int r = (int)L.rank, acc = 1; r >= 1; --r) { t.stride[r] = acc; acc *= (int)t.shape[r]; }
            if (stacked) {
                std::vector<char> all((size_t)(ent * L.bytes));
                for (int64_t j = 0; j < ent; ++j) std::memcpy(all.data() + j * L.bytes, stored[(size_t)j].data(), (size_t)L.bytes);
                t.data = ar.up(all.data(), all.size());
                t.stride[0] = numel;
            } else {
                std::vector<void*> ptr((size_t)ent);
                for (int64_t j = 0; j < ent; ++j) ptr[(size_t)j] = ar.up(stored[(size_t)j].data(), (size_t)L.bytes);
                t.data = ar.up(ptr.data(), ptr.size() * sizeof(void*));
                t.stride[0] = 0;
            }
            d->t[(size_t)opd] = t;
        }
    RadArgs a{};
    a.p = d->p.data(); a.n_p = (int)d->p.size();
    d->scratch_bytes = row->scratch(&a);
    if (d->scratch_bytes < 0) return RAD_E_SCRATCH;
    d->scratch = ar.get((size_t)d->scratch_bytes);
    return RAD_OK;
}

static int launch(const RadKernelInfo* row, const DevOp& d) {
    RadArgs a{};
    a.t = d.t.data(); a.n_t = (int)d.t.size(); a.p = d.p.data(); a.n_p = (int)d.p.size();
    a.scratch = d.scratch; a.scratch_bytes = d.scratch_bytes; a.world_size = 1;
    return row->launch(&a, nullptr);
}

// The pair on the device. h_in: when not null, down reads THIS h (the reference's) instead of the device gate_up's.
struct DevRun { std::vector<uint16_t> h, y; int rc = 0; };
static DevRun run_dev(const Case& c, bool stacked, bool one_class, const std::vector<uint16_t>* h_in = nullptr) {
    DevRun r;
    Arena ar;
    const int64_t T = c.rt.T;
    r.h.assign((size_t)(T * c.W), 0x7E00);
    r.y.assign((size_t)(T * c.D), 0x7FC0);
    void* dx = ar.up(c.a.data(), c.a.size() * 2);
    void* dh = ar.up(r.h.data(), r.h.size() * 2);
    void* dy = ar.up(r.y.data(), r.y.size() * 2);
    HostOp hg, hd;
    const RadTensor tx = mat_t(dx, c.a_bf16 ? RAD_BF16 : RAD_F16, c.rt.n_tok, c.D), th = mat_t(dh, RAD_F16, T, c.W);
    const RadTensor ty = mat_t(dy, RAD_BF16, T, c.D);
    build_op(c, EXL3I_MOE_GATE_UP, false, one_class, tx, th, &hg);   // for the params only
    build_op(c, EXL3I_MOE_DOWN, false, one_class, th, ty, &hd);
    DevOp g, d;
    if ((r.rc = build_dev(c, EXL3I_MOE_GATE_UP, stacked, one_class, tx, th, ar, &g, hg)) != RAD_OK) return r;
    if ((r.rc = build_dev(c, EXL3I_MOE_DOWN, stacked, one_class, th, ty, ar, &d, hd)) != RAD_OK) return r;
    if ((r.rc = launch(PI.gu, g)) != RAD_OK) return r;
    HIPCHECK(hipDeviceSynchronize());
    HIPCHECK(hipMemcpy(r.h.data(), dh, r.h.size() * 2, hipMemcpyDeviceToHost));
    if (h_in) HIPCHECK(hipMemcpy(dh, h_in->data(), h_in->size() * 2, hipMemcpyHostToDevice));
    if ((r.rc = launch(PI.dn, d)) != RAD_OK) return r;
    HIPCHECK(hipDeviceSynchronize());
    HIPCHECK(hipMemcpy(r.y.data(), dy, r.y.size() * 2, hipMemcpyDeviceToHost));
    return r;
}

struct Err { double e = 0, m = 0; long zbad = 0; };
static Err cmp(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref, const Case& c, int64_t width, bool bf) {
    Err r;
    const int64_t ne = c.rt.n_expert;
    for (int64_t i = 0; i < c.rt.T; ++i) {
        const bool zero = i < c.rt.off[0] || i >= c.rt.off[(size_t)ne] || c.rt.sorted[(size_t)i] < 0;
        for (int64_t n = 0; n < width; ++n) {
            const uint16_t g = got[(size_t)(i * width + n)], f = ref[(size_t)(i * width + n)];
            if (zero) { r.zbad += g != 0; continue; }
            const double a = bf ? bf2f(g) : h2f(g), b = bf ? bf2f(f) : h2f(f), d = std::fabs(a - b);
            if (!(d <= r.e)) r.e = d == d ? d : 1e30;   /* a NaN (a row not written) is an infinite error */
            if (std::fabs(b) > r.m) r.m = std::fabs(b);
        }
    }
    return r;
}

static double WORST[3];
static long NCASE = 0, NROWS = 0;

static void test_case(const char* name, Case c) {
    char s[256];
    ++NCASE;
    NROWS += c.rt.T;
    // references: the h_rot 0 pair (h0, y0) and gate_up's rotated h (h1)
    std::vector<uint16_t> h0, y0, h1, y1;
    c.h_rot = 0;
    if (ref_pair(c, false, false, &h0, &y0) != RAD_OK) { fail(std::string(name) + ": the reference refused"); return; }
    c.h_rot = 1;
    if (ref_pair(c, false, false, &h1, &y1) != RAD_OK || y1 != y0) { fail(std::string(name) + ": the reference's h_rot pair"); return; }
    // device: h_rot 0, down fed the reference's h
    c.h_rot = 0;
    const DevRun a = run_dev(c, false, false, &h0);
    if (a.rc != RAD_OK) { std::snprintf(s, sizeof s, "%s: device launch rc %d", name, a.rc); fail(s); return; }
    const Err eh = cmp(a.h, h0, c, c.W, false), ey = cmp(a.y, y0, c, c.D, true);
    // device: the h_rot 1 pair end to end
    c.h_rot = 1;
    const DevRun b = run_dev(c, false, false);
    if (b.rc != RAD_OK) { std::snprintf(s, sizeof s, "%s: device h_rot launch rc %d", name, b.rc); fail(s); return; }
    const Err ep = cmp(b.y, y0, c, c.D, true), er = cmp(b.h, h1, c, c.W, false);
    const double tol = 1.0 / 256, toly = 1.0 / 128;
    if (!(eh.e <= eh.m * tol) || !(ey.e <= ey.m * toly) || !(ep.e <= ep.m * toly) || !(er.e <= er.m * tol) || eh.zbad || ey.zbad ||
        ep.zbad || er.zbad) {
        std::snprintf(s, sizeof s, "%s: h %.3g / %.3g, y(ref h) %.3g / %.3g, pair y %.3g / %.3g, rot h %.3g / %.3g, nonzero "
                      "zero-rows %ld", name, eh.e, eh.m, ey.e, ey.m, ep.e, ep.m, er.e, er.m, eh.zbad + ey.zbad + ep.zbad + er.zbad);
        fail(s);
    }
    if (eh.m > 0) WORST[0] = std::max(WORST[0], eh.e / eh.m);
    if (ey.m > 0) WORST[1] = std::max(WORST[1], ey.e / ey.m);
    if (ep.m > 0) WORST[2] = std::max(WORST[2], ep.e / ep.m);
}

static void test_values() {
    const int rates[] = {32, 48, 64, 80, 96, 40, 66, 8, 122};
    char nm[128];
    for (int m : rates) {
        // 1 token (decode), 3 tokens with drops and protected rows, 16 (the decode band's top), 17 (prefill form)
        std::snprintf(nm, sizeof nm, "A m%d tok1", m);  test_case(nm, make_case(m, 128, 256, 4, 2, 1, 0));
        std::snprintf(nm, sizeof nm, "A m%d tok3", m);  test_case(nm, make_case(m, 128, 256, 9, 2, 3, 0, 2, 1, 40, 1, false));
        std::snprintf(nm, sizeof nm, "A m%d tok16", m); test_case(nm, make_case(m, 256, 256, 9, 8, 16, 0, 1, 0, 16, 2));
        std::snprintf(nm, sizeof nm, "A m%d tok17", m); test_case(nm, make_case(m, 256, 256, 9, 8, 17, 0, 1, 3, 16, 2));
    }
    // more experts, top_k 1 / 8, long runs (several units an expert), empty experts
    test_case("A k4 e64 k8 tok100", make_case(64, 128, 384, 64, 8, 100, 0, 1, 0, 8, 5));
    test_case("A k4 e64 k8 tok100 sparse", make_case(64, 128, 384, 64, 8, 100, 0, 5, 7, 8, 5));
    test_case("A k2.5 e4 k1 tok700", make_case(40, 128, 128, 4, 1, 700, 0, 1, 0, 0, 0, false));
    test_case("A k3 e9 k2 tok300", make_case(48, 384, 256, 9, 2, 300, 0, 2, 5, 30, 9));
    test_case("A k4 e1 k1 tok5", make_case(64, 128, 128, 1, 1, 5, 0));
    {   // every slot dropped: no expert owns a row
        Case c = make_case(64, 128, 128, 4, 2, 4, 0, 1, 0, 256, 0);
        test_case("A all dropped", c);
    }
    for (int m : {64, 40, 122}) {   // Gemma 4 experts: gelu_tanh(gate) * up, both forms
        Case c = make_case(m, 128, 256, 4, 2, 1, 0);
        c.glu = "gelu_tanh";
        std::snprintf(nm, sizeof nm, "A m%d tok1 gelu_tanh", m);  test_case(nm, c);
        c = make_case(m, 256, 256, 9, 8, 17, 0, 1, 3, 16, 2);
        c.glu = "gelu_tanh";
        std::snprintf(nm, sizeof nm, "A m%d tok17 gelu_tanh", m); test_case(nm, c);
    }
    std::printf("A values: %ld cases, %ld sorted rows; max |err| / max |ref|: gate_up h %.3g, down y (reference h) %.3g, "
                "device pair y %.3g (bounds: h 1/256 = 0.0039, y 1/128 = 0.0078, one bf16 ulp)\n", NCASE, NROWS, WORST[0], WORST[1], WORST[2]);
}

static void test_invariants() {
    long n = 0;
    for (int m : {64, 40, 8, 112}) {
        for (int ntok : {3, 40}) {
            Case c = make_case(m, 256, 256, 9, 4, ntok, 0, 1, 2, 24, 2);
            char s[160];
            const DevRun base = run_dev(c, false, false);
            if (base.rc != RAD_OK) { fail("B: launch"); continue; }
            const DevRun again = run_dev(c, false, false);
            const DevRun st = run_dev(c, true, false), oc = run_dev(c, false, true);
            c.h_rot = 1;
            const DevRun hr = run_dev(c, false, false);
            c.h_rot = 0;
            setenv("EXL3I_MOE_FORM", ntok <= 16 ? "prefill" : "decode", 1);
            const DevRun of = run_dev(c, false, false);
            unsetenv("EXL3I_MOE_FORM");
            struct { const char* what; bool ok; } chk[] = {
                { "a repeated launch", again.h == base.h && again.y == base.y },
                { "stacked tables == pointer tables", st.rc == RAD_OK && st.h == base.h && st.y == base.y },
                { "one class == two classes", oc.rc == RAD_OK && oc.h == base.h && oc.y == base.y },
                { "the h_rot 1 pair's y == the h_rot 0 pair's", hr.rc == RAD_OK && hr.y == base.y && hr.h != base.h },
                { "the other form (decode / prefill) on the same rows", of.rc == RAD_OK && of.h == base.h && of.y == base.y },
            };
            for (auto& k : chk) {
                ++n;
                if (!k.ok) { std::snprintf(s, sizeof s, "B m%d tok%d: %s", m, ntok, k.what); fail(s); }
            }
        }
    }
    std::printf("B invariants (bit-exact): %ld checks over 4 rates x {3, 40} tokens\n", n);
}

static void test_refusals() {
    Case c = make_case(64, 128, 128, 4, 2, 3, 1);
    Arena ar;
    const int64_t T = c.rt.T;
    void* dx = ar.get(c.a.size() * 2);
    void* dh = ar.get((size_t)(T * c.W) * 2);
    HostOp hg;
    const RadTensor tx = mat_t(dx, RAD_BF16, c.rt.n_tok, c.D), th = mat_t(dh, RAD_F16, T, c.W);
    build_op(c, EXL3I_MOE_GATE_UP, false, false, tx, th, &hg);
    DevOp g;
    if (build_dev(c, EXL3I_MOE_GATE_UP, false, false, tx, th, ar, &g, hg) != RAD_OK || launch(PI.gu, g) != RAD_OK) { fail("C: the base case"); return; }
    int n = 0;
    auto expect = [&](const char* what, DevOp q, int want) {
        ++n;
        const int rc = launch(PI.gu, q);
        if (rc != want) { char s[160]; std::snprintf(s, sizeof s, "C: %s: rc %d, want %d", what, rc, want); fail(s); }
    };
    { DevOp q = g; q.p[7] = RAD_INT("h_rot", 3); expect("h_rot 3", q, RAD_E_INVAL); }
    { DevOp q = g; q.p[6] = RAD_STR("codebook", "mul1"); expect("codebook mul1", q, RAD_E_DTYPE); }
    { DevOp q = g; q.p[5] = RAD_STR("dtype", "exl3k4"); expect("dtype exl3k4", q, RAD_E_DTYPE); }
    { DevOp q = g; q.p[8] = RAD_INT("a_rot", 1); expect("a_rot 1", q, RAD_E_INVAL); }
    { DevOp q = g; q.t[EXL3I_GU_DN_SUH].data = nullptr; expect("h_rot without dn_suh", q, RAD_E_INVAL); }
    { DevOp q = g; q.t[EXL3I_GU_SVH_ODD].data = nullptr; expect("odd tables partly absent", q, RAD_E_INVAL); }
    { DevOp q = g; q.t[EXL3I_GU_RECORD].dtype = RAD_U32; expect("a record not in the stored form", q, RAD_E_DTYPE); }
    { DevOp q = g; q.t[EXL3I_GU_H].shape[1] = 256; expect("h width", q, RAD_E_SHAPE); }
    { DevOp q = g; q.scratch_bytes = 64; expect("scratch too small", q, RAD_E_SCRATCH); }
    { DevOp q = g; q.t[EXL3I_GU_A].dtype = RAD_F32; expect("a f32", q, RAD_E_DTYPE); }
    { DevOp q = g; q.p.push_back(RAD_STR("glu", "gelu")); expect("glu gelu", q, RAD_E_DTYPE); }
    {
        void* dy = ar.get((size_t)(T * c.D) * 2);
        HostOp hd;
        const RadTensor ty = mat_t(dy, RAD_BF16, T, c.D);
        build_op(c, EXL3I_MOE_DOWN, false, false, th, ty, &hd);
        DevOp d;
        if (build_dev(c, EXL3I_MOE_DOWN, false, false, th, ty, ar, &d, hd) != RAD_OK) { fail("C: down base build"); }
        else {
            DevOp q = d;
            q.p.push_back(RAD_STR("glu", "silu"));
            ++n;
            const int rc = launch(PI.dn, q);
            if (rc != RAD_E_INVAL) { char s[160]; std::snprintf(s, sizeof s, "C: down glu: rc %d, want %d", rc, RAD_E_INVAL); fail(s); }
        }
    }
    HIPCHECK(hipDeviceSynchronize());
    std::printf("C refusals: %d\n", n);
}

// ============================================================================= --bench
static double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
template <class F>
static double time_us(F&& f, int iters) {
    {   // warm up for 30 ms: the card's clocks ramp (the first measurements of a cold card read up to 2x high)
        const double t0 = now_us();
        do { for (int i = 0; i < 4; ++i) f(); HIPCHECK(hipDeviceSynchronize()); } while (now_us() - t0 < 30000.0);
    }
    double best = 1e30;
    for (int rep = 0; rep < 7; ++rep) {
        const double t0 = now_us();
        for (int i = 0; i < iters; ++i) f();
        HIPCHECK(hipDeviceSynchronize());
        best = std::min(best, (now_us() - t0) / iters);
    }
    return best;
}

// One layer's routed experts at [2 W, D] / [D, W], ne experts, top_k: the two MoE ops at n_tok tokens, beside
// exl3i_dense on ONE expert's stored weight (the same bytes) at M = 1 and at M = the mean rows a live expert.
static void bench(int m, int64_t W, int64_t D, int64_t ne, int64_t k) {
    char rate[16];
    exl3i_rate_str(m, rate);
    std::printf("\nK %s, experts %lld x [gate_up %lldx%lld, down %lldx%lld], top_k %lld (us; dense = exl3i_dense f16 row on one "
                "expert's weight)\n", rate, (long long)ne, (long long)(2 * W), (long long)D, (long long)D, (long long)W, (long long)k);
    std::printf("%6s %6s %5s | %9s %9s %9s | %9s %9s | %10s %10s | %9s\n", "tokens", "rows", "live", "gate_up", "down", "pair",
                "gu/expert", "dn/expert", "dense gu", "dense dn", "tok/s/lyr");
    for (int64_t ntok : {1, 2, 4, 8, 16, 64, 256, 1024}) {
        RNG = 0x1234567ull + (uint64_t)ntok;
        Case c = make_case(m, W, D, ne, k, ntok, 1);
        Arena ar;
        const int64_t T = c.rt.T;
        void* dx = ar.up(c.a.data(), c.a.size() * 2);
        void* dh = ar.get((size_t)(T * W) * 2);
        void* dy = ar.get((size_t)(T * D) * 2);
        const RadTensor tx = mat_t(dx, RAD_BF16, ntok, D), th = mat_t(dh, RAD_F16, T, W), ty = mat_t(dy, RAD_BF16, T, D);
        HostOp hg, hd;
        build_op(c, EXL3I_MOE_GATE_UP, false, false, tx, th, &hg);
        build_op(c, EXL3I_MOE_DOWN, false, false, th, ty, &hd);
        DevOp g, d;
        if (build_dev(c, EXL3I_MOE_GATE_UP, false, false, tx, th, ar, &g, hg) != RAD_OK ||
            build_dev(c, EXL3I_MOE_DOWN, false, false, th, ty, ar, &d, hd) != RAD_OK) { std::printf("build failed\n"); return; }
        int live = 0;
        for (int64_t e = 0; e < ne; ++e) live += c.rt.off[(size_t)e + 1] > c.rt.off[(size_t)e];
        const int it = ntok <= 16 ? 200 : ntok <= 256 ? 30 : 8;
        const double tg = time_us([&] { if (launch(PI.gu, g) != RAD_OK) std::exit(3); }, it);
        const double td = time_us([&] { if (launch(PI.dn, d) != RAD_OK) std::exit(3); }, it);
        const double tp = time_us([&] { if (launch(PI.gu, g) != RAD_OK || launch(PI.dn, d) != RAD_OK) std::exit(3); }, it);
        // the dense row on expert 0's stored planes (the same stored form), at M = ceil(rows / live)
        const int64_t Md = live ? (T + live - 1) / live : 1;
        double dense[2] = {0, 0};
        for (int proj = 0; proj < 2; ++proj) {
            const int64_t N = proj ? D : 2 * W, K = proj ? W : D;
            char cbn[8] = "mad", act[8] = "f16";
            std::vector<RadParam> p = { RAD_INT("M", Md), RAD_INT("N", N), RAD_INT("K", K), RAD_STR("rate", rate),
                                        RAD_STR("codebook", cbn), RAD_STR("act", act) };
            const DevOp& src = proj ? d : g;
            const Exl3iMoePos* at = exl3i_moe_positions(proj ? EXL3I_MOE_DOWN : EXL3I_MOE_GATE_UP);
            auto ent0 = [&](int plane, uint32_t dt, int64_t r0, int64_t r1) {
                void* p0 = nullptr;   // the pointer table's first entry (device memory: read it back)
                HIPCHECK(hipMemcpy(&p0, src.t[(size_t)at->plane[0][plane]].data, sizeof p0, hipMemcpyDeviceToHost));
                return mat_t(p0, dt, r0, r1);
            };
            std::vector<RadTensor> t(EXL3I_N_OPD);
            std::vector<uint16_t> xa((size_t)(Md * K));
            for (auto& v : xa) v = f2h(rndn());
            t[EXL3I_OPD_A] = mat_t(ar.up(xa.data(), xa.size() * 2), RAD_F16, Md, K);
            t[EXL3I_OPD_RECORD] = ent0(EXL3I_MP_RECORD, EXL3I_DT_TILES, N / 16, exl3i_row_words(K, m));
            t[EXL3I_OPD_SUH] = ent0(EXL3I_MP_SUH, RAD_F16, 1, K);
            t[EXL3I_OPD_SVH] = ent0(EXL3I_MP_SVH, RAD_F16, N, 1);
            if (!proj) t[EXL3I_OPD_SUH1] = ent0(EXL3I_MP_SUH1, RAD_F16, 1, K);
            t[EXL3I_OPD_Y] = mat_t(ar.get((size_t)(Md * N) * 2), RAD_BF16, Md, N);
            RadArgs a{};
            a.t = t.data(); a.n_t = (int)t.size(); a.p = p.data(); a.n_p = (int)p.size(); a.world_size = 1;
            a.scratch_bytes = PI.dense->scratch(&a);
            a.scratch = ar.get((size_t)a.scratch_bytes);
            if (PI.dense->launch(&a, nullptr) != RAD_OK) { std::printf("dense launch failed\n"); return; }
            dense[proj] = time_us([&] { if (PI.dense->launch(&a, nullptr) != RAD_OK) std::exit(3); }, it);
        }
        std::printf("%6lld %6lld %5d | %9.1f %9.1f %9.1f | %9.2f %9.2f | %7.1f@%-2lld %7.1f@%-2lld | %9.0f\n", (long long)ntok,
                    (long long)T, live, tg, td, tp, live ? tg / live : 0, live ? td / live : 0, dense[0], (long long)Md, dense[1],
                    (long long)Md, ntok * 1e6 / tp);
    }
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: test_moe EXL3I.so [--bench]\n"); return 2; }
    open_plugin(argv[1]);
    std::printf("plugin: %s %s -- %s\n", PI.info->name, PI.info->version, PI.info->description);
    if (argc > 2 && !std::strcmp(argv[2], "--bench")) {
        for (int m : {32, 40, 48, 64, 80, 96}) bench(m, 640, 2048, 128, 8);
        bench(64, 1536, 4096, 256, 8);
        return 0;
    }
    test_values();
    test_invariants();
    test_refusals();
    std::printf(FAILS ? "FAIL (%d)\n" : "PASS\n", FAILS);
    return FAILS ? 1 : 0;
}
