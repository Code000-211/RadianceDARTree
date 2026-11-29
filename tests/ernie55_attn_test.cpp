/* ernie55_attn_test.cpp -- static declare/step/schema tests for ErnieHca and ErnieDsa (IQ8R trunk). */
#include "arch_fakes.h"

#include "../arch/common/rad_block_ernie_dsa.h"
#include "../arch/common/rad_block_ernie_hca.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {
using namespace rad::arch;

RadEncoding rad_enc_iq8r() {
    RadEncoding e{};
    rad_enc_copy_str(e.scheme, "affine");
    rad_enc_copy_str(e.transform, "fwht128");
    e.n_planes = 3;
    rad_enc_copy_str(e.plane[0].role, "codes");
    e.plane[0].kind = RAD_PLANE_TILED;
    e.plane[0].dtype = RAD_I8;
    e.plane[0].block[0] = 1;
    e.plane[0].block[1] = 1;
    rad_enc_copy_str(e.plane[1].role, "scale");
    e.plane[1].kind = RAD_PLANE_TILED;
    e.plane[1].dtype = RAD_U8;
    e.plane[1].block[0] = 1;
    e.plane[1].block[1] = RAD_I8_GROUP_WIDE;
    rad_enc_copy_str(e.plane[2].role, "scale.1");
    e.plane[2].kind = RAD_PLANE_TILED;
    e.plane[2].dtype = RAD_BF16;
    e.plane[2].block[0] = 1;
    e.plane[2].block[1] = 0;
    return e;
}

void ernie_attn_encs(RadBuilder& b) {
    const auto iq8r = rad_enc_iq8r();
    const auto bf16 = rad_enc_plain(RAD_BF16);
    b.encs = {
        { "attn_kv_a_rope", bf16 },
        { "attn_comp_proj", bf16 },
        { "attn_idx_wk", bf16 },
        { "attn_q_a", iq8r },
        { "attn_q_up", iq8r },
        { "attn_q_b", iq8r },
        { "attn_kv", iq8r },
        { "attn_wo_a", iq8r },
        { "attn_gate", iq8r },
        { "attn_output", iq8r },
        { "attn_idx_wq_b", iq8r },
    };
}

Geom attn_geom(int world = 1, int rank = 0, int64_t max_tok = 256, int64_t max_ctx = 4096) {
    Geom g{};
    g.n_layer = 43;
    g.n_embd = 4096;
    g.head_dim = 512;
    g.n_head = g.n_head_all = 64;
    g.n_head_kv = g.n_head_kv_all = 1;
    g.world = world;
    g.rank = rank;
    g.attn_world = world;
    g.attn_rank = rank;
    g.max_tok = max_tok;
    g.max_seqs = 8;
    g.max_ctx = max_ctx;
    g.max_spec = 0;
    g.eps = 1e-6f;
    g.kv_dtype = "bf16";
    g.wire_exact = 1;
    g.i8_group = RAD_I8_GROUP_WIDE;
    return g;
}

struct OpSpec {
    int n_operands = 0, n_req_operands = 0, w_req = 0, w_max = 0, n_tab = 0;
};
struct LoadedSchemas {
    std::map<std::string, OpSpec> ops;
    bool r4d = false;
};
const LoadedSchemas& loaded_schemas() {
    static LoadedSchemas s;
    static bool tried = false;
    if (tried) return s;
    tried = true;
    const char* home = std::getenv("RADIANCE_HOME");
    if (!home) return s;
    for (const char* lib : { "libr4d.so", "libref.so" }) {
        const std::string path = std::string(home) + "/kernels/" + lib;
        void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h) continue;
        auto count = (int (*)(void))dlsym(h, "rad_kernel_schema_count");
        auto at = (const RadOpSchema* (*)(int))dlsym(h, "rad_kernel_schema_at");
        if (!count || !at) continue;
        for (int i = 0; i < count(); ++i) {
            const RadOpSchema* sc = at(i);
            if (!sc || !sc->op || s.ops.count(sc->op)) continue;
            OpSpec spec;
            spec.n_operands = sc->n_operands;
            for (int k = 0; sc->operands && k < sc->n_operands; ++k) {
                if (!sc->operands[k].optional) spec.n_req_operands = k + 1;
                if (sc->operands[k].role == RAD_OPD_WTAB) {
                    ++spec.n_tab;
                } else if (sc->operands[k].role == RAD_OPD_WEIGHT) {
                    ++spec.w_max;
                    if (!sc->operands[k].optional) ++spec.w_req;
                }
            }
            s.ops[sc->op] = spec;
        }
        if (!std::strcmp(lib, "libr4d.so")) s.r4d = true;
    }
    return s;
}

void check_schemas(const RadBuilder& b, const RadCtx& c) {
    const LoadedSchemas& lib = loaded_schemas();
    if (lib.ops.empty()) return;
    for (const RecOp& r : b.ops) {
        auto it = lib.ops.find(r.op);
        if (lib.r4d) REQUIRE(it != lib.ops.end());
        if (it == lib.ops.end()) continue;
        const int nw = (int)r.w.size();
        if (it->second.n_tab > 0) CHECK(nw - it->second.w_max >= it->second.n_tab);
        else { CHECK(nw >= it->second.w_req); CHECK(nw <= it->second.w_max); }
    }
    for (const RecIssue& is : c.issues) {
        const RecOp* op = b.op_of(is.op);
        REQUIRE(op);
        auto it = lib.ops.find(op->op);
        if (it != lib.ops.end()) {
            CHECK((int)is.opd.size() >= it->second.n_req_operands);
            CHECK((int)is.opd.size() <= it->second.n_operands);
        }
    }
}

struct TestInput {
    ActQ in{};
    rad_op op_fill = 0, op_q = 0;
    void issue(RadCtx* c, int64_t T) const {
        RAD_ISSUE_N(c, op_fill, T, brows(in.x, T));
        RAD_ISSUE_N(c, op_q, T, brows(in.x, T), brows(in.cq(), T), brows(in.cs(), T));
    }
};

TestInput make_in(RadBuilder& b, Names& nm, const Geom& g, int64_t width) {
    TestInput ti{};
    ti.in.x = decl_b(&b, nm.f("in.x"), RAD_BF16, { g.max_tok, width });
    CHECK_EQ(ti.in.declare_trunk(&b, nm, g, "in", width), RAD_OK);
    ti.op_fill = rw(&b,
                    RAD_OP(&b, "fill",
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", width),
                                      RAD_STR("dtype", "bf16"), RAD_F64("value", 0.0)),
                           RAD_NOWEIGHTS),
                    {}, { ti.in.x });
    ti.op_q = decl_trunk_quant(&b, g.max_tok, width, ti.in);
    return ti;
}

} // namespace

TEST(ernie_hca_declares_yarn_caches_grouped_wo_and_raw_used) {
    RadBuilder b;
    ernie_attn_encs(b);
    Names nm("");
    const Geom g = attn_geom(2, 1, 256, 4096);
    ErnieHca::Config cfg{};
    TestInput ti = make_in(b, nm, g, 4096);
    ErnieHca::Wire w{};
    w.in = ti.in;
    w.out = decl_b(&b, "out", RAD_BF16, { g.max_tok, 4096 });
    REQUIRE_EQ(ErnieHca::declare_wire(&b, nm, g, cfg, &w), RAD_OK);

    ErnieHca hca{};
    ErnieHca::Caches caches{};
    REQUIRE_EQ(hca.declare(&b, nm, g, 0, cfg, w, "model.layers.0.self_attn", &caches), RAD_OK);

    REQUIRE(caches.raw && caches.state && caches.comp);
    const RecKV& kraw = b.kv_groups[caches.raw - 1];
    CHECK_EQ(kraw.d.kind, RAD_KV_WINDOW);
    CHECK_EQ(kraw.d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(kraw.d.n_head_kv, 1);
    CHECK_EQ(kraw.d.head_dim, 256);
    CHECK_EQ(kraw.d.window, 128);
    CHECK(kraw.replicated);
    CHECK_EQ(rad_kv_block_size(&b, caches.raw), 16);

    const RecKV& kst = b.kv_groups[caches.state - 1];
    CHECK_EQ(kst.d.kind, RAD_KV_LINEAR);
    CHECK_EQ(kst.d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(kst.d.state_dim[0], 128);
    CHECK_EQ(kst.d.state_dim[1], 1024);

    const RecKV& kcomp = b.kv_groups[caches.comp - 1];
    CHECK_EQ(kcomp.d.kind, RAD_KV_FULL);
    CHECK_EQ(kcomp.d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(kcomp.d.n_head_kv, 1);
    CHECK_EQ(kcomp.d.head_dim, 2);
    CHECK(kcomp.dense);
    CHECK(kcomp.replicated);
    CHECK_EQ(rad_kv_block_size(&b, caches.comp), 128);

    CHECK_EQ(b.binds.size(), (size_t)3);
    CHECK_EQ(count_op(b, "all_reduce"), 0);
    CHECK_EQ(count_op(b, "all_gather"), 0);

    for (int i = 0; i < 8; ++i) {
        const RecMap* m = find_map(b, "blk.0.attn_wo_a." + std::to_string(i) + ".weight");
        REQUIRE(m);
        CHECK_EQ(m->mode, RAD_MAP_ROWS);
        REQUIRE_EQ(m->src.size(), (size_t)1);
        CHECK_EQ(m->src[0], "model.layers.0.self_attn.linear_o_group_proj");
        CHECK_EQ(m->src_index[0], (int)i * 1024);
    }

    /* o_mix_act holds 8 * max_tok rows of 4096 i8 codes for per-group wo_a. */
    const RecBuf* omq = find_b(b, "hca.o_mix.q8");
    const RecBuf* oms = find_b(b, "hca.o_mix.s8");
    REQUIRE(omq && oms);
    CHECK_EQ(omq->d.shape[0], 256 * 8);
    CHECK_EQ(omq->d.shape[1], 4096);
    CHECK_EQ(oms->d.shape[1], 16);

    const RecOp* q_rope = find_op(b, "rope", 0);
    const RecOp* k_rope = find_op(b, "rope", 1);
    const RecOp* o_rope = find_op(b, "rope", 2);
    REQUIRE(q_rope && k_rope && o_rope);
    CHECK_EQ(pint(q_rope, "n_head"), 64);
    CHECK_EQ(pint(q_rope, "rotary_offset"), 448);
    CHECK_EQ(pint(k_rope, "n_head"), 1);
    CHECK_EQ(pint(k_rope, "n_head_kv"), 0);
    CHECK_EQ(pint(o_rope, "inverse"), 1);
    CHECK(pstr(q_rope, "mode") == "gptj");
    CHECK(std::fabs(pflt(q_rope, "yarn_factor") - 16.0) < 1e-9);
    CHECK(std::fabs(pflt(q_rope, "yarn_magnitude") - 1.0) < 1e-9);
    CHECK(std::fabs(pflt(q_rope, "yarn_low") - 15.0) < 1e-9);
    CHECK(std::fabs(pflt(q_rope, "yarn_high") - 25.0) < 1e-9);

    auto k = kit(b, {}, { 135 });
    k->b.ckpt_cut = 64;
    int32_t ck_cu[3] = { 0, 64, 135 };
    k->b.ckpt_cu = ck_cu;
    RadCtx ctx;
    ctx.b = &b;
    ctx.batch = &k->b;
    ti.issue(&ctx, 135);
    hca.step(&ctx, &k->b);
    CHECK(ctx.step_fail.empty());
    CHECK_LINT(b, &ctx);
    check_schemas(b, ctx);

    const auto ops = issued_ops(b, ctx);
    auto pos_of = [&](const std::string& name, int nth = 0) -> int {
        int n = nth;
        for (size_t i = 0; i < ops.size(); ++i)
            if (ops[i] == name && n-- == 0) return (int)i;
        return -1;
    };
    const int iw = pos_of("qsa_work");
    const int ic = pos_of("hca_compress");
    const int it0 = pos_of("qsa_tail_store", 0);
    const int it1 = pos_of("qsa_tail_store", 1);
    const int ia = pos_of("hca_attn");
    CHECK(iw >= 0 && ic > iw && it0 > ic && it1 > it0 && ia > it1);
    REQUIRE_EQ(ctx.snaps.size(), (size_t)1);
    CHECK_EQ(ctx.snaps[0].group, (int)caches.state);
    const RecIssue& attn_issue = ctx.issues[(size_t)ia];
    REQUIRE_EQ(attn_issue.opd.size(), (size_t)10);
    CHECK_EQ(attn_issue.opd[5].kind, RAD_OPK_RAW);
}

TEST(ernie_hca_supports_ratio_zero_swa_fallback_and_refuses_bad_config) {
    RadBuilder b;
    ernie_attn_encs(b);
    Names nm("");
    const Geom g = attn_geom(1, 0, 64, 512);
    ErnieHca::Config cfg{};
    cfg.ratio = 0;
    cfg.window = 128;
    TestInput ti = make_in(b, nm, g, 4096);
    ErnieHca::Wire w{};
    w.in = ti.in;
    w.out = decl_b(&b, "out", RAD_BF16, { g.max_tok, 4096 });
    REQUIRE_EQ(ErnieHca::declare_wire(&b, nm, g, cfg, &w), RAD_OK);
    ErnieHca hca{};
    ErnieHca::Caches caches{};
    REQUIRE_EQ(hca.declare(&b, nm, g, 0, cfg, w, "model.layers.0.self_attn", &caches), RAD_OK);
    CHECK(caches.raw && !caches.comp && !caches.state);
    CHECK(find_op(b, "attn_paged_sink") != nullptr);
    CHECK(find_op(b, "hca_compress") == nullptr);

    ErnieHca::Config bad_cfg{};
    bad_cfg.ratio = 64;
    CHECK_EQ(stderr_of_rc([&] { return ErnieHca::declare_wire(&b, nm, g, bad_cfg, &w); }),
             RAD_E_INVAL);
}

TEST(ernie_dsa_declares_caches_split_kva_neox_before_wht_and_chunked_scoring) {
    RadBuilder b;
    ernie_attn_encs(b);
    Names nm("");
    const Geom g = attn_geom(2, 0, 1024, 131072);
    TestInput ti = make_in(b, nm, g, 4096);
    ErnieDsa::Wire w{};
    w.in = ti.in;
    w.out = decl_b(&b, "out", RAD_BF16, { g.max_tok, 4096 });
    REQUIRE_EQ(ErnieDsa::declare_wire(&b, nm, g, &w), RAD_OK);

    const RecBuf* sbuf = find_b(b, "dsa.scores");
    REQUIRE(sbuf);
    CHECK(sbuf->d.shape[0] * sbuf->d.shape[1] * 4LL <= ErnieDsa::kScoreMaxBytes);
    CHECK_EQ(sbuf->d.shape[0], 512);

    ErnieDsa dsa{};
    ErnieDsa::Caches caches{};
    REQUIRE_EQ(dsa.declare(&b, nm, g, 7, w, "model.layers.7.self_attn", &caches), RAD_OK);

    REQUIRE(caches.latent && caches.index);
    const RecKV& klat = b.kv_groups[caches.latent - 1];
    CHECK_EQ(klat.d.kind, RAD_KV_FULL);
    CHECK_EQ(klat.d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(klat.d.n_head_kv, 1);
    CHECK_EQ(klat.d.head_dim, 288);
    CHECK(klat.replicated);
    CHECK_EQ(rad_kv_block_size(&b, caches.latent), 16);

    const RecKV& kidx = b.kv_groups[caches.index - 1];
    CHECK_EQ(kidx.d.kind, RAD_KV_FULL);
    CHECK_EQ(kidx.d.dtype, (uint32_t)RAD_U8);
    CHECK_EQ(kidx.d.n_head_kv, 1);
    CHECK_EQ(kidx.d.head_dim, 66);
    CHECK(kidx.dense);
    CHECK(kidx.replicated);
    CHECK_EQ(rad_kv_block_size(&b, caches.index), 16);

    CHECK_EQ(count_op(b, "all_reduce"), 0);
    CHECK_EQ(count_op(b, "all_gather"), 0);

    const RecMap* mlat = find_map(b, "blk.7.attn_kv_a_lat.weight");
    const RecMap* mrope = find_map(b, "blk.7.attn_kv_a_rope.weight");
    REQUIRE(mlat && mrope);
    CHECK_EQ(mlat->mode, RAD_MAP_ROWS);
    CHECK_EQ(mrope->mode, RAD_MAP_ROWS);
    CHECK_EQ(mlat->src_index[0], 0);
    CHECK_EQ(mrope->src_index[0], 512);
    const RecWeight* wrope = find_w(b, "blk.7.attn_kv_a_rope.weight");
    REQUIRE(wrope);
    CHECK_EQ(wrope->d.dtype, (uint32_t)RAD_BF16);

    auto k1 = kit(b, {}, { 768 });
    RadCtx c1;
    c1.b = &b;
    c1.batch = &k1->b;
    ti.issue(&c1, 768);
    dsa.step(&c1, &k1->b);
    CHECK(c1.step_fail.empty());
    CHECK_LINT(b, &c1);
    check_schemas(b, c1);

    const auto ops = issued_ops(b, c1);
    int n_score = 0, n_select = 0, q_rope_idx = -1, q_wht_idx = -1, k_rope_idx = -1, k_wht_idx = -1;
    for (int i = 0; i < (int)ops.size(); ++i) {
        if (ops[i] == "dsa_token_score") {
            ++n_score;
            const auto& opd = c1.issues[(size_t)i].opd;
            CHECK(opd[7].cols <= k1->kv[caches.index - 1].block_table_pitch * 16);
        }
        if (ops[i] == "dsa_token_select") ++n_select;
        if (ops[i] == "rope" && b.ops[c1.issues[(size_t)i].op - 1].p[6].sval == "neox") {
            if (q_rope_idx < 0) q_rope_idx = i;
            else k_rope_idx = i;
        }
        if (ops[i] == "dsa_query") {
            if (q_wht_idx < 0) q_wht_idx = i;
            else k_wht_idx = i;
        }
    }
    CHECK_EQ(n_score, 2);
    CHECK_EQ(n_select, 2);
    CHECK(q_rope_idx >= 0 && q_wht_idx > q_rope_idx);
    CHECK(k_rope_idx >= 0 && k_wht_idx > k_rope_idx);

    auto k2 = kit(b, {}, { 384, 384 });
    RadCtx c2;
    c2.b = &b;
    c2.batch = &k2->b;
    dsa.step(&c2, &k2->b);
    CHECK(!c2.step_fail.empty());
}

RAD_TEST_MAIN()
