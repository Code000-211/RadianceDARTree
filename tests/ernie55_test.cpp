/* ernie55_test.cpp -- static declare/step/schema tests for ERNIE-5.5-Flash (ernie55, IQ8R trunk). */
#define RAD_ARCH_NO_EXPORTS 1

#include "arch_fakes.h"

#include "../arch/ernie55/ernie55.cpp"

#include <dlfcn.h>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {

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
    e.plane[1].block[1] = rad::arch::RAD_I8_GROUP_WIDE;
    rad_enc_copy_str(e.plane[2].role, "scale.1");
    e.plane[2].kind = RAD_PLANE_TILED;
    e.plane[2].dtype = RAD_BF16;
    e.plane[2].block[0] = 1;
    e.plane[2].block[1] = 0;
    return e;
}

MetaKV ernie55_meta() {
    RadModelMeta m{};
    m.n_embd = 4096;
    m.n_layers = 43;
    m.n_vocab = 201216;
    m.rms_eps = 1e-6f;
    MetaKV kv(m);
    kv.set("hc_mult", "4");
    kv.set("n_routed_experts", "512");
    kv.set("num_experts_per_tok", "10");
    kv.set("moe_latent_size", "2048");
    kv.set("first_k_dense_replace", "1");
    kv.set("index_topk", "2048");
    kv.set("sliding_window", "128");
    return kv;
}

RadBuildCtx ernie55_ctx(int rank = 0, int world = 1, int64_t max_tok = 256, int64_t max_ctx = 4096) {
    RadBuildCtx c{};
    c.rank = rank;
    c.world_size = world;
    c.max_tok = max_tok;
    c.max_seqs = 8;
    c.max_ctx = max_ctx;
    c.kv_dtype = RAD_BF16;
    return c;
}

void ernie55_encs(RadBuilder& b, bool block_fp8_trunk = false) {
    const auto trunk = block_fp8_trunk ? rad_enc_affine(RAD_F8E4M3, RAD_BF16, 128, 128) : rad_enc_iq8r();
    const auto mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    const auto bf16 = rad_enc_plain(RAD_BF16);
    b.encs = {
        { "ffn_gate_up_exps", mx },
        { "ffn_down_exps", mx },
        { "attn_kv_a_rope", bf16 },
        { "attn_comp_proj", bf16 },
        { "attn_idx_wk", bf16 },
        { "ffn_", trunk },
        { "attn_q_a", trunk },
        { "attn_q_up", trunk },
        { "attn_q_b", trunk },
        { "attn_kv", trunk },
        { "attn_wo_a", trunk },
        { "attn_gate", trunk },
        { "attn_output", trunk },
        { "attn_idx_wq_b", trunk },
    };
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

} // namespace

TEST(ernie55_declares_43_layers_iq8r_trunk_mxfp4_experts_replicated_kv_and_head_contract) {
    MetaKV mk = ernie55_meta();
    for (int world : { 1, 2, 3, 4, 8 }) {
        const int rank = world > 1 ? 1 : 0;
        RadBuilder b;
        ernie55_encs(b);
        RadBuildCtx ctx = ernie55_ctx(rank, world);
        REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);

        /* 37 HCA + 6 DSA + 1 dense FFN + 42 MoE layers = 43 layers. */
        CHECK_EQ(count_op(b, "hca_attn"), 37);
        CHECK_EQ(count_op(b, "hca_compress"), 37);
        CHECK_EQ(count_op(b, "mla_attn_sparse"), 6);
        CHECK_EQ(count_op(b, "dsa_token_score"), 6);
        CHECK_EQ(count_op(b, "dsa_token_select"), 6);
        CHECK_EQ(count_op(b, "situ_mul"), 85); /* 1 dense + 42 * (routed + shared) */
        CHECK_EQ(count_op(b, "router_ernie_topk"), 42);
        CHECK_EQ(count_op(b, "multimax"), 1);

        /* Every trunk GEMM is i8a8h at group 256; zero fp8a8 GEMMs anywhere. */
        int n_i8a8h = 0, n_fp8a8 = 0;
        for (const RecOp& o : b.ops) {
            if (o.op == "gemm_nt_q") {
                const std::string dt = pstr(&o, "dtype");
                if (dt == "i8a8h") {
                    CHECK_EQ(pint(&o, "group"), 256);
                    ++n_i8a8h;
                } else if (dt == "fp8a8") {
                    ++n_fp8a8;
                }
            }
        }
        CHECK(n_i8a8h > 500);
        CHECK_EQ(n_fp8a8, 0);

        /* Trunk quantisers are had_quant_act_i8g (256); quant_act_fp8 is ONLY per-32 ue8m0 MXFP8
         * for routed experts (2 per MoE layer = 84). */
        CHECK(count_op(b, "had_quant_act_i8g") > 200);
        CHECK_EQ(count_op(b, "quant_act_fp8"), 84);
        for (const RecOp& o : b.ops) {
            if (o.op == "quant_act_fp8") {
                CHECK_EQ(pint(&o, "group"), 32);
                CHECK_EQ(pint(&o, "ue8m0"), 1);
            }
        }

        /* P1 TP collectives: 0 at TP1; at TP>1, 1 embed all_reduce + 42 MoE latent all_reduce,
         * and at TP3 (attention on ranks 0 and 1) the attention output's shared all_reduce. */
        CHECK_EQ(count_op(b, "all_reduce"), world == 3 ? 44 : world > 1 ? 43 : 0);
        CHECK_EQ(count_op(b, "all_gather"), 0);

        /* Check routed expert EP slice and base in layer 1. */
        const RecOp* moe = find_op(b, "moe_scatter");
        REQUIRE(moe);
        int64_t want_base = 0, want_count = 0;
        REQUIRE_EQ(ernie55::ep_split(rank, world, nullptr, &want_base, &want_count), RAD_OK);
        CHECK_EQ(pint(moe, "n_expert"), want_count);
        CHECK_EQ(pint(moe, "expert_base"), want_base);

        /* Check output_hc.scale 4-element concat + {kStreams}. */
        const RecWeight* hc_sc = find_w(b, "output_hc.scale");
        REQUIRE(hc_sc);
        CHECK_EQ(hc_sc->d.shape[0], 4);
        const RecMap* m_sc = find_map(b, "output_hc.scale");
        REQUIRE(m_sc);
        CHECK_EQ(m_sc->mode, RAD_MAP_CONCAT);
        CHECK_EQ(m_sc->src.size(), (size_t)4);

        /* Check all 5 KV groups and bindings (37 raw/state/comp + 6 latent/index). */
        REQUIRE_EQ(b.kv_groups.size(), (size_t)5);
        for (int g = 0; g < 5; ++g) {
            const RecKV& kv = b.kv_groups[(size_t)g];
            /* Replicated over the attention ranks; at TP3 each attention rank holds its own
             * (rank 2 a zero group). */
            if (kv.d.kind == RAD_KV_FULL || kv.d.kind == RAD_KV_WINDOW)
                CHECK_EQ(kv.replicated, world != 3);
        }
        int binds[6] = { 0 };
        for (const auto& bd : b.binds) {
            REQUIRE(bd.second >= 1 && bd.second <= 5);
            ++binds[bd.second];
        }
        int hca_binds = 0, dsa_binds = 0;
        for (size_t g = 0; g < b.kv_groups.size(); ++g) {
            if (b.kv_groups[g].name.find("hca") != std::string::npos) {
                CHECK_EQ(binds[g + 1], 37);
                ++hca_binds;
            }
            if (b.kv_groups[g].name.find("dsa") != std::string::npos) {
                CHECK_EQ(binds[g + 1], 6);
                ++dsa_binds;
            }
        }
        CHECK_EQ(hca_binds, 3);
        CHECK_EQ(dsa_binds, 2);

        /* Run decode, prefill, mixed passes & check step lint and schemas. */
        auto dec = kit(b, { 1, 1 }, {});
        auto pre = kit(b, {}, { 32, 32 });
        auto mix = kit(b, { 1 }, { 17 });
        std::vector<const Kit*> passes = { dec.get(), pre.get(), mix.get() };
        auto ctxs = run_passes(b, ernie55::step, passes, rank, world);
        CHECK_PASSES(b, ctxs);

        const LoadedSchemas& lib = loaded_schemas();
        if (!lib.ops.empty()) {
            for (const RecOp& r : b.ops) {
                auto it = lib.ops.find(r.op);
                if (lib.r4d) REQUIRE(it != lib.ops.end());
                if (it == lib.ops.end()) continue;
                const int nw = (int)r.w.size();
                if (it->second.n_tab > 0) CHECK(nw - it->second.w_max >= it->second.n_tab);
                else { CHECK(nw >= it->second.w_req); CHECK(nw <= it->second.w_max); }
            }
            for (const auto& c : ctxs) {
                for (const RecIssue& is : c->issues) {
                    const RecOp* op = b.op_of(is.op);
                    REQUIRE(op);
                    auto it = lib.ops.find(op->op);
                    if (it != lib.ops.end()) {
                        CHECK((int)is.opd.size() >= it->second.n_req_operands);
                        CHECK((int)is.opd.size() <= it->second.n_operands);
                    }
                }
            }
        }
    }
}

TEST(ernie55_declares_and_runs_block_fp8_trunk) {
    MetaKV base = ernie55_meta();
    const LoadedSchemas& lib = loaded_schemas();
    for (int world : { 1, 3 }) {
        for (int rank : (world == 3 ? std::vector<int>{ 0, 2 } : std::vector<int>{ 0 })) {
            RadBuilder b;
            ernie55_encs(b, /*block_fp8_trunk=*/true);
            RadBuildCtx ctx = ernie55_ctx(rank, world);
            REQUIRE_EQ(ernie55::declare(&b, base.meta(), &ctx), RAD_OK);

            int n_fp8a8 = 0, n_i8a8h = 0, n_q128 = 0, n_q32 = 0;
            for (const RecOp& o : b.ops) {
                if (o.op == "gemm_nt_q") {
                    const std::string dt = pstr(&o, "dtype");
                    if (dt == "fp8a8") {
                        CHECK_EQ(pint(&o, "group"), 128);
                        ++n_fp8a8;
                    } else if (dt == "i8a8h") {
                        ++n_i8a8h;
                    }
                } else if (o.op == "quant_act_fp8") {
                    CHECK_EQ(pint(&o, "ue8m0"), 1);
                    const int64_t grp = pint(&o, "group");
                    if (grp == 128) ++n_q128;
                    else if (grp == 32) ++n_q32;
                }
            }
            CHECK_EQ(n_i8a8h, 0);
            CHECK_EQ(count_op(b, "had_quant_act_i8g"), 0);
            CHECK(n_fp8a8 >= (rank == 2 ? 42 : 500));
            CHECK(n_q128 > (rank == 2 ? 40 : 200));
            CHECK_EQ(n_q32, 84);

            auto dec = kit(b, { 1, 1 }, {});
            auto pre = kit(b, {}, { 32, 32 });
            auto mix = kit(b, { 1 }, { 17 });
            auto ctxs = run_passes(b, ernie55::step, { dec.get(), pre.get(), mix.get() }, rank, world);
            CHECK_PASSES(b, ctxs);
            if (!lib.ops.empty()) {
                for (const RecOp& r : b.ops) {
                    auto it = lib.ops.find(r.op);
                    if (lib.r4d) REQUIRE(it != lib.ops.end());
                    if (it == lib.ops.end()) continue;
                    const int nw = (int)r.w.size();
                    if (it->second.n_tab > 0) CHECK(nw - it->second.w_max >= it->second.n_tab);
                    else { CHECK(nw >= it->second.w_req); CHECK(nw <= it->second.w_max); }
                }
            }
        }
    }
}

TEST(ernie55_refuses_unsupported_trunk_format_naming_recipes) {
    MetaKV base = ernie55_meta();
    RadBuilder b;
    ernie55_encs(b);
    for (auto& p : b.encs)
        if (p.first == "ffn_") p.second = rad_enc_affine(RAD_U4, RAD_F16, 1, 128);
    RadBuildCtx ctx = ernie55_ctx(0, 1);
    int rc = RAD_OK;
    const std::string err = stderr_of([&] { rc = ernie55::declare(&b, base.meta(), &ctx); });
    CHECK_EQ(rc, RAD_E_UNSUPPORTED);
    CHECK(err.find("ernie55-iq8r.recipe") != std::string::npos);
}

TEST(ernie55_calib_dir_declares_trunk_gram_accum_sites) {
    MetaKV base = ernie55_meta();
    RadBuilder b;
    ernie55_encs(b);
    RadBuildCtx ctx = ernie55_ctx(0, 1);
    ctx.calib_dir = "/tmp/ernie55-calib-test";
    ctx.calib_tokens = 1024;
    ctx.calib_layer_lo = 0;
    ctx.calib_layer_hi = 2;
    REQUIRE_EQ(ernie55::declare(&b, base.meta(), &ctx), RAD_OK);
    /* Layer 0 (HCA + dense): in, cq, 8 wo_a, gated, dff, ffn = 13 sites.
     * Layer 1 (HCA + MoE):   in, cq, 8 wo_a, gated, ffn, sff, ln = 14 sites. Total 27. */
    CHECK_EQ(count_op(b, "gram_accum"), 27);
    CHECK(find_b(b, "calib.stage") != nullptr);
}

TEST(ernie55_refuses_unsupported_tp_worlds_draft_mode_and_geometry_mismatches) {
    MetaKV base = ernie55_meta();
    for (int bad_world : { 5, 6, 7, 16 }) {
        RadBuilder b;
        ernie55_encs(b);
        RadBuildCtx ctx = ernie55_ctx(0, bad_world);
        CHECK_EQ(stderr_of_rc([&] { return ernie55::declare(&b, base.meta(), &ctx); }),
                 RAD_E_UNSUPPORTED);
    }
    {
        RadBuilder b;
        RadBuildCtx ctx = ernie55_ctx(0, 1);
        ctx.is_draft = 1;
        CHECK_EQ(stderr_of_rc([&] { return ernie55::declare(&b, base.meta(), &ctx); }),
                 RAD_E_INVAL);
    }
    const char* kv_keys[] = {
        "hc_mult", "n_routed_experts", "num_experts_per_tok", "moe_latent_size",
        "first_k_dense_replace", "index_topk", "sliding_window",
    };
    for (const char* k : kv_keys) {
        MetaKV bad = ernie55_meta();
        bad.set(k, "99");
        RadBuilder b;
        RadBuildCtx ctx = ernie55_ctx(0, 1);
        CHECK_EQ(stderr_of_rc([&] { return ernie55::declare(&b, bad.meta(), &ctx); }),
                 RAD_E_UNSUPPORTED);
    }
    {
        MetaKV bad = ernie55_meta();
        bad.m.n_embd = 2048;
        RadBuilder b;
        RadBuildCtx ctx = ernie55_ctx(0, 1);
        CHECK_EQ(stderr_of_rc([&] { return ernie55::declare(&b, bad.meta(), &ctx); }),
                 RAD_E_UNSUPPORTED);
    }
    RadArchProbe p{};
    CHECK_EQ(ernie55::probe(base.meta(), &p), RAD_OK);
    CHECK_EQ(p.shape_probe_ok, 1);
}

TEST(ernie55_chunks_moe_passes_at_1024_rows_when_max_tok_is_larger) {
    MetaKV mk = ernie55_meta();
    RadBuilder b;
    ernie55_encs(b);
    RadBuildCtx ctx = ernie55_ctx(0, 2, 2048, 4096);
    REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);

    auto pre = kit(b, {}, { 1500 });
    auto ctxs = run_passes(b, ernie55::step, { pre.get() }, 0, 2);
    CHECK_PASSES(b, ctxs);

    int scatters = 0;
    for (const RecIssue& is : ctxs[0]->issues) {
        const RecOp* op = b.op_of(is.op);
        REQUIRE(op);
        if (op->op == "moe_scatter") {
            ++scatters;
            CHECK(is.opd[0].rows <= 1024);
        }
    }
    /* 42 MoE layers * ceil(1500 / 1024) = 42 * 2 = 84 scatter passes. */
    CHECK_EQ(scatters, 42 * 2);
}

TEST(ernie55_tp3_and_tp4_partition_experts_and_vocab_disjointly_with_stable_hashes) {
    MetaKV mk = ernie55_meta();
    for (int world : { 3, 4 }) {
        int64_t next_expert = 0;
        int64_t next_vocab = 0;
        std::vector<uint64_t> hashes;
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            ernie55_encs(b);
            RadBuildCtx ctx = ernie55_ctx(rank, world);
            REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);

            const RecOp* moe = find_op(b, "moe_scatter");
            REQUIRE(moe);
            const int64_t eb = pint(moe, "expert_base");
            const int64_t ne = pint(moe, "n_expert");
            CHECK_EQ(eb, next_expert);
            CHECK(ne >= 2 && ne % 2 == 0);
            if (world == 3) CHECK_EQ(ne, rank == 0 ? 172 : 170);
            else            CHECK_EQ(ne, 128);
            next_expert += ne;

            const RecOp* emb = find_op(b, "embed_lookup");
            REQUIRE(emb);
            const int64_t vo = pint(emb, "vocab_offset");
            const int64_t nv = pint(emb, "n_vocab");
            CHECK_EQ(vo, next_vocab);
            CHECK_EQ(nv, 201216 / world);
            next_vocab += nv;

            auto dec = kit(b, { 1 }, {});
            auto pre = kit(b, {}, { 32 });
            auto ctxs = run_passes(b, ernie55::step, { dec.get(), pre.get() }, rank, world);
            CHECK_PASSES(b, ctxs);

            const uint64_t h = graph_hash(b);
            for (uint64_t prev : hashes) CHECK(h != prev);
            hashes.push_back(h);

            RadBuilder b2;
            ernie55_encs(b2);
            RadBuildCtx ctx2 = ernie55_ctx(rank, world);
            REQUIRE_EQ(ernie55::declare(&b2, mk.meta(), &ctx2), RAD_OK);
            CHECK_EQ(graph_hash(b2), h);
        }
        CHECK_EQ(next_expert, 512);
        CHECK_EQ(next_vocab, 201216);
    }
}

TEST(ernie55_expert_split_splits_tp3_and_rejects_invalid_lists) {
    MetaKV mk = ernie55_meta();
    int64_t next_expert = 0;
    const int64_t want_n[3] = { 218, 218, 76 };
    for (int rank = 0; rank < 3; ++rank) {
        RadBuilder b;
        ernie55_encs(b);
        RadBuildCtx ctx = ernie55_ctx(rank, 3);
        ctx.expert_split = "218,218,76";
        REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);
        const RecOp* moe = find_op(b, "moe_scatter");
        REQUIRE(moe);
        CHECK_EQ(pint(moe, "expert_base"), next_expert);
        CHECK_EQ(pint(moe, "n_expert"), want_n[rank]);
        next_expert += want_n[rank];
        auto dec = kit(b, { 1 }, {});
        auto ctxs = run_passes(b, ernie55::step, { dec.get() }, rank, 3);
        CHECK_PASSES(b, ctxs);
    }
    CHECK_EQ(next_expert, 512);

    for (const char* bad : { "217,219,76", "200,200,100", "256,256", "218,,218,76" }) {
        RadBuilder b;
        ernie55_encs(b);
        RadBuildCtx ctx = ernie55_ctx(0, 3);
        ctx.expert_split = bad;
        CHECK_EQ(stderr_of_rc([&] { return ernie55::declare(&b, mk.meta(), &ctx); }),
                 RAD_E_INVAL);
    }
}

/* With --expert-profile at TP3 (rank 2 attention-free), each layer's hottest experts go to rank 2
 * and ranks 0 and 1 share the rest by heat: the router rows, bias and scale are read in label
 * order, each rank names the experts its label window holds, and a layer the profile does not
 * cover keeps the index split. */
TEST(ernie55_tp3_hot_first_split_relabels_router_and_expert_names_from_the_profile) {
    MetaKV mk = ernie55_meta();
    const int kUncovered = 5;
    /* A share a layer: a fixed scramble of the ids, so heat order is not index order. */
    auto share_of = [](int l, int e) { return (float)(((e * 167 + l * 31) % 512) + 1) / 512.0f; };
    std::map<int, std::vector<float>> prof;
    for (int l = 1; l < 43; ++l) {
        if (l == kUncovered) continue;
        std::vector<float> v(512);
        for (int e = 0; e < 512; ++e) v[(size_t)e] = share_of(l, e);
        prof[l] = v;
    }
    const int64_t base[3] = { 0, 204, 408 }, cnt[3] = { 204, 204, 104 };
    std::map<int, std::vector<int32_t>> router0;      /* rank 0's router row order a layer */
    std::map<int, std::set<int>> seen;                 /* the experts named a layer, every rank */
    double heat[3] = {};
    for (int rank = 0; rank < 3; ++rank) {
        RadBuilder b;
        ernie55_encs(b);
        b.expert_profile = prof;
        RadBuildCtx ctx = ernie55_ctx(rank, 3);
        ctx.expert_split = "204,204,104";
        REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);
        const RecOp* moe = find_op(b, "moe_scatter");
        REQUIRE(moe);
        CHECK_EQ(pint(moe, "expert_base"), base[rank]);
        CHECK_EQ(pint(moe, "n_expert"), cnt[rank]);
        std::map<int, std::vector<int32_t>> router, bias, scale;
        std::map<int, std::vector<int>> names;         /* layer -> [local expert] model expert */
        for (const RecWeight& w : b.weights) {
            int l = -1;
            long long e = -1;
            char tail[64] = {};
            if (std::sscanf(w.name.c_str(), "blk.%d.ffn_gate_up_exps.%lld.%63s", &l, &e, tail) == 3) {
                if (!std::strcmp(tail, "weight")) {
                    /* Declared class by class (parity), so placed by the unit's group expert. */
                    std::vector<int>& v = names[l];
                    const int local = w.d.group.expert;
                    if ((int)v.size() <= local) v.resize((size_t)local + 1, -1);
                    v[(size_t)local] = (int)e;
                }
                continue;
            }
            if (std::sscanf(w.name.c_str(), "blk.%d.ernie_router.%63s", &l, tail) == 2) {
                if (!std::strcmp(tail, "weight")) router[l] = w.row_order;
                else if (!std::strcmp(tail, "correction")) bias[l] = w.row_order;
                else if (!std::strcmp(tail, "scale")) scale[l] = w.row_order;
            }
        }
        for (int l = 1; l < 43; ++l) {
            const std::vector<int>& n = names[l];
            REQUIRE_EQ((int64_t)n.size(), cnt[rank]);
            if (l == kUncovered) {
                CHECK(router[l].empty() && bias[l].empty() && scale[l].empty());
                for (size_t i = 0; i < n.size(); ++i) CHECK_EQ(n[i], (int)(base[rank] + (int64_t)i));
                continue;
            }
            const std::vector<int32_t>& ro = router[l];
            REQUIRE_EQ(ro.size(), (size_t)1024);
            for (int j = 0; j < 512; ++j) CHECK_EQ(ro[(size_t)(512 + j)], 512 + ro[(size_t)j]);
            CHECK(bias[l] == std::vector<int32_t>(ro.begin(), ro.begin() + 512));
            CHECK(scale[l] == bias[l]);
            /* Local expert i is label base + i, which is model expert order[base + i]. */
            for (size_t i = 0; i < n.size(); ++i) CHECK_EQ(n[i], ro[(size_t)(base[rank] + (int64_t)i)]);
            if (rank == 0) router0[l] = ro;
            else           CHECK(router0[l] == ro);
            for (int e : n) {
                CHECK(seen[l].insert(e).second);
                heat[rank] += share_of(l, e);
            }
            if (rank == 2) {
                /* The 104 hottest. */
                float coldest_held = 2.0f, hottest_left = 0.0f;
                std::set<int> mine(n.begin(), n.end());
                for (int e = 0; e < 512; ++e) {
                    if (mine.count(e)) coldest_held = std::min(coldest_held, share_of(l, e));
                    else               hottest_left = std::max(hottest_left, share_of(l, e));
                }
                CHECK(coldest_held > hottest_left);
            }
        }
        auto dec = kit(b, { 1 }, {});
        auto ctxs = run_passes(b, ernie55::step, { dec.get() }, rank, 3);
        CHECK_PASSES(b, ctxs);
    }
    for (int l = 1; l < 43; ++l)
        if (l != kUncovered) CHECK_EQ(seen[l].size(), (size_t)512);
    /* Ranks 0 and 1 split what rank 2 leaves within a layer's coldest expert or so. */
    CHECK(std::fabs(heat[0] - heat[1]) < 0.05 * heat[0]);
    CHECK(heat[2] > heat[0]);

    /* No attention-free rank (TP2), or no profile: experts keep their numbering. */
    for (int world : { 2, 3 }) {
        RadBuilder b;
        ernie55_encs(b);
        if (world == 2) b.expert_profile = prof;
        RadBuildCtx ctx = ernie55_ctx(1, world);
        REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);
        for (const RecWeight& w : b.weights) CHECK(w.row_order.empty());
    }
}

TEST(ernie55_tp3_attn_zero_shards_attn_outputs_and_zeros_rank2) {
    /* TP3 is always an attention world of 2: rank 2 is attention-zero. */
    MetaKV mk = ernie55_meta();

    for (int rank = 0; rank < 3; ++rank) {
        RadBuilder b;
        ernie55_encs(b);
        RadBuildCtx ctx = ernie55_ctx(rank, 3);
        REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);

        if (rank == 2) {
            CHECK_EQ(count_op(b, "hca_attn"), 0);
            CHECK_EQ(count_op(b, "hca_compress"), 0);
            CHECK_EQ(count_op(b, "mla_attn_sparse"), 0);
            CHECK_EQ(count_op(b, "dsa_token_score"), 0);
            CHECK_EQ(count_op(b, "fill"), 1);
            CHECK(find_w(b, "blk.1.attn_q_a.weight") == nullptr);
            CHECK(find_w(b, "blk.0.ffn_gate_up.weight") == nullptr);
            CHECK(find_w(b, "blk.1.ffn_gate_up_exps.342.weight") != nullptr);
            for (const RecKV& kv : b.kv_groups) {
                CHECK(!kv.replicated);
                if (kv.d.kind == RAD_KV_FULL || kv.d.kind == RAD_KV_WINDOW) CHECK(kv.zero);
                else                                                        CHECK(!kv.zero);
            }
        } else {
            CHECK_EQ(count_op(b, "hca_attn"), 37);
            CHECK_EQ(count_op(b, "mla_attn_sparse"), 6);
            CHECK_EQ(count_op(b, "fill"), 0);
            for (const RecKV& kv : b.kv_groups) {
                CHECK(!kv.replicated);
                CHECK(!kv.zero);
            }
            const RecWeight* wo0 = find_w(b, "blk.1.attn_wo_a.0.weight");
            const RecWeight* wo3 = find_w(b, "blk.1.attn_wo_a.3.weight");
            const RecWeight* wo4 = find_w(b, "blk.1.attn_wo_a.4.weight");
            const RecWeight* wo7 = find_w(b, "blk.1.attn_wo_a.7.weight");
            if (rank == 0) {
                REQUIRE(wo0 && wo3);
                CHECK(wo4 == nullptr);
                CHECK(wo7 == nullptr);
            } else {
                REQUIRE(wo4 && wo7);
                CHECK(wo0 == nullptr);
                CHECK(wo3 == nullptr);
            }
            const RecWeight* o1 = find_w(b, "blk.1.attn_output.weight");
            const RecWeight* o7 = find_w(b, "blk.7.attn_output.weight");
            const RecWeight* d0 = find_w(b, "blk.0.ffn_down.weight");
            REQUIRE(o1 && o7 && d0);
            CHECK_EQ(o1->d.shape[1], 4096);
            CHECK_EQ(o1->d.shard, (int)RAD_SHARD_COL);
            CHECK_EQ(o7->d.shape[1], 8192);
            CHECK_EQ(o7->d.shard, (int)RAD_SHARD_COL);
            CHECK_EQ(d0->d.shape[1], 7168);
            CHECK_EQ(d0->d.shard, (int)RAD_SHARD_COL);
        }
        /* 1 embed_ar + 1 shared m.attn_ar + 42 MoE latent all_reduces = 44 declared; 87 issued/step. */
        CHECK_EQ(count_op(b, "all_reduce"), 44);

        auto dec = kit(b, { 1, 1 }, {});
        auto pre = kit(b, {}, { 32 });
        auto ctxs = run_passes(b, ernie55::step, { dec.get(), pre.get() }, rank, 3);
        CHECK_PASSES(b, ctxs);
        int ar_issued = 0;
        for (const RecIssue& is : ctxs[0]->issues)
            if (b.op_of(is.op)->op == "all_reduce") ++ar_issued;
        CHECK_EQ(ar_issued, 87);
    }
}

RAD_TEST_MAIN()
