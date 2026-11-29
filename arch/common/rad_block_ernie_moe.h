/* rad_block_ernie_moe.h -- ERNIE-5.5-Flash's feed-forward blocks: layer 0's dense SiTU MLP and the
 * latent MoE of layers 1..42.
 *
 *   ErnieDense   act -> gate_up (IQ8R) -> situ_mul -> had_quant_act_i8g (256) -> down (IQ8R) -> out
 *
 *   ErnieMoe     act.x -> gemm_nt_f32 [gate | gate_1] -> router_ernie_topk          -> ids, ew
 *                act   -> shared gate_up (IQ8R) -> situ_mul -> had_quant_act_i8g -> down -> sout
 *                act   -> fc1_latent (IQ8R) -> z -> quant 32/ue8m0 (MXFP8)
 *                      -> MoeQ (scatter, MXFP4 gate_up a_group 32, situ_mul, quant 32/ue8m0,
 *                               MXFP4 down a_group 32, gather; all_reduce when Config::reduce)
 *                      -> latent_norm rmsnorm -> had_quant_act_i8g (256) -> fc2_latent (IQ8R) -> out
 *                out += sout
 *
 * ============================== FORMATS ==============================
 *
 * Every trunk linear is IQ8R (rotated int8 codes with a u8 scale per 256 of K under a bf16 row
 * scale, read by `gemm_nt_q` at `i8a8h`, group 256 against `had_quant_act_i8g` codes); the routed
 * experts stay byte-exact OCP MXFP4 (E2M1 codes, one E8M0 per 32 of K) read by `moe_gemm_q` at
 * `mxfp4a8` against per-32 E4M3 activations under E8M0 scales (`a_group` 32 on both GEMMs).
 *
 * ============================== PARALLELISM ==============================
 *
 * The trunk (dense MLP, shared expert, router, fc1, latent_norm, fc2) is replicated: every rank
 * holds every weight whole and computes every token. The routed experts are expert parallel, whole
 * experts [expert_base, expert_base + n_expert) a rank: the replicated router picks from all 512,
 * the scatter drops the slots outside the window, and each rank's gather is the partial latent sum
 * of its experts. With Config::reduce that 2048-wide partial is all-reduced over the world before
 * latent_norm, the layer's only collective.
 *
 * The window is in router labels. With Config::order a layer's labels are a permutation of the
 * model's experts: the router's rows, bias and scale are loaded in label order, so a rank's window
 * of labels may hold any experts (the plugin's hot-first split puts each layer's hottest on the
 * attention-free rank). The selection breaks exact ties to the lower label, which under a
 * permutation is not always the lower model expert.
 *
 * ============================== NAMES ==============================
 *
 *   blk.L.ffn_gate_up / ffn_down                 the dense MLP (layer 0), gate rows first
 *   blk.L.ernie_router.{weight,correction,scale} [gate.weight | gate.weight_1], bias, scale
 *   blk.L.ffn_gate_up_shexp / ffn_down_shexp     the shared expert (w1 | w3, w2)
 *   blk.L.ffn_latent_in / ffn_latent_out         fc1_latent_proj / fc2_latent_proj
 *   blk.L.ffn_latent_norm.weight                 latent_norm
 *   blk.L.ffn_{gate_up,down}_exps.E.{weight,scale}  routed expert E (w1 | w3, w2) in model numbering
 */
#ifndef RAD_BLOCK_ERNIE_MOE_H
#define RAD_BLOCK_ERNIE_MOE_H

#include "rad_linear.h"
#include "rad_block_moe_q.h"

#include <cstdio>
#include <vector>

namespace rad {
namespace arch {

/* The released geometry; the plugin refuses any other checkpoint by name. */
struct ErnieFfnShape {
    static constexpr int64_t kEmbd = 4096, kDenseFF = 14336, kSharedFF = 2048, kLatent = 2048,
                             kExpertFF = 2048, kExperts = 512, kTopK = 10;
    static constexpr double  kSituBeta = 4.0, kSituLinearBeta = 25.0;
    /* The routed experts' activation group (MXFP8) and the trunk's IQ8R group. */
    static constexpr int64_t kExpertGroup = RAD_MX_GROUP, kTrunkGroup = RAD_I8_GROUP_WIDE;
};

/* One SiTU-GLU over an IQ8R trunk activation: gate_up (gate rows first) into `gu`, situ_mul into
 * `ff.x`, down quantises `ff.x` with had_quant_act_i8g at g.i8_group into `ff.{q8,s8}` and writes
 * `out`. The dense MLP and the shared expert. */
struct ErnieGlu {
    LinearQ   gate_up{}, down{};
    GateQuant act{};
    ActQ      in{}, ff{};
    rad_buf   gu = 0, out = 0;
    int64_t   n_ff = 0;

    int declare(RadBuilder* b, Names& nm, const Geom& g, int layer, const char* gate_up_base,
                const char* down_base, const char* src_gate, const char* src_up,
                const char* src_down, int64_t width, const ActQ& input, rad_buf gate_up_out,
                const ActQ& inter, rad_buf output, int shard_row = RAD_SHARD_NONE,
                int shard_col = RAD_SHARD_NONE, int64_t span_off = 0, int64_t full_width = 0) {
        in = input;
        ff = inter;
        gu = gate_up_out;
        out = output;
        n_ff = width;
        if (!in.x || !in.cq() || !in.cs() || !gu || !ff.x ||
            (g.i8_group ? !(ff.q8 && ff.s8) : !(ff.q && ff.s)) || !out || n_ff <= 0)
            return RAD_E_INVAL;
        const RadWeightGroup grp = grp_layer(layer);
        if (shard_row != RAD_SHARD_NONE) {
            RAD_ARCH_TRY(gate_up.declare(b, nm, g, gate_up_base, 2 * n_ff, g.n_embd, shard_row,
                                         grp, { src_gate, src_up }, in, gu, 0, { n_ff, n_ff }));
            const int64_t lo[2] = { span_off, span_off };
            const int64_t hi[2] = { span_off + n_ff, span_off + n_ff };
            const int64_t tot[2] = { full_width, full_width };
            RAD_ARCH_TRY(gate_up.span_parts(b, lo, hi, tot, 2));
        } else {
            RAD_ARCH_TRY(gate_up.declare(b, nm, g, gate_up_base, 2 * n_ff, g.n_embd, RAD_SHARD_NONE,
                                         grp, { src_gate, src_up }, in, gu, 0, { n_ff, n_ff }));
        }
        act.silu_only = g.i8_group != 0;
        act.situ_beta = ErnieFfnShape::kSituBeta;
        act.situ_linear_beta = ErnieFfnShape::kSituLinearBeta;
        RAD_ARCH_TRY(act.declare(b, g, gu, ff, n_ff, "situ"));
        const int64_t d_hi = shard_col != RAD_SHARD_NONE ? span_off + n_ff : 0;
        return down.declare(b, nm, g, down_base, g.n_embd, n_ff, shard_col, grp, { src_down },
                            ff, out, 0, {}, span_off, d_hi);
    }
    void step(RadCtx* c, int64_t T) const {
        gate_up.step(c, in, gu, T);
        act.step(c, gu, T);
        down.step(c, ff, out, T);
    }
};

/* The block input every ERNIE feed-forward reads: the post-attention norm's bf16 row and its
 * rotated int8 codes at group 256, written by the plugin. */
inline int ernie_check_input(const Geom& g, const ActQ& in, rad_buf out, const char* what) {
    const bool iq8r_ok = g.i8_group == ErnieFfnShape::kTrunkGroup;
    const bool fp8_ok = !g.i8_group && g.native_fp;
    if (g.n_embd != ErnieFfnShape::kEmbd || g.w_bf16 || (!iq8r_ok && !fp8_ok)) {
        fprintf(stderr, "radiance: %s is ERNIE-5.5-Flash's (n_embd %lld, IQ8R group-%lld or "
                        "block-FP8 linears); this geometry has n_embd %lld, i8_group %lld%s\n",
                what, (long long)ErnieFfnShape::kEmbd, (long long)ErnieFfnShape::kTrunkGroup,
                (long long)g.n_embd, (long long)g.i8_group,
                g.w_bf16 ? " and bf16 linears" : "");
        return RAD_E_UNSUPPORTED;
    }
    const bool pair_ok = iq8r_ok
        ? (in.q8 && in.s8 && in.q8_fed && in.q8_rot && in.g8 == ErnieFfnShape::kTrunkGroup)
        : (in.q && in.s && !in.q8_fed && in.group == RAD_SCALE_GROUP);
    if (!in.x || !pair_ok || !out) {
        fprintf(stderr, "radiance: %s reads the normed input's bf16 row and its %s codes (Wire::in), "
                        "and writes Wire::out; the wire lacks them\n",
                what, iq8r_ok ? "rotated int8 group-256" : "ue8m0 E4M3 group-128");
        return RAD_E_INVAL;
    }
    return RAD_OK;
}

/* ================================================================== layer 0: the dense MLP */
struct ErnieDense {
    struct Wire {
        ActQ    in{};      /* [max_tok, 4096]   bf16 + rotated i8 group-256 codes, set by caller */
        rad_buf out = 0;   /* [max_tok, 4096]   bf16, set by caller */
        rad_buf gu  = 0;   /* [max_tok, 28672]  bf16, gate | up */
        ActQ    ff{};      /* [max_tok, 14336]  bf16 SiTU product + i8 group-256 scratch for down */
    };

    Geom     g{};
    Wire     w{};
    int      layer = 0;
    ErnieGlu glu{};

    /* Declares the scratch (gu, ff) once; `in` and `out` are the caller's and left as they are. */
    static int declare_wire(RadBuilder* b, Names& nm, const Geom& g, Wire* w) {
        if (!b || !w) return RAD_E_INVAL;
        const int aw = g.attn_world > 0 && g.attn_world < g.world ? g.attn_world : g.world;
        const bool sharded = !g.attn_zero && aw > 1 && aw < g.world;
        const int64_t T = g.max_tok;
        const int64_t F = sharded ? ErnieFfnShape::kDenseFF / aw : ErnieFfnShape::kDenseFF;
        w->gu = decl_b(b, nm.f("ernie_dense.gate_up"), RAD_BF16, { T, 2 * F });
        w->ff.x = decl_b(b, nm.f("ernie_dense.ff"), RAD_BF16, { T, F });
        if (!w->gu || !w->ff.x) return RAD_E_INVAL;
        return w->ff.declare_trunk_self(b, nm, g, "ernie_dense.ff", F);
    }

    /* `ckpt_mlp`: "model.layers.0.mlp". */
    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Wire& wire,
                const char* ckpt_mlp) {
        g = geom;
        w = wire;
        layer = l;
        if (!b || !ckpt_mlp) return RAD_E_INVAL;
        if (g.attn_zero) return RAD_OK;
        RAD_ARCH_TRY(ernie_check_input(g, w.in, w.out, "the dense SiTU MLP"));
        const int aw = g.attn_world > 0 && g.attn_world < g.world ? g.attn_world : g.world;
        const bool sharded = aw > 1 && aw < g.world;
        if (sharded && ErnieFfnShape::kDenseFF % aw != 0) return RAD_E_UNSUPPORTED;
        const int64_t F = sharded ? ErnieFfnShape::kDenseFF / aw : ErnieFfnShape::kDenseFF;
        const int64_t off = sharded ? (int64_t)g.attn_rank * F : 0;
        return glu.declare(b, nm, g, l, nm.f("blk.%d.ffn_gate_up", l), nm.f("blk.%d.ffn_down", l),
                           nm.ckpt("%s.gate_proj.weight", ckpt_mlp),
                           nm.ckpt("%s.up_proj.weight", ckpt_mlp),
                           nm.ckpt("%s.down_proj.weight", ckpt_mlp), F,
                           w.in, w.gu, w.ff, w.out,
                           sharded ? RAD_SHARD_ROW : RAD_SHARD_NONE,
                           sharded ? RAD_SHARD_COL : RAD_SHARD_NONE,
                           off, ErnieFfnShape::kDenseFF);
    }

    /* act.in -> out, overwriting out. */
    void step(RadCtx* c, const RadBatch* batch) const {
        if (!g.attn_zero) glu.step(c, batch->n_tok);
    }
};

/* ================================================================== layers 1..42: the latent MoE */
struct ErnieMoe {
    struct Config {
        /* This rank's whole experts [expert_base, expert_base + n_expert) of the model's 512. */
        int64_t n_expert = 512, expert_base = 0;
        /* All-reduce the routed experts' latent partial sum over the world before latent_norm. */
        bool    reduce = false;
        /* Tokens per routed pass (MoeQ::Config::rows); 0 is the whole step. The expert planes
         * are rows * 10 tall. */
        int64_t rows = 0;
        /* Relabelled experts, per layer: (*order)[layer][j] is the model's expert behind router
         * label j, a permutation of the 512. The router's rows (both halves), its correction
         * bias and its scale are read in that order (rad_weight_row_order), so label j scores
         * exactly as model expert order[j] does, and this rank's window
         * [expert_base, expert_base + n_expert) of labels holds the experts named there. That lets
         * an expert-parallel split give a rank any set of experts, not only an index range.
         * Null, or an empty row for a layer: labels are the model's numbering. */
        const std::vector<std::vector<int32_t>>* order = nullptr;
    };
    struct Wire {
        ActQ    in{};          /* [max_tok, 4096]  bf16 + rotated i8 group-256 codes, set by caller */
        rad_buf out = 0;       /* [max_tok, 4096]  bf16, set by caller */
        rad_buf logits = 0;    /* [max_tok, 1024]  f32, the two routers' logits side by side */
        rad_buf sgu = 0;       /* [max_tok, 4096]  bf16, the shared expert's w1 | w3 */
        ActQ    sff{};         /* [max_tok, 2048]  its SiTU product + i8 group-256 scratch for down */
        rad_buf sout = 0;      /* [max_tok, 4096]  bf16, the shared expert's output */
        /* fc1's output z with its per-32 E8M0-scaled E4M3 codes (MXFP8); then (MoeQ's gather) the
         * routed latent sum, all-reduced in place with Config::reduce. */
        ActQ    lat{};         /* [max_tok, 2048] */
        ActQ    ln{};          /* [max_tok, 2048]  latent_norm's output, rotated i8 group-256 */
        /* The routed arm's planes (ids, f32 ew, eoff, ecnt, sorted, egu, eff at group 32, edn);
         * its `h` is `lat`, set at declare. */
        MoeQ::Wire moe{};
    };

    Geom   g{};
    Config cfg{};
    Wire   w{};
    int    layer = 0;
    rad_weight w_router = 0, w_bias = 0, w_scale = 0, w_lnorm = 0;
    rad_op op_router = 0, op_topk = 0, op_lnorm = 0, op_add = 0;
    ErnieGlu shared{};
    LinearQ  fc1{}, fc2{};
    QuantAct lat_q{}, ln_q{};
    MoeQ     moe{};

    static int64_t pass_rows(const Geom& g, const Config& c) {
        return c.rows > 0 && c.rows < g.max_tok ? c.rows : g.max_tok;
    }

    static int check_config(const Config& c) {
        const int64_t ne = c.n_expert;
        if (ne < 2 || ne % 2 || c.expert_base < 0 || c.expert_base + ne > ErnieFfnShape::kExperts ||
            c.rows < 0) {
            fprintf(stderr, "radiance: ERNIE's routed experts are taken as whole experts, an even "
                            "count a rank inside the model's %lld; asked for [%lld, %lld)\n",
                    (long long)ErnieFfnShape::kExperts, (long long)c.expert_base,
                    (long long)(c.expert_base + ne));
            return RAD_E_INVAL;
        }
        return RAD_OK;
    }

    /* Declares the scratch once, for every MoE layer; `in` and `out` are the caller's and left as
     * they are. */
    static int declare_wire(RadBuilder* b, Names& nm, const Geom& g, const Config& c, Wire* w) {
        if (!b || !w) return RAD_E_INVAL;
        RAD_ARCH_TRY(check_config(c));
        using S = ErnieFfnShape;
        const int64_t T = g.max_tok, slots = pass_rows(g, c) * S::kTopK, ne = c.n_expert;
        w->logits = decl_b(b, nm.f("ernie_moe.logits"), RAD_F32, { T, 2 * S::kExperts });
        w->sgu = decl_b(b, nm.f("ernie_moe.shared_gate_up"), RAD_BF16, { T, 2 * S::kSharedFF });
        w->sff.x = decl_b(b, nm.f("ernie_moe.shared_ff"), RAD_BF16, { T, S::kSharedFF });
        w->sout = decl_b(b, nm.f("ernie_moe.shared_out"), RAD_BF16, { T, S::kEmbd });
        w->lat.x = decl_b(b, nm.f("ernie_moe.latent"), RAD_BF16, { T, S::kLatent });
        w->ln.x = decl_b(b, nm.f("ernie_moe.latent_norm"), RAD_BF16, { T, S::kLatent });
        if (!w->logits || !w->sgu || !w->sff.x || !w->sout || !w->lat.x || !w->ln.x)
            return RAD_E_INVAL;
        /* The routed arm's latent codes stay MXFP8 (per-32 ue8m0 E4M3) for the MXFP4 experts. */
        w->lat.group = S::kExpertGroup;
        w->lat.ue8m0 = true;
        RAD_ARCH_TRY(w->sff.declare_trunk_self(b, nm, g, "ernie_moe.shared_ff", S::kSharedFF));
        RAD_ARCH_TRY(w->lat.declare_qs(b, nm, g, "ernie_moe.latent", S::kLatent));
        RAD_ARCH_TRY(w->ln.declare_trunk(b, nm, g, "ernie_moe.latent_norm", S::kLatent));

        MoeQ::Wire& m = w->moe;
        m = MoeQ::Wire{};
        m.ids = decl_b(b, nm.f("ernie_moe.ids"), RAD_I32, { T, S::kTopK });
        m.ew = decl_b(b, nm.f("ernie_moe.ew"), RAD_F32, { T, S::kTopK });
        m.eoff = decl_b(b, nm.f("ernie_moe.eoff"), RAD_I32, { ne + 1 });
        m.ecnt = decl_b(b, nm.f("ernie_moe.ecnt"), RAD_I32, { ne }, RAD_BUF_PERSIST);
        m.sorted = decl_b(b, nm.f("ernie_moe.sorted"), RAD_I32, { slots });
        m.egu = decl_b(b, nm.f("ernie_moe.egu"), RAD_BF16, { slots, 2 * S::kExpertFF });
        m.eff.x = decl_b(b, nm.f("ernie_moe.eff"), RAD_BF16, { slots, S::kExpertFF });
        m.edn = decl_b(b, nm.f("ernie_moe.edn"), RAD_BF16, { slots, S::kLatent });
        if (!m.ids || !m.ew || !m.eoff || !m.ecnt || !m.sorted || !m.egu || !m.eff.x || !m.edn)
            return RAD_E_INVAL;
        m.eff.group = S::kExpertGroup;
        m.eff.ue8m0 = true;
        return m.eff.declare_qs(b, nm, g, "ernie_moe.eff", S::kExpertFF, slots);
    }

    /* `ckpt_moe`: "model.layers.L.block_sparse_moe". */
    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Config& config,
                const Wire& wire, const char* ckpt_moe) {
        using S = ErnieFfnShape;
        g = geom;
        cfg = config;
        w = wire;
        layer = l;
        if (!b || !ckpt_moe) return RAD_E_INVAL;
        RAD_ARCH_TRY(ernie_check_input(g, w.in, w.out, "the latent MoE"));
        RAD_ARCH_TRY(check_config(cfg));
        if (!w.logits || !w.sgu || !w.sout || !w.lat.x || !w.lat.q || !w.lat.s ||
            w.lat.group != S::kExpertGroup || !w.ln.x || !w.ln.cq() || !w.ln.cs() ||
            w.ln.cg() != (g.i8_group ? S::kTrunkGroup : (int64_t)RAD_SCALE_GROUP) ||
            !w.moe.ids || !w.moe.ew) {
            fprintf(stderr, "radiance: layer %d: the latent MoE's scratch is ErnieMoe::declare_wire's; "
                            "declare it before the layers\n", l);
            return RAD_E_INVAL;
        }
        const RadWeightGroup grp = grp_layer(l);
        const char* pre = ckpt_moe;
        const int32_t* ord = nullptr;
        if (cfg.order && l >= 0 && (size_t)l < cfg.order->size() &&
            !(*cfg.order)[(size_t)l].empty()) {
            if ((int64_t)(*cfg.order)[(size_t)l].size() != S::kExperts) return RAD_E_INVAL;
            ord = (*cfg.order)[(size_t)l].data();
        }

        /* ---- The split-feature router: both [512, 4096] bf16 projections as one [1024, 4096]
         * weight, f32 logits (a sigmoid each, summed, inside the selection), top 10 of
         * sum + correction bias, the unbiased sums renormalised then times the per-expert scale.
         * Replicated, so every rank routes alike and only the scatter knows the window. */
        {
            const char* rn = nm.f("blk.%d.ernie_router.weight", l);
            const char* cn = nm.f("blk.%d.ernie_router.correction", l);
            const char* sn = nm.f("blk.%d.ernie_router.scale", l);
            RAD_ARCH_TRY(map_concat(b, rn, { nm.ckpt("%s.gate.weight", pre),
                                             nm.ckpt("%s.gate.weight_1", pre) }));
            RAD_ARCH_TRY(map_copy(b, cn, nm.ckpt("%s.e_score_correction_bias", pre)));
            RAD_ARCH_TRY(map_copy(b, sn, nm.ckpt("%s.gate.routed_scaling_factor_param", pre)));
            w_router = decl_w(b, rn, RAD_BF16, { 2 * S::kExperts, S::kEmbd }, RAD_ACCESS_PER_TOKEN,
                              RAD_SHARD_NONE, grp);
            w_bias = decl_w(b, cn, RAD_F32, { S::kExperts }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                            grp);
            w_scale = decl_w(b, sn, RAD_F32, { S::kExperts }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                             grp);
            if (!w_router || !w_bias || !w_scale) return RAD_E_INVAL;
            if (ord) {
                /* Label j is model expert ord[j] in both halves of the split-feature router. */
                std::vector<int32_t> rows((size_t)(2 * S::kExperts));
                for (int64_t j = 0; j < S::kExperts; ++j) {
                    rows[(size_t)j] = ord[j];
                    rows[(size_t)(S::kExperts + j)] = (int32_t)S::kExperts + ord[j];
                }
                RAD_ARCH_TRY(rad_weight_row_order(b, w_router, rows.data(), 2 * S::kExperts));
                RAD_ARCH_TRY(rad_weight_row_order(b, w_bias, ord, S::kExperts));
                RAD_ARCH_TRY(rad_weight_row_order(b, w_scale, ord, S::kExperts));
            }
            op_router = rw(b, RAD_OP(b, "gemm_nt_f32",
                                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                RAD_INT("N", 2 * S::kExperts),
                                                RAD_INT("K", S::kEmbd), RAD_STR("dtype", "bf16"),
                                                RAD_STR("w_dtype", "bf16")),
                                     RAD_WEIGHTS(w_router)),
                           { w.in.x }, { w.logits });
            op_topk = rw(b, RAD_OP(b, "router_ernie_topk",
                                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                              RAD_INT("n_expert", S::kExperts),
                                              RAD_INT("top_k", S::kTopK), RAD_INT("norm", 1),
                                              RAD_STR("dtype", "f32")),
                                   RAD_WEIGHTS(w_bias, w_scale)),
                         { w.logits }, { w.moe.ids, w.moe.ew });
            if (!op_router || !op_topk) return RAD_E_INVAL;
        }

        /* ---- The shared expert, ungated, on the unprojected 4096-wide input. */
        RAD_ARCH_TRY(shared.declare(b, nm, g, l, nm.f("blk.%d.ffn_gate_up_shexp", l),
                                    nm.f("blk.%d.ffn_down_shexp", l),
                                    nm.ckpt("%s.shared_experts.w1.weight", pre),
                                    nm.ckpt("%s.shared_experts.w3.weight", pre),
                                    nm.ckpt("%s.shared_experts.w2.weight", pre), S::kSharedFF,
                                    w.in, w.sgu, w.sff, w.sout));

        /* ---- fc1 into the latent, and its MXFP8 codes for the routed gate_up. */
        RAD_ARCH_TRY(fc1.declare(b, nm, g, nm.f("blk.%d.ffn_latent_in", l), S::kLatent, S::kEmbd,
                                 RAD_SHARD_NONE, grp,
                                 { nm.ckpt("%s.fc1_latent_proj.weight", pre) }, w.in, w.lat.x));
        RAD_ARCH_TRY(lat_q.declare(b, g, w.lat, S::kLatent));

        /* ---- The routed experts over the latent. */
        MoeQ::Src ms{};
        ms.experts = nm.ckpt("%s.experts", pre);
        ms.expert_gate = "w1";
        ms.expert_up = "w3";
        ms.expert_down = "w2";
        MoeQ::Config& mc = ms.cfg;
        mc.n_expert = cfg.n_expert;
        mc.n_expert_all = S::kExperts;
        mc.expert_base = cfg.expert_base;
        mc.top_k = S::kTopK;
        mc.n_ff_exp = S::kExpertFF;
        mc.ext_router = 1;
        mc.situ = 1;
        mc.allow_mxfp4 = 1;
        mc.no_reduce = cfg.reduce ? 0 : 1;
        mc.rows = pass_rows(g, cfg);
        mc.expert_ids = ord ? ord + cfg.expert_base : nullptr;
        mc.probed_expert = ord ? ord[cfg.expert_base] : cfg.expert_base;
        RAD_ARCH_TRY(MoeQ::probe(b, nm, l, ms, &mc));
        /* The release's experts are MXFP4. A builder with no model behind it (the probe reads no
         * encoding) declares them so; any other stored format is refused by name. */
        {
            RadEncoding e{};
            const char* pn = nm.f("blk.%d.ffn_gate_up_exps.%lld.weight", l,
                                  (long long)mc.probed_expert);
            const bool known = weight_enc(b, pn, &e);
            if (known && !linear_is_mxfp4(e)) {
                char en[256];
                rad_enc_format(&e, en, sizeof en);
                fprintf(stderr, "radiance: '%s' is %s; ERNIE-5.5's routed experts are served as the "
                                "release stores them, OCP MXFP4 (fp4_e2m1*e8m0[1x32])\n", pn, en);
                return RAD_E_DTYPE;
            }
            mc.expert_mx = 1;
        }
        Geom ge = g;
        ge.n_embd = S::kLatent;
        ge.n_ff_all = S::kExpertFF;
        MoeQ::Wire mw = w.moe;
        mw.h = w.lat;
        RAD_ARCH_TRY(moe.declare(b, nm, ge, l, mw, ms, false, false));

        /* ---- latent_norm, its rotated int8 codes, fc2 back to 4096, plus the shared expert. */
        {
            const char* nn = nm.f("blk.%d.ffn_latent_norm.weight", l);
            RAD_ARCH_TRY(map_copy(b, nn, nm.ckpt("%s.latent_norm.weight", pre)));
            w_lnorm = decl_w(b, nn, RAD_F32, { S::kLatent }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                             grp);
            if (!w_lnorm) return RAD_E_INVAL;
            op_lnorm = rw(b, RAD_OP(b, "rmsnorm",
                                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                               RAD_INT("n", S::kLatent), RAD_F64("eps", g.eps),
                                               RAD_STR("dtype", "bf16")),
                                    RAD_WEIGHTS(w_lnorm)),
                          { w.lat.x }, { w.ln.x });
            if (!op_lnorm) return RAD_E_INVAL;
        }
        RAD_ARCH_TRY(ln_q.declare(b, g, w.ln, S::kLatent));
        RAD_ARCH_TRY(fc2.declare(b, nm, g, nm.f("blk.%d.ffn_latent_out", l), S::kEmbd, S::kLatent,
                                 RAD_SHARD_NONE, grp,
                                 { nm.ckpt("%s.fc2_latent_proj.weight", pre) }, w.ln, w.out));
        op_add = rw(b, RAD_OP(b, "add",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", S::kEmbd),
                                         RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                    { w.out, w.sout }, { w.out });
        return op_add ? RAD_OK : RAD_E_INVAL;
    }

    /* act.in -> out, overwriting out. In declaration order. */
    void step(RadCtx* c, const RadBatch* batch) const {
        using S = ErnieFfnShape;
        const int64_t T = batch->n_tok;
        RAD_ISSUE_N(c, op_router, T, brows(w.in.x, T), RAD_W(w_router), brows(w.logits, T));
        RAD_ISSUE_N(c, op_topk, T, brows(w.logits, T), RAD_W(w_bias), RAD_W(w_scale),
                    brows(w.moe.ids, T), brows(w.moe.ew, T));
        shared.step(c, T);
        fc1.step(c, w.in, w.lat.x, T);
        lat_q.step(c, T);
        moe.step(c, batch);
        RAD_ISSUE_N(c, op_lnorm, T, brows(w.lat.x, T), RAD_W(w_lnorm), brows(w.ln.x, T));
        ln_q.step(c, T);
        fc2.step(c, w.ln, w.out, T);
        RAD_ISSUE_N(c, op_add, T, brow_slice(w.out, 0, T, S::kEmbd),
                    brow_slice(w.sout, 0, T, S::kEmbd), brow_slice(w.out, 0, T, S::kEmbd));
    }
};

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_BLOCK_ERNIE_MOE_H */
