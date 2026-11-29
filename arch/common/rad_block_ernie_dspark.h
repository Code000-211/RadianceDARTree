/* rad_block_ernie_dspark.h -- the DSpark drafter ERNIE-5.5-Flash bundles under `model.mtp.*`
 * (SPEC §8): three full ERNIE H+MoE decoder layers that denoise a block of seven rows in one pass
 * over K and V derived from three trunk taps, then the target's head and a rank-256 Markov walk.
 *
 * ============================== WHY ITS OWN BLOCK ==============================
 *
 * rad_block_dspark.h (MiniCPM / Qwen) and rad_block_dspark_inkling.h share the drive with this one
 * (RAD_DRAFT_BLOCK: a context pass per trunk step, a query pass per proposal) and nothing else:
 * ERNIE's stages are the trunk's own layers (four mHC streams, HCA attention without its
 * compressor, the latent MoE with 512 MXFP4 experts), so this block is built from ErnieHca,
 * ErnieMoe and ManifoldConn over the trunk's own wires, and its walk adds the target's multimax.
 *
 * ============================== THE FORWARD PASS ==============================
 *
 * vLLM-ERNIE `nvidia/dspark.py` and SGLang `ernie55_dspark.py` (the lead's contract, P2-DSPARK.md,
 * settles the points they disagree on):
 *
 *   taps, written by the trunk step: the mean of the four streams after layers 40, 41 and 42
 *       (mhc_contract of the stream row after the layer's ffn write), [T, 3 * 4096] PERSIST
 *   context, one row per trunk row:
 *       main_x = feature_norm(feature_projection(taps))         IQ8R [4096, 12288]
 *       per stage i: k = rope(kv_layernorm_i(linear_kv_proj_i(main_x)))  into stage i's window
 *   query, [anchor, 1024 x 6] at positions p .. p + 6 (sample_from_anchor: every row predicts):
 *       x = embed_tokens(ids) as four identical streams
 *       per stage: the trunk's H+MoE layer, its attention hca_attn's anchor form (every row sees
 *                  the window behind the anchor and the whole block, non-causal)
 *       h = norm(mhc_head(streams))                             model.mtp.mhc_contract, mtp.norm
 *       logits = lm_head(h)                                     f32, the target's, vocab-sharded
 *   walk, per step i = 0..6 over every sequence:
 *       l = logits[i] + markov_w2 . markov_w1[prev]             prev = the anchor, then step i-1's
 *       l = multimax(l)                                         the target's r, t (not monotonic)
 *       proposal[i] = prev = argmax l                           ties to the lower id, gathered
 *
 * Every stage's K for a block row is the trunk HCA path (kv proj -> kv_layernorm -> rope), stored
 * past the context's end, where the next context pass overwrites it (rad_block_dspark.h).
 *
 * ============================== THE DRAFT ROPE ==============================
 *
 * Plain RoPE at rope_theta 8e6, GPT-J pairs over [448, 512) as the trunk's: vLLM-ERNIE's form
 * ("trained with plain RoPE at rope_theta, like SWA layers"). SGLang rotates the stages with the
 * HCA layers' YaRN rope instead (theta 160000, factor 16: "trained on the compressed YaRN rope").
 * Measured on two R9700 (TP2, the 8 golden prompts, 128 greedy tokens each, ~196 blocks a form):
 * both are lossless and accept alike, 3.79 tokens a verify step plain against 3.78 YaRN; over a
 * 128-token window the two agree in the high-frequency pairs that carry the short distances.
 * Plain did better at the two deepest positions (0.69 / 0.81 against 0.61 / 0.52, on 52 and 36
 * blocks), the only difference the run showed.
 *
 * ============================== THE WALK, COMPOSED ==============================
 *
 * Seven serial steps, each from existing ops: embed_lookup (markov_w1 transposed to [V, 256]),
 * logits_gemm at K 256 for the bias over this rank's vocabulary rows of markov_w2, add, multimax,
 * cast to bf16, row_topk, and under TP all_gather + pair_argmax. Two roundings the reference does
 * not make: the bias is f32 (the GEMM's accumulator), and the argmax reads the f32 score rounded to
 * bf16, because libr4d's row_topk is bf16 only: two ids whose scores round together resolve to the
 * lower id. Either costs acceptance only; P3 fuses the walk into one op with an f32 argmax.
 *
 * The confidence head (model.mtp.confidence_head) is not declared: it gates the verify width (P3).
 *
 * ============================== PARALLELISM ==============================
 *
 * As the trunk: the stages are replicated with expert-parallel routed experts and the 2048-wide
 * latent all-reduce; the embedding, lm_head and markov_w2 are vocabulary-sharded (markov_w1 is
 * read by id and replicated). Each rank scores its slice, its top-R pairs are gathered and
 * pair_argmax picks the same global winner everywhere.
 */
#ifndef RAD_BLOCK_ERNIE_DSPARK_H
#define RAD_BLOCK_ERNIE_DSPARK_H

#include "rad_arch.h"
#include "rad_linear.h"
#include "rad_block_glm_mhc.h"
#include "rad_block_ernie_hca.h"
#include "rad_block_ernie_moe.h"

#include <cstdio>

namespace rad {
namespace arch {

struct ErnieDspark {
    static constexpr int     kStages = 3, kTaps = 3, kStreams = 4;
    static constexpr int64_t kEmbd = 4096, kBlock = 7, kRank = 256, kWindow = 128;
    static constexpr int32_t kNoise = 1024;   /* dspark_noise_token_id */

    struct Config {
        /* The first absolute layer index of the stages (the trunk's layer count): their weight
         * groups, name prefixes and KV bindings. */
        int     base_layer = 43;
    };

    /* The trunk's buffers, wires and weights the drafter runs over. The stages are the trunk's own
     * layers, so they share the trunk's scratch; the passes run after the trunk step. */
    struct Trunk {
        rad_buf h0 = 0, h1 = 0, x = 0, y = 0, post = 0, comb = 0;
        ActQ    act{};               /* the normalised layer input, rotated int8 group 256 */
        ErnieHca::Wire hw{};         /* the HCA scratch (a ratio-0 stage reads its base part) */
        ErnieMoe::Wire mw{};
        ErnieMoe::Config moe_cfg{};
        rad_weight token = 0, head = 0, mm_r = 0, mm_t = 0;
        rad_buf taps = 0;            /* [max_tok, 3 * 4096] bf16 PERSIST, written by the trunk */
    };

    /* One draft stage: model.mtp.i, the trunk's H+MoE layer without the compressor. */
    struct Stage {
        ManifoldConn attn_hc{}, ffn_hc{};
        rad_weight   attn_gain = 0, ffn_gain = 0;
        rad_op       attn_norm = 0, attn_quant = 0, ffn_norm = 0, ffn_quant = 0;
        ErnieHca     hca{};
        ErnieMoe     moe{};
    };

    Geom    g{};
    Config  cfg{};
    Trunk   t{};
    int64_t smax = 0, qrows = 0, walk_r = 1;
    ErnieHca::Caches kv{};           /* .raw: the drafter's window group, layers base..base+2 */
    Stage   st[kStages]{};

    /* ---- the context pass */
    ActQ       feat{};               /* the taps' rotated int8 codes (x = Trunk::taps) */
    QuantAct   feat_q{}, act_q{};
    LinearQ    feat_proj{};
    rad_weight w_fnorm = 0;
    rad_op     op_fnorm = 0;

    /* ---- the query pass and the head */
    rad_buf    dh = 0, hs = 0, dlog = 0;
    rad_weight w_hc_fn = 0, w_hc_scale = 0, w_hc_base = 0, w_norm = 0;
    rad_op     op_embed = 0, op_embed_ar = 0, op_expand = 0, op_contract = 0, op_norm = 0;
    rad_op     op_gather = 0, op_logits = 0, op_attn_ar = 0, op_zero_y = 0;

    /* ---- the walk */
    rad_buf    memb = 0, e = 0, bias = 0, lg = 0, lgb = 0, tidx = 0, tval = 0, pairs = 0,
               gath = 0, prev = 0, tokens = 0;
    rad_weight w_mk1 = 0, w_mk2 = 0;
    rad_op     op_mk_all = 0, op_mk_anc = 0, op_mk = 0, op_bias = 0, op_add = 0, op_mm = 0,
               op_cast = 0, op_topk = 0, op_wgather = 0, op_pick = 0, op_prev = 0;

    /* The tap op the trunk issues after layer 40, 41 or 42: the mean of the stream row `h0`
     * (rows [T, 4 * 4096]) into a [T, 4096] column slice of the taps. */
    static rad_op decl_tap(RadBuilder* b, const Geom& g, rad_buf h0, rad_buf taps) {
        return rw(b,
                  RAD_OP(b, "mhc_contract",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", kEmbd),
                                    RAD_INT("hc", kStreams), RAD_STR("dtype", "bf16")),
                         RAD_NOWEIGHTS),
                  { h0 }, { taps });
    }
    static void issue_tap(RadCtx* c, rad_op op, rad_buf h0, rad_buf taps, int tap, int64_t T) {
        RAD_ISSUE_N(c, op, T, brows(h0, T), bcol(taps, (int64_t)tap * kEmbd, kEmbd, T));
    }

    int  declare(RadBuilder* b, Names& nm, const Geom& geom, const Config& c, const Trunk& trunk);
    /* The context pass, one row per trunk row (RadBatch::draft_pass < 0). */
    void context(RadCtx* c, const RadBatch* batch) const;
    /* The query pass, the head and the walk, `kBlock` rows a sequence (draft_pass > 0). */
    void step(RadCtx* c, const RadBatch* batch) const;
    /* The proposal, [max_seqs, kBlock] i32 (RadDrafterDecl::proposal, pitch kBlock). */
    rad_buf proposal() const { return tokens; }

private:
    int declare_stage(RadBuilder* b, Names& nm, int i);
    int connection(RadBuilder* b, Names& nm, ManifoldConn& hc, const char* pre, const char* kind,
                   int l, const ManifoldConn::Wire& w) const;
    int norm_quant(RadBuilder* b, Names& nm, const char* declared, const char* src, int l,
                   rad_weight* gain, rad_op* norm, rad_op* q) const;
    rad_op rmsnorm(RadBuilder* b, int64_t rows, rad_weight w, rad_buf x, rad_buf y) const {
        return rw(b,
                  RAD_OP(b, "rmsnorm",
                         RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", kEmbd),
                                    RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                         RAD_WEIGHTS(w)),
                  { x }, { y });
    }
};

/* ------------------------------------------------------------------------------ a stage */

inline int ErnieDspark::connection(RadBuilder* b, Names& nm, ManifoldConn& hc, const char* pre,
                                   const char* kind, int l, const ManifoldConn::Wire& w) const {
    ManifoldConn::Config c;
    c.hc = kStreams;
    c.iterations = 20;
    c.eps = g.eps;
    c.hc_eps = 1e-6;
    c.eps_outside = true;
    c.split = false;
    ManifoldConn::Src s;
    s.fn = nm.ckpt("%s.%s_hyper_connection.mapping_proj.weight", pre, kind);
    s.fn_transposed = true;
    s.scale_parts[0] = nm.ckpt("%s.%s_hyper_connection.alpha_pre", pre, kind);
    s.scale_parts[1] = nm.ckpt("%s.%s_hyper_connection.alpha_post", pre, kind);
    s.scale_parts[2] = nm.ckpt("%s.%s_hyper_connection.alpha_res", pre, kind);
    s.base = nm.ckpt("%s.%s_hyper_connection.bias", pre, kind);
    const char* name = nm.f("blk.%d.hc_%s", l, kind[0] == 's' ? "attn" : "ffn");
    return hc.declare(b, nm, g, l, name, c, w, s, true);
}

inline int ErnieDspark::norm_quant(RadBuilder* b, Names& nm, const char* declared, const char* src,
                                   int l, rad_weight* gain, rad_op* norm, rad_op* q) const {
    RAD_ARCH_TRY(map_copy(b, declared, src));
    *gain = decl_w(b, declared, RAD_F32, { kEmbd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                   grp_layer(l));
    if (!*gain) return RAD_E_INVAL;
    *norm = rmsnorm(b, g.max_tok, *gain, t.x, t.act.x);
    *q = decl_trunk_quant(b, g.max_tok, kEmbd, t.act);
    return *norm && *q ? RAD_OK : RAD_E_INVAL;
}

/* model.mtp.i at absolute layer base + i, in the trunk layer's order (declaration is liveness). */
inline int ErnieDspark::declare_stage(RadBuilder* b, Names& nm, int i) {
    Stage& s = st[i];
    const int l = cfg.base_layer + i;
    const char* pre = nm.ckpt("model.mtp.%d", i);
    RAD_ARCH_TRY(connection(b, nm, s.attn_hc, pre, "self_attention", l,
                            { t.h0, t.x, t.y, t.h1, t.post, t.comb }));
    if (!g.attn_zero)
        RAD_ARCH_TRY(norm_quant(b, nm, nm.f("blk.%d.attn_norm.weight", l),
                                nm.ckpt("%s.input_layernorm.weight", pre), l, &s.attn_gain,
                                &s.attn_norm, &s.attn_quant));
    ErnieHca::Config hc{};
    hc.ratio = 0;
    hc.window = kWindow;
    hc.block = true;
    // Plain RoPE at rope_theta (THE DRAFT ROPE).
    hc.theta = 8000000.0;
    hc.yarn = false;
    ErnieHca::Wire hw = t.hw;
    hw.in = t.act;
    hw.out = t.y;
    RAD_ARCH_TRY(s.hca.declare(b, nm, g, l, hc, hw, nm.ckpt("%s.self_attn", pre), &kv));
    RAD_ARCH_TRY(s.attn_hc.declare_post(b));
    RAD_ARCH_TRY(connection(b, nm, s.ffn_hc, pre, "mlp", l,
                            { t.h1, t.x, t.y, t.h0, t.post, t.comb }));
    RAD_ARCH_TRY(norm_quant(b, nm, nm.f("blk.%d.ffn_norm.weight", l),
                            nm.ckpt("%s.post_attention_layernorm.weight", pre), l, &s.ffn_gain,
                            &s.ffn_norm, &s.ffn_quant));
    ErnieMoe::Wire mw = t.mw;
    mw.in = t.act;
    mw.out = t.y;
    RAD_ARCH_TRY(s.moe.declare(b, nm, g, l, t.moe_cfg, mw,
                               nm.ckpt("%s.block_sparse_moe", pre)));
    return s.ffn_hc.declare_post(b);
}

/* ------------------------------------------------------------------------------ declare */

inline int ErnieDspark::declare(RadBuilder* b, Names& nm, const Geom& geom, const Config& c,
                                const Trunk& trunk) {
    g = geom; cfg = c; t = trunk;
    if (!b || !t.h0 || !t.h1 || !t.x || !t.y || !t.post || !t.comb || !t.act.x || !t.act.cq() ||
        !t.act.cs() || !t.token || !t.head || !t.mm_r || !t.mm_t ||
        (!g.attn_zero && !t.taps) || g.n_embd != kEmbd)
        return RAD_E_INVAL;
    /* A step carries at most max_tok rows, so at most max_tok / 7 sequences draft at once (the
     * scheduler's block_begin caps them the same way). */
    smax = std::min<int64_t>(g.max_seqs, g.max_tok / kBlock);
    if (smax < 1) {
        fprintf(stderr, "radiance: ernie55: the DSpark block is %lld rows a sequence and a step "
                        "here carries %lld tokens; raise --max-num-batched-tokens to draft\n",
                (long long)kBlock, (long long)g.max_tok);
        return RAD_E_UNSUPPORTED;
    }
    qrows = smax * kBlock;
    walk_r = g.world > 1 ? 2 : 1;   /* a gathered pair row is whole 16-byte words (OPS.md) */
    const int64_t T = g.max_tok, Vs = g.n_vocab, S = smax;
    const auto mg = grp_model();
    const bool rep_kv = !(g.attn_world > 0 && g.attn_world < g.world);

    /* ---------------------------------------------------------------- the drafter's window
     * One RAD_KV_WINDOW group for the three stages, the trunk HCA window's layout (a 512-wide
     * latent as K | V halves of 256, block 16). */
    {
        RadKVGroupDecl d{};
        d.kind = RAD_KV_WINDOW;
        d.dtype = RAD_BF16;
        d.n_head_kv = 1;
        d.head_dim = ErnieHca::kHeadDim / 2;
        d.window = kWindow;
        kv.raw = rad_decl_kv_group(b, nm.f("kv_dspark"), &d);
        if (!kv.raw) return RAD_E_INVAL;
        if (rep_kv) RAD_ARCH_TRY(rad_kv_group_replicated(b, kv.raw));
        if (g.attn_zero) {
            RAD_ARCH_TRY(rad_kv_group_zero(b, kv.raw));
            if (!rw(b, RAD_OP(b, "kv_store",
                              RAD_PARAMS(RAD_RANGE("M", 1, T),
                                         RAD_INT("head_dim", ErnieHca::kHeadDim / 2),
                                         RAD_INT("n_head_kv", 1),
                                         RAD_INT("block_size", ErnieHca::kRawBlock),
                                         RAD_STR("kv_dtype", "bf16")),
                              RAD_NOWEIGHTS),
                    {}, {}))
                return RAD_E_INVAL;
        }
    }

    /* ---------------------------------------------------------------- model-scope weights */
    if (!g.attn_zero) {
        const char* fn_nm = nm.f("dspark.feature_norm.weight");
        RAD_ARCH_TRY(map_copy(b, fn_nm, nm.ckpt("model.mtp.feature_norm.weight")));
        w_fnorm = decl_w(b, fn_nm, RAD_F32, { kEmbd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, mg);
        if (!w_fnorm) return RAD_E_INVAL;
    }
    RAD_ARCH_TRY(map_transpose(b, nm.f("dspark.output_hc.fn"),
                               nm.ckpt("model.mtp.mhc_contract.hc_head_fn")));
    const char* hc_sc = nm.ckpt("model.mtp.mhc_contract.hc_head_scale");
    RAD_ARCH_TRY(map_concat(b, nm.f("dspark.output_hc.scale"), { hc_sc, hc_sc, hc_sc, hc_sc }));
    RAD_ARCH_TRY(map_copy(b, nm.f("dspark.output_hc.base"),
                          nm.ckpt("model.mtp.mhc_contract.hc_head_base")));
    RAD_ARCH_TRY(map_copy(b, nm.f("dspark.norm.weight"), nm.ckpt("model.mtp.norm.weight")));
    w_hc_fn = decl_w(b, nm.f("dspark.output_hc.fn"), RAD_F32, { kStreams, kStreams * kEmbd },
                     RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, mg);
    w_hc_scale = decl_w(b, nm.f("dspark.output_hc.scale"), RAD_F32, { kStreams },
                        RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, mg);
    w_hc_base = decl_w(b, nm.f("dspark.output_hc.base"), RAD_F32, { kStreams },
                       RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, mg);
    w_norm = decl_w(b, nm.f("dspark.norm.weight"), RAD_F32, { kEmbd }, RAD_ACCESS_PER_TOKEN,
                    RAD_SHARD_NONE, mg);
    /* markov_w1 is stored [256, V] (SPEC §11.2): transposed to [V, 256] and read by id, whole on
     * every rank. markov_w2 [V, 256] is the bias GEMM's weight, row-sharded with the vocabulary. */
    RAD_ARCH_TRY(map_transpose(b, nm.f("dspark.markov_w1"),
                               nm.ckpt("model.mtp.markov_head.markov_w1.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("dspark.markov_w2"),
                          nm.ckpt("model.mtp.markov_head.markov_w2.weight")));
    w_mk1 = decl_w(b, nm.f("dspark.markov_w1"), RAD_BF16, { g.n_vocab_all, kRank },
                   RAD_ACCESS_VOCAB, RAD_SHARD_NONE, mg);
    w_mk2 = decl_w(b, nm.f("dspark.markov_w2"), RAD_BF16, { Vs, kRank }, RAD_ACCESS_VOCAB,
                   RAD_SHARD_ROW, mg);
    if (!w_hc_fn || !w_hc_scale || !w_hc_base || !w_norm || !w_mk1 || !w_mk2)
        return RAD_E_INVAL;

    /* ---------------------------------------------------------------- buffers */
    if (!g.attn_zero) {
        feat.x = t.taps;
        RAD_ARCH_TRY(feat.declare_trunk(b, nm, g, "dspark.feat", kTaps * kEmbd));
        if (!feat.cq() || !feat.cs()) return RAD_E_INVAL;
    }
    dh     = decl_b(b, nm.f("dspark.hidden"), RAD_BF16, { qrows, kEmbd });
    hs     = decl_b(b, nm.f("dspark.head_in"), RAD_BF16, { qrows, kEmbd });
    /* The block's logits, a sequence's seven rows side by side: the head writes them as
     * [S * 7, Vs] and step i reads its column slice [S, Vs] at a pitch of seven rows. */
    dlog   = decl_b(b, nm.f("dspark.logits"), RAD_F32, { S, kBlock * Vs });
    memb   = decl_b(b, nm.f("dspark.markov_rows"), RAD_BF16, { qrows, kRank });
    e      = decl_b(b, nm.f("dspark.markov_prev"), RAD_BF16, { S, kRank });
    bias   = decl_b(b, nm.f("dspark.markov_bias"), RAD_F32, { S, Vs });
    lg     = decl_b(b, nm.f("dspark.score"), RAD_F32, { S, Vs });
    lgb    = decl_b(b, nm.f("dspark.score_bf16"), RAD_BF16, { S, Vs });
    tidx   = decl_b(b, nm.f("dspark.top_idx"), RAD_I32, { S, walk_r });
    tval   = decl_b(b, nm.f("dspark.top_val"), RAD_F32, { S, walk_r });
    pairs  = decl_b(b, nm.f("dspark.top_pairs"), RAD_F32, { S, walk_r * 2 });
    if (g.world > 1) {
        gath = decl_b(b, nm.f("dspark.top_gathered"), RAD_F32, { S, g.world * walk_r * 2 });
        prev = decl_b(b, nm.f("dspark.prev"), RAD_I32, { S, 1 });
        if (!gath || !prev) return RAD_E_INVAL;
    } else {
        prev = tidx;   /* R = 1: row_topk's id is the winner */
    }
    /* The proposal the engine reads (RadDrafterDecl::proposal), one row a sequence. */
    tokens = decl_b(b, nm.f("dspark.tokens"), RAD_I32, { S, kBlock });
    if (!dh || !hs || !dlog || !memb || !e || !bias || !lg || !lgb ||
        !tidx || !tval || !pairs || !tokens)
        return RAD_E_INVAL;

    /* ---------------------------------------------------------------- the context pass
     * taps -> IQ8R rotated int8 codes -> feature_projection -> feature_norm -> the layer input's
     * codes; each stage's raw KV path then reads them (ErnieHca::store_kv). */
    if (!g.attn_zero) {
        RAD_ARCH_TRY(feat_q.declare(b, g, feat, kTaps * kEmbd));
        RAD_ARCH_TRY(feat_proj.declare(b, nm, g, nm.f("dspark.feature_proj"), kEmbd, kTaps * kEmbd,
                                       RAD_SHARD_NONE, mg,
                                       { nm.ckpt("model.mtp.feature_projection.weight") }, feat,
                                       t.x));
        op_fnorm = rmsnorm(b, T, w_fnorm, t.x, t.act.x);
        RAD_ARCH_TRY(act_q.declare(b, g, t.act, kEmbd));
        if (!op_fnorm || !feat_q.op || !act_q.op) return RAD_E_INVAL;
    }

    /* ---------------------------------------------------------------- the query pass */
    op_embed = rw(b,
                  RAD_OP(b, "embed_lookup",
                         RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", kEmbd),
                                    RAD_INT("n_vocab", Vs), RAD_STR("dtype", "bf16"),
                                    RAD_INT("vocab_offset", g.vocab_off)),
                         RAD_WEIGHTS(t.token)),
                  {}, { t.x });
    op_embed_ar = GlmTp::reduce(b, g, t.x, true);
    op_expand = rw(b,
                   RAD_OP(b, "cast",
                          RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kEmbd),
                                     RAD_STR("from", "bf16"), RAD_STR("to", "bf16")),
                          RAD_NOWEIGHTS),
                   { t.x }, { t.h0 });
    if (!op_embed || (g.world > 1 && !op_embed_ar) || !op_expand) return RAD_E_INVAL;
    if (g.attn_world > 0 && g.attn_world < g.world) {
        op_attn_ar = GlmTp::reduce(b, g, t.y, true);
        if (!op_attn_ar) return RAD_E_INVAL;
        if (g.attn_zero) {
            op_zero_y = rw(b, RAD_OP(b, "fill",
                                     RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kEmbd),
                                                RAD_STR("dtype", "bf16")),
                                     RAD_NOWEIGHTS),
                           {}, { t.y });
            if (!op_zero_y) return RAD_E_INVAL;
        }
    }
    for (int i = 0; i < kStages; ++i) RAD_ARCH_TRY(declare_stage(b, nm, i));
    /* The kv_stores read the window group's block size back once its first op resolved it. */
    if (!g.attn_zero && rad_kv_block_size(b, kv.raw) != ErnieHca::kRawBlock) return RAD_E_INVAL;

    /* ---------------------------------------------------------------- the head */
    op_contract = rw(b,
                     RAD_OP(b, "mhc_head",
                            RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kEmbd),
                                       RAD_INT("hc", kStreams), RAD_F64("eps", g.eps),
                                       RAD_F64("hc_eps", 1e-6), RAD_INT("eps_outside", 1),
                                       RAD_STR("dtype", "bf16")),
                            RAD_WEIGHTS(w_hc_fn, w_hc_scale, w_hc_base)),
                     { t.h0 }, { t.x });
    op_norm = rmsnorm(b, qrows, w_norm, t.x, dh);
    op_gather = rw(b,
                   RAD_OP(b, "gather_rows",
                          RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("n", kEmbd),
                                     RAD_STR("dtype", "bf16")),
                          RAD_NOWEIGHTS),
                   { dh }, { hs });
    op_logits = rw(b,
                   RAD_OP(b, "logits_gemm",
                          RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("n_vocab", Vs),
                                     RAD_INT("n_embd", kEmbd), RAD_STR("dtype", "bf16")),
                          RAD_WEIGHTS(t.head)),
                   { hs }, { dlog });
    if (!op_contract || !op_norm || !op_gather || !op_logits) return RAD_E_INVAL;

    /* ---------------------------------------------------------------- the walk
     * Declared once and issued per step, in issue order. */
    auto embed_mk = [&](int64_t rows, rad_buf out) {
        return rw(b,
                  RAD_OP(b, "embed_lookup",
                         RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n_embd", kRank),
                                    RAD_INT("n_vocab", g.n_vocab_all), RAD_STR("dtype", "bf16")),
                         RAD_WEIGHTS(w_mk1)),
                  {}, { out });
    };
    op_mk_all = embed_mk(qrows, memb);   /* step 0: every block row, the anchors gathered */
    op_mk_anc = rw(b,
                   RAD_OP(b, "gather_rows",
                          RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", kRank),
                                     RAD_STR("dtype", "bf16")),
                          RAD_NOWEIGHTS),
                   { memb }, { e });
    op_mk = rw(b,
               RAD_OP(b, "embed_lookup",
                      RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n_embd", kRank),
                                 RAD_INT("n_vocab", g.n_vocab_all), RAD_STR("dtype", "bf16")),
                      RAD_WEIGHTS(w_mk1)),
               { prev }, { e });
    op_bias = rw(b,
                 RAD_OP(b, "logits_gemm",
                        RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n_vocab", Vs),
                                   RAD_INT("n_embd", kRank), RAD_STR("dtype", "bf16")),
                        RAD_WEIGHTS(w_mk2)),
                 { e }, { bias });
    op_add = rw(b,
                RAD_OP(b, "add",
                       RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", Vs), RAD_STR("dtype", "f32")),
                       RAD_NOWEIGHTS),
                { dlog, bias }, { lg });
    /* Before the argmax at every step: multimax is not monotonic for this checkpoint. */
    op_mm = rw(b,
               RAD_OP(b, "multimax",
                      RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", Vs), RAD_STR("dtype", "f32")),
                      RAD_WEIGHTS(t.mm_r, t.mm_t)),
               { lg }, { lg });
    op_cast = rw(b,
                 RAD_OP(b, "cast",
                        RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", Vs), RAD_STR("from", "f32"),
                                   RAD_STR("to", "bf16")),
                        RAD_NOWEIGHTS),
                 { lg }, { lgb });
    /* Sharded, row_topk reports global ids and writes the pair plane the gather moves; whole, the
     * optional `vocab_off` is left out (present at 0 is another declaration). */
    op_topk = g.world > 1
        ? rw(b,
             RAD_OP(b, "row_topk",
                    RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("N", Vs), RAD_INT("R", walk_r),
                               RAD_INT("vocab_off", g.vocab_off), RAD_STR("dtype", "bf16")),
                    RAD_NOWEIGHTS),
             { lgb }, { tidx, tval, pairs })
        : rw(b,
             RAD_OP(b, "row_topk",
                    RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("N", Vs), RAD_INT("R", walk_r),
                               RAD_STR("dtype", "bf16")),
                    RAD_NOWEIGHTS),
             { lgb }, { tidx, tval, pairs });
    if (g.world > 1)
        op_wgather = rw(b,
                        RAD_OP(b, "all_gather",
                               RAD_PARAMS(RAD_INT("world_size", g.world),
                                          RAD_INT("numel", S * walk_r * 2),
                                          RAD_STR("dtype", "f32"), RAD_INT("row", walk_r * 2)),
                               RAD_NOWEIGHTS),
                        { pairs }, { gath });
    const int64_t n_pairs = g.world * walk_r;
    op_pick = rw(b,
                 RAD_OP(b, "pair_argmax",
                        RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", n_pairs),
                                   RAD_STR("dtype", "f32")),
                        RAD_NOWEIGHTS),
                 { g.world > 1 ? gath : pairs }, { tokens });
    if (g.world > 1)
        op_prev = rw(b,
                     RAD_OP(b, "pair_argmax",
                            RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", n_pairs),
                                       RAD_STR("dtype", "f32")),
                            RAD_NOWEIGHTS),
                     { gath }, { prev });
    if (!op_mk_all || !op_mk_anc || !op_mk || !op_bias || !op_add || !op_mm || !op_cast ||
        !op_topk || (g.world > 1 && (!op_wgather || !op_prev)) || !op_pick)
        return RAD_E_INVAL;
    /* The walk's ops are declared once and issued seven times, so every buffer they touch is live
     * to the last of them: step i + 1 reads the block's logits, and writes every plane, after
     * step i's last op. Declared as reads of that op (liveness only; `prev`, op_prev's own
     * output under TP, is already live from op_mk to it). */
    const rad_buf live[] = { dlog, memb, e, bias, lg, lgb, tidx, tval, pairs,
                             g.world > 1 ? gath : pairs };
    return rad_op_reads(b, op_prev ? op_prev : op_pick, live, (int)(sizeof live / sizeof live[0]));
}

/* ------------------------------------------------------------------------------ the context pass */

inline void ErnieDspark::context(RadCtx* c, const RadBatch* batch) const {
    if (g.attn_zero) return;
    const int64_t T = batch->n_tok;
    if (T <= 0) return;
    feat_q.step(c, T);
    feat_proj.step(c, feat, t.x, T);
    RAD_ISSUE_N(c, op_fnorm, T, brows(t.x, T), RAD_W(w_fnorm), brows(t.act.x, T));
    act_q.step(c, T);
    for (int i = 0; i < kStages; ++i) st[i].hca.store_kv(c, batch);
}

/* ------------------------------------------------------------------------------ the query pass */

inline void ErnieDspark::step(RadCtx* c, const RadBatch* batch) const {
    const int64_t T = batch->n_tok, S = batch->n_seq;
    if (T <= 0 || S <= 0) return;
    if (T != S * kBlock || S > smax || batch->max_q_len != kBlock) {
        rad_step_fail(c, "ernie55 dspark: a query pass is 7 rows a sequence, at most "
                         "max_tok / 7 sequences");
        return;
    }
    RAD_ISSUE_N(c, op_embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(t.token),
                brows(t.x, T));
    if (op_embed_ar) RAD_ISSUE_N(c, op_embed_ar, T * kEmbd, brows(t.x, T), RAD_NONE);
    for (int i = 0; i < kStreams; ++i)
        RAD_ISSUE_N(c, op_expand, T, brows(t.x, T), bcol(t.h0, i * kEmbd, kEmbd, T));
    for (int i = 0; i < kStages; ++i) {
        const Stage& s = st[i];
        s.attn_hc.read(c, T);
        if (op_zero_y) {
            RAD_ISSUE_N(c, op_zero_y, T, brows(t.y, T));
        } else {
            RAD_ISSUE_N(c, s.attn_norm, T, brows(t.x, T), RAD_W(s.attn_gain), brows(t.act.x, T));
            RAD_ISSUE_N(c, s.attn_quant, T, brows(t.act.x, T), brows(t.act.cq(), T),
                        brows(t.act.cs(), T));
            s.hca.step(c, batch);
        }
        if (op_attn_ar) RAD_ISSUE_N(c, op_attn_ar, T * kEmbd, brows(t.y, T), RAD_NONE);
        s.attn_hc.write(c, T);
        s.ffn_hc.read(c, T);
        RAD_ISSUE_N(c, s.ffn_norm, T, brows(t.x, T), RAD_W(s.ffn_gain), brows(t.act.x, T));
        RAD_ISSUE_N(c, s.ffn_quant, T, brows(t.act.x, T), brows(t.act.cq(), T),
                    brows(t.act.cs(), T));
        s.moe.step(c, batch);
        s.ffn_hc.write(c, T);
    }
    RAD_ISSUE_N(c, op_contract, T, brows(t.h0, T), RAD_W(w_hc_fn), RAD_W(w_hc_scale),
                RAD_W(w_hc_base), brows(t.x, T));
    RAD_ISSUE_N(c, op_norm, T, brows(t.x, T), RAD_W(w_norm), brows(dh, T));

    /* Every row predicts (block = depth), so the scheduler names all of them, sequence-major. */
    const int64_t R = batch->n_out;
    if (R <= 0) return;
    if (R != T || !batch->out_ids) {
        rad_step_fail(c, "ernie55 dspark: the query pass samples every block row");
        return;
    }
    const int64_t Vs = g.n_vocab;
    RAD_ISSUE_N(c, op_gather, R, brows(dh, T), praw(batch->out_ids, RAD_I32, R), brows(hs, R));
    /* [S, 7 * Vs] read as the head's [S * 7, Vs] rows. */
    RAD_ISSUE_N(c, op_logits, R, brows(hs, R), RAD_W(t.head),
                RAD_P_T2(rad_buf_ptr(c, dlog), RAD_F32, R, Vs));

    for (int64_t i = 0; i < kBlock; ++i) {
        if (i == 0) {
            /* The anchors are each sequence's first row (cu_seqlens). */
            RAD_ISSUE_N(c, op_mk_all, T, praw(batch->token_ids, RAD_I32, T), RAD_W(w_mk1),
                        brows(memb, T));
            RAD_ISSUE_N(c, op_mk_anc, S, brows(memb, T), praw(batch->cu_seqlens, RAD_I32, S),
                        brows(e, S));
        } else {
            RAD_ISSUE_N(c, op_mk, S, brows(prev, S), RAD_W(w_mk1), brows(e, S));
        }
        RAD_ISSUE_N(c, op_bias, S, brows(e, S), RAD_W(w_mk2), brows(bias, S));
        RAD_ISSUE_N(c, op_add, S, bcol(dlog, i * Vs, Vs, S), brows(bias, S), brows(lg, S));
        RAD_ISSUE_N(c, op_mm, S, brows(lg, S), RAD_W(t.mm_r), RAD_W(t.mm_t), brows(lg, S));
        RAD_ISSUE_N(c, op_cast, S, brows(lg, S), brows(lgb, S));
        RAD_ISSUE_N(c, op_topk, S, brows(lgb, S), brows(tidx, S), brows(tval, S),
                    brows(pairs, S));
        if (op_wgather) RAD_ISSUE(c, op_wgather, brows(pairs, S), brows(gath, S));
        const RadOperand src = op_wgather ? brows(gath, S) : brows(pairs, S);
        RAD_ISSUE_N(c, op_pick, S, src, bcol(tokens, i, 1, S), RAD_NONE);
        if (op_prev && i + 1 < kBlock) RAD_ISSUE_N(c, op_prev, S, src, brows(prev, S), RAD_NONE);
    }
}

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_BLOCK_ERNIE_DSPARK_H */
