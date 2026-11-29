/* Qwen3 retrieval: a causal backbone, last-token pooling, and an optional
 * two-row vocabulary head. Whole sequences share one prefill, without KV.
 * The endpoint normalises embeddings; rerank scores are already probabilities. */
#include <arch/rad_linear.h>
#include <cmath>
#include <cstring>
#include <vector>

namespace qwen3_embed {
using namespace rad::arch;
#ifdef RAD_QWEN3_EMBED_FFN_IQ8R
constexpr bool ffn_iq8r = true;
constexpr char quant[] = "w8a8_ffn_fwht128";
#else
constexpr bool ffn_iq8r = false;
constexpr char quant[] = "";
#endif

struct Layer {
    rad_weight norm = 0, ff_norm = 0, qkv = 0, qnorm = 0, knorm = 0, out = 0;
    LinearQ gate_up, down;
    rad_op pre = 0, project = 0, qk_norm = 0, rotary = 0, attn = 0, output = 0, add = 0;
    rad_op pre_ff = 0, silu = 0, mul = 0, add_ff = 0;
};
struct Model {
    Geom g{};
    bool rerank = false;
    ActQ ff_input, ff_product;
    rad_buf x = 0, h = 0, qkv = 0, a = 0, o = 0, gu = 0, ff = 0;
    rad_buf final = 0, last = 0, logits = 0, probs = 0, pooled = 0;
    rad_weight tok = 0, norm = 0, head = 0;
    rad_op embed = 0, final_norm = 0, gather = 0, project = 0, softmax = 0, cast = 0;
    std::vector<Layer> layers;
};
static Model models[RAD_MAX_SLOTS];

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->rank < 0 || rad_build_slot(ctx) >= RAD_MAX_SLOTS ||
        ctx->max_seqs <= 0 || ctx->max_ctx <= 0) return RAD_E_INVAL;
    // rad-convert declares with a nonzero speculative capacity to include optional heads.
    // A pooled graph has no sampler or draft head; that capacity does not alter its weights.
    if (ctx->world_size > 1 || ctx->rank || ctx->is_draft ||
        ctx->max_audio_frames > 0 || std::strcmp(meta->quant ? meta->quant : "", quant)) return RAD_E_UNSUPPORTED;
    if (std::strcmp(rad_meta_gets(meta, "model_type", ""), "qwen3") ||
        std::strcmp(rad_meta_gets(meta, "hidden_act", "silu"), "silu") ||
        rad_meta_geti(meta, "attention_bias", 0) || rad_meta_geti(meta, "use_sliding_window", 0))
        return RAD_E_UNSUPPORTED;
    // Do not mistake a generative Qwen3 checkpoint for a retrieval model.
    const char* role = rad_meta_gets(meta, "retrieval.type", "");
    const bool rerank = !std::strcmp(role, "rerank");
    if (!rerank && std::strcmp(role, "embedding")) {
        std::fprintf(stderr, "radiance: qwen3 retrieval requires pooling/LogitScore metadata or "
                             "an explicit retrieval.type=embedding|rerank\n");
        return RAD_E_UNSUPPORTED;
    }
    if (!rerank) {
        if (!rad_meta_geti(meta, "pooling.pooling_mode_lasttoken", 1)) return RAD_E_UNSUPPORTED;
        for (const char* key : {"pooling.pooling_mode_cls_token", "pooling.pooling_mode_mean_tokens",
             "pooling.pooling_mode_max_tokens", "pooling.pooling_mode_mean_sqrt_len_tokens",
             "pooling.pooling_mode_weightedmean_tokens"})
            if (rad_meta_geti(meta, key, 0)) return RAD_E_UNSUPPORTED;
        if (rad_meta_geti(meta, "pooling.word_embedding_dimension", meta->n_embd) != meta->n_embd ||
            !rad_meta_geti(meta, "pooling.include_prompt", 1)) return RAD_E_UNSUPPORTED;
    }
    const char* scaling = rad_meta_gets(meta, "rope_scaling.rope_type",
        rad_meta_gets(meta, "rope_scaling.type", rad_meta_gets(meta, "rope_parameters.rope_type", "default")));
    if (std::strcmp(scaling, "default")) return RAD_E_UNSUPPORTED;
    if (meta->n_ctx_train <= 0 || ctx->max_ctx > meta->n_ctx_train) return RAD_E_INVAL;
    Model& m = models[rad_build_slot(ctx)];
    m = Model{};
    m.rerank = rerank;
    RAD_ARCH_TRY(geom_from(m.g, meta, ctx, "bf16", RAD_BF16));
    m.g.w_bf16 = !ffn_iq8r;
    const Geom& g = m.g;
    if (g.n_head_kv <= 0 || g.n_head % g.n_head_kv || g.head_dim % 2) return RAD_E_INVAL;
    Names nm(ctx->scope), src(rerank ? "model" : "");
    const int64_t T = g.max_tok, S = g.max_seqs, E = g.n_embd, Q = g.q_dim(), K = g.kv_dim(), F = g.n_ff;
    m.x = decl_b(b, nm.f("x"), RAD_BF16, {T, E});
    m.h = decl_b(b, nm.f("h"), RAD_BF16, {T, E});
    m.qkv = decl_b(b, nm.f("qkv"), RAD_BF16, {T, Q + 2 * K});
    m.a = decl_b(b, nm.f("attn"), RAD_BF16, {T, Q});
    m.o = decl_b(b, nm.f("o"), RAD_BF16, {T, E});
    m.gu = decl_b(b, nm.f("gate_up"), RAD_BF16, {T, 2 * F});
    m.ff = decl_b(b, nm.f("ff"), RAD_BF16, {T, F});
    m.ff_input.x = m.h;
    m.ff_product.x = m.ff;
    if constexpr (ffn_iq8r) {
        RAD_ARCH_TRY(m.ff_input.declare_qs(b, nm, g, "ff_input", E, T, true, false));
        RAD_ARCH_TRY(m.ff_product.declare_qs(b, nm, g, "ff_product", F, T, true, false));
    }
    // Store final states starting at row 1: cu[s+1] then directly indexes the last
    // token. Row 0 is never read. This avoids a host readback or an index kernel.
    m.final = decl_b(b, nm.f("final"), RAD_BF16, {T + 1, E});
    m.last = decl_b(b, nm.f("last"), RAD_BF16, {S, E});
    m.pooled = decl_b(b, nm.f("pooled"), RAD_F32, {S, rerank ? 1 : E}, RAD_BUF_PERSIST);
    RAD_ARCH_TRY(rad_declare_pooled(b, m.pooled));
    auto weight = [&](const char* dest, const char* source, std::initializer_list<int64_t> shape,
                      RadWeightGroup group, uint32_t dtype = RAD_BF16) {
        if (map_copy(b, dest, source) < 0) return rad_weight(0);
        return decl_w(b, dest, dtype, shape, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, group);
    };
    auto rms = [&](rad_weight w) {
        return RAD_OP(b, "rmsnorm", RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                      RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")), RAD_WEIGHTS(w));
    };
    auto gemm = [&](int64_t n, int64_t k, rad_weight w) {
        return RAD_OP(b, "gemm_nt", RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("N", n),
                      RAD_INT("K", k), RAD_STR("dtype", "bf16")), RAD_WEIGHTS(w));
    };
    auto ffn_linear = [&](LinearQ& linear, const char* base, int64_t n, int64_t k,
                          RadWeightGroup group, std::initializer_list<const char*> sources,
                          const ActQ& input, rad_buf output) -> int {
        if constexpr (ffn_iq8r) {
            RAD_ARCH_TRY(linear.probe(b, nm, g, base, sources));
            RadEncoding enc{};
            if (k % RAD_SCALE_GROUP || !weight_enc(b, nm.f("%s.weight", base), &enc) ||
                linear_w8h_form(enc) != W8hForm::I8 || enc.n_planes != 2) {
                std::fprintf(stderr, "radiance: %s.weight requires rotated INT8 with BF16 scales "
                                     "per 128 columns; use the Qwen3 FFN IQ8R recipe\n", base);
                return RAD_E_UNSUPPORTED;
            }
        }
        return linear.declare(b, nm, g, base, n, k, RAD_SHARD_NONE, group, sources, input, output);
    };
    auto unary = [&](const char* op, int64_t n) {
        return RAD_OP(b, op, RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", n),
                      RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS);
    };
    m.tok = weight(nm.f("token_embd.weight"), src.f("embed_tokens.weight"), {g.n_vocab, E}, grp_model());
    m.norm = weight(nm.f("output_norm.weight"), src.f("norm.weight"), {E}, grp_model(), RAD_F32);
    m.embed = rw(b, RAD_OP(b, "embed_lookup", RAD_PARAMS(RAD_RANGE("M", 1, T),
                 RAD_INT("n_embd", E), RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", "bf16")),
                 RAD_WEIGHTS(m.tok)), {}, {m.x});
    m.layers.resize(g.n_layer);
    for (int i = 0; i < g.n_layer; ++i) {
        Layer& l = m.layers[i];
        const auto group = grp_layer(i);
        l.norm = weight(nm.f("blk.%d.attn_norm.weight", i), src.f("layers.%d.input_layernorm.weight", i), {E}, group, RAD_F32);
        l.ff_norm = weight(nm.f("blk.%d.ffn_norm.weight", i), src.f("layers.%d.post_attention_layernorm.weight", i), {E}, group, RAD_F32);
        l.qnorm = weight(nm.f("blk.%d.q_norm.weight", i), src.f("layers.%d.self_attn.q_norm.weight", i), {g.head_dim}, group, RAD_F32);
        l.knorm = weight(nm.f("blk.%d.k_norm.weight", i), src.f("layers.%d.self_attn.k_norm.weight", i), {g.head_dim}, group, RAD_F32);
        RAD_ARCH_TRY(map_concat(b, nm.f("blk.%d.qkv.weight", i),
            {src.f("layers.%d.self_attn.q_proj.weight", i), src.f("layers.%d.self_attn.k_proj.weight", i),
             src.f("layers.%d.self_attn.v_proj.weight", i)}, 0));
        l.qkv = decl_w(b, nm.f("blk.%d.qkv.weight", i), RAD_BF16, {Q + 2 * K, E}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, group);
        l.out = weight(nm.f("blk.%d.attn_o.weight", i), src.f("layers.%d.self_attn.o_proj.weight", i), {E, Q}, group);
        l.pre = rw(b, rms(l.norm), {m.x}, {m.h});
        l.project = rw(b, gemm(Q + 2 * K, E, l.qkv), {m.h}, {m.qkv});
        l.qk_norm = rw(b, RAD_OP(b, "qk_norm_rope", RAD_PARAMS(RAD_RANGE("M", 1, T),
            RAD_INT("head_dim", g.head_dim), RAD_INT("n_head", g.n_head), RAD_INT("n_head_kv", g.n_head_kv),
            RAD_F64("theta", g.theta), RAD_F64("eps", g.eps), RAD_INT("rotary_dim", 0)),
            RAD_WEIGHTS(l.qnorm, l.knorm)), {m.qkv}, {m.qkv});
        // Qwen's rotary casts cos/sin and rounds each product before adding, as Ministral does.
        l.rotary = rw(b, RAD_OP(b, "ministral_rope", RAD_PARAMS(RAD_RANGE("M", 1, T),
            RAD_INT("head_dim", g.head_dim), RAD_INT("n_head", g.n_head), RAD_INT("n_head_kv", g.n_head_kv),
            RAD_F64("theta", g.theta), RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS), {m.qkv}, {m.qkv});
        l.attn = rw(b, RAD_OP(b, "attn_dense", RAD_PARAMS(RAD_RANGE("M", 1, T),
            RAD_INT("head_dim", g.head_dim), RAD_INT("gqa", g.gqa()), RAD_INT("causal", 1),
            RAD_INT("max_seqlen", std::min(T, g.max_ctx)), RAD_STR("dtype", "bf16"),
            RAD_F64("scale", 1.0 / std::sqrt(double(g.head_dim)))), RAD_NOWEIGHTS), {m.qkv}, {m.a});
        l.output = rw(b, gemm(E, Q, l.out), {m.a}, {m.o});
        l.add = rw(b, unary("add", E), {m.x, m.o}, {m.x});
        l.pre_ff = rw(b, rms(l.ff_norm), {m.x}, {m.h});
        RAD_ARCH_TRY(ffn_linear(l.gate_up, nm.f("blk.%d.gate_up", i), 2 * F, E, group,
            {src.f("layers.%d.mlp.gate_proj.weight", i), src.f("layers.%d.mlp.up_proj.weight", i)},
            m.ff_input, m.gu));
        // Transformers rounds SiLU before the product with up.
        l.silu = rw(b, unary("silu", F), {m.gu}, {m.gu});
        l.mul = rw(b, unary("mul", F), {m.gu}, {m.ff});
        RAD_ARCH_TRY(ffn_linear(l.down, nm.f("blk.%d.ffn_down", i), E, F, group,
            {src.f("layers.%d.mlp.down_proj.weight", i)}, m.ff_product, m.o));
        l.add_ff = rw(b, unary("add", E), {m.x, m.o}, {m.x});
    }
    m.final_norm = rw(b, rms(m.norm), {m.x}, {m.final});
    m.gather = rw(b, RAD_OP(b, "gather_rows", RAD_PARAMS(RAD_RANGE("M", 1, S),
        RAD_INT("n", E), RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS), {m.final}, {m.last});
    if (rerank) {
        const int64_t yes = rad_meta_geti(meta, "logit_score.true_token_id", -1);
        const int64_t no = rad_meta_geti(meta, "logit_score.false_token_id", -1);
        if (yes < 0 || no < 0 || yes >= g.n_vocab || no >= g.n_vocab || yes == no) return RAD_E_INVAL;
        const char* head = rad_meta_geti(meta, "tie_word_embeddings", 0)
            ? src.f("embed_tokens.weight") : "lm_head.weight";
        RAD_ARCH_TRY(map_rows(b, nm.f("score.weight"),
            {{head, int(no), 1}, {head, int(yes), 1}}));
        m.head = decl_w(b, nm.f("score.weight"), RAD_BF16, {2, E}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
        m.logits = decl_b(b, nm.f("scores"), RAD_F32, {S, 2});
        m.probs = decl_b(b, nm.f("probabilities"), RAD_F32, {S, 2});
        m.project = rw(b, RAD_OP(b, "logits_gemm", RAD_PARAMS(RAD_RANGE("M", 1, S),
            RAD_INT("n_vocab", 2), RAD_INT("n_embd", E), RAD_STR("dtype", "bf16")),
            RAD_WEIGHTS(m.head)), {m.last}, {m.logits});
        m.softmax = rw(b, RAD_OP(b, "softmax", RAD_PARAMS(RAD_RANGE("M", 1, S),
            RAD_INT("n", 2), RAD_STR("dtype", "f32")), RAD_NOWEIGHTS), {m.logits}, {m.probs});
        m.cast = rw(b, RAD_OP(b, "cast", RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", 1),
            RAD_STR("from", "f32"), RAD_STR("to", "f32")), RAD_NOWEIGHTS), {m.probs}, {m.pooled});
    } else {
        m.cast = rw(b, RAD_OP(b, "cast", RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", E),
            RAD_STR("from", "bf16"), RAD_STR("to", "f32")), RAD_NOWEIGHTS), {m.last}, {m.pooled});
    }
    // Reject any recipe that quantises weights outside the supported FFN variant.
    auto plain = [&](const char* name, uint32_t dtype) -> int {
        RadEncoding enc{};
        const int rc = rad_weight_encoding(b, name, &enc, nullptr, nullptr);
        if (rc == RAD_E_NOTFOUND) return RAD_OK;
        const RadEncoding expected = rad_enc_plain(dtype);
        const RadEncoding bf16 = rad_enc_plain(RAD_BF16);
        if (rc == RAD_OK && dtype == RAD_F32 && rad_enc_equal(&enc, &bf16)) return RAD_OK;
        if (rc < 0) return rc;
        if (rad_enc_equal(&enc, &expected)) return RAD_OK;
        std::fprintf(stderr, "radiance: qwen3 retrieval cannot read the encoding of '%s'; "
                             "keep this weight unquantised\n", name);
        return RAD_E_UNSUPPORTED;
    };
    RAD_ARCH_TRY(plain(nm.f("token_embd.weight"), RAD_BF16));
    RAD_ARCH_TRY(plain(nm.f("output_norm.weight"), RAD_F32));
    if (rerank) RAD_ARCH_TRY(plain(nm.f("score.weight"), RAD_BF16));
    for (int i = 0; i < g.n_layer; ++i) {
        for (const char* s : {"qkv", "attn_o"})
            RAD_ARCH_TRY(plain(nm.f("blk.%d.%s.weight", i, s), RAD_BF16));
        if constexpr (!ffn_iq8r) {
            RAD_ARCH_TRY(plain(nm.f("blk.%d.gate_up.weight", i), RAD_BF16));
            RAD_ARCH_TRY(plain(nm.f("blk.%d.ffn_down.weight", i), RAD_BF16));
        }
        for (const char* s : {"attn_norm", "ffn_norm", "q_norm", "k_norm"})
            RAD_ARCH_TRY(plain(nm.f("blk.%d.%s.weight", i, s), RAD_F32));
    }
    rad_note(b, "Qwen3 %s %s, causal last-token pooling, TP1", ffn_iq8r ? "FFN IQ8R" : "BF16", role);
    return RAD_OK;
}

static void step(RadCtx* c, const RadBatch* batch) {
    const Model& m = models[rad_slot(c)];
    const Geom& g = m.g;
    const int64_t T = batch->n_tok, S = batch->n_seq, Q = g.q_dim(), K = g.kv_dim(), E = g.n_embd;
    if (batch->phase != RAD_PHASE_PREFILL || batch->enc || batch->n_mm_rows || T <= 0 || T > g.max_tok ||
        S <= 0 || S > g.max_seqs || batch->max_q_len > g.max_ctx || !batch->token_ids ||
        !batch->positions || !batch->cu_seqlens) {
        rad_step_fail(c, "qwen3 retrieval requires whole text sequences within the declared bounds");
        return;
    }
    const auto pos = praw(batch->positions, RAD_I32, T), cu = praw(batch->cu_seqlens, RAD_I32, S + 1);
    RAD_ISSUE(c, m.embed, praw(batch->token_ids, RAD_I32, T), RAD_W(m.tok), brows(m.x, T));
    for (const Layer& l : m.layers) {
        RAD_ISSUE(c, l.pre, brows(m.x, T), RAD_W(l.norm), brows(m.h, T));
        RAD_ISSUE(c, l.project, brows(m.h, T), RAD_W(l.qkv), brows(m.qkv, T));
        RAD_ISSUE(c, l.qk_norm, brows(m.qkv, T), RAD_NONE, RAD_W(l.qnorm), RAD_W(l.knorm));
        RAD_ISSUE(c, l.rotary, brows(m.qkv, T), pos);
        RAD_ISSUE(c, l.attn, bcol(m.qkv, 0, Q, T), bcol(m.qkv, Q, K, T), bcol(m.qkv, Q + K, K, T), cu, brows(m.a, T));
        RAD_ISSUE(c, l.output, brows(m.a, T), RAD_W(l.out), brows(m.o, T));
        RAD_ISSUE(c, l.add, brows(m.x, T), brows(m.o, T), brows(m.x, T));
        RAD_ISSUE(c, l.pre_ff, brows(m.x, T), RAD_W(l.ff_norm), brows(m.h, T));
        l.gate_up.step(c, m.ff_input, m.gu, T);
        RAD_ISSUE(c, l.silu, bcol(m.gu, 0, g.n_ff, T), bcol(m.gu, 0, g.n_ff, T));
        RAD_ISSUE(c, l.mul, bcol(m.gu, 0, g.n_ff, T), bcol(m.gu, g.n_ff, g.n_ff, T), brows(m.ff, T));
        l.down.step(c, m.ff_product, m.o, T);
        RAD_ISSUE(c, l.add_ff, brows(m.x, T), brows(m.o, T), brows(m.x, T));
    }
    RAD_ISSUE_N(c, m.final_norm, T, brows(m.x, T), RAD_W(m.norm), brow_slice(m.final, 1, T, E));
    RAD_ISSUE_N(c, m.gather, S, brows(m.final, T + 1), praw(batch->cu_seqlens + 1, RAD_I32, S), brows(m.last, S));
    if (m.rerank) {
        RAD_ISSUE_N(c, m.project, S, brows(m.last, S), RAD_W(m.head), brows(m.logits, S));
        RAD_ISSUE_N(c, m.softmax, S, brows(m.logits, S), brows(m.probs, S));
        RAD_ISSUE_N(c, m.cast, S, bcol(m.probs, 1, 1, S), brows(m.pooled, S));
    } else {
        RAD_ISSUE_N(c, m.cast, S, brows(m.last, S), brows(m.pooled, S));
    }
}
} // namespace qwen3_embed

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_MULTI_INSTANCE()
#ifdef RAD_QWEN3_EMBED_FFN_IQ8R
namespace qwen3_embed_ffn_iq8r = qwen3_embed;
RAD_ARCH_PLUGIN(qwen3_embed_ffn_iq8r, "qwen3", qwen3_embed::quant, "0.1.0",
                "Qwen3 FFN IQ8R text embeddings and reranking, TP1")
#else
RAD_ARCH_PLUGIN(qwen3_embed, "qwen3", "", "0.1.0", "Qwen3 BF16 text embeddings and reranking, TP1")
#endif
#endif
