/* gemma4_exl3_test.cpp -- the declared graph of the gemma4_exl3 architecture plugin, with the fakes of
 * tests/arch_fakes.h (no GPU, no model file): an EXL3-V3 container's trunk linears become exl3i_dense ops,
 * the residual junctions write the bf16 norm row they read, at tensor parallelism 2 and 4 each rank declares its
 * share (a KV head shared by some ranks is refused), a step
 * issues them, and two engines in one process keep
 * their own g_model slots. Geometries: Gemma 4 31B and 12B cut to twelve layers, and E4B whole (KV-shared layers,
 * per-layer embeddings); and 26B-A4B whole (the routed branch: EXL3-V3 experts beside the dense arm, expert-parallel).
 */

#define RAD_ARCH_NO_EXPORTS 1
#undef NDEBUG   /* the checks below are assert()s: keep them in a Release build */

#include "arch_fakes.h"
#include "exl3i_encoding.h"

/* The container: these weights answer exl3i encodings, every other weight the fakes' (plain bf16). */
struct V3Weight { std::string name; int m, cb, stacked; int64_t rows, cols; };
static std::vector<V3Weight> g_v3;

/* A vocabulary table's form, answered for token_embd.weight (g_tok) and for the E-series' ple_token_embd.weight
 * (g_ple): 0 the fakes' bf16; B > 0 tq, B-bit codes with a bf16 scale per 128 columns and a 2^B table under fwht128
 * (a B past 8 is a u9 plane, which embed_tq does not take); -m an exl3i trellis at rate m over [rows, cols], stacked
 * when asked. */
static int     g_tok = 0, g_tok_stacked = 0, g_ple = 0;
static int64_t g_tok_rows = 262144, g_tok_cols = 5376, g_ple_rows = 262144, g_ple_cols = 42 * 256;
static int table_encoding(int form, int stacked, int64_t rows, int64_t cols, RadEncoding* out) {
    if (form < 0) return exl3i_encoding_make(-form, EXL3I_CB_MAD, stacked, rows, cols, out);
    char dt[8];
    std::snprintf(dt, sizeof dt, "u%d", form);
    rad_enc_clear(out);
    rad_enc_copy_str(out->scheme, "affine");
    rad_enc_copy_str(out->transform, "fwht128");
    rad_enc_add_plane(out, "codes", rad_dtype_parse(dt), 1, 1);
    rad_enc_add_plane(out, "scale", RAD_BF16, 1, 128);
    rad_enc_add_table(out, "table", RAD_F32, 1, (int64_t)1 << (form <= 8 ? form : 8));
    return RAD_OK;
}
static int tok_encoding(RadEncoding* out) { return table_encoding(g_tok, g_tok_stacked, g_tok_rows, g_tok_cols, out); }

static int test_weight_encoding(RadBuilder* b, const char* source, RadEncoding* out, int64_t* shape, uint32_t* rank) {
    if (source && g_tok && !std::strcmp(source, "token_embd.weight")) return tok_encoding(out);
    if (source && g_ple && !std::strcmp(source, "ple_token_embd.weight"))
        return table_encoding(g_ple, 0, g_ple_rows, g_ple_cols, out);
    for (const auto& w : g_v3)
        if (source && w.name == source)
            return exl3i_encoding_make(w.m, w.cb, w.stacked, w.rows, w.cols, out);
    return rad_weight_encoding(b, source, out, shape, rank);
}
#define rad_weight_encoding test_weight_encoding
#include "../gemma4_exl3.cpp"
#undef rad_weight_encoding

#include <cassert>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {

/* Gemma 4 31B's text geometry cut to twelve layers: global layers at (l + 1) % 6 == 0 (5 and 11), ten sliding. */
const char* k_keys[] = {
    "sliding_window", "global_head_dim", "num_global_key_value_heads",
    "rope_parameters.sliding_attention.rope_theta", "rope_parameters.full_attention.rope_theta",
    "rope_parameters.full_attention.partial_rotary_factor", "num_kv_shared_layers",
    "final_logit_softcapping", "full_attention_interval", "attention_k_eq_v",
};
const char* k_vals[] = { "1024", "512", "4", "10000", "1000000", "0.25", "0", "30", "6", "1" };

constexpr int64_t kEmbd = 5376, kFf = 21504, kHeads = 32, kKvS = 16, kKvG = 4, kHdS = 256, kHdG = 512;

/* A model's text geometry: Gemma 4 31B (the constants above) and Gemma 4 12B, whose global layers have one KV head. */
struct Geo { int64_t embd, ff, heads, kv_s, hd_s, hd_g; };
constexpr Geo k31{ kEmbd, kFf, kHeads, kKvS, kHdS, kHdG };
constexpr Geo k12{ 3840, 15360, 16, 8, 256, 512 };

RadModelMeta make_meta(const std::vector<const char*>& keys, const std::vector<const char*>& vals,
                       const Geo& geo = k31) {
    RadModelMeta m{};
    m.arch_id     = "gemma4";
    m.name        = "test-gemma4-exl3";
    m.quant       = "exl3";
    m.n_layers    = 12;
    m.n_embd      = geo.embd;
    m.n_head      = geo.heads;
    m.n_head_kv   = geo.kv_s;
    m.head_dim    = geo.hd_s;
    m.n_ff        = geo.ff;
    m.n_vocab     = 262144;
    m.n_ctx_train = 262144;
    m.rms_eps     = 1e-6f;
    m.rope_theta  = 1e6f;
    m.rope_scale  = 1.0f;
    m.n_kv        = (int)keys.size();
    m.kv_key      = keys.data();
    m.kv_val      = vals.data();
    return m;
}

RadModelMeta base_meta() {
    static std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
    static std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
    return make_meta(keys, vals);
}

/* The trunk's container weights for layers [l0, l1): attn_q / attn_k / attn_v (none on a global layer) / attn_o,
 * the stacked ffn_gate_up and ffn_down, each at the rate m (16 K, exl3i_encoding.h) and codebook mad. */
void fill_container(int l0, int l1, int m, int64_t kv_g = kKvG, const Geo& geo = k31) {
    g_v3.clear();
    for (int l = l0; l < l1; ++l) {
        const bool global = (l + 1) % 6 == 0;
        const int64_t qd = geo.heads * (global ? geo.hd_g : geo.hd_s);
        const int64_t kvd = global ? kv_g * geo.hd_g : geo.kv_s * geo.hd_s;
        auto add = [&](const char* n, int stacked, int64_t rows, int64_t cols) {
            g_v3.push_back({ "blk." + std::to_string(l) + "." + n + ".weight", m, EXL3I_CB_MAD, stacked, rows, cols });
        };
        add("attn_q", 0, qd, geo.embd);
        add("attn_k", 0, kvd, geo.embd);
        if (!global) add("attn_v", 0, kvd, geo.embd);
        add("attn_o", 0, geo.embd, qd);
        add("ffn_gate_up", 1, 2 * geo.ff, geo.embd);
        add("ffn_down", 0, geo.embd, geo.ff);
    }
}

int count_prefix(const RadBuilder& b, const char* prefix) {
    int n = 0;
    for (const auto& op : b.ops)
        if (op.op.rfind(prefix, 0) == 0) ++n;
    return n;
}

std::string param_s(const RecOp& op, const char* key) {
    for (const auto& p : op.p)
        if (p.key == key) return p.sval;
    return "";
}

void test_container_declares_exl3i_ops() {
    printf("[TEST] every trunk linear of an EXL3-V3 container is an exl3i_dense op, fed by the junctions...\n");
    fill_container(0, 12, 40);   /* K2.5 */
    RadBuilder b;
    RadModelMeta meta = base_meta();
    RadBuildCtx ctx = build_ctx();
    assert(gemma4_exl3::declare(&b, &meta, &ctx) == RAD_OK);

    /* 10 sliding x 6 (q, k, v, o, gate_up, down) + 2 global x 5 (no v) */
    assert(count_op(b, "exl3i_dense") == 70);
    assert(count_op(b, "gemm_nt") == 0);
    assert(count_op(b, "exl3_dense") == 0);
    /* nothing quantises an activation for an exl3 linear: they read bf16. The residual junctions fuse
     * the norms: the entry, then attention -> feed-forward in 12 layers and feed-forward -> attention in 11,
     * each writing the bf16 norm row (out_bf16) the next block's linears read. */
    assert(count_prefix(b, "quant_act") == 0);
    assert(count_op(b, "rmsnorm_quant_i8g") == 24);
    assert(count_op(b, "rmsnorm_quant_i8") == 0);
    assert(count_prefix(b, "ar_rmsnorm_quant") == 0);
    assert(count_prefix(b, "gelu_mul_quant") == 0);
    assert(count_op(b, "gelu_mul") == 12);
    assert(count_op(b, "logits_gemm") == 1);   /* the head stays stock */

    std::set<std::string> seen;
    for (const auto& op : b.ops) {
        if (op.op != "exl3i_dense") continue;
        assert(param_s(op, "act") == "f16");   /* no exl3.act.* key: f16 */
        for (const auto& p : op.p) assert(p.key != "aq_planes" || p.ival == 0);
        const auto& rec = b.weights[op.w[0] - 1];
        seen.insert(rec.name);
        const V3Weight* w = nullptr;
        for (const auto& v : g_v3) if (rec.name == v.name + ".record") w = &v;
        assert(w);
        long long N = 0, K = 0;
        for (const auto& p : op.p) { if (p.key == "N") N = p.ival; if (p.key == "K") K = p.ival; }
        assert(N == w->rows && K == w->cols && N % 128 == 0 && K % 128 == 0);
        assert(op.w.size() == (size_t)(w->stacked ? 4 : 3));
        char want[16];
        assert(param_s(op, "rate") == exl3i_rate_str(w->m, want));
        assert(param_s(op, "codebook") == "mad");
    }
    assert(seen.size() == 70);
    printf("  -> OK (70 exl3i_dense ops, record planes of the 70 container weights)\n");
}

/* Tensor parallelism 2 and 4 over an EXL3-V3 container: every trunk linear is still one exl3i_dense op a rank,
 * declared at this rank's extents (exl3_dense_op.h: the loader cuts each plane). q, k, v and the stacked ffn_gate_up
 * split their rows, attn_o and ffn_down their columns. A row split cuts the record by 16-row groups and svh with it
 * (gate_up's record and svh with their two parts) and reads suh whole; a column split cuts the record's K and suh and
 * reads svh whole. */
void test_tp_two_and_four_declare_each_rank_s_share() {
    printf("[TEST] at tensor parallelism 2 and 4 each rank declares its share of every exl3i weight...\n");
    fill_container(0, 12, 40);
    for (int world : { 2, 4 }) {
        for (int rank : { 0, world - 1 }) {
            RadBuilder b;
            RadModelMeta meta = base_meta();
            RadBuildCtx ctx = build_ctx(rank, world);
            assert(gemma4_exl3::declare(&b, &meta, &ctx) == RAD_OK);
            assert(count_op(b, "exl3i_dense") == 70);
            int n_row = 0, n_col = 0;
            for (const auto& op : b.ops) {
                if (op.op != "exl3i_dense") continue;
                const auto& rec = b.weights[op.w[0] - 1];
                const V3Weight* w = nullptr;
                for (const auto& v : g_v3) if (rec.name == v.name + ".record") w = &v;
                assert(w);
                long long N = 0, K = 0;
                for (const auto& p : op.p) {
                    if (p.key == "N") N = p.ival;
                    if (p.key == "K") K = p.ival;
                }
                const bool by_cols = rec.d.shard == RAD_SHARD_COL;
                assert(by_cols || rec.d.shard == RAD_SHARD_ROW);
                const bool o_or_down = w->name.find(".attn_o.") != std::string::npos ||
                                       w->name.find(".ffn_down.") != std::string::npos;
                assert(by_cols == o_or_down);
                assert(by_cols ? (N == w->rows && K * world == w->cols) : (N * world == w->rows && K == w->cols));
                assert(rec.d.shape[0] == N / 16 && rec.d.shape[1] == exl3i_row_words(K, w->m));
                assert(rec.d.n_row_parts == (w->stacked ? 2 : 0));
                if (w->stacked) assert(rec.d.row_parts[0] == kFf / world / 16);
                const auto& suh = b.weights[op.w[1] - 1];
                const auto& svh = b.weights[op.w[2] - 1];
                assert(svh.d.shard == (by_cols ? RAD_SHARD_NONE : RAD_SHARD_ROW));
                assert(suh.d.shard == (by_cols ? RAD_SHARD_COL : RAD_SHARD_NONE));
                if (w->stacked) assert(svh.d.n_row_parts == 2 && svh.d.row_parts[0] == kFf / world);
                if (by_cols) ++n_col; else ++n_row;
            }
            /* 12 layers: o and down by columns (24); q, k, v (no v on the 2 global layers) and gate_up by rows (46) */
            assert(n_col == 24 && n_row == 46);
        }
    }
    printf("  -> OK (TP2 and TP4, first and last rank: 70 exl3i_dense ops, 46 row shares, 24 column shares)\n");
}

/* A KV head shared by some ranks but not all (two global KV heads at four ranks) gives a rank rows that are neither
 * the whole k weight nor an even share of it, which an exl3i record cannot be cut to: refused at declare. The same
 * container at two ranks (one head a rank, an even share) declares. */
void test_a_kv_head_shared_by_some_ranks_is_refused() {
    printf("[TEST] a KV head shared by some ranks over exl3i weights is refused, an even share is not...\n");
    fill_container(0, 12, 40, 2);
    std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
    std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
    vals[2] = "2";   /* num_global_key_value_heads */
    for (int world : { 2, 4 }) {
        RadBuilder b;
        RadModelMeta meta = make_meta(keys, vals);
        RadBuildCtx ctx = build_ctx(0, world);
        const int rc = gemma4_exl3::declare(&b, &meta, &ctx);
        assert(world == 2 ? rc == RAD_OK : rc != RAD_OK);
    }
    printf("  -> OK (two ranks declare, four refused)\n");
}

/* The prefill overlap (two ranks, a step past two slices) issues the junctions as row slices. An EXL3 linear reads
 * the bf16 norm row on every row, so each slice writes that row (the junction's out_bf16): without it the EXL3
 * linears of a tensor-parallel prefill read a stale row. The test fails if no slice is issued at all. */
void test_overlap_slices_write_the_bf16_row() {
    printf("[TEST] the tensor-parallel prefill overlap's junction slices write the bf16 row the exl3i linears read...\n");
    fill_container(0, 12, 40);
    RadBuilder b;
    RadModelMeta meta = base_meta();
    RadBuildCtx ctx = build_ctx(0, 2);
    ctx.max_tok = 4096;   /* past two slices of the overlap */
    assert(gemma4_exl3::declare(&b, &meta, &ctx) == RAD_OK);
    const int64_t T = 2048;
    const int32_t out[1] = { (int32_t)(T - 1) };
    RadBatch batch{};
    batch.phase = RAD_PHASE_PREFILL; batch.n_tok = T; batch.n_seq = 1; batch.max_q_len = T;
    batch.max_ctx_len = T; batch.n_out = 1; batch.out_ids = out;
    RadCtx c; c.b = &b; c.rank = 0; c.world = 2; c.batch = &batch;
    gemma4_exl3::step(&c, &batch);
    int slices = 0, without = 0;
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        if (!o || o->op != "rmsnorm_quant_i8g" || i.n < 0 || i.n >= T) continue;
        ++slices;
        if (i.opd.size() < 6 || i.opd[5].kind != RAD_OPK_BUF || i.opd[5].handle == 0) ++without;
    }
    printf("  junction slices %d, without the bf16 row %d\n", slices, without);
    assert(slices > 0);
    assert(without == 0);
    printf("  -> OK\n");
}

/* Gemma 4 12B's geometry (hidden 3840, ffn 15360, 16 q heads, 8 sliding KV heads of 256, one global KV head of 512).
 * At one rank every trunk linear is an exl3i_dense op at its container's extents. At two and four ranks each rank
 * holds the one global KV head whole: its k weight serves whole on every rank (no row share), and the other linears
 * split as at 31B. */
void test_the_12b_s_one_global_kv_head_serves_whole_on_every_rank() {
    printf("[TEST] Gemma 4 12B's geometry: exl3i_dense ops at tp 1, the one global KV head whole on every rank...\n");
    fill_container(0, 12, 40, 1, k12);
    std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
    std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
    vals[2] = "1";   /* num_global_key_value_heads */
    for (int world : { 1, 2, 4 }) {
        for (int rank : { 0, world - 1 }) {
            RadBuilder b;
            RadModelMeta meta = make_meta(keys, vals, k12);
            RadBuildCtx ctx = build_ctx(rank, world);
            const int rc = gemma4_exl3::declare(&b, &meta, &ctx);
            printf("  tp %d rank %d: declare rc %d\n", world, rank, rc);
            assert(rc == RAD_OK);
            assert(count_op(b, "exl3i_dense") == 70);
            int whole = 0;
            for (const auto& op : b.ops) {
                if (op.op != "exl3i_dense") continue;
                const auto& rec = b.weights[op.w[0] - 1];
                const V3Weight* w = nullptr;
                for (const auto& v : g_v3) if (rec.name == v.name + ".record") w = &v;
                assert(w);
                long long N = 0, K = 0;
                for (const auto& p : op.p) {
                    if (p.key == "N") N = p.ival;
                    if (p.key == "K") K = p.ival;
                }
                assert(N % 128 == 0 && K % 128 == 0);
                if (rec.d.shard == RAD_SHARD_NONE) {
                    assert(N == w->rows && K == w->cols);
                    if (world > 1) {
                        /* only a global layer's k: 2 of the 12 layers */
                        assert(w->name.find(".attn_k.") != std::string::npos && w->rows == k12.hd_g);
                        ++whole;
                    }
                } else if (rec.d.shard == RAD_SHARD_COL) {
                    assert(N == w->rows && K * world == w->cols);
                } else {
                    assert(rec.d.shard == RAD_SHARD_ROW && N * world == w->rows && K == w->cols);
                }
            }
            assert(whole == (world > 1 ? 2 : 0));
        }
    }
    printf("  -> OK (70 exl3i_dense ops at tp 1, 2 and 4; at tp 2 and 4 the two global k weights whole)\n");
}

void test_act_modes_reach_the_op() {
    printf("[TEST] exl3.act.* keys reach the op as act...\n");
    fill_container(0, 12, 40);
    std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
    std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
    keys.push_back("exl3.act.blk.0.attn_q.weight");   vals.push_back("a8g128");
    keys.push_back("exl3.act.blk.3.ffn_down.weight"); vals.push_back("a8t");
    RadBuilder b;
    RadModelMeta meta = make_meta(keys, vals);
    RadBuildCtx ctx = build_ctx();
    assert(gemma4_exl3::declare(&b, &meta, &ctx) == RAD_OK);
    int a8g = 0, a8t = 0, f16 = 0;
    for (const auto& op : b.ops) {
        if (op.op != "exl3i_dense") continue;
        const std::string act = param_s(op, "act");
        const std::string rec = b.weights[op.w[0] - 1].name;
        if (act == "a8g128") { ++a8g; assert(rec == "blk.0.attn_q.weight.record"); }
        else if (act == "a8t") { ++a8t; assert(rec == "blk.3.ffn_down.weight.record"); }
        else ++f16;
    }
    assert(a8g == 1 && a8t == 1 && f16 == 68);

    /* a value that is not a mode refuses the declaration */
    keys.push_back("exl3.act.blk.1.attn_o.weight"); vals.push_back("a7x");
    RadBuilder b2;
    RadModelMeta meta2 = make_meta(keys, vals);
    assert(gemma4_exl3::declare(&b2, &meta2, &ctx) != RAD_OK);
    printf("  -> OK\n");
}

/* One step over every shape: the declared ops are issued, the lint (operand order, buffer liveness) is clean. */
void run_step(const RadBuilder& b, RadBatch batch, int want_exl3i) {
    RadCtx c; c.b = const_cast<RadBuilder*>(&b); c.rank = 0; c.world = 1; c.batch = &batch;
    gemma4_exl3::step(&c, &batch);
    assert(c.step_fail.empty());
    assert(report_lint(lint_step(b, { &c })) == 0);
    int n = 0;
    for (const std::string& o : issued_ops(b, c)) if (o == "exl3i_dense") ++n;
    assert(n == want_exl3i);
}

void test_step_issues_the_exl3_ops() {
    printf("[TEST] a step issues the exl3i_dense ops in the layers' order...\n");
    fill_container(0, 12, 40);
    RadBuilder b;
    RadModelMeta meta = base_meta();
    RadBuildCtx ctx = build_ctx();
    assert(gemma4_exl3::declare(&b, &meta, &ctx) == RAD_OK);
    run_step(b, prefill_batch(), 70);
    run_step(b, decode_batch(), 70);
    /* the junctions are issued, and nothing of the chains they replace: no add into the residual
     * stream and no layer scalar between blocks */
    for (RadBatch batch : { prefill_batch(), decode_batch() }) {
        RadCtx c; c.b = &b; c.rank = 0; c.world = 1; c.batch = &batch;
        gemma4_exl3::step(&c, &batch);
        int junc = 0, add = 0, scale = 0;
        for (const std::string& o : issued_ops(b, c)) {
            junc  += o == "rmsnorm_quant_i8g";
            add   += o == "add";
            scale += o == "scale";
        }
        assert(junc == 24);
        assert(add == 1 && scale == 1);   /* the last layer closes on its own: one add, one scalar */
    }
    printf("  -> OK (prefill and decode steps, 24 junctions)\n");
}

void test_mixed_container() {
    printf("[TEST] a container with exl3i in layer 0 only: the other layers stay plain bf16...\n");
    fill_container(0, 1, 40);
    RadBuilder b;
    RadModelMeta meta = base_meta();
    RadBuildCtx ctx = build_ctx();
    assert(gemma4_exl3::declare(&b, &meta, &ctx) == RAD_OK);
    assert(count_op(b, "exl3i_dense") == 6);
    assert(count_op(b, "gemm_nt") == 64);
    /* a bf16 linear reads neither a pair nor a junction's row: no junction anywhere, every block
     * keeps its own norm, post-norm and add */
    assert(count_prefix(b, "rmsnorm_quant") == 0);
    run_step(b, prefill_batch(), 6);
    printf("  -> OK (6 exl3i_dense, 64 gemm_nt, no junction)\n");
}

/* Two engines in one process (rad_arch_multi_instance): each declare writes its own slot of g_model
 * (RadBuildCtx::slot_base), and each step reads its own, so a second engine neither clobbers the first's
 * state nor serves it. Engine A holds a full EXL3-V3 container (70 exl3i ops), engine B a layer-0-only one
 * (6): one shared slot would fail the counts. The fakes' rad_slot honours slot_base (arch_fakes.h); at
 * slot_base zero, every other test, the slot stays the rank. */
void test_two_engines_in_one_process() {
    printf("[TEST] two engines in one process keep their own g_model slots...\n");
    fill_container(0, 12, 40);
    RadBuilder b0;
    RadModelMeta meta = base_meta();
    RadBuildCtx ctx0 = build_ctx();                     /* slot 0 */
    assert(gemma4_exl3::declare(&b0, &meta, &ctx0) == RAD_OK);
    assert(count_op(b0, "exl3i_dense") == 70);

    fill_container(0, 1, 40);
    RadBuilder b1;
    RadBuildCtx ctx1 = build_ctx();
    ctx1.slot_base = 1;                                 /* slot 1: the second engine's */
    assert(gemma4_exl3::declare(&b1, &meta, &ctx1) == RAD_OK);
    assert(count_op(b1, "exl3i_dense") == 6);

    for (int round = 0; round < 2; ++round) {           /* twice, in either order */
        RadBatch p0 = prefill_batch(), p1 = prefill_batch();
        RadCtx c0; c0.b = &b0; c0.rank = 0; c0.world = 1; c0.slot_base = 0; c0.batch = &p0;
        RadCtx c1; c1.b = &b1; c1.rank = 0; c1.world = 1; c1.slot_base = 1; c1.batch = &p1;
        gemma4_exl3::step(&c0, &p0);
        gemma4_exl3::step(&c1, &p1);
        assert(c0.step_fail.empty() && c1.step_fail.empty());
        assert(report_lint(lint_step(b0, { &c0 })) == 0);
        assert(report_lint(lint_step(b1, { &c1 })) == 0);
        int n0 = 0, n1 = 0;
        for (const std::string& o : issued_ops(b0, c0)) n0 += o == "exl3i_dense";
        for (const std::string& o : issued_ops(b1, c1)) n1 += o == "exl3i_dense";
        assert(n0 == 70 && n1 == 6);
    }
    printf("  -> OK (70 and 6 exl3i ops a step, from each engine's own slot, twice)\n");
}


/* ---- the token table (G4TokTable) */

/* One parameter's value, integer or float. */
long long param_i(const RecOp& op, const char* key) {
    for (const auto& p : op.p) if (p.key == key) return p.ival;
    return LLONG_MIN;
}
double param_d(const RecOp& op, const char* key) {
    for (const auto& p : op.p) if (p.key == key) return p.dval;
    return -1.0;
}

/* The ops of the trunk's embedding: the gather (embed_tq or embed_exl3i), the scale's fill and mul, a zero fill on a
 * rank past 0, the all-reduce. Found by what they read and write, from the gather's or the zero fill's output. */
struct EmbedOps { const RecOp *gather = nullptr, *sfill = nullptr, *mul = nullptr, *zero = nullptr, *ar = nullptr;
                  rad_op h_gather = 0, h_sfill = 0, h_mul = 0, h_zero = 0, h_ar = 0; int n_gather = 0; };
EmbedOps embed_ops(const RadBuilder& b, int64_t embd, double scale) {
    EmbedOps e;
    rad_buf x = 0;
    for (size_t i = 0; i < b.ops.size(); ++i) {
        const RecOp& o = b.ops[i];
        if (o.op == "embed_tq" || o.op == "embed_exl3i") {
            ++e.n_gather;
            if (!e.gather) { e.gather = &o; e.h_gather = (rad_op)(i + 1); x = o.writes.at(0); }
        }
        if (o.op == "fill" && param_i(o, "n") == embd && param_d(o, "value") == 0.0 && !e.zero &&
            (!x || o.writes.at(0) == x)) {
            e.zero = &o; e.h_zero = (rad_op)(i + 1); x = o.writes.at(0);
        }
    }
    for (size_t i = 0; i < b.ops.size(); ++i) {
        const RecOp& o = b.ops[i];
        if (o.op == "fill" && param_i(o, "n") == embd && param_d(o, "value") == scale && param_i(o, "M") == 1 &&
            !e.sfill) { e.sfill = &o; e.h_sfill = (rad_op)(i + 1); }
        if (o.op == "mul" && e.sfill && o.reads.size() == 2 && o.reads[0] == x && o.reads[1] == e.sfill->writes.at(0) &&
            o.writes.at(0) == x) { e.mul = &o; e.h_mul = (rad_op)(i + 1); }
        if (o.op == "all_reduce" && !o.reads.empty() && o.reads[0] == x && !e.ar) {
            e.ar = &o; e.h_ar = (rad_op)(i + 1);
        }
    }
    return e;
}

/* The position of an op's first issue in a step, or -1. */
int issued_at(const RadCtx& c, rad_op h) {
    for (size_t i = 0; i < c.issues.size(); ++i) if (c.issues[i].op == h) return (int)i;
    return -1;
}

/* A quantised token table (tq at 4 and 5 bits, an exl3i trellis at rate 4) on Gemma 4 12B's geometry. Every rank
 * gathers it whole (n_vocab 262144, every plane unsharded), and each plane is read by that gather alone: the placement
 * finds a table by its readers in each rank's program and stops the start where a rank reads none (tp 2 with no draft
 * head). Rank 0 scales the rows by sqrt(n_embd) rounded to bf16, 62.0 at 3840: a fill of one row and a
 * mul, since neither gather scales. A rank past 0 writes zeros over its rows instead, and the all-reduce stays at two
 * ranks, so the media rows rank 0 alone holds still sum in exactly. No embed_lookup reads the table. A step issues
 * the gather, then the scale or the zeros, before the all-reduce and before the first block. */
void test_a_quantised_token_table_is_gathered_on_every_rank_and_scaled_on_rank_0() {
    printf("[TEST] a quantised token table: every rank gathers, rank 0 scales by bf16(sqrt(n_embd)), others zero...\n");
    assert(gemma4::embed_scale(3840) == 62.0 && gemma4::embed_scale(5376) == 73.5);
    fill_container(0, 12, 64, 1, k12);
    std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
    std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
    vals[2] = "1";   /* num_global_key_value_heads */
    g_tok_rows = 262144; g_tok_cols = k12.embd; g_tok_stacked = 0;
    for (int form : { 4, 5, -64 }) {
        g_tok = form;
        for (int world : { 1, 2 }) {
            for (int rank = 0; rank < world; ++rank) {
                RadBuilder b;
                RadModelMeta meta = make_meta(keys, vals, k12);
                RadBuildCtx ctx = build_ctx(rank, world);
                assert(gemma4_exl3::declare(&b, &meta, &ctx) == RAD_OK);
                assert(count_op(b, "embed_lookup") == 0);
                const EmbedOps e = embed_ops(b, k12.embd, 62.0);
                assert((world > 1) == (e.ar != nullptr));
                assert(e.n_gather == 1 && e.gather);
                {
                    assert(e.gather->op == (form > 0 ? "embed_tq" : "embed_exl3i"));
                    assert(param_i(*e.gather, "n_vocab") == 262144 && param_i(*e.gather, "n_embd") == k12.embd);
                    assert(e.gather->w.size() == 3);
                    for (rad_weight pw : e.gather->w) {   /* read by the gather alone, on this rank too */
                        int readers = 0;
                        for (const RecOp& o : b.ops) for (rad_weight x : o.w) readers += x == pw;
                        assert(readers == 1);
                    }
                    const auto& p0 = b.weights[e.gather->w[0] - 1].d;
                    const auto& p1 = b.weights[e.gather->w[1] - 1].d;
                    const auto& p2 = b.weights[e.gather->w[2] - 1].d;
                    for (const auto* d : { &p0, &p1, &p2 }) assert(d->shard == RAD_SHARD_NONE);
                    if (form > 0) {
                        assert(param_i(*e.gather, "bits") == form);
                        assert(p0.shape[0] == 262144 && p0.shape[1] == k12.embd && rad_dtype_bits(p0.dtype) == form);
                        assert(p1.shape[0] == 262144 && p1.shape[1] == k12.embd / 128 && p1.dtype == RAD_BF16);
                        assert(p2.shape[0] == 1 && p2.shape[1] == (1 << form) && p2.dtype == RAD_F32);
                    } else {
                        assert(param_i(*e.gather, "m") == 64 && param_s(*e.gather, "codebook") == "mad");
                        assert(p0.shape[0] == 262144 / 16 && p0.shape[1] == exl3i_row_words(k12.embd, 64));
                        assert(p1.shape[0] == 1 && p1.shape[1] == k12.embd && p1.dtype == RAD_F16);
                        assert(p2.shape[0] == 262144 && p2.shape[1] == 1 && p2.dtype == RAD_F16);
                    }
                }
                if (rank == 0) {
                    assert(e.sfill && e.mul && !e.zero);
                    assert(param_d(*e.sfill, "value") == gemma4::embed_scale(k12.embd));
                } else {
                    assert(e.zero && !e.sfill && !e.mul);
                }
                for (RadBatch batch : { prefill_batch(), decode_batch() }) {
                    RadCtx c; c.b = &b; c.rank = rank; c.world = world; c.batch = &batch;
                    gemma4_exl3::step(&c, &batch);
                    assert(c.step_fail.empty());
                    assert(report_lint(lint_step(b, { &c })) == 0);
                    int first_block = -1;
                    for (size_t i = 0; i < c.issues.size() && first_block < 0; ++i) {
                        const RecOp* o = b.op_of(c.issues[i].op);
                        if (o && o->op == "exl3i_dense") first_block = (int)i;
                    }
                    const int last = rank == 0 ? issued_at(c, e.h_mul) : issued_at(c, e.h_zero);
                    const int g = issued_at(c, e.h_gather);
                    assert(g >= 0 && last > g);
                    assert(c.issues[(size_t)g].n == batch.n_tok && c.issues[(size_t)last].n == batch.n_tok);
                    if (rank == 0) assert(issued_at(c, e.h_sfill) > g && last > issued_at(c, e.h_sfill));
                    assert(last >= 0 && first_block > last);
                    if (world > 1) assert(issued_at(c, e.h_ar) > last && issued_at(c, e.h_ar) < first_block);
                }
            }
        }
    }
    g_tok = 0;
    printf("  -> OK (tq 4 and 5 bits and exl3i K4, at tp 1 and 2, every rank, prefill and decode)\n");
}

/* The assistant head embeds through the trunk's table, scaled as the trunk scales it. With a quantised table every
 * rank gathers whole rows into the head's entry, so there is no all-reduce there at two ranks, and the fill and the
 * mul follow the gather. The head's own lm_head is untouched. */
void test_the_assistant_head_embeds_through_a_quantised_table() {
    printf("[TEST] the assistant head gathers and scales a quantised trunk table on every rank, no all-reduce...\n");
    fill_container(0, 12, 64);
    std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
    std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
    const char* dk[] = { "draft.architectures", "draft.hidden_size", "draft.backbone_hidden_size",
                         "draft.num_hidden_layers", "draft.num_attention_heads", "draft.num_key_value_heads",
                         "draft.num_global_key_value_heads", "draft.head_dim", "draft.global_head_dim",
                         "draft.intermediate_size", "draft.sliding_window", "draft.vocab_size", "draft.rms_norm_eps",
                         "draft.rope_parameters.sliding_attention.rope_theta",
                         "draft.rope_parameters.full_attention.rope_theta",
                         "draft.rope_parameters.full_attention.partial_rotary_factor", "draft.layer_types" };
    const char* dv[] = { "Gemma4AssistantForCausalLM", "1024", "5376", "4", "32", "16", "4", "256", "512", "4096",
                         "1024", "262144", "1e-06", "10000", "1000000", "0.25",
                         "sliding_attention sliding_attention sliding_attention full_attention" };
    for (size_t i = 0; i < sizeof dk / sizeof dk[0]; ++i) { keys.push_back(dk[i]); vals.push_back(dv[i]); }
    g_tok_rows = 262144; g_tok_cols = kEmbd; g_tok_stacked = 0;
    for (int form : { 0, 4, -64 }) {
        g_tok = form;
        for (int world : { 1, 2 }) {
            RadBuilder b;
            RadModelMeta meta = make_meta(keys, vals);
            RadBuildCtx ctx = spec_ctx(0, world, 3);
            const int rc = gemma4_exl3::declare(&b, &meta, &ctx);
            printf("  form %d tp %d: declare rc %d\n", form, world, rc);
            assert(rc == RAD_OK);
            const int lookups = count_op(b, "embed_lookup"), tq = count_op(b, "embed_tq"),
                      x3 = count_op(b, "embed_exl3i");
            /* the trunk's and the head's gather: two of one kind */
            assert(form == 0 ? (lookups == 2 && tq == 0 && x3 == 0)
                             : (lookups == 0 && (form > 0 ? tq : x3) == 2 && (form > 0 ? x3 : tq) == 0));
            /* the head's gather is the one at its rows (max_seqs) */
            const RecOp* hg = nullptr;
            for (const auto& o : b.ops)
                if ((o.op == "embed_lookup" || o.op == "embed_tq" || o.op == "embed_exl3i") && o.p.size() &&
                    o.p[0].key == "M" && o.p[0].ihi == ctx.max_seqs) hg = &o;
            assert(hg);
            const rad_buf e = hg->writes.at(0);
            int ar_on_e = 0, mul_on_e = 0;
            for (const auto& o : b.ops) {
                ar_on_e  += o.op == "all_reduce" && !o.reads.empty() && o.reads[0] == e;
                mul_on_e += o.op == "mul" && !o.reads.empty() && o.reads[0] == e && o.writes.at(0) == e;
            }
            assert(ar_on_e == (form == 0 && world > 1 ? 1 : 0));
            assert(mul_on_e == (form == 0 ? 0 : 1));
            if (form == 0) assert(param_d(*hg, "mult") == 73.5);

            /* a decode step, the head's history pass over its rows, then a drafting round: each pass embeds */
            RadBatch tb = decode_batch(), hb = decode_batch(), rb = decode_batch();
            hb.draft_pass = -1; hb.n_draft_out = hb.n_tok;
            rb.draft_pass = 1;
            RadCtx ct; ct.b = &b; ct.rank = 0; ct.world = world; ct.batch = &tb;
            RadCtx ch; ch.b = &b; ch.rank = 0; ch.world = world; ch.batch = &hb;
            RadCtx cr; cr.b = &b; cr.rank = 0; cr.world = world; cr.batch = &rb;
            gemma4_exl3::step(&ct, &tb);
            gemma4_exl3::step(&ch, &hb);
            gemma4_exl3::step(&cr, &rb);
            assert(ct.step_fail.empty() && ch.step_fail.empty() && cr.step_fail.empty());
            assert(report_lint(lint_step(b, { &ct, &ch, &cr })) == 0);
            for (const RadCtx* c : { &ch, &cr }) {
                int g = -1, m = -1;
                for (size_t i = 0; i < c->issues.size(); ++i) {
                    const RecOp* o = b.op_of(c->issues[i].op);
                    if (o == hg) g = (int)i;
                    if (o && o->op == "mul" && o->writes.at(0) == e) m = (int)i;
                }
                assert(g >= 0 && (form == 0 ? m < 0 : m > g));
            }
        }
    }
    g_tok = 0;
    printf("  -> OK (bf16, tq and exl3i at tp 1 and 2: the head's gather at its rows, scaled, no all-reduce)\n");
}

/* Token tables the gathers do not serve are refused at declare, each by name: an exl3i table that is stacked or not
 * [n_vocab, n_embd], tq codes wider than 8 bits, and a quantised table under a DFlash drafter, which embeds through
 * the bf16 table. The same container with a bf16 table, or without the drafter, declares. */
void test_token_tables_the_gathers_do_not_serve_are_refused() {
    printf("[TEST] token tables the gathers do not serve, and a quantised one under DFlash, are refused...\n");
    fill_container(0, 12, 64);
    auto declare_rc = [](int form, int stacked, int64_t rows, bool dflash) {
        std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
        std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
        if (dflash) {
            keys.push_back("draft.architectures"); vals.push_back("DFlashDraftModel");
            keys.push_back("draft.target_layer_ids"); vals.push_back("1 5");
        }
        g_tok = form; g_tok_stacked = stacked; g_tok_rows = rows; g_tok_cols = kEmbd;
        RadBuilder b;
        RadModelMeta meta = make_meta(keys, vals);
        RadBuildCtx ctx = spec_ctx(0, 1, dflash ? 4 : 0);
        const int rc = gemma4_exl3::declare(&b, &meta, &ctx);
        g_tok = 0; g_tok_stacked = 0; g_tok_rows = 262144;
        /* the drafter's taps were read (layers 1 and 5): the refusal is the table's, not the tap list's */
        if (dflash) assert(gemma4_exl3::g_model[0].n_taps == 2);
        return rc;
    };
    assert(declare_rc(-64, 1, 262144, false) == RAD_E_FORMAT);   /* stacked */
    assert(declare_rc(-64, 0, 131072, false) == RAD_E_FORMAT);   /* not n_vocab rows */
    assert(declare_rc(9, 0, 262144, false) == RAD_E_DTYPE);      /* u9 codes */
    assert(declare_rc(4, 0, 262144, true) == RAD_E_UNSUPPORTED);
    assert(declare_rc(-64, 0, 262144, true) == RAD_E_UNSUPPORTED);
    assert(declare_rc(4, 0, 262144, false) == RAD_OK);
    printf("  -> OK (four refusals by name; the served form declares)\n");
}

/* Gemma 4 E4B's text geometry, all 42 layers: global layers at (l + 1) % 6 == 0, two KV heads in both classes
 * (no num_global_key_value_heads, so the global layers take num_key_value_heads), a global layer with its own v
 * (attention_k_eq_v 0), the last 18 layers KV-shared, per-layer embeddings 256 wide. */
const char* k_e4b_keys[] = {
    "sliding_window", "global_head_dim", "num_key_value_heads",
    "rope_parameters.sliding_attention.rope_theta", "rope_parameters.full_attention.rope_theta",
    "rope_parameters.full_attention.partial_rotary_factor", "num_kv_shared_layers",
    "final_logit_softcapping", "full_attention_interval", "attention_k_eq_v", "hidden_size_per_layer_input",
};
const char* k_e4b_vals[] = { "512", "512", "2", "10000", "1000000", "0.25", "18", "30", "6", "0", "256" };
constexpr Geo kE4b{ 2560, 10240, 8, 2, 256, 512 };
constexpr int kE4bLayers = 42, kE4bOwn = 24;   /* layers 24..41 share KV */

RadModelMeta e4b_meta() {
    static std::vector<const char*> keys(std::begin(k_e4b_keys), std::end(k_e4b_keys));
    static std::vector<const char*> vals(std::begin(k_e4b_vals), std::end(k_e4b_vals));
    RadModelMeta m = make_meta(keys, vals, kE4b);
    m.n_layers = kE4bLayers;
    return m;
}

/* E4B's container: a layer with a cache of its own holds q, k, v (a global layer too), o, gate_up and down; a
 * KV-shared layer holds q, o, gate_up and down (the checkpoint's k and v of these layers are unused). The
 * per-layer branch's linears are not in it: they stay bf16. */
void fill_e4b(int m) {
    g_v3.clear();
    for (int l = 0; l < kE4bLayers; ++l) {
        const bool global = (l + 1) % 6 == 0;
        const int64_t qd = kE4b.heads * (global ? kE4b.hd_g : kE4b.hd_s);
        const int64_t kvd = kE4b.kv_s * (global ? kE4b.hd_g : kE4b.hd_s);
        auto add = [&](const char* n, int stacked, int64_t rows, int64_t cols) {
            g_v3.push_back({ "blk." + std::to_string(l) + "." + n + ".weight", m, EXL3I_CB_MAD, stacked, rows, cols });
        };
        add("attn_q", 0, qd, kE4b.embd);
        if (l < kE4bOwn) {
            add("attn_k", 0, kvd, kE4b.embd);
            add("attn_v", 0, kvd, kE4b.embd);
        }
        add("attn_o", 0, kE4b.embd, qd);
        add("ffn_gate_up", 1, 2 * kE4b.ff, kE4b.embd);
        add("ffn_down", 0, kE4b.embd, kE4b.ff);
    }
}

/* Gemma 4 E4B at one rank: every container weight is an exl3i_dense op, a KV-shared layer declares no k or v
 * and binds no cache, and its attention reads the last earlier layer of its class that keeps one (sliding 22,
 * global 23). The per-layer branch (each layer's gate and projection, the model projection) stays bf16 gemm_nt.
 * A prefill and a decode step issue every exl3i op and lint clean. */
void test_the_e4b_s_shared_layers_hold_no_k_or_v_and_its_per_layer_branch_stays_bf16() {
    printf("[TEST] Gemma 4 E4B at tp 1: exl3i_dense ops, no k or v on the 18 KV-shared layers, the per-layer branch bf16...\n");
    fill_e4b(40);
    /* 24 layers x 6 (q, k, v, o, gate_up, down) + 18 KV-shared x 4 (q, o, gate_up, down) */
    const int want = kE4bOwn * 6 + (kE4bLayers - kE4bOwn) * 4;
    assert((int)g_v3.size() == want);
    RadBuilder b;
    RadModelMeta meta = e4b_meta();
    RadBuildCtx ctx = build_ctx();
    assert(gemma4_exl3::declare(&b, &meta, &ctx) == RAD_OK);
    assert(count_op(b, "exl3i_dense") == want);
    /* the per-layer branch: a gate and a projection a layer, and the model projection of the embedding */
    assert(count_op(b, "gemm_nt") == 2 * kE4bLayers + 1);
    assert(count_op(b, "act_mul") == kE4bLayers);
    assert(count_op(b, "embed_lookup") == 2);   /* the token table and the per-layer table */
    assert((int)b.binds.size() == kE4bOwn);
    for (const auto& bd : b.binds) assert((int)bd.first < kE4bOwn);
    for (const auto& w : b.weights)
        for (int l = kE4bOwn; l < kE4bLayers; ++l)
            for (const char* kv : { ".attn_k.", ".attn_v.", ".attn_k_norm." })
                assert(w.name.rfind("blk." + std::to_string(l) + kv, 0) != 0);
    for (const auto& op : b.ops) {
        if (op.op != "exl3i_dense") continue;
        const auto& rec = b.weights[op.w[0] - 1];
        const V3Weight* w = nullptr;
        for (const auto& v : g_v3) if (rec.name == v.name + ".record") w = &v;
        assert(w);
        long long N = 0, K = 0;
        for (const auto& p : op.p) { if (p.key == "N") N = p.ival; if (p.key == "K") K = p.ival; }
        assert(N == w->rows && K == w->cols && N % 128 == 0 && K % 128 == 0);
    }
    run_step(b, prefill_batch(), want);
    run_step(b, decode_batch(), want);

    RadBatch batch = decode_batch();
    RadCtx c; c.b = &b; c.rank = 0; c.world = 1; c.batch = &batch;
    gemma4_exl3::step(&c, &batch);
    std::vector<int64_t> src;
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        if (!o || o->op != "attn_paged") continue;
        assert(i.opd.size() > 1 && i.opd[1].kind == RAD_OPK_KV);
        src.push_back(i.opd[1].offset);
    }
    assert((int)src.size() == kE4bLayers);
    for (int l = 0; l < kE4bLayers; ++l)
        assert(src[(size_t)l] == (l < kE4bOwn ? l : (l + 1) % 6 == 0 ? 23 : 22));
    printf("  -> OK (%d exl3i_dense ops, %d gemm_nt in the per-layer branch, %d caches, shared layers read 22 / 23)\n",
           want, 2 * kE4bLayers + 1, kE4bOwn);
}

/* Gemma 4 E4B above one rank: at two ranks each rank holds one KV head of each class, an even share, and every
 * exl3i weight declares this rank's share. At four ranks each KV head is held by two of the four ranks: a k or v
 * weight's rows are then neither the whole weight nor an even share, which an exl3i record cannot be cut to, so
 * the declaration is refused (as 31B's two global KV heads at four ranks). */
void test_the_e4b_declares_at_two_ranks_and_is_refused_at_four() {
    printf("[TEST] Gemma 4 E4B: tp 2 declares each rank's share, tp 4 (KV heads held by some ranks) is refused...\n");
    fill_e4b(40);
    const int want = kE4bOwn * 6 + (kE4bLayers - kE4bOwn) * 4;
    for (int rank : { 0, 1 }) {
        RadBuilder b;
        RadModelMeta meta = e4b_meta();
        RadBuildCtx ctx = build_ctx(rank, 2);
        assert(gemma4_exl3::declare(&b, &meta, &ctx) == RAD_OK);
        assert(count_op(b, "exl3i_dense") == want);
        int n_row = 0, n_col = 0;
        for (const auto& op : b.ops) {
            if (op.op != "exl3i_dense") continue;
            const auto& rec = b.weights[op.w[0] - 1];
            const V3Weight* w = nullptr;
            for (const auto& v : g_v3) if (rec.name == v.name + ".record") w = &v;
            assert(w);
            long long N = 0, K = 0;
            for (const auto& p : op.p) { if (p.key == "N") N = p.ival; if (p.key == "K") K = p.ival; }
            if (rec.d.shard == RAD_SHARD_COL) { assert(N == w->rows && K * 2 == w->cols); ++n_col; }
            else { assert(rec.d.shard == RAD_SHARD_ROW && N * 2 == w->rows && K == w->cols); ++n_row; }
        }
        /* o and down by columns (2 a layer); q, gate_up and, on the 24 layers with a cache, k and v by rows */
        assert(n_col == 2 * kE4bLayers && n_row == want - 2 * kE4bLayers);
    }
    RadBuilder b;
    RadModelMeta meta = e4b_meta();
    RadBuildCtx ctx = build_ctx(0, 4);
    const int rc = gemma4_exl3::declare(&b, &meta, &ctx);
    printf("  tp 4: declare rc %d\n", rc);
    assert(rc != RAD_OK);
    printf("  -> OK (tp 2 ranks 0 and 1: %d exl3i_dense ops, each a share; tp 4 refused)\n", want);
}

/* E4B's per-layer table (262144 x 42 * 256 = 10752 wide), quantised as the token table may be (tq at 4, 5 and 8 bits,
 * an exl3i trellis at rate 4). Every rank gathers whole rows (every plane unsharded and read by the gather alone, so
 * the placement finds the table on each rank), the rows are scaled by sqrt(256) = 16 with a fill and a mul, and no
 * all-reduce reads them: each rank's rows are whole already. The bf16 token table keeps its embed_lookup. A prefill
 * and a decode step issue gather, fill and mul before the first per-layer read, at tp 1 and 2, and lint clean. */
void test_a_quantised_per_layer_table_is_gathered_whole_on_every_rank_and_scaled_by_sqrt_n_ple() {
    printf("[TEST] E4B's per-layer table quantised: every rank gathers whole rows, scaled by 16, no all-reduce...\n");
    fill_e4b(40);
    const int64_t P = (int64_t)kE4bLayers * 256;
    g_ple_rows = 262144; g_ple_cols = P;
    for (int form : { 4, 5, 8, -64 }) {
        g_ple = form;
        for (int world : { 1, 2 }) {
            for (int rank = 0; rank < world; ++rank) {
                RadBuilder b;
                RadModelMeta meta = e4b_meta();
                RadBuildCtx ctx = build_ctx(rank, world);
                assert(gemma4_exl3::declare(&b, &meta, &ctx) == RAD_OK);
                assert(count_op(b, "embed_lookup") == 1);   /* the bf16 token table only */
                const RecOp* gather = nullptr;
                rad_op hg = 0, hf = 0, hm = 0;
                for (size_t i = 0; i < b.ops.size(); ++i) {
                    const RecOp& o = b.ops[i];
                    if ((o.op == "embed_tq" || o.op == "embed_exl3i") && param_i(o, "n_embd") == P) {
                        assert(!gather); gather = &o; hg = (rad_op)(i + 1);
                    }
                }
                assert(gather && gather->op == (form > 0 ? "embed_tq" : "embed_exl3i"));
                assert(param_i(*gather, "n_vocab") == 262144);
                if (form > 0) assert(param_i(*gather, "bits") == form);
                const rad_buf x = gather->writes.at(0);
                for (rad_weight pw : gather->w) {
                    assert(b.weights[pw - 1].d.shard == RAD_SHARD_NONE);
                    int readers = 0;
                    for (const RecOp& o : b.ops) for (rad_weight y : o.w) readers += y == pw;
                    assert(readers == 1);
                }
                if (form > 0) {
                    const auto& c0 = b.weights[gather->w[0] - 1].d;
                    assert(c0.shape[0] == 262144 && c0.shape[1] == P && rad_dtype_bits(c0.dtype) == form);
                }
                for (size_t i = 0; i < b.ops.size(); ++i) {
                    const RecOp& o = b.ops[i];
                    if (o.op == "fill" && param_i(o, "n") == P && param_d(o, "value") == 16.0) hf = (rad_op)(i + 1);
                    if (o.op == "mul" && o.reads.size() == 2 && o.reads[0] == x && o.writes.at(0) == x) hm = (rad_op)(i + 1);
                    assert(!(o.op == "all_reduce" && !o.reads.empty() && o.reads[0] == x));
                }
                assert(hf && hm);
                for (RadBatch batch : { prefill_batch(), decode_batch() }) {
                    RadCtx c; c.b = &b; c.rank = rank; c.world = world; c.batch = &batch;
                    gemma4_exl3::step(&c, &batch);
                    assert(c.step_fail.empty());
                    assert(report_lint(lint_step(b, { &c })) == 0);
                    const int g = issued_at(c, hg), f = issued_at(c, hf), mu = issued_at(c, hm);
                    assert(g >= 0 && f > g && mu > f);
                    assert(c.issues[(size_t)g].n == batch.n_tok && c.issues[(size_t)mu].n == batch.n_tok);
                    int first_read = -1;   /* the first op after the mul that reads the rows */
                    for (size_t i = (size_t)mu + 1; i < c.issues.size() && first_read < 0; ++i) {
                        const RecOp* o = b.op_of(c.issues[i].op);
                        if (o) for (rad_buf r : o->reads) if (r == x) first_read = (int)i;
                    }
                    assert(first_read > mu);
                }
            }
        }
    }
    g_ple = 0;
    printf("  -> OK (tq 4, 5 and 8 bits and exl3i K4, at tp 1 and 2, every rank, prefill and decode)\n");
}

/* The per-layer table's refusals, by name: an exl3i one that is not [n_vocab, n_layer * n_ple], and tq codes wider
 * than 8 bits. */
void test_per_layer_tables_the_gathers_do_not_serve_are_refused() {
    printf("[TEST] per-layer tables the gathers do not serve are refused...\n");
    fill_e4b(40);
    auto rc = [](int form, int64_t rows, int64_t cols) {
        g_ple = form; g_ple_rows = rows; g_ple_cols = cols;
        RadBuilder b;
        RadModelMeta meta = e4b_meta();
        RadBuildCtx ctx = build_ctx();
        const int r = gemma4_exl3::declare(&b, &meta, &ctx);
        g_ple = 0; g_ple_rows = 262144; g_ple_cols = (int64_t)kE4bLayers * 256;
        return r;
    };
    const int64_t P = (int64_t)kE4bLayers * 256;
    assert(rc(-64, 131072, P) == RAD_E_FORMAT);       /* not n_vocab rows */
    assert(rc(-64, 262144, P - 256) == RAD_E_FORMAT); /* not n_layer x n_ple wide */
    assert(rc(9, 262144, P) == RAD_E_DTYPE);          /* u9 codes */
    assert(rc(4, 262144, P) == RAD_OK);
    printf("  -> OK (three refusals by name; the served form declares)\n");
}

/* ---- the DFlash drafters beside EXL3-V3 trunk linears */

/* The drafter's linears and the table's head copy on the int8 grid (w8a8), as a recipe makes them for radiance 2. */
void dflash_encs(RadBuilder& b) {
    const RadEncoding q8 = rad_enc_affine(RAD_I8, RAD_F16, 1, 128);
    b.encs = { { "dflash.fc.", q8 }, { "dflash.blk.", q8 }, { "dflash.draft_head.", q8 } };
}

int buf_named(const RadBuilder& b, const char* name) {
    for (size_t i = 0; i < b.bufs.size(); ++i) if (b.bufs[i].name == name) return (int)i + 1;
    return 0;
}

int writes_to(const RadBuilder& b, const RadCtx& c, int buf) {
    int n = 0;
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        if (o) for (rad_buf w : o->writes) n += (int)w == buf;
    }
    return n;
}

/* One decode step, then the drafter's context pass and its query pass, linted together (the context pass reads the
 * taps the step wrote). Neither pass issues a trunk linear. Returns the step's writes to the tap buffer. */
int dflash_step_and_passes(RadBuilder& b, int rank, int world) {
    const int src = buf_named(b, "dflash_src");
    assert(src > 0);
    RadBatch bd = decode_batch(), bc = decode_batch(), bq = decode_batch();
    bc.draft_pass = -1; bq.draft_pass = 1;
    RadCtx cd, cc, cq;
    for (auto [c, bt] : { std::pair<RadCtx*, RadBatch*>{ &cd, &bd }, { &cc, &bc }, { &cq, &bq } }) {
        c->b = &b; c->rank = rank; c->world = world; c->batch = bt;
        gemma4_exl3::step(c, bt);
        assert(c->step_fail.empty());
    }
    assert(report_lint(lint_step(b, { &cd, &cc, &cq })) == 0);
    for (const RadCtx* c : { &cc, &cq }) {
        const std::vector<std::string> ops = issued_ops(b, *c);
        assert(!ops.empty() && count_issued(ops, "exl3i_dense") == 0);
    }
    assert(issued_ops(b, cq).front() == "embed_lookup");
    return writes_to(b, cd, src);
}

/* A DFlash drafter (z-lab/gemma-4-31B-it-DFlash's shape: 5376 wide, 64 heads / 8 kv x 128, ffn 10752, five layers at
 * block 16) merged under `draft.` on the twelve-layer 31B container, reading the trunk at layers 1, 5 and 9. It
 * declares as gemma4_bf16 declares it, a block drafter past the trunk with its own cache, and a decode step writes each
 * tap once: the junctions leave the tapped rows whole. The context pass and the query pass run the drafter alone, and
 * the decode step and both passes lint clean. */
void test_a_dflash_drafter_declares_beside_exl3_trunk_linears_and_reads_whole_rows() {
    printf("[TEST] a DFlash drafter beside EXL3-V3 trunk linears: declared, three taps written, its passes clean...\n");
    fill_container(0, 12, 64);
    std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
    std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
    const char* dk[] = { "draft.architectures", "draft.num_hidden_layers", "draft.head_dim", "draft.num_attention_heads",
                         "draft.num_key_value_heads", "draft.intermediate_size", "draft.rms_norm_eps", "draft.rope_theta",
                         "draft.hidden_size", "draft.vocab_size", "draft.block_size", "draft.dflash_config.target_layer_ids",
                         "draft.dflash_config.mask_token_id", "draft.layer_types", "draft.sliding_window" };
    const char* dv[] = { "[\"DFlashDraftModel\"]", "5", "128", "64", "8", "10752", "1e-06", "1000000", "5376", "262144", "16",
                         "[1, 5, 9]", "4",
                         "[\"sliding_attention\", \"sliding_attention\", \"sliding_attention\", \"sliding_attention\", "
                         "\"full_attention\"]", "2048" };
    for (size_t i = 0; i < sizeof dk / sizeof dk[0]; ++i) { keys.push_back(dk[i]); vals.push_back(dv[i]); }
    RadBuilder b;
    dflash_encs(b);
    RadModelMeta meta = make_meta(keys, vals);
    RadBuildCtx ctx = spec_ctx(0, 1, 15);
    assert(gemma4_exl3::declare(&b, &meta, &ctx) == RAD_OK);
    assert(b.drafter_name == "dflash" && (int)b.drafter.kind == (int)RAD_DRAFT_BLOCK);
    assert(b.drafter.depth == 15 && (int)b.drafter.block == 16 && b.drafter.mask_token == 4);
    assert(gemma4_exl3::g_model[0].n_taps == 3);
    assert(count_op(b, "exl3i_dense") == (int)g_v3.size());
    assert(dflash_step_and_passes(b, 0, 1) == 3);
    printf("  -> OK (block 16, depth 15, three taps written once a decode step, both passes clean)\n");
}

/* Nemotron-3.5-Bolt-E4B's DFlash drafter on Gemma 4 E4B's geometry: 2560 wide, 32 heads / 8 kv x 128, ffn 5120, five
 * sliding layers over a 1024 window at block 8, reading the trunk at layers 5, 11, 17, 23 and 35 (the last a KV-shared
 * layer, whose row is written all the same). It declares at tp 1 and at both ranks of tp 2 beside the per-layer branch,
 * every rank writes the five taps a decode step, and the step and both passes lint clean. */
void test_bolt_e4b_s_dflash_drafter_declares_at_one_and_two_ranks_beside_the_per_layer_branch() {
    printf("[TEST] Bolt-E4B's DFlash drafter on E4B: declared at tp 1 and 2, five taps a step, its passes clean...\n");
    fill_e4b(40);
    static std::vector<const char*> keys(std::begin(k_e4b_keys), std::end(k_e4b_keys));
    static std::vector<const char*> vals(std::begin(k_e4b_vals), std::end(k_e4b_vals));
    if (keys.size() == sizeof k_e4b_keys / sizeof k_e4b_keys[0]) {
        const char* dk[] = { "draft.architectures", "draft.num_hidden_layers", "draft.head_dim", "draft.num_attention_heads",
                             "draft.num_key_value_heads", "draft.intermediate_size", "draft.rms_norm_eps",
                             "draft.rope_theta", "draft.hidden_size", "draft.vocab_size", "draft.block_size",
                             "draft.dflash_config.target_layer_ids", "draft.dflash_config.mask_token_id",
                             "draft.dflash_config.use_swa", "draft.dflash_config.swa_window_size",
                             "draft.dflash_config.causal", "draft.layer_types", "draft.sliding_window" };
        const char* dv[] = { "[\"DFlashDraftModel\"]", "5", "128", "32", "8", "5120", "1e-06", "1000000.0", "2560", "262144",
                             "8", "[5, 11, 17, 23, 35]", "4", "1", "1024", "0",
                             "[\"sliding_attention\", \"sliding_attention\", \"sliding_attention\", \"sliding_attention\", "
                             "\"sliding_attention\"]", "1024" };
        for (size_t i = 0; i < sizeof dk / sizeof dk[0]; ++i) { keys.push_back(dk[i]); vals.push_back(dv[i]); }
    }
    for (int world : { 1, 2 }) {
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            dflash_encs(b);
            RadModelMeta meta = make_meta(keys, vals, kE4b);
            meta.n_layers = kE4bLayers;
            RadBuildCtx ctx = spec_ctx(rank, world, 7);
            assert(gemma4_exl3::declare(&b, &meta, &ctx) == RAD_OK);
            assert(b.drafter_name == "dflash" && (int)b.drafter.block == 8 && b.drafter.depth == 7);
            assert(gemma4_exl3::g_model[0].n_taps == 5);
            assert(dflash_step_and_passes(b, rank, world) == 5);
        }
    }
    printf("  -> OK (block 8, five taps incl. the KV-shared layer 35, tp 1 and both ranks of tp 2)\n");
}

/* ---- Gemma 4 E2B */

/* Gemma 4 E2B's text geometry as google/gemma-4-E2B-it's config.json states it (revision 4adf1574): 35 layers, hidden
 * 1536, 8 q heads over 1 KV head in both classes (sliding 256, global 512, a global layer with its own v), a global
 * layer every fifth, the last 20 layers KV-shared, per-layer embeddings 256 wide, and use_double_wide_mlp: ffn 6144,
 * 12288 on the KV-shared layers. */
const char* k_e2b_keys[] = {
    "sliding_window", "global_head_dim", "num_key_value_heads",
    "rope_parameters.sliding_attention.rope_theta", "rope_parameters.full_attention.rope_theta",
    "rope_parameters.full_attention.partial_rotary_factor", "num_kv_shared_layers",
    "final_logit_softcapping", "full_attention_interval", "attention_k_eq_v", "hidden_size_per_layer_input",
    "use_double_wide_mlp",
};
const char* k_e2b_vals[] = { "512", "512", "1", "10000", "1000000", "0.25", "20", "30", "5", "0", "256", "true" };
constexpr Geo kE2b{ 1536, 6144, 8, 1, 256, 512 };
constexpr int kE2bLayers = 35, kE2bOwn = 15;   /* layers 15..34 share KV and have the double-wide MLP */

RadModelMeta e2b_meta() {
    static std::vector<const char*> keys(std::begin(k_e2b_keys), std::end(k_e2b_keys));
    static std::vector<const char*> vals(std::begin(k_e2b_vals), std::end(k_e2b_vals));
    RadModelMeta m = make_meta(keys, vals, kE2b);
    m.n_layers = kE2bLayers;
    return m;
}

/* E2B's container: a layer with a cache of its own holds q, k, v (a global layer too), o, gate_up and down; a KV-shared
 * layer holds q, o, gate_up and down, the last two twice as wide. */
void fill_e2b(int m) {
    g_v3.clear();
    for (int l = 0; l < kE2bLayers; ++l) {
        const bool global = (l + 1) % 5 == 0;
        const int64_t qd = kE2b.heads * (global ? kE2b.hd_g : kE2b.hd_s);
        const int64_t kvd = kE2b.kv_s * (global ? kE2b.hd_g : kE2b.hd_s);
        const int64_t ff = l < kE2bOwn ? kE2b.ff : 2 * kE2b.ff;
        auto add = [&](const char* n, int stacked, int64_t rows, int64_t cols) {
            g_v3.push_back({ "blk." + std::to_string(l) + "." + n + ".weight", m, EXL3I_CB_MAD, stacked, rows, cols });
        };
        add("attn_q", 0, qd, kE2b.embd);
        if (l < kE2bOwn) {
            add("attn_k", 0, kvd, kE2b.embd);
            add("attn_v", 0, kvd, kE2b.embd);
        }
        add("attn_o", 0, kE2b.embd, qd);
        add("ffn_gate_up", 1, 2 * ff, kE2b.embd);
        add("ffn_down", 0, kE2b.embd, ff);
    }
}

/* Gemma 4 E2B at tp 1, 2, 4 and 8: every container weight is an exl3i_dense op whose N and K are multiples of 128 on
 * every rank (each width of E2B is: 1536, 2048, 4096, 256, 512, 6144, 12288, and their shares). The one KV head is held
 * whole on every rank (unsharded); q, gate_up by rows and o, down by columns. A KV-shared layer declares no k or v and
 * the 15 others bind a cache each; the KV-shared layers' MLP is double-wide. A prefill and a decode step at tp 1, and a
 * decode step on each rank at tp 2, lint clean. tp 3 is refused: 8 heads do not split into three. */
void test_e2b_declares_at_one_two_four_and_eight_ranks_and_is_refused_at_three() {
    printf("[TEST] Gemma 4 E2B: tp 1, 2, 4 and 8 declare each rank's share, 128-multiples, tp 3 refused...\n");
    fill_e2b(40);
    const int want = kE2bOwn * 6 + (kE2bLayers - kE2bOwn) * 4;
    assert((int)g_v3.size() == want);
    for (int world : { 1, 2, 4, 8 }) {
        for (int rank : { 0, world - 1 }) {
            RadBuilder b;
            RadModelMeta meta = e2b_meta();
            RadBuildCtx ctx = build_ctx(rank, world);
            assert(gemma4_exl3::declare(&b, &meta, &ctx) == RAD_OK);
            assert(count_op(b, "exl3i_dense") == want);
            assert((int)b.binds.size() == kE2bOwn);
            int n_none = 0, n_wide = 0;
            for (const auto& op : b.ops) {
                if (op.op != "exl3i_dense") continue;
                const auto& rec = b.weights[op.w[0] - 1];
                const V3Weight* w = nullptr;
                for (const auto& v : g_v3) if (rec.name == v.name + ".record") w = &v;
                assert(w);
                long long N = 0, K = 0;
                for (const auto& p : op.p) { if (p.key == "N") N = p.ival; if (p.key == "K") K = p.ival; }
                assert(N % 128 == 0 && K % 128 == 0);
                if (w->name.find(".ffn_gate_up.") != std::string::npos && w->rows == 4 * kE2b.ff) ++n_wide;
                if (world == 1 || rec.d.shard == RAD_SHARD_NONE) {
                    assert(N == w->rows && K == w->cols);
                    if (world > 1) ++n_none;
                } else if (rec.d.shard == RAD_SHARD_COL) {
                    assert(N == w->rows && K * world == w->cols);
                } else {
                    assert(rec.d.shard == RAD_SHARD_ROW && N * world == w->rows && K == w->cols);
                }
            }
            assert(n_wide == kE2bLayers - kE2bOwn);
            if (world > 1) assert(n_none == 2 * kE2bOwn);   /* k and v, whole on every rank */
            for (const auto& wt : b.weights)
                for (int l = kE2bOwn; l < kE2bLayers; ++l)
                    for (const char* kv : { ".attn_k.", ".attn_v.", ".attn_k_norm." })
                        assert(wt.name.rfind("blk." + std::to_string(l) + kv, 0) != 0);
            if (world == 1) {
                run_step(b, prefill_batch(), want);
                run_step(b, decode_batch(), want);
            } else if (world == 2) {
                RadBatch batch = decode_batch();
                RadCtx c; c.b = &b; c.rank = rank; c.world = world; c.batch = &batch;
                gemma4_exl3::step(&c, &batch);
                assert(c.step_fail.empty());
                assert(report_lint(lint_step(b, { &c })) == 0);
            }
        }
    }
    RadBuilder b;
    RadModelMeta meta = e2b_meta();
    RadBuildCtx ctx = build_ctx(0, 3);
    const int rc = gemma4_exl3::declare(&b, &meta, &ctx);
    printf("  tp 3: declare rc %d\n", rc);
    assert(rc == RAD_E_INVAL);   /* "n_head = 8 is not divisible by world_size = 3" */
    printf("  -> OK (%d exl3i_dense ops at tp 1, 2, 4 and 8, first and last rank; k and v whole; tp 3 refused)\n", want);
}

/* ---- Media container: the conditional-generation tower carried beside the 26B trunk.
 * This slim tower uses width 64 (4 heads x 16), ff 128, 2 layers, 2x2 pooling, a 32-entry position
 * table, 8x8 patches, the standardiser, and clipped linears. It pins the graph structure and weight
 * names rather than 26B dimensions. Tower weights are plain bf16 rows declared without a row probe,
 * so any trunk quantisation serves the tower. The two flags below select tower variants. */
const char* k_vis_keys[] = {
    "vision_config.model_type", "vision_config.hidden_size", "vision_config.num_attention_heads",
    "vision_config.head_dim", "vision_config.intermediate_size", "vision_config.pooling_kernel_size",
    "vision_config.position_embedding_size", "vision_config.num_hidden_layers",
    "vision_config.patch_size", "vision_config.num_key_value_heads", "vision_config.rms_norm_eps",
    "vision_config.rope_parameters.rope_theta", "vision_config.rope_parameters.rope_type",
    "vision_config.hidden_activation", "vision_config.standardize", "vision_config.use_clipped_linears",
};
constexpr int64_t kVisL = 2, kVisP = 1024, kVisR = kVisP / 4;   /* layers, patches, pooled rows */

/* The tower's keys appended to any meta, `rotary`, `activation` and `layers` the three fields the
 * refusals vary (the values below are the ones the arch serves). */
void with_tower(std::vector<const char*>& keys, std::vector<const char*>& vals, const char* rotary,
                const char* activation, const char* layers) {
    const char* const v[] = { "gemma4_vision", "64", "4", "16", "128", "2", "32", layers, "8", "4",
                              "1e-6", "10000", rotary, activation, "1", "1" };
    for (int i = 0; i < 16; ++i) { keys.push_back(k_vis_keys[i]); vals.push_back(v[i]); }
}

/* ---- Gemma 4 26B-A4B routed branch. Uses padded checkpoint dimensions (hidden 2816, 128 experts of
 * 768, top 8, dense arm 2560, 5 full layers with 16 q / 2 kv heads x 512, 25 sliding layers with 16 q /
 * 8 kv heads x 256) across all 30 layers. Trunk and dense arm weights use encoding 40 (K2.5); expert
 * gate_up uses 42 (K2.625) and expert down uses 26 (K1.625). */
const char* k_moe_extra_keys[] = { "enable_moe_block", "moe_intermediate_size", "num_experts", "top_k_experts" };
constexpr Geo k26{ 2816, 2560, 16, 8, 256, 512 };
constexpr int kMoeLayers = 30, kMoeExperts = 128, kMoeTop = 8;
constexpr int64_t kMoeWidth = 768;

/* Model metadata for routed tests. `ff` and `width` set dense and expert widths (unpadded 2112/704,
 * padded 2560/768). `kv_g` sets global KV heads (2 in 26B; 4 lets 4 ranks hold one head each, since
 * an exl3i record cannot split a shared head). Non-copyable because metadata points into vectors. */
struct MoeMeta {
    std::vector<const char*> keys, vals;
    std::string width, experts;
    RadModelMeta m{};
    explicit MoeMeta(int64_t ff = k26.ff, int64_t width_ = kMoeWidth, int n_expert = kMoeExperts,
                     int kv_g = 2, bool tower = false) {
        keys.assign(std::begin(k_keys), std::end(k_keys));
        vals.assign(std::begin(k_vals), std::end(k_vals));
        kv_g_s = std::to_string(kv_g);
        vals[2] = kv_g_s.c_str();   /* num_global_key_value_heads */
        width = std::to_string(width_);
        experts = std::to_string(n_expert);
        for (const char* k : k_moe_extra_keys) keys.push_back(k);
        vals.push_back("true");
        vals.push_back(width.c_str());
        vals.push_back(experts.c_str());
        vals.push_back("8");
        if (tower) with_tower(keys, vals, "default", "gelu_pytorch_tanh", "2");
        Geo geo = k26;
        geo.ff = ff;
        m = make_meta(keys, vals, geo);
        m.n_layers = kMoeLayers;
        m.n_expert = n_expert;
        m.n_expert_used = kMoeTop;
    }
    MoeMeta(const MoeMeta&) = delete;
    std::string kv_g_s;
};

/* The container: the trunk and the dense arm as fill_container, and every expert's stacked gate_up and plain down. */
void fill_moe_container(int m_trunk, int m_gu, int m_dn, int64_t width = kMoeWidth, int n_expert = kMoeExperts,
                        int64_t kv_g = 2, int64_t ff = k26.ff) {
    Geo geo = k26;
    geo.ff = ff;
    fill_container(0, kMoeLayers, m_trunk, kv_g, geo);
    for (int l = 0; l < kMoeLayers; ++l)
        for (int e = 0; e < n_expert; ++e) {
            const std::string s = "blk." + std::to_string(l);
            g_v3.push_back({ s + ".ffn_gate_up_exps." + std::to_string(e) + ".weight", m_gu, EXL3I_CB_MAD, 1,
                             2 * width, k26.embd });
            g_v3.push_back({ s + ".ffn_down_exps." + std::to_string(e) + ".weight", m_dn, EXL3I_CB_MAD, 0,
                             k26.embd, width });
        }
}

/* declare's status, and what it printed. */
int declare_moe(RadBuilder& b, MoeMeta& mm, const RadBuildCtx& ctx, std::string* err = nullptr) {
    int rc = 0;
    const std::string e = stderr_of([&] { rc = gemma4_exl3::declare(&b, &mm.m, &ctx); });
    if (err) *err = e;
    return rc;
}

/* How many declared ops of `name` carry a range parameter `key` whose upper bound is `hi`. */
int count_range_hi(const RadBuilder& b, const char* name, const char* key, long long hi) {
    int n = 0;
    for (const auto& op : b.ops)
        if (op.op == name)
            for (const auto& p : op.p)
                if (p.key == key && p.kind == RAD_P_RANGE && p.ihi == hi) ++n;
    return n;
}

/* Verify routed declare at TP 1, 2, and 4. Each layer declares arch/gemma4's routed chain with
 * moe_exl3_gate_up and moe_exl3_down, the exl3i_dense MLP arm, and no junctions. Checks op counts,
 * expert parameters (N, K, dtype, a_rot 0, glu gelu_tanh, h_rot 1), rank-local parity tables, the
 * shared [2T, n_embd] layer all-reduce at TP 2 and 4, and buffer shapes. */
void test_moe_declares_the_routed_chain_at_one_two_and_four_ranks() {
    printf("[TEST] a routed checkpoint (26B-A4B, 30 layers) declares the dense arm and the EXL3-V3 experts...\n");
    struct Case { int world; int rank; int kv_g; };
    const Case cases[] = { { 1, 0, 2 }, { 2, 0, 2 }, { 2, 1, 2 }, { 4, 0, 4 }, { 4, 3, 4 } };
    for (const Case& cs : cases) {
        const int world = cs.world;
        const int64_t NL = kMoeExperts / world, base = (int64_t)cs.rank * NL, ffr = k26.ff / world;
        fill_moe_container(40, 42, 26, kMoeWidth, kMoeExperts, cs.kv_g);
        MoeMeta mm(k26.ff, kMoeWidth, kMoeExperts, cs.kv_g);
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(cs.rank, world);
        std::string err;
        const int rc = declare_moe(b, mm, ctx, &err);
        if (rc != RAD_OK) fprintf(stderr, "%s\n", err.c_str());
        assert(rc == RAD_OK);

        /* a routed layer is two EXL3-V3 expert ops, the router, its top-k and the sort (fused with them at
         * decode heights too: both forms are declared), the scale, and the gather */
        assert(count_op(b, "moe_exl3_gate_up") == kMoeLayers && count_op(b, "moe_exl3_down") == kMoeLayers);
        assert(count_op(b, "router_topk") == kMoeLayers && count_op(b, "moe_scatter") == kMoeLayers);
        assert(count_op(b, "router_topk_scatter") == kMoeLayers);
        assert(count_op(b, "router_gemm_topk_scatter") == kMoeLayers);
        assert(count_op(b, "expert_scale") == kMoeLayers && count_op(b, "moe_gather") == kMoeLayers);
        assert(count_op(b, "embed_lookup") == 1);   /* the token table's; the scale is expert_scale's */
        assert(count_op(b, "gemm_nt") == kMoeLayers);   /* the routers: everything else is exl3i */
        assert(count_op(b, "gelu_mul") == kMoeLayers);  /* the dense arm's; the experts' is inside gate_up */
        assert(count_op(b, "act_mul") == 0 && count_op(b, "moe_gemm") == 0 && count_op(b, "moe_gemm_q") == 0);
        /* 25 sliding layers x (q, k, v, o, gate_up, down) and 5 full x (q, k, o, gate_up, down), none of the experts */
        assert(count_op(b, "exl3i_dense") == 25 * 6 + 5 * 5);
        assert(count_prefix(b, "rmsnorm_quant") == 0 && count_prefix(b, "ar_rmsnorm_quant") == 0);
        assert(count_op(b, "prefetch") == 0);
        assert(count_op(b, "logits_gemm") == 1);
        /* the post-norms of the join: the two arms', the sum's, in every layer */
        for (const char* w : { "ffn_post_norm1", "ffn_post_norm2", "ffn_post_norm", "ffn_norm_exps", "ffn_norm" })
            assert(find_w(b, std::string("blk.17.") + w + ".weight"));
        assert(find_w(b, "blk.17.ffn_gate_inp.scale"));
        const RecWeight* router = find_w(b, "blk.17.ffn_gate_inp.weight");
        assert(router && router->d.shape[0] == kMoeExperts && router->d.shape[1] == k26.embd);
        const RecWeight* escale = find_w(b, "blk.17.ffn_exp_scale");
        assert(escale && escale->d.shape[0] == kMoeExperts);
        /* the checkpoint's names: each expert a dim-0 slice of the layer's stacked tensor, as arch/gemma4 */
        const RecMap* mg = find_map(b, "blk.0.ffn_gate_up_exps." + std::to_string(base) + ".weight");
        assert(mg && mg->src.size() == 1 && mg->src_index.size() == 1 && mg->src_index[0] == base);
        assert(mg->src[0].find("layers.0.experts.gate_up_proj") != std::string::npos);
        const RecMap* md = find_map(b, "blk.0.ffn_down_exps." + std::to_string(base + 1) + ".weight");
        assert(md && md->src.size() == 1 && md->src_index.size() == 1 && md->src_index[0] == base + 1);
        assert(md->src[0].find("layers.0.experts.down_proj") != std::string::npos);
        assert(find_map(b, "blk.0.ffn_down_exps." + std::to_string(base + NL - 1) + ".weight"));
        assert(find_map(b, "blk.0.ffn_exp_scale") && find_map(b, "blk.0.ffn_gate_inp.scale"));
        /* the experts of another rank are not declared here */
        assert(!find_map(b, "blk.0.ffn_down_exps." + std::to_string((base + NL) % kMoeExperts) + ".weight") ||
               world == 1);

        const RecOp* gu = find_op(b, "moe_exl3_gate_up");
        const RecOp* dn = find_op(b, "moe_exl3_down");
        assert(pint(gu, "N") == 2 * kMoeWidth && pint(gu, "K") == k26.embd);
        assert(pint(gu, "n_expert") == NL && pint(gu, "top_k") == kMoeTop);
        assert(pstr(gu, "dtype") == "2.625" && pstr(gu, "codebook") == "mad");
        assert(pint(gu, "N_odd") == 2 * kMoeWidth && pint(gu, "K_odd") == k26.embd);
        assert(pint(gu, "h_rot") == 1 && pint(gu, "a_rot") == 0 && pstr(gu, "glu") == "gelu_tanh");   /* Gemma's gated activation, not silu */
        assert(param(gu, "M")->ival == 1 && param(gu, "M")->ihi == 256);
        assert(pint(dn, "N") == k26.embd && pint(dn, "K") == kMoeWidth);
        assert(pint(dn, "n_expert") == NL && pint(dn, "top_k") == kMoeTop);
        assert(pstr(dn, "dtype") == "1.625" && pstr(dn, "codebook") == "mad");
        assert(pint(dn, "N_odd") == k26.embd && pint(dn, "K_odd") == kMoeWidth);
        assert(pint(dn, "h_rot") == 1 && pstr(dn, "glu") == "<absent>");   /* down has no activation */

        /* the tables, in the ops' operand order: a class a plane, its half of this rank's experts a run */
        auto tab = [&](const RecOp* op, int i) { return b.weights[op->w[i] - 1].name; };
        const int half = (int)NL / 2;
        assert((int)gu->w.size() == 5 * NL && (int)dn->w.size() == 3 * NL);
        auto gu_at = [&](int q, int t, int j) { return tab(gu, (q * 5 + t) * half + j); };
        auto dn_at = [&](int q, int t, int j) { return tab(dn, (q * 3 + t) * half + j); };
        const std::string gp = "blk.0.ffn_gate_up_exps.", dp = "blk.0.ffn_down_exps.";
        assert(gu_at(0, 0, 0) == gp + std::to_string(base) + ".weight.record");
        assert(gu_at(1, 0, 0) == gp + std::to_string(base + 1) + ".weight.record");
        assert(gu_at(0, 0, half - 1) == gp + std::to_string(base + NL - 2) + ".weight.record");
        assert(gu_at(1, 0, half - 1) == gp + std::to_string(base + NL - 1) + ".weight.record");
        assert(gu_at(0, 1, 0) == gp + std::to_string(base) + ".weight.suh");
        assert(gu_at(0, 2, 0) == gp + std::to_string(base) + ".weight.suh.1");
        assert(gu_at(0, 3, 0) == gp + std::to_string(base) + ".weight.svh");
        assert(gu_at(0, 4, 0) == dp + std::to_string(base) + ".weight.suh");   /* down's suh: h_rot's rotation */
        assert(gu_at(1, 4, 0) == dp + std::to_string(base + 1) + ".weight.suh");
        assert(dn_at(0, 0, 0) == dp + std::to_string(base) + ".weight.record");
        assert(dn_at(1, 0, 0) == dp + std::to_string(base + 1) + ".weight.record");
        assert(dn_at(0, 2, 0) == dp + std::to_string(base) + ".weight.svh");
        const auto& r0 = b.weights[gu->w[0] - 1];
        assert(r0.d.dtype == (uint32_t)RAD_U32 && r0.d.shape[0] == 2 * kMoeWidth / 16);
        assert(r0.d.shape[1] == exl3i_row_words(k26.embd, 42));
        const auto& d0 = b.weights[dn->w[0] - 1];
        assert(d0.d.shape[0] == k26.embd / 16 && d0.d.shape[1] == exl3i_row_words(kMoeWidth, 26));

        /* the dense arm is the MLP's exl3i pair at this rank's share of 2560, gate_up by rows and down by columns */
        for (const auto& op : b.ops) {
            if (op.op != "exl3i_dense") continue;
            const auto& rec = b.weights[op.w[0] - 1];
            if (rec.name.find("blk.0.ffn_gate_up.") == 0) assert(pint(&op, "N") == 2 * ffr && pint(&op, "K") == k26.embd);
            if (rec.name.find("blk.0.ffn_down.") == 0) assert(pint(&op, "N") == k26.embd && pint(&op, "K") == ffr);
        }

        /* one all-reduce carries both arms: [2T, n_embd]. Attention's is [T, n_embd], and the embedding's the same */
        const long long TE = 256LL * k26.embd;
        assert(count_range_hi(b, "all_reduce", "numel", 2 * TE) == (world > 1 ? kMoeLayers : 0));
        assert(count_range_hi(b, "all_reduce", "numel", TE) == (world > 1 ? kMoeLayers + 1 : 0));
        assert(count_op(b, "all_reduce") == (world > 1 ? 2 * kMoeLayers + 1 : 0));

        /* the buffers: the join's two halves, the routing planes a pass tall, the experts' f16 h and bf16 rows */
        const RecBuf* x = find_b(b, "ff2");
        assert(x && x->d.shape[0] == 2 * 256 && x->d.shape[1] == k26.embd);
        x = find_b(b, "moe_sorted");    assert(x && x->d.shape[0] == 256 * kMoeTop);
        x = find_b(b, "moe_eoff");      assert(x && x->d.shape[0] == NL + 1);
        x = find_b(b, "moe_ecnt");      assert(x && x->d.shape[0] == NL);
        x = find_b(b, "moe_logits");    assert(x && x->d.shape[0] == 256 && x->d.shape[1] == kMoeExperts);
        x = find_b(b, "moe_exl3_h");
        assert(x && x->d.dtype == (uint32_t)RAD_F16 && x->d.shape[0] == 256 * kMoeTop && x->d.shape[1] == kMoeWidth);
        x = find_b(b, "moe_edn");       assert(x && x->d.dtype == (uint32_t)RAD_BF16 && x->d.shape[1] == k26.embd);
        printf("  tp %d rank %d: %d experts from %lld, dense arm %lld a rank: ok\n", world, cs.rank, (int)NL,
               (long long)base, (long long)ffr);
    }
    printf("  -> OK (30 layers at tp 1, 2 and 4: counts, parameters, tables, one all-reduce, buffers)\n");
}

/* Verify routed step execution across all router paths and lint checks. Tests fused router (<= 64
 * rows), pair router_topk_scatter (<= 128 rows), separate top-k/scatter (> 128 rows), and multi-pass
 * routing (3000 tokens split into 2048 + 952). Checks op counts, routing reports, TP 2/4 all-reduces,
 * and layer scalars. */
void test_moe_step_issues_the_chain_on_every_router_path() {
    printf("[TEST] a routed step issues the dense arm, the routed chain and the join, lint clean...\n");
    struct Case { int world; int rank; int kv_g; };
    const Case cases[] = { { 1, 0, 2 }, { 2, 1, 2 }, { 4, 2, 4 } };
    for (const Case& cs : cases) {
        fill_moe_container(40, 42, 26, kMoeWidth, kMoeExperts, cs.kv_g);
        MoeMeta mm(k26.ff, kMoeWidth, kMoeExperts, cs.kv_g);
        RadBuilder b;
        RadBuildCtx ctx = build_ctx(cs.rank, cs.world);
        assert(declare_moe(b, mm, ctx) == RAD_OK);
        struct Path { int n_tok; int fused, pair, sep; };
        const Path paths[] = { { 4, 1, 0, 0 }, { 64, 1, 0, 0 }, { 100, 0, 1, 0 }, { 200, 0, 0, 1 } };
        for (const Path& p : paths) {
            RadBatch batch = p.n_tok <= 4 ? decode_batch() : prefill_batch();
            batch.n_tok = p.n_tok;
            RadCtx c; c.b = &b; c.rank = cs.rank; c.world = cs.world; c.batch = &batch;
            gemma4_exl3::step(&c, &batch);
            assert(c.step_fail.empty());
            assert(report_lint(lint_step(b, { &c })) == 0);
            int n[16] = {};
            const char* names[] = { "moe_exl3_gate_up", "moe_exl3_down", "router_gemm_topk_scatter",
                                    "router_topk_scatter", "router_topk", "moe_scatter", "expert_scale",
                                    "moe_gather", "gemm_nt", "gelu_mul", "all_reduce", "scale", "rmsnorm",
                                    "add", "exl3i_dense" };
            for (const std::string& o : issued_ops(b, c))
                for (size_t i = 0; i < sizeof names / sizeof names[0]; ++i) n[i] += o == names[i];
            assert(n[0] == kMoeLayers && n[1] == kMoeLayers && n[6] == kMoeLayers && n[7] == kMoeLayers);
            assert(n[2] == p.fused * kMoeLayers && n[3] == p.pair * kMoeLayers);
            assert(n[4] == p.sep * kMoeLayers && n[5] == p.sep * kMoeLayers);
            assert(n[8] == (p.fused ? 0 : kMoeLayers));   /* the router GEMM, where it is not fused into the top-k */
            assert(n[9] == kMoeLayers);
            assert(n[10] == (cs.world > 1 ? 2 * kMoeLayers + 1 : 0));   /* attention, the join, the embedding */
            assert(n[11] == kMoeLayers);   /* the layer scalar after every layer */
            assert(n[14] == 25 * 6 + 5 * 5);
            /* every layer reported its routing to the stager, once */
            assert((int)c.routed_layers.size() == kMoeLayers);
        }
        if (cs.world == 1) {
            /* a step of 3000 tokens in a deployment of 4096 is two routed passes of 2048 and 952 */
            RadBuilder b2;
            RadBuildCtx big = build_ctx(0, 1);
            big.max_tok = 4096;
            MoeMeta mm2(k26.ff, kMoeWidth, kMoeExperts, 2);
            assert(declare_moe(b2, mm2, big) == RAD_OK);
            const RecOp* gu = find_op(b2, "moe_exl3_gate_up");
            assert(param(gu, "M")->ihi == 2048);
            RadBatch batch = prefill_batch();
            batch.n_tok = 3000;
            RadCtx c; c.b = &b2; c.rank = 0; c.world = 1; c.batch = &batch;
            gemma4_exl3::step(&c, &batch);
            assert(c.step_fail.empty());
            assert(report_lint(lint_step(b2, { &c })) == 0);
            int n_gu = 0;
            for (const std::string& o : issued_ops(b2, c)) n_gu += o == "moe_exl3_gate_up";
            assert(n_gu == 2 * kMoeLayers);
            assert((int)c.routed_layers.size() == kMoeLayers);   /* reported once, on the last pass */
        }
        printf("  tp %d rank %d: fused, pair and separate router paths lint clean\n", cs.world, cs.rank);
    }
    printf("  -> OK (decode, 64, 100 and 200 rows at tp 1, 2 and 4; two passes at 3000 rows)\n");
}

/* Verify all routed refusals name the offending field and fix: unpadded expert width (704), unpadded
 * dense width (2112 at TP 1 and 2), mixed rates within a layer projection, plain bf16 or missing
 * experts, world sizes that leave fractional or odd expert counts, and assistant heads on a routed
 * trunk. Also verifies the padded container declares cleanly. */
void test_moe_refusals_name_the_field_and_the_fix() {
    printf("[TEST] a routed checkpoint is refused by name: unpadded widths, mixed rates, non-exl3i experts, worlds...\n");
    auto has = [](const std::string& s, const char* t) { return s.find(t) != std::string::npos; };

    {   /* an unpadded expert width: 704 is 5.5 groups of 128 */
        fill_moe_container(40, 42, 26, 704);
        MoeMeta mm(k26.ff, 704);
        RadBuilder b;
        std::string err;
        assert(declare_moe(b, mm, build_ctx(), &err) == RAD_E_SHAPE);
        assert(has(err, "moe_intermediate_size 704") && has(err, "pad the checkpoint first") &&
               has(err, "experts to 768") && has(err, "dense arm to 2560"));
    }
    for (int world : { 1, 2 }) {   /* an unpadded dense arm: 2112 whole, and 1056 a rank at two */
        fill_moe_container(40, 42, 26, kMoeWidth, kMoeExperts, 2, 2112);
        MoeMeta mm(2112, kMoeWidth);
        RadBuilder b;
        std::string err;
        assert(declare_moe(b, mm, build_ctx(0, world), &err) == RAD_E_SHAPE);
        assert(has(err, "intermediate_size 2112") && has(err, "pad the checkpoint first"));
        assert(world == 1 || has(err, "1056 a rank"));
    }
    {   /* experts of one layer and projection at different rates: expert 5 of layer 3 is K3
        * where its siblings are K2.625 */
        fill_moe_container(40, 42, 26);
        for (auto& w : g_v3)
            if (w.name == "blk.3.ffn_gate_up_exps.5.weight") w.m = 48;
        MoeMeta mm;
        RadBuilder b;
        std::string err;
        assert(declare_moe(b, mm, build_ctx(), &err) == RAD_E_DTYPE);
        assert(has(err, "blk.3.ffn_gate_up_exps.5.weight") && has(err, "one rate and codebook") &&
               has(err, "layer 3"));
    }
    {   /* an expert that is a plain bf16 weight, not an exl3i record */
        fill_moe_container(40, 42, 26);
        g_v3.erase(std::remove_if(g_v3.begin(), g_v3.end(),
                                  [](const V3Weight& w) { return w.name == "blk.2.ffn_down_exps.7.weight"; }),
                   g_v3.end());
        MoeMeta mm;
        RadBuilder b;
        b.encs.push_back({ "blk.2.ffn_down_exps.7.weight", rad_enc_plain(RAD_BF16) });
        std::string err;
        assert(declare_moe(b, mm, build_ctx(), &err) == RAD_E_DTYPE);
        assert(has(err, "blk.2.ffn_down_exps.7.weight") && has(err, "exl3i"));
    }
    {   /* an expert the builder knows nothing of */
        fill_moe_container(40, 42, 26);
        g_v3.erase(std::remove_if(g_v3.begin(), g_v3.end(),
                                  [](const V3Weight& w) { return w.name == "blk.0.ffn_gate_up_exps.0.weight"; }),
                   g_v3.end());
        MoeMeta mm;
        RadBuilder b;
        std::string err;
        assert(declare_moe(b, mm, build_ctx(), &err) == RAD_E_DTYPE);
        assert(has(err, "blk.0.ffn_gate_up_exps.0.weight") && has(err, "no encoding"));
    }
    {   /* a container whose experts are not the config's width: the config says 768, the weights 704 */
        fill_moe_container(40, 42, 26, 704);
        MoeMeta mm;   /* config 768 */
        RadBuilder b;
        std::string err;
        assert(declare_moe(b, mm, build_ctx(), &err) == RAD_E_SHAPE);
        assert(has(err, "blk.0.ffn_gate_up_exps.0.weight") && has(err, "convert the padded checkpoint"));
    }
    {   /* 129 experts divide over no two ranks; 130 give a rank 65, odd (two equal parity tables) */
        fill_moe_container(40, 42, 26, kMoeWidth, 4);
        for (int ne : { 129, 130 }) {
            MoeMeta mm(k26.ff, kMoeWidth, ne);
            RadBuilder b;
            std::string err;
            assert(declare_moe(b, mm, build_ctx(0, 2), &err) == RAD_E_INVAL);
            assert(has(err, "num_experts") && has(err, ne == 129 ? "whole experts" : "even number"));
        }
    }
    {   /* a checkpoint without the routed arm's switch: enable_moe_block is not true, and
         * the build serves routed experts only */
        fill_moe_container(40, 42, 26);
        MoeMeta mm;
        mm.vals[mm.vals.size() - 4] = "false";   /* enable_moe_block */
        RadBuilder b;
        std::string err;
        assert(declare_moe(b, mm, build_ctx(), &err) == RAD_E_UNSUPPORTED);
        assert(has(err, "enable_moe_block is not true") && has(err, "serves routed experts only") &&
               has(err, "128 experts"));
    }
    {   /* the counts: top_k_experts 0 and past the 128 experts, the fields all named */
        fill_moe_container(40, 42, 26);
        for (const char* tk : { "0", "129" }) {
            MoeMeta mm;
            mm.vals[mm.vals.size() - 1] = tk;   /* top_k_experts */
            RadBuilder b;
            std::string err;
            assert(declare_moe(b, mm, build_ctx(), &err) == RAD_E_INVAL);
            assert(has(err, "enable_moe_block with num_experts") && has(err, "top_k_experts") &&
                   has(err, "moe_intermediate_size"));
        }
    }
    {   /* the assistant head over a routed trunk: refused by name when the serve speculates, ignored when it does not */
        fill_moe_container(40, 42, 26);
        MoeMeta mm;
        mm.keys.push_back("draft.architectures");
        mm.vals.push_back("Gemma4AssistantForCausalLM");
        mm.m = make_meta(mm.keys, mm.vals, k26);
        mm.m.n_layers = kMoeLayers; mm.m.n_expert = kMoeExperts; mm.m.n_expert_used = kMoeTop;
        RadBuilder b;
        std::string err;
        assert(declare_moe(b, mm, spec_ctx(0, 1, 3), &err) == RAD_E_UNSUPPORTED);
        assert(has(err, "assistant (MTP) head") && has(err, "routed-expert trunk"));
        RadBuilder b2;
        assert(declare_moe(b2, mm, build_ctx()) == RAD_OK);   /* no speculation: the head is not declared */
    }
    {   /* and the padded container declares, at one rank */
        fill_moe_container(40, 42, 26);
        MoeMeta mm;
        RadBuilder b;
        assert(declare_moe(b, mm, build_ctx()) == RAD_OK);
    }
    printf("  -> OK (unpadded experts and dense arm, mixed rates, plain and missing experts, a wrong width, two worlds, the switch off, the counts, the head)\n");
}

/* The tower's weights on a builder: 0 when no tower is declared. */
int count_v_weights(const RadBuilder& b) {
    int n = 0;
    for (const auto& w : b.weights) n += w.name.rfind("v.", 0) == 0;
    return n;
}

/* Verify the declared vision tower graph beside a trunk. Checks encoder metadata, unique tower maps
 * and weights, source tensor counts (position table sliced twice), and tower op counts added to
 * trunk base counts. */
void assert_tower_graph(RadBuilder& b, int64_t embd, int gemm, int lookup, int act, int fill, int mul,
                        int scat) {
    assert(b.encoder_name == "vision");
    assert(b.encoder.modalities == (RAD_MM_IMAGE | RAD_MM_VIDEO));
    assert(b.encoder.max_patches == kVisP && b.encoder.merge == 4 && b.encoder.patch_dim == 192);
    assert(b.encoder.n_embd == embd && b.encoder.out != 0);
    std::set<std::string> names, wnames;
    std::map<std::string, int> cited;
    int n_maps = 0, n_ws = 0, n_srcs = 0, twice = 0;
    for (const auto& m : b.maps) {
        if (m.declared.rfind("v.", 0) != 0) continue;
        ++n_maps;
        assert(names.insert(m.declared).second);
        for (const auto& s : m.src) ++cited[s];
        n_srcs += (int)m.src.size();
    }
    for (const auto& w : b.weights)
        if (w.name.rfind("v.", 0) == 0) { ++n_ws; assert(wnames.insert(w.name).second); }
    /* the standardiser's two rows, then two layers of ten weights and nine clamp pairs each */
    assert(n_maps == n_ws && n_maps == 6 + 28 * (int)kVisL);
    assert(n_srcs == 6 + 31 * (int)kVisL);   /* the qkv and gate_up concats carry 3 and 2 rows */
    for (const auto& c : cited) twice += c.second == 2;
    assert(twice == 1 && cited["model.vision_tower.patch_embedder.position_embedding_table"] == 2);
    const RecMap* p = find_map(b, "v.patch.weight");
    assert(p && p->src.size() == 1 &&
           p->src[0] == "model.vision_tower.patch_embedder.input_proj.weight");
    const RecMap* qkv = find_map(b, "v.blk.1.qkv");
    assert(qkv && qkv->src.size() == 3 &&
           qkv->src[0].find(".self_attn.q_proj.linear.weight") != std::string::npos &&
           qkv->src[1].find(".self_attn.k_proj.linear.weight") != std::string::npos &&
           qkv->src[2].find(".self_attn.v_proj.linear.weight") != std::string::npos);
    const RecMap* gu = find_map(b, "v.blk.0.gate_up");
    assert(gu && gu->src.size() == 2 && gu->src[0].find(".mlp.gate_proj.linear.weight") != std::string::npos &&
           gu->src[1].find(".mlp.up_proj.linear.weight") != std::string::npos);
    const RecWeight* pw = find_w(b, "v.patch.weight");
    assert(pw && pw->d.shape[0] == 64 && pw->d.shape[1] == 192);
    for (const char* n : { "v.patch.weight", "v.pos_x.weight", "v.pos_y.weight", "v.embed.weight",
                           "v.std_bias", "v.blk.0.qkv", "v.blk.1.down", "v.blk.0.clip0.lo",
                           "v.blk.1.clip8.hi" }) assert(find_w(b, n));
    for (const char* n : { "v.x", "v.h", "v.o", "v.qkv", "v.att", "v.gu", "v.ff", "v.px", "v.py",
                           "v.pool", "v.sb", "v.pn", "v.out" }) assert(find_b(b, n));
    const RecBuf* ob = find_b(b, "v.out");
    assert(ob && ob->d.shape[0] == kVisR && ob->d.shape[1] == embd);
    /* the patch projection, each layer's four gemms and the embed projection; the position table's
     * two lookups; the ops no trunk of this arch declares: the tower's attention and rope, the
     * pooling, the clamps, the standardiser's fill and its two gains; the trunk's media scatter */
    assert(count_op(b, "gemm_nt") == gemm + 2 + 4 * (int)kVisL);
    assert(count_op(b, "embed_lookup") == lookup + 2);
    assert(count_op(b, "act_mul") == act + (int)kVisL);
    assert(count_op(b, "attn_dense") == (int)kVisL && count_op(b, "qk_norm_rope") == (int)kVisL);
    assert(count_op(b, "pool_rows") == 1 && count_op(b, "clamp") == 9 * (int)kVisL);
    assert(count_op(b, "fill") == fill && count_op(b, "mul_weight") == mul);
    assert(count_op(b, "scatter_rows") == scat);
}

/* Verify vision tower declaration on dense 31B and routed 26B-A4B trunks. Checks graceful fallback
 * to text-only when tower keys or max_enc_patches are absent, and checks named refusals for
 * unsupported rotary type, unsupported activation, and zero layers. */
void test_the_media_graph_declares_on_the_dense_and_routed_arms() {
    printf("[TEST] a vision tower declares beside the dense and the routed arm, absent and refused by name...\n");
    auto has = [](const std::string& s, const char* t) { return s.find(t) != std::string::npos; };

    {   /* the dense arm: the 31B's fixture, the tower's keys, 1024 patches a pass */
        fill_container(0, 12, 40);
        std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
        std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
        with_tower(keys, vals, "default", "gelu_pytorch_tanh", "2");
        RadModelMeta meta = make_meta(keys, vals);
        RadBuilder b;
        RadBuildCtx ctx = build_ctx();
        ctx.max_enc_patches = kVisP;
        assert(gemma4_exl3::declare(&b, &meta, &ctx) == RAD_OK);
        assert_tower_graph(b, k31.embd, 0, 1, 0, 1, 2, 1);
    }
    {   /* the routed arm: the same tower beside the 26B-A4B's chain */
        fill_moe_container(40, 42, 26);
        MoeMeta mm(k26.ff, kMoeWidth, kMoeExperts, 2, true);
        RadBuilder b;
        RadBuildCtx ctx = build_ctx();
        ctx.max_enc_patches = kVisP;
        assert(declare_moe(b, mm, ctx) == RAD_OK);
        assert_tower_graph(b, k26.embd, kMoeLayers, 1, 0, 1, 2, 1);
    }
    {   /* a container without the tower's keys is text-only, patches or not */
        fill_container(0, 12, 40);
        RadModelMeta meta = base_meta();
        RadBuilder b;
        RadBuildCtx ctx = build_ctx();
        ctx.max_enc_patches = kVisP;
        assert(gemma4_exl3::declare(&b, &meta, &ctx) == RAD_OK);
        assert(b.encoder_name.empty() && b.encoder.max_patches == 0);
        assert(count_v_weights(b) == 0 && count_op(b, "scatter_rows") == 0);
    }
    {   /* a tower the deployment serves no patches to stays undeclared: the weights of this arch
         * carry no row probe, so the ctx's bound -- not a container row -- is the gate */
        fill_container(0, 12, 40);
        std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
        std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
        with_tower(keys, vals, "default", "gelu_pytorch_tanh", "2");
        RadModelMeta meta = make_meta(keys, vals);
        RadBuilder b;
        RadBuildCtx ctx = build_ctx();
        assert(gemma4_exl3::declare(&b, &meta, &ctx) == RAD_OK);
        assert(b.encoder_name.empty() && count_v_weights(b) == 0);
        assert(count_op(b, "scatter_rows") == 0 && count_op(b, "attn_dense") == 0);
    }
    {   /* the refusals: the two by name, the third by the shape field */
        struct Refusal { const char *rotary, *act, *layers, *needle; int rc; };
        const Refusal cases[] = {
            { "full", "gelu_pytorch_tanh", "2", "'full' rotary", RAD_E_UNSUPPORTED },
            { "default", "silu", "2", "'silu' activation", RAD_E_UNSUPPORTED },
            { "default", "gelu_pytorch_tanh", "0", "vision_config is incomplete", RAD_E_INVAL },
        };
        for (const Refusal& rf : cases) {
            fill_container(0, 12, 40);
            std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
            std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
            with_tower(keys, vals, rf.rotary, rf.act, rf.layers);
            RadModelMeta meta = make_meta(keys, vals);
            RadBuilder b;
            RadBuildCtx ctx = build_ctx();
            ctx.max_enc_patches = kVisP;
            int rc = 0;
            const std::string err = stderr_of([&] { rc = gemma4_exl3::declare(&b, &meta, &ctx); });
            assert(rc == rf.rc && has(err, rf.needle));
            assert(b.encoder_name.empty() && count_v_weights(b) == 0);
        }
    }
    printf("  -> OK (the tower's 62 maps and weights on both arms, the degrades, the refusals by name)\n");
}

/* Verify encoder-only stepping and text-pass media scattering. Confirms an encoder pass issues only
 * tower ops and a text pass scatters media rows on both dense and routed trunks. */
void test_an_encoder_pass_steps_the_tower_and_the_trunk_scatters_the_media_rows() {
    printf("[TEST] an encoder pass runs the tower alone; a text pass scatters the media rows in...\n");

    RadBatch batch{};   /* an encoder pass carries no token rows, no KV, no logits of its own */
    static int32_t coord[4 * 16], cu[3] = { 0, 8, 16 };
    static char pixels[16 * 192 * 2];
    for (int i = 0; i < 16; ++i) {
        coord[i] = i % 4; coord[16 + i] = (i / 4) % 2; coord[32 + i] = 8; coord[48 + i] = 2;
    }
    batch.enc = RAD_MM_IMAGE; batch.enc_n_patch = 16; batch.enc_n_seg = 2;
    batch.enc_coord = coord; batch.enc_cu = cu; batch.enc_pixels = pixels;

    {   /* the routed arm's encoder pass: every tower op issues, and nothing of the trunk's */
        fill_moe_container(40, 42, 26);
        MoeMeta mm(k26.ff, kMoeWidth, kMoeExperts, 2, true);
        RadBuilder b;
        RadBuildCtx ctx = build_ctx();
        ctx.max_enc_patches = kVisP;
        assert(declare_moe(b, mm, ctx) == RAD_OK);
        RadCtx c; c.b = &b; c.rank = 0; c.world = 1; c.batch = &batch;
        gemma4_exl3::step(&c, &batch);
        assert(c.step_fail.empty());
        assert(report_lint(lint_step(b, { &c })) == 0);
        const char* const names[] = { "gemm_nt", "rmsnorm", "add", "embed_lookup", "qk_norm_rope",
                                      "attn_dense", "act_mul", "pool_rows", "clamp", "fill",
                                      "mul_weight" };
        int n[16] = {}, total = 0, other = 0;
        for (const std::string& o : issued_ops(b, c)) {
            ++total;
            bool known = false;
            for (size_t i = 0; i < sizeof names / sizeof names[0]; ++i)
                if (o == names[i]) { ++n[i]; known = true; }
            if (!known && o.rfind("exl3i_dense", 0) != 0) ++other;   /* the trunk's ops, tower excepted */
        }
        /* the patch gemm, per layer the qkv/o/gate_up/down four, the embed projection; two lookups;
         * the clamps; the pooling; the standardiser's fill, add and two gains. Nothing else steps. */
        assert(n[0] == 10 && n[1] == 4 * (int)kVisL + 1 && n[2] == 2 * (int)kVisL + 3);
        assert(n[3] == 2 && n[4] == (int)kVisL && n[5] == (int)kVisL && n[6] == (int)kVisL);
        assert(n[7] == 1 && n[8] == 9 * (int)kVisL && n[9] == 1 && n[10] == 2);
        assert(other == 0);   /* no router, no scatter, no logits */
    }
    static int32_t mm_rows[2] = { 3, 7 };
    {   /* the same two image rows on a dense text pass: one scatter into the embedding, and none
         * without media rows */
        fill_container(0, 12, 40);
        std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
        std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
        with_tower(keys, vals, "default", "gelu_pytorch_tanh", "2");
        RadModelMeta meta = make_meta(keys, vals);
        RadBuilder b;
        RadBuildCtx ctx = build_ctx();
        ctx.max_enc_patches = kVisP;
        assert(gemma4_exl3::declare(&b, &meta, &ctx) == RAD_OK);
        static char emb[2 * (int)k31.embd * 2];
        for (int with_media = 0; with_media < 2; ++with_media) {
            RadBatch p = decode_batch();
            if (with_media) { p.n_mm_rows = 2; p.mm_rows = mm_rows; p.mm_embd = emb; }
            RadCtx c; c.b = &b; c.rank = 0; c.world = 1; c.batch = &p;
            gemma4_exl3::step(&c, &p);
            assert(c.step_fail.empty() && report_lint(lint_step(b, { &c })) == 0);
            int scat = 0;
            for (const std::string& o : issued_ops(b, c)) scat += o == "scatter_rows";
            assert(scat == with_media);
        }
    }
    {   /* the routed arm's text pass: the scatter rides beside the whole routed chain */
        fill_moe_container(40, 42, 26);
        MoeMeta mm(k26.ff, kMoeWidth, kMoeExperts, 2, true);
        RadBuilder b;
        RadBuildCtx ctx = build_ctx();
        ctx.max_enc_patches = kVisP;
        assert(declare_moe(b, mm, ctx) == RAD_OK);
        static char emb[2 * (int)k26.embd * 2];
        RadBatch p = decode_batch();
        p.n_mm_rows = 2; p.mm_rows = mm_rows; p.mm_embd = emb;
        RadCtx c; c.b = &b; c.rank = 0; c.world = 1; c.batch = &p;
        gemma4_exl3::step(&c, &p);
        assert(c.step_fail.empty() && report_lint(lint_step(b, { &c })) == 0);
        int scat = 0, routed = 0;
        for (const std::string& o : issued_ops(b, c)) {
            scat += o == "scatter_rows";
            routed += o == "moe_exl3_gate_up";
        }
        assert(scat == 1 && routed == kMoeLayers);
    }
    printf("  -> OK (the tower alone in an encoder pass; one scatter a text pass, beside the chain)\n");
}

/* Verify E-series per-layer image placeholders wire alongside a vision tower. Checks the pad row
 * slice of the per-layer table and its fill/mul/scatter trio alongside the trunk media scatter. */
void test_the_e_series_image_placeholders_wire_under_a_media_container() {
    printf("[TEST] a ple-bearing container that carries a tower wires its image placeholders...\n");
    fill_e4b(40);
    std::vector<const char*> keys(std::begin(k_e4b_keys), std::end(k_e4b_keys));
    std::vector<const char*> vals(std::begin(k_e4b_vals), std::end(k_e4b_vals));
    with_tower(keys, vals, "default", "gelu_pytorch_tanh", "2");
    RadModelMeta meta = make_meta(keys, vals, kE4b);
    meta.n_layers = kE4bLayers;
    RadBuilder b;
    RadBuildCtx ctx = build_ctx();
    ctx.max_enc_patches = kVisP;
    assert(gemma4_exl3::declare(&b, &meta, &ctx) == RAD_OK);
    /* the tower itself, beside the E4B's branches */
    assert_tower_graph(b, kE4b.embd, 2 * kE4bLayers + 1, 2, kE4bLayers, 2, 3, 2);
    /* the placeholders: the pad row (the 262144-row table's row pad_token_id), its buffer, the trio */
    const RecWeight* pad = find_w(b, "ple_pad_row.weight");
    assert(pad && pad->d.shape[0] == (int64_t)kE4bLayers * 256);
    const RecMap* pm = find_map(b, "ple_pad_row.weight");
    assert(pm && pm->src.size() == 1 &&
           pm->src[0] == "model.language_model.embed_tokens_per_layer.weight" &&
           pm->src_index.size() == 1 && pm->src_index[0] == 0);
    assert(find_b(b, "ple_pad"));
    /* a text pass with two image rows: the trunk's scatter and the placeholder trio's */
    static int32_t mm_rows[2] = { 3, 7 };
    static char emb[2 * (int)kE4b.embd * 2];
    RadBatch batch = decode_batch();
    batch.n_mm_rows = 2; batch.mm_rows = mm_rows; batch.mm_embd = emb;
    RadCtx c; c.b = &b; c.rank = 0; c.world = 1; c.batch = &batch;
    gemma4_exl3::step(&c, &batch);
    assert(c.step_fail.empty() && report_lint(lint_step(b, { &c })) == 0);
    int scat = 0, fill = 0, mul = 0;
    for (const std::string& o : issued_ops(b, c)) {
        if (o == "scatter_rows") ++scat; else if (o == "fill") ++fill; else if (o == "mul_weight") ++mul;
    }
    assert(scat == 2 && fill == 1 && mul == 1);
    printf("  -> OK (the pad row, its buffer, the fill/mul/scatter trio, the trunk scatter)\n");
}

} /* namespace */

int main() {
    test_container_declares_exl3i_ops();
    test_tp_two_and_four_declare_each_rank_s_share();
    test_a_kv_head_shared_by_some_ranks_is_refused();
    test_the_12b_s_one_global_kv_head_serves_whole_on_every_rank();
    test_the_e4b_s_shared_layers_hold_no_k_or_v_and_its_per_layer_branch_stays_bf16();
    test_the_e4b_declares_at_two_ranks_and_is_refused_at_four();
    test_overlap_slices_write_the_bf16_row();
    test_act_modes_reach_the_op();
    test_step_issues_the_exl3_ops();
    test_mixed_container();
    test_two_engines_in_one_process();
    test_a_quantised_token_table_is_gathered_on_every_rank_and_scaled_on_rank_0();
    test_the_assistant_head_embeds_through_a_quantised_table();
    test_token_tables_the_gathers_do_not_serve_are_refused();
    test_a_quantised_per_layer_table_is_gathered_whole_on_every_rank_and_scaled_by_sqrt_n_ple();
    test_per_layer_tables_the_gathers_do_not_serve_are_refused();
    test_a_dflash_drafter_declares_beside_exl3_trunk_linears_and_reads_whole_rows();
    test_bolt_e4b_s_dflash_drafter_declares_at_one_and_two_ranks_beside_the_per_layer_branch();
    test_e2b_declares_at_one_two_four_and_eight_ranks_and_is_refused_at_three();
    test_moe_declares_the_routed_chain_at_one_two_and_four_ranks();
    test_moe_step_issues_the_chain_on_every_router_path();
    test_moe_refusals_name_the_field_and_the_fix();
    test_the_media_graph_declares_on_the_dense_and_routed_arms();
    test_an_encoder_pass_steps_the_tower_and_the_trunk_scatters_the_media_rows();
    test_the_e_series_image_placeholders_wire_under_a_media_container();
    printf("ALL TESTS PASSED.\n");
    return 0;
}
