/* exl3i_moe_abi.h -- the interface of EXL3-V3's routed-expert ops, `moe_exl3_gate_up` and `moe_exl3_down`: the gate/up
 * and the down projection of a routed mixture of experts whose weights are exl3i records (include/exl3i_encoding.h: the
 * trellis at any rate m / 16 in the format's codebook). Header-only C.
 *
 * LINEAGE. The two ops, their routing contract, the weight tables and the h_rot flag are radiance-exl3's
 * (Dylan Johnston, Apache-2.0; docs/OPS-exl3.md of that tree, interface version 3), as imported by
 * mikoskinen/r9700-exact-serving and Dad_Vibes/radiance-ds4.1-vibes (exl3/include/exl3_abi.h). What changed for EXL3-V3:
 * the weight is the exl3i record (plane `record`, not a uK `codes` plane), so the ops name it by `rate` and `codebook`
 * as exl3i_dense does (not by dtype exl3k2..8), every rate of the format is served (fractional and sub-1 too), and the
 * decode is the format's ONE codebook hook (common/exl3i_decode.h on the host, the rate policy of exl3i_rate.hip.h on
 * the device). Not carried over (see plugin/exl3i/README.md "MoE"): prep_gu / a_rot, the fused gate_up_down, the _mod4
 * forms, two classes of different width.
 *
 * ROUTING (radiance's moe_scatter contract, as moe_gemm_q): sorted_tok i32 [>= T] is `token * top_k + slot` grouped by
 * expert, -1 for a dropped slot; expert_offset i32 [n_expert + 1], expert e owns the sorted rows [off[e], off[e + 1]).
 * T is the output's row count (the block issues T = M * top_k).
 *
 * WEIGHT TABLES (RAD_OPD_WTAB): one table a plane a parity class -- the even experts' record, suh, [suh.1,] svh,
 * [gate_up: dn_suh,] then after the routing operands the odd experts' (expert e at entry e / 2 of class e % 2). With
 * the odd tables absent (all of them; a null RadTensor.data), one class: expert e at entry e. Every expert of an op has
 * one geometry [N, K], one rate and one codebook (a table takes one encoding).
 *
 * moe_exl3_gate_up: N = 2 W (gate rows [0, W), then up rows), K = hidden. Per sorted row i of expert e, token t =
 *   sorted_tok[i] / top_k:
 *     1. for each half p (gate: suh, up: suh.1): x_p = f16(had(f16(a[t] * s_p)))        (had: exl3_had128)
 *     2. acc_p[n] = sum_k x_p[k] * What_e[p W + n][k]                                   (What: the exl3i decode)
 *     3. o_p = had(acc_p) * svh_e[p W + n]                                              (f32)
 *     4. with `limit` > 0 both sides are clipped first, as the stock block's `swiglu_clamped` clips: o_0 =
 *        min(o_0, limit) (the gate has no lower clip), o_1 = clamp(o_1, -limit, limit); `limit` 0 or absent is no clip
 *     5. h[i][n] = f16(f(o_0[n]) * o_1[n]), f by `glu`: silu(g) = g * (1 / (1 + exp(-g))), the default, or
 *        gelu_tanh(g) = 0.5 g (1 + tanh(0.7978845608028654 (g + 0.044715 g^3))) (libref's act_gelu_tanh)
 *     6. with h_rot = 1: h[i] = f16(had(f16(h[i] * dn_suh_e)))   -- down's step 1, with down's suh of the same expert
 * moe_exl3_down: N = hidden, K = W. Per sorted row i of expert e:
 *     1. x = f16(had(f16(h[i] * suh_e)))    -- skipped with h_rot = 1 (x = h[i] as given; suh is not read)
 *     2. acc[n] = sum_k x[k] * What_e[n][k]
 *     3. y[i][n] = bf16(had(acc)[n] * svh_e[n])
 * A row i is ZERO in every column when i < off[0], i >= off[n_expert] or sorted_tok[i] < 0. expert_w is not applied (the
 * gather does it). gate_up's `a` is f16 or bf16, one row a TOKEN; down's h is f16, one row a sorted row; gate_up writes
 * f16 [T, N / 2], down bf16 [T, N].
 *
 * Parameters: M (the pass's token count, ranged), N, K, n_expert, top_k, rate, codebook (as exl3i_dense), h_rot (0 | 1,
 * REQUIRED: a constraint on an absent key never holds), act (optional; "f16" is the one mode served: version 1 has no A8
 * path for routed rows), N_odd / K_odd (optional; if given they must equal N / K: version 1 serves experts whole),
 * glu (optional, gate_up only: `silu`, the default, or `gelu_tanh`; anything else is refused), limit (optional,
 * gate_up only, f64: the clip of step 4, 0 or absent for none; a limit on down, or one that is not positive, finite
 * and inside f32, is refused).
 *
 * Both sides check EXL3I_MOE_IFACE_VERSION; bump it on any change below. Version 2 adds `glu`, version 3 adds
 * `limit`; a call without either is version 1's, bit for bit. */
#ifndef EXL3I_MOE_ABI_H
#define EXL3I_MOE_ABI_H

#include "rad_abi.h"
#include "rad_plugin.h"
#include "exl3i_encoding.h"

#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EXL3I_MOE_IFACE_VERSION 3

#define EXL3I_OP_MOE_GU "moe_exl3_gate_up"
#define EXL3I_OP_MOE_DN "moe_exl3_down"
enum { EXL3I_MOE_GATE_UP = 0, EXL3I_MOE_DOWN = 1 };

/* the planes of a class's tables (gate_up reads all five, down record / suh / svh) */
enum { EXL3I_MP_RECORD = 0, EXL3I_MP_SUH = 1, EXL3I_MP_SUH1 = 2, EXL3I_MP_SVH = 3, EXL3I_MP_DN_SUH = 4, EXL3I_MP_N = 5 };

/* operand positions */
enum { EXL3I_GU_A = 0, EXL3I_GU_RECORD = 1, EXL3I_GU_SUH = 2, EXL3I_GU_SUH1 = 3, EXL3I_GU_SVH = 4, EXL3I_GU_DN_SUH = 5,
       EXL3I_GU_SORTED = 6, EXL3I_GU_OFFSET = 7, EXL3I_GU_RECORD_ODD = 8, EXL3I_GU_SUH_ODD = 9, EXL3I_GU_SUH1_ODD = 10,
       EXL3I_GU_SVH_ODD = 11, EXL3I_GU_DN_SUH_ODD = 12, EXL3I_GU_H = 13, EXL3I_GU_N_OPD = 14 };
enum { EXL3I_DN_H = 0, EXL3I_DN_RECORD = 1, EXL3I_DN_SUH = 2, EXL3I_DN_SVH = 3, EXL3I_DN_SORTED = 4, EXL3I_DN_OFFSET = 5,
       EXL3I_DN_RECORD_ODD = 6, EXL3I_DN_SUH_ODD = 7, EXL3I_DN_SVH_ODD = 8, EXL3I_DN_Y = 9, EXL3I_DN_N_OPD = 10 };

typedef struct Exl3iMoePos {
    int x, sorted, offset, y, n_opd;
    int plane[2][EXL3I_MP_N];   /* [class][plane] -> operand, -1 for a plane the op has not */
} Exl3iMoePos;

static inline const Exl3iMoePos* exl3i_moe_positions(int op) {
    static const Exl3iMoePos gu = { EXL3I_GU_A, EXL3I_GU_SORTED, EXL3I_GU_OFFSET, EXL3I_GU_H, EXL3I_GU_N_OPD,
        { { EXL3I_GU_RECORD, EXL3I_GU_SUH, EXL3I_GU_SUH1, EXL3I_GU_SVH, EXL3I_GU_DN_SUH },
          { EXL3I_GU_RECORD_ODD, EXL3I_GU_SUH_ODD, EXL3I_GU_SUH1_ODD, EXL3I_GU_SVH_ODD, EXL3I_GU_DN_SUH_ODD } } };
    static const Exl3iMoePos dn = { EXL3I_DN_H, EXL3I_DN_SORTED, EXL3I_DN_OFFSET, EXL3I_DN_Y, EXL3I_DN_N_OPD,
        { { EXL3I_DN_RECORD, EXL3I_DN_SUH, -1, EXL3I_DN_SVH, -1 },
          { EXL3I_DN_RECORD_ODD, EXL3I_DN_SUH_ODD, -1, EXL3I_DN_SVH_ODD, -1 } } };
    return op == EXL3I_MOE_GATE_UP ? &gu : op == EXL3I_MOE_DOWN ? &dn : 0;
}

/* The plane (EXL3I_MP_*) and class of operand `operand` of op, or -1 when it is not a table. */
static inline int exl3i_moe_plane_of(int op, int operand, int* cls) {
    const Exl3iMoePos* at = exl3i_moe_positions(op);
    int c, p;
    if (!at) return -1;
    for (c = 0; c < 2; ++c)
        for (p = 0; p < EXL3I_MP_N; ++p)
            if (at->plane[c][p] == operand) {
                if (cls) *cls = c;
                return p;
            }
    return -1;
}
/* The encoding role a plane's table entries carry (dn_suh: DOWN's suh, a view of the down weight). */
static inline const char* exl3i_moe_role(int plane) {
    static const char* const r[EXL3I_MP_N] = { "record", "suh", "suh.1", "svh", "suh" };
    return plane >= 0 && plane < EXL3I_MP_N ? r[plane] : 0;
}

static inline int exl3i_moe_schema_count(void) { return 2; }

static inline const RadOpSchema* exl3i_moe_schema_at(int i) {
    static const RadParamSpec p_op[] = {
        { "M",        RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "N",        RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "K",        RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "n_expert", RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "top_k",    RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "rate",     RAD_P_STR, RAD_REQUIRED, RAD_PROLE_NONE },
        { "codebook", RAD_P_STR, RAD_REQUIRED, RAD_PROLE_NONE },
        { "h_rot",    RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "act",      RAD_P_STR, RAD_OPTIONAL, RAD_PROLE_NONE },
        { "N_odd",    RAD_P_INT, RAD_OPTIONAL, RAD_PROLE_NONE },
        { "K_odd",    RAD_P_INT, RAD_OPTIONAL, RAD_PROLE_NONE },
        { "glu",      RAD_P_STR, RAD_OPTIONAL, RAD_PROLE_NONE },
        { "limit",    RAD_P_F64, RAD_OPTIONAL, RAD_PROLE_NONE },
    };
    static const RadOperandSpec gu_opd[EXL3I_GU_N_OPD] = {
        { "a",             RAD_OPD_IN,   0 },
        { "record",        RAD_OPD_WTAB, 0 },
        { "suh",           RAD_OPD_WTAB, 0 },
        { "suh1",          RAD_OPD_WTAB, 0 },
        { "svh",           RAD_OPD_WTAB, 0 },
        { "dn_suh",        RAD_OPD_WTAB, 1 },
        { "sorted_tok",    RAD_OPD_IN,   0 },
        { "expert_offset", RAD_OPD_IN,   0 },
        { "record_odd",    RAD_OPD_WTAB, 1 },
        { "suh_odd",       RAD_OPD_WTAB, 1 },
        { "suh1_odd",      RAD_OPD_WTAB, 1 },
        { "svh_odd",       RAD_OPD_WTAB, 1 },
        { "dn_suh_odd",    RAD_OPD_WTAB, 1 },
        { "h",             RAD_OPD_OUT,  0 },
    };
    static const RadOperandSpec dn_opd[EXL3I_DN_N_OPD] = {
        { "h",             RAD_OPD_IN,   0 },
        { "record",        RAD_OPD_WTAB, 0 },
        { "suh",           RAD_OPD_WTAB, 0 },
        { "svh",           RAD_OPD_WTAB, 0 },
        { "sorted_tok",    RAD_OPD_IN,   0 },
        { "expert_offset", RAD_OPD_IN,   0 },
        { "record_odd",    RAD_OPD_WTAB, 1 },
        { "suh_odd",       RAD_OPD_WTAB, 1 },
        { "svh_odd",       RAD_OPD_WTAB, 1 },
        { "y",             RAD_OPD_OUT,  0 },
    };
    static const RadOpSchema s[2] = {
        { EXL3I_OP_MOE_GU, p_op, (int)(sizeof p_op / sizeof p_op[0]), gu_opd, EXL3I_GU_N_OPD,
          "EXL3-V3 routed experts, gate/up: per sorted row of expert e (token sorted_tok / top_k), a x suh_e / suh.1_e "
          "rotated, times the expert's stacked exl3i weight (any rate, the format's codebook), rotated back x svh_e, "
          "h = f16(silu(gate) * up), or gelu_tanh(gate) with glu, both clipped to limit with limit > 0; with h_rot = 1 "
          "rotated again by down's suh (dn_suh). Rows no expert owns and dropped slots are zero. include/exl3i_moe_abi.h." },
        { EXL3I_OP_MOE_DN, p_op, (int)(sizeof p_op / sizeof p_op[0]), dn_opd, EXL3I_DN_N_OPD,
          "EXL3-V3 routed experts, down: per sorted row of expert e, h x suh_e rotated (as given with h_rot = 1), times "
          "the expert's exl3i weight, rotated back x svh_e, bf16. Rows no expert owns and dropped slots are zero. "
          "include/exl3i_moe_abi.h." },
    };
    return i >= 0 && i < 2 ? &s[i] : 0;
}

typedef struct Exl3iMoeGeom {
    int     op;                 /* EXL3I_MOE_GATE_UP / _DOWN */
    int64_t M, N, K;            /* the weight's [rows, cols] (gate_up: N = 2 W) */
    int64_t n_expert, top_k;
    int64_t y_cols;             /* the output's width: gate_up N / 2, down N */
    int     m, cb, h_rot;
    int     glu;                /* gate_up's activation: 0 silu, 1 gelu_tanh */
    float   limit;              /* gate_up's clip of the gated product (step 4): 0 none, else as swiglu_clamped */
} Exl3iMoeGeom;

/* RAD_OK, or: RAD_E_SCHEMA a required parameter absent; RAD_E_DTYPE a rate, codebook, act or
 * glu this interface does not serve; RAD_E_INVAL h_rot not 0 or 1, glu or limit on down, a limit
 * that is not positive, finite and inside f32; RAD_E_SHAPE
 * K or the output width not a positive multiple of 128, n_expert or top_k < 1, M < 1, or N, K,
 * n_expert, top_k or y_cols past int32 (moe.c writes them into int32 launch fields);
 * RAD_E_UNSUPPORTED N_odd / K_odd that differ from N / K. Every implementation parses through
 * this. */
static inline int exl3i_moe_geom_parse(int op, const RadParam* p, int n_p, Exl3iMoeGeom* g) {
    static const char* const req[] = { "M", "N", "K", "n_expert", "top_k", "rate", "codebook", "h_rot" };
    const char* rt = rad_param_gets(p, n_p, "rate", 0);
    const char* cb = rad_param_gets(p, n_p, "codebook", 0);
    const char* ac = rad_param_gets(p, n_p, "act", 0);
    const char* gl = rad_param_gets(p, n_p, "glu", 0);
    const double lm = rad_param_getf(p, n_p, "limit", 0.0);
    int c;
    memset(g, 0, sizeof *g);
    if (op != EXL3I_MOE_GATE_UP && op != EXL3I_MOE_DOWN) return RAD_E_INVAL;
    for (c = 0; c < (int)(sizeof req / sizeof req[0]); ++c)
        if (!rad_param_find(p, n_p, req[c])) return RAD_E_SCHEMA;
    if (!rt || !cb) return RAD_E_SCHEMA;
    g->op = op;
    g->m = exl3i_rate_parse(rt);
    g->cb = exl3i_codebook_from_name(cb);
    if (g->m < 0 || g->cb < 0) return RAD_E_DTYPE;
    if (ac && strcmp(ac, "f16") != 0) return RAD_E_DTYPE;
    if (gl) {   /* down has no activation: a glu there is a mistake, not a no-op */
        if (op != EXL3I_MOE_GATE_UP) return RAD_E_INVAL;
        if (strcmp(gl, "gelu_tanh") == 0) g->glu = 1;
        else if (strcmp(gl, "silu") != 0) return RAD_E_DTYPE;
    }
    if (lm != 0.0) {   /* down has no gated product: a limit there is a mistake, not a no-op */
        if (op != EXL3I_MOE_GATE_UP) return RAD_E_INVAL;
        /* positive, finite and inside f32: one test, so a NaN fails it too */
        if (!(lm > 0.0 && lm <= 3.4028234663852886e+38)) return RAD_E_INVAL;
        g->limit = (float)lm;
    }
    g->N = rad_param_geti(p, n_p, "N", 0);
    g->K = rad_param_geti(p, n_p, "K", 0);
    g->n_expert = rad_param_geti(p, n_p, "n_expert", 0);
    g->top_k = rad_param_geti(p, n_p, "top_k", 0);
    g->h_rot = (int)rad_param_geti(p, n_p, "h_rot", -1);
    if (g->h_rot != 0 && g->h_rot != 1) return RAD_E_INVAL;
    g->y_cols = op == EXL3I_MOE_GATE_UP ? g->N / 2 : g->N;
    if (g->K < 128 || g->K % 128 || g->N < 128 || g->y_cols % 128 || g->n_expert < 1 || g->top_k < 1) return RAD_E_SHAPE;
    if (g->N > 0x7FFFFFFF || g->K > 0x7FFFFFFF || g->n_expert > 0x7FFFFFFF || g->top_k > 0x7FFFFFFF ||
        g->y_cols > 0x7FFFFFFF) return RAD_E_SHAPE;   /* the launch block's fields are int32: refuse, never narrow */
    if (rad_param_geti(p, n_p, "N_odd", g->N) != g->N || rad_param_geti(p, n_p, "K_odd", g->K) != g->K)
        return RAD_E_UNSUPPORTED;
    g->M = rad_param_getdim(p, n_p, "M", 0);
    if (g->M < 1) return RAD_E_SHAPE;
    return RAD_OK;
}

/* Entries class c's tables hold with n_class classes. */
static inline int64_t exl3i_moe_class_entries(int64_t n_expert, int n_class, int c) {
    return (n_expert - c + n_class - 1) / n_class;
}

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* EXL3I_MOE_ABI_H */
