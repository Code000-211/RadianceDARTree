/* qwen35_fp8_plugin.cpp -- multi-claim wrapper compiling Qwen3.5/3.6/3.8 dense & MoE
 * (fp8_e4m3 and w8a8_fwht128) into a single qwen35_fp8.so plugin. */
#define RAD_ARCH_NO_EXPORTS

#include "qwen35_fp8.cpp"

#undef QWEN35_MOE
#undef QWEN35_W8A8
#undef QWEN35_NS
#undef QWEN35_ARCH_ID
#define QWEN35_MOE     1
#define QWEN35_NS      qwen35moe_fp8
#define QWEN35_ARCH_ID "qwen35moe"
#include "qwen35_fp8.cpp"

#undef QWEN35_MOE
#undef QWEN35_W8A8
#undef QWEN35_NS
#undef QWEN35_ARCH_ID
#define QWEN35_W8A8    1
#define QWEN35_NS      qwen35_w8a8
#define QWEN35_ARCH_ID "qwen35"
#include "qwen35_fp8.cpp"

#undef QWEN35_MOE
#undef QWEN35_W8A8
#undef QWEN35_NS
#undef QWEN35_ARCH_ID
#define QWEN35_MOE     1
#define QWEN35_W8A8    1
#define QWEN35_NS      qwen35moe_w8a8
#define QWEN35_ARCH_ID "qwen35moe"
#include "qwen35_fp8.cpp"

#undef RAD_ARCH_NO_EXPORTS

namespace qwen35_dispatch {

static int g_variant[rad::arch::MAX_SLOTS];

static int pick(const RadModelMeta* m) {
    const bool moe  = m && m->arch_id && std::strcmp(m->arch_id, "qwen35moe") == 0;
    const bool w8a8 = m && m->quant   && std::strcmp(m->quant,   "w8a8_fwht128") == 0;
    return (moe ? 1 : 0) | (w8a8 ? 2 : 0);
}

static int declare(RadBuilder* b, const RadModelMeta* m, const RadBuildCtx* c) {
    const int slot = rad_build_slot(c);
    if (slot < 0 || slot >= rad::arch::MAX_SLOTS) return RAD_E_INVAL;
    const int v = pick(m);
    g_variant[slot] = v;
    switch (v) {
    case 0: return qwen35_fp8::declare(b, m, c);
    case 1: return qwen35moe_fp8::declare(b, m, c);
    case 2: return qwen35_w8a8::declare(b, m, c);
    case 3: return qwen35moe_w8a8::declare(b, m, c);
    }
    return RAD_E_INVAL;
}

static void step(RadCtx* c, const RadBatch* batch) {
    switch (g_variant[rad_slot(c)]) {
    case 0: qwen35_fp8::step(c, batch); return;
    case 1: qwen35moe_fp8::step(c, batch); return;
    case 2: qwen35_w8a8::step(c, batch); return;
    case 3: qwen35moe_w8a8::step(c, batch); return;
    }
}

static int probe(const RadModelMeta* m, RadArchProbe* out) {
    switch (pick(m)) {
    case 0: return qwen35_fp8::probe(m, out);
    case 1: return qwen35moe_fp8::probe(m, out);
    case 2: return qwen35_w8a8::probe(m, out);
    case 3: return qwen35moe_w8a8::probe(m, out);
    }
    return RAD_E_INVAL;
}

}  /* namespace qwen35_dispatch */

RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PROBE(qwen35_dispatch)
RAD_ARCH_PLUGIN_CLAIMS_NAMED(qwen35_dispatch, "qwen35_fp8", "0.1.0",
    "Qwen3.5 / 3.6 / 3.8 dense and MoE, block-scaled fp8 and rotated int8 (w8a8_fwht128)",
    { "qwen35",    "fp8_e4m3",     0,                         0 },
    { "qwen35moe", "fp8_e4m3",     0,                         0 },
    { "qwen35",    "w8a8_fwht128", RAD_ARCH_CLAIM_NO_IMPORTS, 0 },
    { "qwen35moe", "w8a8_fwht128", RAD_ARCH_CLAIM_NO_IMPORTS, 0 })
