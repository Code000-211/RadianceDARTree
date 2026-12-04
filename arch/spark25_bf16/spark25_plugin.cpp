/* spark25_plugin.cpp -- multi-claim wrapper compiling spark25_bf16 and spark25_w8a8 into one
 * spark25_bf16.so plugin. */
#define RAD_ARCH_NO_EXPORTS 1
#include "spark25_bf16.cpp"
#define SPARK25_W8A8 1
#include "spark25_bf16.cpp"
#undef SPARK25_W8A8
#undef RAD_ARCH_NO_EXPORTS

namespace spark25_dispatch {

static bool g_w8a8[rad::arch::MAX_SLOTS];

static bool is_w8a8(const RadModelMeta* m) {
    return m && m->quant && std::strcmp(m->quant, "w8a8_fwht128") == 0;
}

static int declare(RadBuilder* b, const RadModelMeta* m, const RadBuildCtx* c) {
    const int slot = rad_build_slot(c);
    if (slot < 0 || slot >= rad::arch::MAX_SLOTS) return RAD_E_INVAL;
    const bool w8 = is_w8a8(m);
    g_w8a8[slot] = w8;
    return w8 ? spark25_w8a8::declare(b, m, c) : spark25_bf16::declare(b, m, c);
}

static void step(RadCtx* c, const RadBatch* batch) {
    if (g_w8a8[rad_slot(c)]) spark25_w8a8::step(c, batch);
    else spark25_bf16::step(c, batch);
}

static int probe(const RadModelMeta* m, RadArchProbe* out) {
    return is_w8a8(m) ? spark25_w8a8::probe(m, out) : spark25_bf16::probe(m, out);
}

static const RadChatFormat* chat_format(const RadModelMeta*) {
    return spark25_bf16::spark_chat_format();
}

}  /* namespace spark25_dispatch */

RAD_ARCH_PROBE(spark25_dispatch)
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_CHAT_FORMAT(spark25_dispatch)
RAD_ARCH_PLUGIN_CLAIMS_NAMED(spark25_dispatch, "spark25_bf16", "0.1.0",
    "Spark X2.6 (bf16 and rotated int8 w8a8_fwht128 trunks)",
    { "spark25", "",             0, 0 },
    { "spark25", "w8a8_fwht128", 0, 0 })
#ifdef SPARK25_HAVE_PREFILL_SPLIT
extern "C" uint64_t rad_arch_pass_key(RadCtx* c, const RadBatch* batch,
                                      const int32_t* used_max_h) {
    return spark25_dispatch::g_w8a8[rad_slot(c)]
        ? spark25_w8a8::pass_key(c, batch, used_max_h)
        : spark25_bf16::pass_key(c, batch, used_max_h);
}
#endif
