/* Shared biased GEMM linear helper for Wan's conditioning and denoiser blocks. */
#pragma once

#include <arch/rad_arch.h>

#include <initializer_list>

namespace wan {

struct Linear {
    rad_weight w = 0, b = 0;
    rad_op op = 0;
};

inline int declare_linear(RadBuilder* b, rad::arch::Names& names, const char* name,
                          std::initializer_list<const char*> sources, RadWeightGroup group,
                          int access, const char* type, int64_t n_in, int64_t n_out,
                          int64_t m_lo, int64_t m_hi, rad_buf input, rad_buf output,
                          Linear& linear, const char* act = nullptr) {
    using namespace rad::arch;
    const char* weight_name = names.ckpt("%s.weight", name);
    const char* bias_name = names.ckpt("%s.bias", name);
    const int mode = sources.size() > 1 ? RAD_MAP_CONCAT : RAD_MAP_COPY;
    RadNameMap weight = map_base(weight_name, mode), bias = map_base(bias_name, mode);
    for (const char* source : sources) {
        weight.src[weight.n_src++] = names.ckpt("%s.weight", source);
        bias.src[bias.n_src++] = names.ckpt("%s.bias", source);
    }
    RAD_ARCH_TRY(rad_decl_name_map(b, &weight));
    RAD_ARCH_TRY(rad_decl_name_map(b, &bias));
    const uint32_t dtype = rad_dtype_parse(type);
    linear.w = decl_w(b, weight_name, dtype, {n_out, n_in}, access, RAD_SHARD_NONE, group);
    linear.b = decl_w(b, bias_name, dtype, {n_out}, access, RAD_SHARD_NONE, group);
    if (!linear.w || !linear.b) return RAD_E_INVAL;
    const RadParam params[] = {
        RAD_RANGE("M", m_lo, m_hi), RAD_INT("N", n_out), RAD_INT("K", n_in),
        RAD_STR("dtype", type), RAD_STR("act", act ? act : "none")
    };
    const rad_weight weights[] = {linear.w, linear.b};
    linear.op = rw(b, rad_decl_op(b, "gemm_nt_bias", params, act ? 5 : 4, weights, 2),
                   {input}, {output});
    return linear.op ? RAD_OK : RAD_E_NOKERNEL;
}

inline void issue_linear(RadCtx* c, const Linear& linear, int64_t rows, RadOperand x, RadOperand y) {
    RAD_ISSUE_N(c, linear.op, rows, x, RAD_W(linear.w), RAD_W(linear.b), RAD_NONE, y);
}

}  // namespace wan
