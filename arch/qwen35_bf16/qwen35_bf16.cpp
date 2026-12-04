/* qwen35_bf16 -- Qwen3.5 / 3.6 / 3.8 dense, bf16 weights and bf16 activations.
 *
 * Built from arch/qwen35_fp8/qwen35_fp8.cpp with QWEN35_BF16=1 so every Qwen3.5/3.6/3.8 variant
 * (bf16, fp8, w8a8, moe) shares one source body. */
#define QWEN35_BF16    1
#define QWEN35_NS      qwen35_bf16
#define QWEN35_ARCH_ID "qwen35"
#include "../qwen35_fp8/qwen35_fp8.cpp"
#undef QWEN35_BF16
#undef QWEN35_NS
#undef QWEN35_ARCH_ID
