/* qwen35moe_exl3.cpp -- the routed translation unit of this plugin.
 *
 * One source builds two translation units, the engine's own way (arch/qwen35moe_fp8/ to
 * arch/qwen35_fp8/): the (arch_id, quant) pair is the selection key, matched exactly with no
 * fallback, and one .so cannot claim both ids -- so the routed build of qwen35_exl3.cpp is this
 * unit, with its own ids, everything else carried by the macros the source reads. It serves
 * Ornith-1.5-35B-A3B and the family: arch qwen35moe, the routed feed-forward the MoE block of
 * this branch's core, vendored (rad_block_moe_q_exl3.h, MoeQEXL3), reads at expert_exl3i, format 15 -- the two ops
 * moe_exl3_gate_up / moe_exl3_down, the routed experts whole on their rank, the shared expert
 * the block's own dense arm over plain bf16 weights. It serves TP1/2 with the experts whole
 * on their rank (the router replicated), the container's MTP head with its own routed leg and
 * the stock vision tower when the container carries one; a DFlash2 drafter container is
 * refused (the trunk only), the plain softmax router over the model's experts. */
#define QWEN35_EXL3_MOE 1
#define QWEN35_EXL3_NS qwen35moe_exl3
#define QWEN35_EXL3_PLUGIN_NAME "qwen35moe_exl3"
#define QWEN35_EXL3_ARCH_ID "qwen35moe"
#define QWEN35_EXL3_DESC "Qwen3.5 routed (Ornith, qwen35moe) architecture plugin with EXL3 block code"
#include "qwen35_exl3.cpp"
