/* lfm3_bf16 -- LiquidAI's LFM3, bf16 activations over bf16 or int8 (IQ8R) linears, one rank. */
#define LFM_VER 3
#define LFM_NS  lfm3_bf16
#include "../lfm2_bf16/lfm_body.h"
#undef LFM_VER
#undef LFM_NS
