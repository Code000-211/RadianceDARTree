// exl3i_moe_mad.hip -- exl3i's routed-expert GEMMs, codebook mad (every rate): exl3i_moe.hip.h instantiated once. A
// codebook is one such file: its rate policies (exl3i_rate.hip.h) and this export (README "The codebook hook").
#include "exl3i_moe.hip.h"

extern "C" int exl3i_launch_moe_mad(const Exl3iMoe* a, void* stream) {
  return exl3i_moe_launch_cb<EXL3I_DEV_CB_MAD>(a, stream);
}
