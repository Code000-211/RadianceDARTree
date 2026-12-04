/* halo_fp8_layout.cpp -- libhalo FP8 / I8 / HC weight layout hooks.
 * Shared host implementation lives in kernelcommon/rad_gpu_fp8_layout.h. */

#include "halo_plugin.h"
#include "halo_fp8_frag.h"
#include "halo_fp8_lm.h"
#include "halo_hc_fp8.h"
#include "halo_enc.h"

#define RAD_FP8L_PFX    halo
#define RAD_FP8L_UPFX   HALO
#define RAD_FP8L_IS_R4D 0

#include "rad_gpu_fp8_layout.h"
