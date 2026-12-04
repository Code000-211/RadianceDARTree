/* r3d_fuse.cpp -- libr3d RadFuseFn hooks (collective fusions).
 * Shared host implementation lives in kernelcommon/rad_gpu_fuse.h. */

#include "r3d_plugin.h"

#define RAD_FUSE_PFX     r3d
#define RAD_FUSE_UPFX    R3D
#define RAD_FUSE_IS_R4D  0
#define RAD_FUSE_AR_ONLY 1

#include "rad_gpu_fuse.h"
