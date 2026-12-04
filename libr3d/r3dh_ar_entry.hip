/* r3dh_ar_entry.hip -- libr3d (gfx1151/r3dh) all-reduce host shims and init/fini.
 * Shared host implementation lives in kernelcommon/rad_ar_entry.h. */

#include "r3dh_args.h"
#include "r3dh.h"
#include "r3dh_ar_shards.h"
#include "r3dh_ar_links.h"

#define RAD_AR_PFX      r3dh
#define RAD_AR_UPFX     R3DH
#define RAD_AR_TAG      "halo"
#define RAD_AR_LINK_T   HaloArLink
#define RAD_AR_AR8SET_T HaloAr8Settings
#define RAD_AR_CFG_T    HaloArCfg
#define RAD_AR_EXTENDED 0

#include "rad_ar_entry.h"
