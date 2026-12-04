/* r4d_ar_entry.hip -- libr4d all-reduce host shims and init/fini.
 * Shared host implementation lives in kernelcommon/rad_ar_entry.h. */

#include "r4d_args.h"
#include "r4d_ar_gather_admit.h"
#include "r4d.h"
#include "r4d_ar_shards.h"
#include "r4d_ar_links.h"
#include "r4d_chain.h"

#define RAD_AR_PFX      r4d
#define RAD_AR_UPFX     R4D
#define RAD_AR_TAG      "r4d"
#define RAD_AR_LINK_T   R4DArLink
#define RAD_AR_AR8SET_T R4DAr8Settings
#define RAD_AR_CFG_T    R4dArCfg
#define RAD_AR_EXTENDED 1

#include "rad_ar_entry.h"
