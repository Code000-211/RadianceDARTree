/* halo_shapes.cpp -- libhalo RadShapeFn hooks.
 * Shared host implementation lives in kernelcommon/rad_gpu_shapes.h. */

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "halo_plugin.h"
#include "rad_sample.h"

#define RAD_SHAPES_PFX    halo
#define RAD_SHAPES_UPFX   HALO
#define RAD_SHAPES_IS_R4D 0

#include "rad_gpu_shapes.h"
