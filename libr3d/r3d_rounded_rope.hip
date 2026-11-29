/* The rounded BF16 NeoX rotation is shared with RDNA4. */
#include "r3d_codecs.h"
#include "../libr4d/r4d_rounded_rope.h"

extern "C" int r3d_ministral_init(const RadParam* p, int n, int, int, void** out) {
    return rounded_rope::rotary_init(p, n, out, false, rad_param_getf(p, n, "theta", 0));
}

extern "C" void r3d_ministral_fini(void* p) {
    delete static_cast<rounded_rope::RotaryFrequency*>(p);
}

extern "C" int64_t r3d_ministral_scratch(const RadArgs*) {
    return sizeof(int);
}

extern "C" int r3d_rad_ministral_rope(const RadArgs* a, RadStream stream) {
    return rounded_rope::rotary(a, stream, false, rad_args_getf_or(a, "theta", 0));
}
