/* emu_backend.h -- backend selector for emulator tests shared by r4d_emu and halo_emu.
 *
 * Compile with -DRAD_EMU_BACKEND_HALO for libhalo, or without it for libr4d. */
#pragma once

#if defined(RAD_EMU_BACKEND_HALO)
#  include "halo_plugin.h"
#  define EMU_SYM(name)     halo_##name
#  define EMU_RAD(name)     halo_rad_##name
#  define EMU_BACKEND_NAME  "halo"
#else
#  include "r4d_plugin.h"
#  define EMU_SYM(name)     r4d_##name
#  define EMU_RAD(name)     r4d_rad_##name
#  define EMU_BACKEND_NAME  "r4d"
#endif
