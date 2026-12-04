/* Ported from libhalo/halo_launch.h, verbatim but for the halo_ -> r3dh_ rename, so libr3d builds and loads
 * on its own. libhalo's paged decode is libr4d's ported to the gfx11 wave matrix and checked
 * against libref on gfx1151 (rad-kbench); it compiles for gfx11-generic unchanged. */
/* Derived from libr4d/r4d_launch.h by the libhalo rename transform (2026-10-26);
 * see libhalo/README.md. Op schemas, row names and stored weight layouts are
 * shared with libr4d by design. Everything else in this file is libhalo's own
 * and diverges as it is measured on gfx1151. */
/* r3dh_launch.h -- the kernel-launch spelling for the libhalo units tests/r3dh_emu runs on the host:
 * the windowed paged attention, pair_argmax, the sandwich-norm joins, expert_scale and the QSA
 * block selection.
 *
 * R3DH_KNAME wraps a template kernel name containing commas, as HIP_KERNEL_NAME does for
 * hipLaunchKernelGGL. A test may define R3DH_KLAUNCH to drive the same sources through a host SIMT
 * emulator; a build does not, and gets the triple-chevron launch, which the engine services via
 * hipLaunchKernel on its own queues (docs/PLUGIN.md §5).
 *
 * R3DH_DYN_LDS declares a kernel's dynamic LDS, sized by the launch: `extern __shared__` in a
 * build. The emulator has no such storage class and defines its own. */
#ifndef R3DH_LAUNCH_H
#define R3DH_LAUNCH_H
#define R3DH_KNAME(...) __VA_ARGS__
#ifndef R3DH_KLAUNCH
#define R3DH_KLAUNCH(kernel, grid, block, stream, ...) kernel<<<grid, block, 0, stream>>>(__VA_ARGS__)
#endif
#ifndef R3DH_DYN_LDS
#define R3DH_DYN_LDS(type, name) extern __shared__ type name[]
#endif
#endif
