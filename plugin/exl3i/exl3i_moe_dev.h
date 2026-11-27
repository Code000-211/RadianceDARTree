/* exl3i_moe_dev.h -- what the routed-expert ops' host side (moe.c) hands their device side (exl3i_moe.hip.h): the GEMM's
 * argument block (exl3i_dev.h: the class records are the expert TABLES here) and the unit table. By value (< 512 B). */
#ifndef EXL3I_MOE_DEV_H
#define EXL3I_MOE_DEV_H

#include "exl3i_dev.h"

#ifdef __cplusplus
extern "C" {
#endif

/* A UNIT is one workgroup row of the GEMM grid: up to `rw` consecutive sorted rows of one expert's run. The units kernel
 * writes the table from expert_offset at the start of every launch: units[0] the count, unit u at units[4 + 4 u] =
 * { expert, first row, end row, 0 }. */
#define EXL3I_MOE_UNIT_HEAD 4
static inline int64_t exl3i_moe_max_units(int64_t T, int64_t n_expert, int64_t rw) {
    const int64_t u = (T + rw - 1) / rw + n_expert;
    return u < T ? u : T;
}
static inline int64_t exl3i_moe_unit_bytes(int64_t T, int64_t n_expert, int64_t rw) {
    return ((EXL3I_MOE_UNIT_HEAD + 4 * exl3i_moe_max_units(T, n_expert, rw)) * 4 + 255) / 256 * 256;
}
/* rows a unit: the decode form (one 16-row tile a workgroup, rows rotated in the workgroup) up to EXL3I_MOE_DEC_TOK
 * tokens a pass -- a run is at most the pass's tokens --, the prefill form (EXL3I_MOE_MT tiles, a prep dispatch) past it */
#define EXL3I_MOE_DEC_TOK 16
#define EXL3I_MOE_MT 4
static inline int exl3i_moe_rw(int64_t T, int64_t top_k) {
    return (T + top_k - 1) / top_k <= EXL3I_MOE_DEC_TOK ? 16 : 16 * EXL3I_MOE_MT;
}

typedef struct Exl3iMoe {
    Exl3iGemm q;         /* g.cls[c]: class c's tables (codes = the records, tiles k-major); g.xr the rotated rows */
    int32_t*  units;     /* the unit table (scratch) */
    int32_t   gate_up;   /* 1 gate_up (two matrices a workgroup, h out), 0 down */
    int32_t   rw;        /* rows a unit: 16 (decode form) or 16 EXL3I_MOE_MT (prefill form) */
    int32_t   max_units; /* grid.y */
    int32_t   rot;       /* the op rotates its input (0: down with h_rot = 1, xr is h itself) */
} Exl3iMoe;

/* The launch (mad, the one codebook; exl3i_moe_mad.hip): the units kernel, the prep kernel (prefill form), the GEMM.
 * RAD_OK or a negative RAD_E_*; never allocates or synchronises. */
int exl3i_launch_moe_mad(const Exl3iMoe* a, void* stream);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* EXL3I_MOE_DEV_H */
