/* exl3i_moe.h -- what the routed-expert ops' host files share (moe.c: the device rows' host side; moe_ref.c: the host
 * reference). The ops: include/exl3i_moe_abi.h. */
#ifndef EXL3I_MOE_H
#define EXL3I_MOE_H

#include "exl3i.h"
#include "exl3i_moe_abi.h"

#if EXL3I_MOE_IFACE_VERSION != 3
#error "exl3i's routed-expert rows are written against EXL3I_MOE_IFACE_VERSION 3 (include/exl3i_moe_abi.h)"
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* the host reference (moe_ref.c): op = EXL3I_MOE_GATE_UP / _DOWN; tables in the container's form */
int exl3i_moe_ref_launch(const RadArgs* a, int op);
int exl3i_moe_ref_gate_up(const RadArgs* a, RadStream s);
int exl3i_moe_ref_down(const RadArgs* a, RadStream s);

/* the device rows (moe.c) */
int     exl3i_moe_gu_launch(const RadArgs* a, RadStream s);
int     exl3i_moe_dn_launch(const RadArgs* a, RadStream s);
int64_t exl3i_moe_gu_scratch(const RadArgs* a);
int64_t exl3i_moe_dn_scratch(const RadArgs* a);
int     exl3i_moe_gu_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int     exl3i_moe_dn_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
#define EXL3I_MOE_HOOKS(tag)                                                                                            \
    int exl3i_moe_##tag##_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,       \
                                 const RadTensor* planes, int n_planes, RadLayout* out);                               \
    int exl3i_moe_##tag##_relayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,     \
                                   const RadTensor* planes, int n_planes, void* dst, int64_t dst_bytes);               \
    int exl3i_moe_##tag##_unrelayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,   \
                                     const void* src, int64_t src_bytes, const RadTensor* planes, int n_planes);
EXL3I_MOE_HOOKS(gu)
EXL3I_MOE_HOOKS(dn)
#undef EXL3I_MOE_HOOKS

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* EXL3I_MOE_H */
