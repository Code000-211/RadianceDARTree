/* exl3i_moe_schema_test.cpp -- the moe_exl3_gate_up / moe_exl3_down schemas exl3i declares (plugin/exl3import/include/
 * exl3i_moe_abi.h) against the stock exl3 schemas of exl3/include/exl3_abi.h, slot for slot, as the engine's loader
 * compares them (core/plugin/loader.cpp, schema_same): the parameter keys, types, requiredness and roles, and the
 * operands' count, roles and optionality. A disagreement refuses the second library to load, so both libraries die
 * together with the model behind them (the card gate's S1); this catches the regression here, in milliseconds, with
 * no card. In-tree only: the stock ABI header is part of the tree. */
#include "exl3i_moe_abi.h"
#include "exl3_abi.h"   /* the stock: exl3/include/exl3_abi.h */

#include <cstdio>
#include <cstring>

static int fails = 0;

static void agree(const RadOpSchema& a, const RadOpSchema& b, const char* op) {
    if (a.n_params != b.n_params) {
        std::printf("FAIL %s: %d parameters vs %d\n", op, a.n_params, b.n_params);
        ++fails;
        return;
    }
    for (int i = 0; i < a.n_params; ++i) {
        const RadParamSpec& x = a.params[i], &y = b.params[i];
        if (std::strcmp(x.key, y.key) != 0 || x.type != y.type || x.required != y.required || x.role != y.role) {
            std::printf("FAIL %s: parameter %d is '%s' vs '%s' (type %d vs %d, required %d vs %d, role %d vs %d)\n", op,
                        i, x.key, y.key, x.type, y.type, x.required, y.required, x.role, y.role);
            ++fails;
        }
    }
    if (a.n_operands != b.n_operands) {
        std::printf("FAIL %s: %d operands vs %d\n", op, a.n_operands, b.n_operands);
        ++fails;
        return;
    }
    for (int i = 0; i < a.n_operands; ++i) {
        if (a.operands[i].role != b.operands[i].role || a.operands[i].optional != b.operands[i].optional) {
            std::printf("FAIL %s: operand %d ('%s' / '%s') has role %d vs %d, optional %d vs %d\n", op, i,
                        a.operands[i].name, b.operands[i].name, a.operands[i].role, b.operands[i].role,
                        a.operands[i].optional, b.operands[i].optional);
            ++fails;
        }
    }
}

int main() {
    if (exl3i_moe_schema_count() != 2) {
        std::printf("FAIL: exl3i declares %d moe ops, want 2\n", exl3i_moe_schema_count());
        return 1;
    }
    const RadOpSchema* g = exl3i_moe_schema_at(0), *d = exl3i_moe_schema_at(1);
    if (!g || !d || std::strcmp(g->op, "moe_exl3_gate_up") != 0 || std::strcmp(d->op, "moe_exl3_down") != 0) {
        std::printf("FAIL: the op names are not the stock ones\n");
        return 1;
    }
    if (g->n_params != 15 || std::strcmp(g->params[14].key, "glu") != 0) {
        std::printf("FAIL: gate_up slot 14 is not optional glu\n");
        return 1;
    }
    /* stock exl3_schema_at: s[0] = moe_exl3_gate_up, s[1] = moe_exl3_down */
    agree(*g, *exl3_schema_at(0), "moe_exl3_gate_up");
    agree(*d, *exl3_schema_at(1), "moe_exl3_down");
    std::printf(fails ? "FAIL (%d)\n" : "PASS\n", fails);
    return fails ? 1 : 0;
}
