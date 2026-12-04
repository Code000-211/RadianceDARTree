/* Wan's padded prompt projection into the denoiser's cross-attention width. */
#pragma once

#include "wan_linear.h"
#include "wan_umt5.h"

namespace wan {

struct TextConditioning {
    static constexpr int64_t prompt_rows = rad_umt5::max_tokens;
    static constexpr int64_t width = 3072;

    int declare(RadBuilder* b, rad::arch::Names& names, int lanes) {
        using namespace rad::arch;
        if (lanes < 1) return RAD_E_SHAPE;
        lane_count = lanes;
        RAD_ARCH_TRY(encoder.declare(b, names));

        padded = decl_b(b, names.f("text.padded"), RAD_BF16, {2 * prompt_rows, Umt5Encoder::width});
        hidden = decl_b(b, names.f("text.hidden"), RAD_BF16, {2 * prompt_rows, width});
        projected = decl_b(b, names.f("text.projected"), RAD_BF16,
                           {2 * prompt_rows * lanes, width}, RAD_BUF_PERSIST);
        if (!padded || !hidden || !projected) return RAD_E_INVAL;

        zero = rw(b, RAD_OP(b, "fill",
                             RAD_PARAMS(RAD_RANGE("M", prompt_rows, 2 * prompt_rows),
                                        RAD_INT("n", Umt5Encoder::width), RAD_STR("dtype", "bf16"),
                                        RAD_F64("value", 0.0)), RAD_NOWEIGHTS), {}, {padded});
        copy = rw(b, RAD_OP(b, "cast",
                             RAD_PARAMS(RAD_RANGE("M", 1, prompt_rows), RAD_INT("n", Umt5Encoder::width),
                                        RAD_STR("from", "bf16"), RAD_STR("to", "bf16")),
                             RAD_NOWEIGHTS), {encoder.encoded}, {padded});
        RAD_ARCH_TRY(wan::declare_linear(b, names, names.f("text.proj1"),
                                         {"transformer.condition_embedder.text_embedder.linear_1"},
                                         grp_model(), RAD_ACCESS_PER_REQUEST, "bf16",
                                         Umt5Encoder::width, width, prompt_rows, 2 * prompt_rows,
                                         padded, hidden, first, "gelu_tanh"));
        RAD_ARCH_TRY(wan::declare_linear(b, names, names.f("text.proj2"),
                                         {"transformer.condition_embedder.text_embedder.linear_2"},
                                         grp_model(), RAD_ACCESS_PER_REQUEST, "bf16",
                                         width, width, prompt_rows, 2 * prompt_rows,
                                         hidden, projected, second, "none"));
        return zero && copy ? RAD_OK : RAD_E_NOKERNEL;
    }

    void step(RadCtx* c, const RadBatch& batch) const {
        using namespace rad::arch;
        if (!batch.vgen_b) {
            rad_step_fail(c, "wan: missing video conditioning batch");
            return;
        }
        const int64_t lane = batch.vgen_b->lane, negative = batch.vgen_b->n_neg;
        if (lane < 0 || lane >= lane_count || negative < 0 || negative > prompt_rows ||
            batch.n_seq != (negative ? 2 : 1) || batch.n_tok <= negative ||
            batch.n_tok > negative + prompt_rows || !batch.token_ids || !batch.cu_seqlens) {
            rad_step_fail(c, "wan: invalid video conditioning prompts or lane");
            return;
        }
        const int64_t positive = batch.n_tok - negative;
        const int64_t rows = batch.n_seq * prompt_rows;
        encoder.step(c, batch);

        // Wan pads encoder output to 512 with zeros before the biased projections.
        // The projected padding contributes to cross-attention like the prompt rows.
        RAD_ISSUE_N(c, zero, rows, brows(padded, rows));
        RAD_ISSUE_N(c, copy, positive, brows(encoder.encoded, positive), brows(padded, positive));
        if (negative)
            RAD_ISSUE_N(c, copy, negative,
                        brow_slice(encoder.encoded, positive, negative, Umt5Encoder::width),
                        brow_slice(padded, prompt_rows, negative, Umt5Encoder::width));
        wan::issue_linear(c, first, rows, brows(padded, rows), brows(hidden, rows));
        wan::issue_linear(c, second, rows, brows(hidden, rows),
                          brow_slice(projected, lane * 2 * prompt_rows, rows, width));
    }

    rad_buf buffer() const { return projected; }

    // Caller supplies a validated video lane and branch (0 positive, 1 negative).
    RadOperand context(int lane, int branch) const {
        return rad::arch::brow_slice(projected, (2 * (int64_t)lane + branch) * prompt_rows,
                                     prompt_rows, width);
    }

private:
    Umt5Encoder encoder;
    Linear first, second;
    int lane_count = 0;
    rad_buf padded = 0, hidden = 0, projected = 0;
    rad_op zero = 0, copy = 0;
};

}  // namespace wan
