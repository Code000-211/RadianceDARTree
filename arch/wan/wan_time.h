/* Wan DiT's timestep embedding and shared six-way block modulation. */
#pragma once

#include "wan_linear.h"

#include <array>

namespace wan {

struct TimeConditioning {
    static constexpr int64_t width = 3072;
    static constexpr int64_t frequency_width = 256;
    static constexpr int64_t modulation_width = 6 * width;

    rad_buf embedding = 0, modulation = 0;

    int declare(RadBuilder* b, rad::arch::Names& names) {
        using namespace rad::arch;
        timestep = decl_b(b, names.f("time.timestep"), RAD_F32, {2, 1});
        sinusoid = decl_b(b, names.f("time.sinusoid"), RAD_F32, {2, frequency_width});
        hidden = decl_b(b, names.f("time.hidden"), RAD_F32, {2, width});
        activated = decl_b(b, names.f("time.activated"), RAD_F32, {2, width});
        embedding = decl_b(b, names.f("time.embedding"), RAD_F32, {2, width});
        modulation = decl_b(b, names.f("time.modulation"), RAD_F32, {2, modulation_width});
        if (!timestep || !sinusoid || !hidden || !activated || !embedding || !modulation)
            return RAD_E_INVAL;

        zero = rw(b, RAD_OP(b, "fill",
                             RAD_PARAMS(RAD_RANGE("M", 1, 1), RAD_INT("n", 1),
                                        RAD_STR("dtype", "f32"), RAD_F64("value", 0.0)),
                             RAD_NOWEIGHTS), {}, {timestep});
        copy = rw(b, RAD_OP(b, "cast",
                             RAD_PARAMS(RAD_RANGE("M", 1, 1), RAD_INT("n", 1),
                                        RAD_STR("from", "f32"), RAD_STR("to", "f32")),
                             RAD_NOWEIGHTS), {}, {timestep});
        sinus = rw(b, RAD_OP(b, "timestep_embed_f64",
                              RAD_PARAMS(RAD_RANGE("M", 1, 2), RAD_INT("n", frequency_width),
                                         RAD_F64("max_period", 10000.0),
                                         RAD_STR("dtype", "f32")), RAD_NOWEIGHTS), {timestep}, {sinusoid});
        RAD_ARCH_TRY(wan::declare_linear(b, names, names.f("time.first"),
                                         {"transformer.condition_embedder.time_embedder.linear_1"},
                                         grp_model(), RAD_ACCESS_PER_TOKEN, "f32",
                                         frequency_width, width, 1, 2, sinusoid, hidden, linear[0]));
        activate_hidden = declare_activation(b, hidden, activated);
        RAD_ARCH_TRY(wan::declare_linear(b, names, names.f("time.second"),
                                         {"transformer.condition_embedder.time_embedder.linear_2"},
                                         grp_model(), RAD_ACCESS_PER_TOKEN, "f32",
                                         width, width, 1, 2, activated, embedding, linear[1]));
        activate_embedding = declare_activation(b, embedding, activated);
        RAD_ARCH_TRY(wan::declare_linear(b, names, names.f("time.project"),
                                         {"transformer.condition_embedder.time_proj"},
                                         grp_model(), RAD_ACCESS_PER_TOKEN, "f32",
                                         width, modulation_width, 1, 2, activated, modulation, linear[2]));
        return zero && copy && sinus && activate_hidden && activate_embedding ? RAD_OK : RAD_E_NOKERNEL;
    }

    void step(RadCtx* c, const RadVideoGenBatch& video) const {
        using namespace rad::arch;
        if (!video.sched) {
            rad_step_fail(c, "wan: missing video timestep");
            return;
        }
        const int64_t denoise_row = video.has_image ? 1 : 0;
        const int64_t rows = denoise_row + 1;
        // The image's first temporal patch plane reads row 0 at timestep zero.
        // With no reference, every plane reads the one denoising row.
        if (denoise_row) RAD_ISSUE_N(c, zero, 1, brows(timestep, 1));
        RAD_ISSUE_N(c, copy, 1, praw2(video.sched, RAD_F32, 1, 1),
                    brow_slice(timestep, denoise_row, 1, 1));
        RAD_ISSUE_N(c, sinus, rows, brows(timestep, rows), brows(sinusoid, rows));
        wan::issue_linear(c, linear[0], rows, brows(sinusoid, rows), brows(hidden, rows));
        RAD_ISSUE_N(c, activate_hidden, rows, brows(hidden, rows), brows(activated, rows));
        wan::issue_linear(c, linear[1], rows, brows(activated, rows), brows(embedding, rows));
        RAD_ISSUE_N(c, activate_embedding, rows, brows(embedding, rows), brows(activated, rows));
        wan::issue_linear(c, linear[2], rows, brows(activated, rows), brows(modulation, rows));
    }

private:
    rad_buf timestep = 0, sinusoid = 0, hidden = 0, activated = 0;
    rad_op zero = 0, copy = 0, sinus = 0, activate_hidden = 0, activate_embedding = 0;
    std::array<Linear, 3> linear;

    static rad_op declare_activation(RadBuilder* b, rad_buf input, rad_buf output) {
        return rad::arch::rw(b, RAD_OP(b, "silu",
                                       RAD_PARAMS(RAD_RANGE("M", 1, 2), RAD_INT("n", width),
                                                  RAD_STR("dtype", "f32")), RAD_NOWEIGHTS), {input}, {output});
    }
};

}  // namespace wan
