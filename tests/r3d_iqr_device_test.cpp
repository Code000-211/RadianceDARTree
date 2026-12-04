#include "rad_device.h"
#include "rad_encoding.h"
#include "rad_plugin.h"
#include "plugin_loader.h"
#include "rad_dev_buf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(int status, const char* operation) {
    if (status != RAD_OK) throw std::runtime_error(std::string(operation) + ": " + std::to_string(status));
}

const RadKernelInfo& dev_row(const KernelPlugin& plug, const char* name, const char* op = "gemm_nt_q") {
    return *plug.row_or_throw(name, op, true);
}

using DeviceBuffer = RadDevVec;
inline RadTensor matrix(void* data, uint32_t dtype, int rows, int columns, int pitch = 0) {
    return rad_tensor_2d(data, dtype, rows, columns, pitch);
}

std::vector<int8_t> make_mad_table(const uint32_t coefficients[2]) {
    std::vector<int8_t> table(65536);
    for (unsigned state = 0; state < table.size(); ++state) {
        uint32_t word = state * (coefficients[0] & 0xffffffu) + coefficients[1];
        int value = -126;
        for (int byte = 0; byte < 4; ++byte, word >>= 8) value += int(word & 63);
        table[state] = int8_t(value);
    }
    return table;
}

struct FactoredTrellis {
    std::vector<uint8_t> weight, scales;
    RadLayout layout[2]{};
};

FactoredTrellis pack_factored_u4(const RadKernelInfo& row, int columns, int reduction,
                                 const RadParam* params, int n_params, std::mt19937& random) {
    const int groups = reduction / 128;
    RadEncoding encoding{};
    rad_enc_copy_str(encoding.scheme, "trellis"); rad_enc_copy_str(encoding.transform, "fwht128");
    const int code_id = rad_enc_add_plane(&encoding, "codes", RAD_U4, 1, 1);
    const int scale_id = rad_enc_add_plane(&encoding, "scale", RAD_F32, 1, 0);
    const int table_id = rad_enc_add_table(&encoding, "trellis", RAD_I8, 65536, 1);
    encoding.plane[table_id].block[0] = 128; encoding.plane[table_id].block[1] = 1;
    const int mad_id = rad_enc_add_table(&encoding, "trellis.mad", RAD_U32, 2, 1);
    const int col_id = rad_enc_add_plane(&encoding, "scale.col", RAD_F32, 0, 128);
    uint32_t coefficients[]{0x9e3779b9u, 0x7f4a7c15u};
    auto table = make_mad_table(coefficients);
    std::vector<uint8_t> codes(size_t(columns) * reduction * 4 / 8);
    for (auto& byte : codes) byte = uint8_t(random());
    auto scale = [&]() { return float(1 + random() % 4093) / 3901.f; };
    std::vector<float> row_scales(columns), col_scales(groups);
    std::generate(row_scales.begin(), row_scales.end(), scale);
    std::generate(col_scales.begin(), col_scales.end(), scale);
    RadTensor weight_planes[]{matrix(codes.data(), RAD_U4, columns, reduction), matrix(table.data(), RAD_I8, 65536, 1),
                              matrix(coefficients, RAD_U32, 2, 1)};
    RadTensor scale_planes[]{matrix(row_scales.data(), RAD_F32, columns, 1), matrix(col_scales.data(), RAD_F32, 1, groups)};
    const int weight_ids[]{code_id, table_id, mad_id}, scale_ids[]{scale_id, col_id};
    FactoredTrellis out;
    auto pack = [&](int operand, const int* ids, const RadTensor* planes, int count) {
        auto& desc = out.layout[operand - 2];
        check(row.layout(params, n_params, operand, &encoding, ids, planes, count, &desc), "layout");
        std::vector<uint8_t> result(desc.bytes);
        check(row.relayout(params, n_params, operand, &encoding, ids, planes, count, result.data(), desc.bytes), "relayout");
        return result;
    };
    out.weight = pack(2, weight_ids, weight_planes, 3);
    out.scales = pack(3, scale_ids, scale_planes, 2);
    return out;
}

int lane_failures = 0, lane_cases = 0;
constexpr float kLaneBoundDiv = 700.f;   /* about a quarter of the measured worst divisor (2917) */
float lane_min_div = INFINITY;                  /* smallest divisor any factored element needed */

void differential(const RadKernelInfo& row, RadStream stream, unsigned bits, int run, bool grouped, int rows, bool lane = false) {
    const int groups = lane ? 4 : 3, reduction = 128 * groups;   /* the lane kernels take K % 256 */
    const int columns = 2 * run, input_pitch = reduction + (lane ? 0 : 7), scale_pitch = groups + 2,
              out_pitch = columns + (lane ? 0 : 9);               /* a 16-byte activation pitch; y's row pitch is N */
    const RadParam params[]{RAD_STR("dtype", "i8a8h"), RAD_INT("M", 16), RAD_INT("N", columns),
                            RAD_INT("K", reduction), RAD_INT("group", 128)};
    const uint32_t dtype = bits == 3 ? RAD_U3 : bits == 4 ? RAD_U4 : RAD_U5;
    RadEncoding encoding{};
    rad_enc_copy_str(encoding.scheme, "trellis"); rad_enc_copy_str(encoding.transform, "fwht128");
    const int code_id = rad_enc_add_plane(&encoding, "codes", dtype, 1, 1);
    const int scale_id = rad_enc_add_plane(&encoding, "scale", grouped ? RAD_BF16 : RAD_F32, 1, grouped ? 128 : 0);
    const int table_id = rad_enc_add_table(&encoding, "trellis", RAD_I8, 65536, 1);
    encoding.plane[table_id].block[0] = run; encoding.plane[table_id].block[1] = 1;
    const int mad_id = rad_enc_add_table(&encoding, "trellis.mad", RAD_U32, 2, 1);
    const int col_id = grouped ? -1 : rad_enc_add_plane(&encoding, "scale.col", RAD_F32, 0, 128);

    uint32_t coefficients[]{0x9e3779b9u, 0x7f4a7c15u};
    std::vector<int8_t> table = make_mad_table(coefficients);
    std::mt19937 random(573 + bits + run);
    std::vector<uint8_t> symbols(columns * reduction), codes(symbols.size() * bits / 8);
    for (size_t index = 0; index < symbols.size(); ++index) {
        symbols[index] = random() % (1u << bits);
        for (unsigned bit = 0; bit < bits; ++bit)
            if ((symbols[index] >> bit) & 1u) codes[(index * bits + bit) / 8] |= 1u << ((index * bits + bit) % 8);
    }
    std::vector<int8_t> decoded(symbols.size());
    for (int start = 0; start < columns; start += run) for (int pos = 0; pos < reduction; ++pos) {
        uint16_t state = 0;
        for (int pass = 0; pass < 2; ++pass) for (int col = start; col < start + run; ++col) {
            state = uint16_t((uint32_t(state) << bits) | symbols[col * reduction + pos]);
            if (pass) decoded[col * reduction + pos] = table[state];
        }
    }
    auto scale = [&]() { return float(1 + random() % 4093) / 3901.f; };
    std::vector<int8_t> activation(rows * input_pitch);
    std::vector<float> activation_scales(rows * scale_pitch), row_scales(columns), col_scales(groups);
    std::vector<uint16_t> group_scales(columns * groups);
    for (auto& value : activation) value = int8_t(int(random() % 256) - 128);
    std::generate(activation_scales.begin(), activation_scales.end(), scale);
    std::generate(row_scales.begin(), row_scales.end(), scale);
    std::generate(col_scales.begin(), col_scales.end(), scale);
    for (auto& value : group_scales) value = rad_f32_to_bf16(scale());
    RadTensor weight_planes[]{matrix(codes.data(), dtype, columns, reduction), matrix(table.data(), RAD_I8, 65536, 1),
                              matrix(coefficients, RAD_U32, 2, 1)};
    RadTensor scale_planes[]{grouped ? matrix(group_scales.data(), RAD_BF16, columns, groups)
                                     : matrix(row_scales.data(), RAD_F32, columns, 1),
                             matrix(col_scales.data(), RAD_F32, 1, groups)};
    const int weight_ids[]{code_id, table_id, mad_id}, scale_ids[]{scale_id, col_id};
    RadLayout layout[2]{};
    auto pack = [&](int operand, const int* ids, const RadTensor* planes, int count) {
        auto& desc = layout[operand - 2];
        check(row.layout(params, 5, operand, &encoding, ids, planes, count, &desc), "layout");
        std::vector<uint8_t> result(desc.bytes);
        check(row.relayout(params, 5, operand, &encoding, ids, planes, count, result.data(), desc.bytes), "relayout");
        return result;
    };
    auto weight = pack(2, weight_ids, weight_planes, 3), scales = pack(3, scale_ids, scale_planes, grouped ? 1 : 2);
    constexpr int guard = 32;
    std::vector<uint16_t> output(2 * guard + rows * out_pitch, 0xdead), expected = output;
    std::vector<float> bound(output.size(), 0.f);
    for (int token = 0; token < rows; ++token) for (int col = 0; col < columns; ++col) {
        float sum = 0, mag = 0;
        for (int group = 0; group < groups; ++group) {
            int subtotal = 0;
            for (int pos = group * 128; pos < (group + 1) * 128; ++pos)
                subtotal += int(activation[token * input_pitch + pos]) * decoded[col * reduction + pos];
            float term = float(subtotal) * activation_scales[token * scale_pitch + group];
            sum += term * (grouped ? rad_bf16_to_f32(group_scales[col * groups + group]) : col_scales[group]);
            mag += std::fabs(term * (grouped ? rad_bf16_to_f32(group_scales[col * groups + group]) : col_scales[group]));
        }
        expected[guard + token * out_pitch + col] = rad_f32_to_bf16(grouped ? sum : sum * row_scales[col]);
        bound[guard + token * out_pitch + col] = grouped ? mag : mag * std::fabs(row_scales[col]);
    }
    DeviceBuffer input(activation, stream), input_scale(activation_scales, stream), packed(weight, stream),
                 packed_scale(scales, stream), result(output, stream);
    const int scale_view_width = grouped ? groups : reduction;
    RadTensor tensors[7]{matrix(input.data, RAD_I8, rows, reduction, input_pitch),
                        matrix(input_scale.data, RAD_F32, rows, groups, scale_pitch),
                        matrix(packed.data, layout[0].dtype, columns, reduction),
                        matrix(packed_scale.data, layout[1].dtype, columns, scale_view_width),
                        matrix(static_cast<uint16_t*>(result.data) + guard, RAD_BF16, rows, columns, out_pitch)};
    if (rows > 1 && !lane) {
        tensors[4].rank = 3; tensors[4].shape[1] = columns / 16; tensors[4].shape[2] = 16;
        tensors[4].stride[1] = 16; tensors[4].stride[2] = 1;
    }
    RadArgs args{}; args.t = tensors; args.n_t = 7; args.p = params; args.n_p = 5;
    check(row.launch(&args, stream), "launch");
    check(rad_memcpy_async(output.data(), result.data, output.size() * sizeof(uint16_t), stream), "download");
    check(rad_stream_sync(stream), "sync");
    if (lane) {
        float magnitude = 0.f, worst_error = 0.f, worst_relative = 0.f, worst_ratio = 0.f;
        size_t bad = 0, samples = 0, sample_offset[4]{};
        uint16_t sample_got[4]{}, sample_want[4]{};
        for (int i = guard; i < guard + rows * out_pitch; ++i)
            magnitude = std::max(magnitude, std::fabs(rad_bf16_to_f32(expected[i])));
        for (size_t i = 0; i < output.size(); ++i) {
            const float got = rad_bf16_to_f32(output[i]), want = rad_bf16_to_f32(expected[i]);
            const float error = std::fabs(got - want), relative = magnitude > 0.f ? error / magnitude : error;
            const float base = std::fabs(want) / 128.f, allowed = base + bound[i] / kLaneBoundDiv;
            if (bound[i] > 0.f && error > base) lane_min_div = std::min(lane_min_div, bound[i] / (error - base));
            const bool ok = bound[i] == 0.f ? output[i] == expected[i] : error <= allowed;
            if (ok) continue;
            ++bad; worst_error = std::max(worst_error, error); worst_relative = std::max(worst_relative, relative);
            if (allowed > 0.f) worst_ratio = std::max(worst_ratio, error / allowed);
            if (samples < 4) {
                sample_offset[samples] = i; sample_got[samples] = output[i]; sample_want[samples] = expected[i];
                ++samples;
            }
        }
        ++lane_cases;
        std::fprintf(stdout, "lane %s row=%s u%u run=%d scales=%s M=%d bad=%zu/%zu worst_abs=%g worst_rel=%g",
                     bad ? "FAIL" : "pass", row.name, bits, run, grouped ? "group" : "factored", rows, bad, output.size(),
                     worst_error, worst_relative);
        if (bad) std::fprintf(stdout, " bound_ratio=%g", worst_ratio);
        for (size_t sample = 0; sample < samples; ++sample)
            std::fprintf(stdout, " %soffset=%zu:got=%04x:want=%04x:bound=%g", sample ? "," : " [",
                         sample_offset[sample], sample_got[sample], sample_want[sample], bound[sample_offset[sample]]);
        if (samples) std::fputc(']', stdout);
        std::fputc('\n', stdout);
        std::fflush(stdout);
        if (bad) ++lane_failures;
        return;
    }
    const auto mismatch = std::mismatch(output.begin(), output.end(), expected.begin());
    if (mismatch.first != output.end()) {
        std::fprintf(stderr, "u%u run=%d scales=%s M=%d offset=%td: got %04x expected %04x\n", bits, run,
                     grouped ? "group" : "factored", rows, mismatch.first - output.begin(), *mismatch.first, *mismatch.second);
        throw std::runtime_error("output or guard mismatch");
    }
}
}

static constexpr int kBenchM[] = {1, 2, 4, 8, 16, 64, 128, 512};

static double median_us(std::vector<double> values) { std::sort(values.begin(), values.end()); return values[values.size() / 2]; }

/* microseconds per kBenchM entry for one row at (K, N) in the u4 run-128 factored form; -1 where the row refuses. */
static std::vector<double> bench_row(const RadKernelInfo& row, RadStream stream, int reduction, int columns, bool gated = false) {
    constexpr int warmup = 3, iterations = 20, max_m = 512;
    const int groups = reduction / 128;
    std::vector<double> times(std::size(kBenchM), -1.0);
    const RadParam params[]{RAD_STR("dtype", "i8a8h"), RAD_INT("M", 16), RAD_INT("N", columns), RAD_INT("K", reduction), RAD_INT("group", 128)};
    std::mt19937 random(11);
    FactoredTrellis ft;
    try {
        ft = pack_factored_u4(row, columns, reduction, params, 5, random);
    } catch (const std::exception&) { return times; }
    const auto& weight = ft.weight;
    const auto& scales = ft.scales;
    const auto& layout = ft.layout;
    /* >= 3 copies, enough that the rotated working set is over ~160 MB: every launch reads weights the L2 does not hold */
    const size_t stride = (weight.size() + 255) / 256 * 256;
    const int copies = std::max(3, int((size_t(160) << 20) / stride) + 1);
    std::vector<uint8_t> rotated(stride * copies);
    for (int copy = 0; copy < copies; ++copy) std::memcpy(rotated.data() + copy * stride, weight.data(), weight.size());
    std::vector<int8_t> activation(size_t(max_m) * reduction);
    for (auto& value : activation) value = int8_t(int(random() % 256) - 128);
    std::vector<float> activation_scales(size_t(max_m) * groups, 0.01f);
    std::vector<uint16_t> output(size_t(max_m) * columns, 0);
    DeviceBuffer packed(rotated, stream), packed_scale(scales, stream), input(activation, stream),
                 input_scale(activation_scales, stream), result(output, stream);
    std::vector<int8_t> gated_codes(size_t(16) * columns / 2);
    std::vector<float> gated_scales(size_t(16) * columns / 256);
    std::vector<uint16_t> gated_out(size_t(16) * columns / 2);
    std::vector<uint8_t> gated_scratch(gated ? size_t(16) * columns * 2 + 256 : 1);
    DeviceBuffer gated_q(gated_codes, stream), gated_s(gated_scales, stream), gated_o(gated_out, stream), gated_work(gated_scratch, stream);
    RadEvent begin[iterations], end[iterations];
    for (int i = 0; i < iterations; ++i) { check(rad_event_create(&begin[i]), "event"); check(rad_event_create(&end[i]), "event"); }
    for (size_t slot = 0; slot < std::size(kBenchM); ++slot) {
        const int m = kBenchM[slot];
        if (m > 64 && std::strstr(row.name, "m64")) continue;      /* the m64 rows are the M <= 64 band */
        if (gated && m > 16) continue;                              /* the gated row is the M <= 16 band */
        const RadParam launch_params[]{RAD_STR("dtype", "i8a8h"), RAD_INT("M", m), RAD_INT("N", columns), RAD_INT("K", reduction), RAD_INT("group", 128)};
        const RadParam gated_launch_params[]{RAD_STR("dtype", "i8a8h"), RAD_INT("M", m), RAD_INT("N", columns), RAD_INT("K", reduction), RAD_INT("group", 128), RAD_STR("act", "silu")};
        bool refused = false;
        std::vector<double> samples;
        for (int step = 0; step < warmup + iterations && !refused; ++step) {
            const int timed = step - warmup;
            RadTensor tensors[7]{matrix(input.data, RAD_I8, m, reduction), matrix(input_scale.data, RAD_F32, m, groups),
                                 matrix(static_cast<uint8_t*>(packed.data) + (step % copies) * stride, layout[0].dtype, columns, reduction),
                                 matrix(packed_scale.data, layout[1].dtype, columns, reduction), matrix(result.data, RAD_BF16, m, columns)};
            RadArgs args{}; args.t = tensors; args.n_t = 7; args.p = launch_params; args.n_p = 5;
            if (gated) {
                tensors[4] = matrix(gated_q.data, RAD_I8, m, columns / 2);
                tensors[5] = matrix(gated_s.data, RAD_F32, m, columns / 256);
                tensors[6] = matrix(gated_o.data, RAD_BF16, m, columns / 2);
                args.p = gated_launch_params; args.n_p = 6;
                args.scratch = gated_work.data; args.scratch_bytes = int64_t(gated_scratch.size());
            }
            if (timed >= 0) check(rad_event_record(begin[timed], stream), "record");
            if (row.launch(&args, stream) != RAD_OK) { refused = true; break; }
            if (timed >= 0) check(rad_event_record(end[timed], stream), "record");
        }
        check(rad_stream_sync(stream), "sync");
        if (refused) continue;
        for (int i = 0; i < iterations; ++i) {
            float ms = 0.f;
            check(rad_event_elapsed_ms(begin[i], end[i], &ms), "elapsed");
            samples.push_back(1000.0 * ms);
        }
        times[slot] = median_us(samples);
    }
    for (int i = 0; i < iterations; ++i) { rad_event_destroy(begin[i]); rad_event_destroy(end[i]); }
    return times;
}

/* The gated IQR row against the unfused pair it is defined as: the plain IQR row into [M, N] bf16, then the gated quantiser over it.
 * Same weight, same activation; the codes, the scales and the bf16 product must agree byte for byte. The proof is of the wiring
 * (scratch pitch, the second launch's operands, the N/256 scale planes), not an independent oracle of the GEMM. */
static bool gated_chain_case(const RadKernelInfo& row, const RadKernelInfo& plain, void* library_handle, RadStream stream, int m, int reduction, int columns) {
    const int groups = reduction / 128;
    const RadParam params[]{RAD_STR("dtype", "i8a8h"), RAD_INT("M", 16), RAD_INT("N", columns), RAD_INT("K", reduction), RAD_INT("group", 128)};
    std::mt19937 random(11);
    FactoredTrellis ft;
    try {
        ft = pack_factored_u4(row, columns, reduction, params, 5, random);
    } catch (const std::exception& error) {
        std::printf("gated chain M=%d K=%d N=%d: weight pack failed: %s\n", m, reduction, columns, error.what());
        return false;
    }
    const auto& weight = ft.weight;
    const auto& scales = ft.scales;
    const auto& layout = ft.layout;
    const int n = columns / 2, out_groups = columns / 256;
    std::vector<int8_t> activation(size_t(m) * reduction);
    for (auto& value : activation) value = int8_t(int(random() % 256) - 128);
    std::vector<float> activation_scales(size_t(m) * groups, 0.01f);
    std::vector<int8_t> codes0(size_t(m) * n, 0);
    std::vector<float> scales0(size_t(m) * out_groups, 0.f);
    std::vector<uint16_t> out0(size_t(m) * n, 0), full0(size_t(m) * columns, 0);
    DeviceBuffer packed(weight, stream), packed_scale(scales, stream), input(activation, stream), input_scale(activation_scales, stream),
                 fused_q(codes0, stream), fused_s(scales0, stream), fused_out(out0, stream), full(full0, stream),
                 chain_q(codes0, stream), chain_s(scales0, stream), chain_out(out0, stream);
    const RadParam gated_params[]{RAD_STR("dtype", "i8a8h"), RAD_INT("M", m), RAD_INT("N", columns), RAD_INT("K", reduction), RAD_INT("group", 128), RAD_STR("act", "silu")};
    RadArgs probe{}; probe.p = gated_params; probe.n_p = 6;
    const int64_t scratch_bytes = row.scratch ? row.scratch(&probe) : 0;
    if (scratch_bytes < int64_t(m) * columns * 2) {
        std::printf("gated chain M=%d K=%d N=%d: the scratch hook gives %lld bytes\n", m, reduction, columns, (long long)scratch_bytes);
        return false;
    }
    std::vector<uint8_t> zero_scratch(size_t(scratch_bytes), 0);
    DeviceBuffer scratch(zero_scratch, stream);
    RadTensor tensors[7]{matrix(input.data, RAD_I8, m, reduction), matrix(input_scale.data, RAD_F32, m, groups),
                         matrix(packed.data, layout[0].dtype, columns, reduction), matrix(packed_scale.data, layout[1].dtype, columns, reduction),
                         matrix(fused_q.data, RAD_I8, m, n), matrix(fused_s.data, RAD_F32, m, out_groups), matrix(fused_out.data, RAD_BF16, m, n)};
    RadArgs args{}; args.t = tensors; args.n_t = 7; args.p = gated_params; args.n_p = 6;
    args.scratch = scratch.data; args.scratch_bytes = scratch_bytes;
    check(row.launch(&args, stream), "gated launch");
    const RadParam plain_params[]{RAD_STR("dtype", "i8a8h"), RAD_INT("M", m), RAD_INT("N", columns), RAD_INT("K", reduction), RAD_INT("group", 128)};
    RadTensor plain_tensors[5]{tensors[0], tensors[1], tensors[2], tensors[3], matrix(full.data, RAD_BF16, m, columns)};
    RadArgs plain_args{}; plain_args.t = plain_tensors; plain_args.n_t = 5; plain_args.p = plain_params; plain_args.n_p = 5;
    check(plain.launch(&plain_args, stream), "plain launch");
    auto second = reinterpret_cast<int (*)(const RadArgs*, RadStream)>(dlsym(library_handle, "r3dh_rad_gated_had_quant_i8g"));
    if (!second) throw std::runtime_error("missing r3dh_rad_gated_had_quant_i8g");
    RadTensor second_tensors[4]{matrix(full.data, RAD_BF16, m, columns), matrix(chain_q.data, RAD_I8, m, n),
                                matrix(chain_s.data, RAD_F32, m, out_groups), matrix(chain_out.data, RAD_BF16, m, n)};
    const RadParam second_params[]{RAD_INT("group", 128), RAD_STR("act", "silu")};
    RadArgs second_args{}; second_args.t = second_tensors; second_args.n_t = 4; second_args.p = second_params; second_args.n_p = 2;
    check(second(&second_args, stream), "chain quantiser launch");
    check(rad_stream_sync(stream), "sync");
    auto fetch = [&](void* device, size_t bytes) {
        std::vector<uint8_t> host(bytes);
        check(rad_memcpy_async(host.data(), device, bytes, stream), "download");
        check(rad_stream_sync(stream), "sync");
        return host;
    };
    auto differ = [&](void* a, void* b, size_t bytes) {
        const auto x = fetch(a, bytes), y = fetch(b, bytes);
        size_t bad = 0;
        for (size_t i = 0; i < bytes; ++i) bad += x[i] != y[i];
        return bad;
    };
    const auto fused_codes = fetch(fused_q.data, codes0.size());
    size_t nonzero = 0;
    for (const uint8_t code : fused_codes) nonzero += code != 0;
    const size_t bad_q = differ(fused_q.data, chain_q.data, codes0.size());
    const size_t bad_s = differ(fused_s.data, chain_s.data, scales0.size() * 4);
    const size_t bad_o = differ(fused_out.data, chain_out.data, out0.size() * 2);
    const bool pass = !bad_q && !bad_s && !bad_o && nonzero > 0;
    std::printf("gated chain %s M=%d K=%d N=%d: codes %zu, scales %zu, product %zu bytes differ, %zu of %zu codes nonzero\n",
                pass ? "pass" : "FAIL", m, reduction, columns, bad_q, bad_s, bad_o, nonzero, codes0.size());
    std::fflush(stdout);
    return pass;
}

static std::string us_text(double value) {
    if (value < 0) return "n/a";
    char text[32]; std::snprintf(text, sizeof text, "%.1f", value); return text;
}

static void run_bench(const KernelPlugin& library, const std::string& halo_path) {
    RadStreamGuard queue;
    const RadKernelInfo* rows[3]{&dev_row(library, "gemm_nt_q_iqr"), &dev_row(library, "gemm_nt_q_iqr_m64"), &dev_row(library, "gemm_nt_q_iqr_tiled")};
    const RadKernelInfo* halo_rows[2]{nullptr, nullptr};
    KernelPlugin halo;
    try {
        halo.open_or_throw(halo_path.c_str(), false);
        halo_rows[0] = &dev_row(halo, "gemm_iqr_nt_m64"); halo_rows[1] = &dev_row(halo, "gemm_iqr_tiled");
    } catch (const std::exception& error) { std::fprintf(stderr, "no libhalo leg (%s): %s\n", halo_path.c_str(), error.what()); halo_rows[0] = halo_rows[1] = nullptr; }
    const int shapes[4][2]{{5120, 5120}, {5120, 17408}, {5120, 1024}, {17408, 5120}};   /* K, N */
    std::puts("K N M old_us new_us halo_us new/halo   [m64=.. tiled=.. halo_m64=.. halo_tiled=..]");
    for (const auto& shape : shapes) {
        std::vector<double> times[3];
        for (int which = 0; which < 3; ++which) times[which] = bench_row(*rows[which], queue.stream, shape[0], shape[1]);
        std::vector<double> halo_times[2]{std::vector<double>(std::size(kBenchM), -1.0), std::vector<double>(std::size(kBenchM), -1.0)};
        for (int which = 0; which < 2; ++which)
            if (halo_rows[which]) halo_times[which] = bench_row(*halo_rows[which], queue.stream, shape[0], shape[1]);
        for (size_t slot = 0; slot < std::size(kBenchM); ++slot) {
            const bool small = kBenchM[slot] <= 64;
            const double fresh = small ? times[1][slot] : times[2][slot], theirs = small ? halo_times[0][slot] : halo_times[1][slot];
            const double ratio = fresh > 0 && theirs > 0 ? fresh / theirs : -1.0;
            char ratio_text[32] = "n/a";
            if (ratio > 0) std::snprintf(ratio_text, sizeof ratio_text, "%.2f", ratio);
            std::printf("%d %d %d %s %s %s %s%s   [m64=%s tiled=%s halo_m64=%s halo_tiled=%s]\n", shape[0], shape[1], kBenchM[slot],
                        us_text(times[0][slot]).c_str(), us_text(fresh).c_str(), us_text(theirs).c_str(), ratio_text, ratio > 1.05 ? " SLOWER" : "",
                        us_text(times[1][slot]).c_str(), us_text(times[2][slot]).c_str(),
                        us_text(halo_times[0][slot]).c_str(), us_text(halo_times[1][slot]).c_str());
        }
        std::fflush(stdout);
    }
}

/* The gated gate_up band against libhalo's gemm_iqr_gated: the same two launches in each library, one op. Ratio above 1.05 is marked. */
static void run_gated_bench(const KernelPlugin& library, const std::string& halo_path) {
    RadStreamGuard queue;
    const RadKernelInfo& gated = dev_row(library, "gemm_nt_q_gated_iqr_m16", "gemm_nt_q_gated");
    KernelPlugin halo;
    const RadKernelInfo* halo_gated = nullptr;
    try {
        halo.open_or_throw(halo_path.c_str(), false);
        halo_gated = &dev_row(halo, "gemm_iqr_gated", "gemm_nt_q_gated");
    } catch (const std::exception& error) { std::fprintf(stderr, "no libhalo gated leg (%s): %s\n", halo_path.c_str(), error.what()); halo_gated = nullptr; }
    const int shapes[3][2]{{5120, 34816}, {5120, 12288}, {2048, 8192}};   /* K, N */
    std::puts("gated K N M r3d_us halo_us r3d/halo");
    for (const auto& shape : shapes) {
        const auto fresh = bench_row(gated, queue.stream, shape[0], shape[1], true);
        const auto theirs = halo_gated ? bench_row(*halo_gated, queue.stream, shape[0], shape[1], true) : std::vector<double>(std::size(kBenchM), -1.0);
        for (size_t slot = 0; slot < std::size(kBenchM); ++slot) {
            if (kBenchM[slot] > 16) continue;
            const double ratio = fresh[slot] > 0 && theirs[slot] > 0 ? fresh[slot] / theirs[slot] : -1.0;
            char ratio_text[32] = "n/a";
            if (ratio > 0) std::snprintf(ratio_text, sizeof ratio_text, "%.2f", ratio);
            std::printf("gated %d %d %d %s %s %s%s\n", shape[0], shape[1], kBenchM[slot], us_text(fresh[slot]).c_str(),
                        us_text(theirs[slot]).c_str(), ratio_text, ratio > 1.05 ? " SLOWER" : "");
        }
        std::fflush(stdout);
    }
}

int main(int argc, char** argv) try {
    const bool catalogue = argc == 3 && !std::strcmp(argv[2], "--catalogue-only");
    const bool bench = (argc == 3 || argc == 4) && !std::strcmp(argv[2], "--bench");
    if (argc != 2 && !catalogue && !bench) {
        std::fprintf(stderr, "usage: %s path/to/libr3d.so [--catalogue-only | --bench [path/to/libhalo.so]]\n", argv[0]); return 2;
    }
    std::string halo_path = argc == 4 ? argv[3] : std::string(argv[1]).substr(0, std::string(argv[1]).find_last_of('/') + 1) + "libhalo.so";
    KernelPlugin library;
    library.open_or_throw(argv[1], false);
    const auto& row = dev_row(library, "gemm_nt_q_iqr");
    if (!row.layout || !row.relayout || !row.unrelayout || row.priority >= dev_row(library, "gemm_nt_q_i8a8").priority)
        throw std::runtime_error("invalid packed hooks or native int8 precedence");
    const RadParam params[]{RAD_STR("dtype", "i8a8h"), RAD_INT("M", 1), RAD_INT("N", 256), RAD_INT("K", 128)};
    const auto plane = matrix(nullptr, RAD_I8, 256, 128);
    const int selected = 0;
    RadLayout layout{};
    for (const auto& native : {rad_enc_plain(RAD_I8), rad_enc_affine(RAD_I8, RAD_BF16, 1, 128)})
        if (row.layout(params, 4, 2, &native, &selected, &plane, 1, &layout) != RAD_E_DTYPE)
            throw std::runtime_error("packed row claimed native int8 encoding");
    for (const char* name : {"gemm_nt_q_iqr_m64", "gemm_nt_q_iqr_tiled"}) {
        const auto& lane_row = dev_row(library, name);
        if (!lane_row.layout || !lane_row.relayout || !lane_row.unrelayout || !lane_row.opd_shape || lane_row.priority <= row.priority)
            throw std::runtime_error(std::string("invalid hooks or priority on ") + name);
        for (const auto& native : {rad_enc_plain(RAD_I8), rad_enc_affine(RAD_I8, RAD_BF16, 1, 128)})
            if (lane_row.layout(params, 4, 2, &native, &selected, &plane, 1, &layout) != RAD_E_DTYPE)
                throw std::runtime_error(std::string(name) + " claimed native int8 encoding");
    }
    if (catalogue) { std::puts("passed dense IQR catalogue and native int8 exclusions"); return 0; }
    for (int device = 0; device < rad_dev_count(); ++device) {
        RadDeviceProps props{};
        check(rad_dev_props(device, &props), "device properties");
        if (props.is_host_backend || std::strcmp(props.arch, "gfx1100")) continue;
        check(rad_dev_set(device), "select visible gfx1100");
        RadStreamGuard queue;
        if (bench) { run_bench(library, halo_path); run_gated_bench(library, halo_path); return 0; }
        for (unsigned bits : {3u, 4u, 5u}) for (int run : {128, 256})
            for (bool grouped : {false, true}) for (int rows : {1, 5})
                differential(row, queue.stream, bits, run, grouped, rows);
        for (const char* name : {"gemm_nt_q_iqr_m64", "gemm_nt_q_iqr_tiled"}) {
            const auto& lane_row = dev_row(library, name);
            for (unsigned bits : {3u, 4u, 5u}) for (int run : {128, 256}) for (bool grouped : {false, true}) {
                if (grouped && bits == 3) continue;   /* libhalo builds the bf16 form from 4 bits */
                for (int rows : {1, 2, 5, 16, 17, 64, 65, 130})
                    differential(lane_row, queue.stream, bits, run, grouped, rows, true);
            }
        }
        std::printf("lane differential: %d/%d cases failed\n", lane_failures, lane_cases);
        std::printf("lane worst needed bound divisor %g (kLaneBoundDiv %g)\n", lane_min_div, kLaneBoundDiv);
        if (lane_failures) throw std::runtime_error(std::to_string(lane_failures) + " of "
            + std::to_string(lane_cases) + " IQR lane-layout differential cases outside the bound");
        std::puts("passed IQR lane-layout differential cases");
        {
            const auto& gated = dev_row(library, "gemm_nt_q_gated_iqr_m16", "gemm_nt_q_gated");
            const auto& plain = dev_row(library, "gemm_nt_q_iqr_m64");
            static const int gated_shapes[][2]{{256, 256}, {512, 1024}, {5120, 34816}};   /* K, N */
            int gated_bad = 0, gated_cases = 0;
            for (const auto& shape : gated_shapes) for (const int m : {1, 5, 16}) {
                ++gated_cases;
                if (!gated_chain_case(gated, plain, library.handle, queue.stream, m, shape[0], shape[1])) ++gated_bad;
            }
            std::printf("gated chain: %d/%d cases failed\n", gated_bad, gated_cases);
            if (gated_bad) throw std::runtime_error("gated IQR row differs from the unfused pair");
            std::puts("passed gated IQR chain cases");
        }
        std::printf("passed 24 dense IQR differential cases on %s\n", props.name);
        return 0;
    }
    std::fprintf(stderr, "skipped: no visible gfx1100 device\n");
    return 77;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what()); return 1;
}
