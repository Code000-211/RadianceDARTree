/* lora_fixture.h -- shared deterministic values & safetensors writer for lora_test / gen_lora_test. */
#ifndef RAD_TEST_LORA_FIXTURE_H
#define RAD_TEST_LORA_FIXTURE_H

#include "plugin/registry.h"
#include "rad_abi.h"
#include "rad_plugin.h"
#include "util/json.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace rad_loratest {

inline rad::Registry& empty_registry() {
    static rad::Registry r;
    return r;
}

inline float val(uint32_t seed, uint64_t i) {
    uint64_t x = (uint64_t)seed * 0x9E3779B97F4A7C15ull + i * 0xBF58476D1CE4E5B9ull + 1;
    x ^= x >> 31; x *= 0x94D049BB133111EBull; x ^= x >> 29;
    return (float)((double)(x >> 11) / (double)(1ull << 53) - 0.5) * 0.5f;
}

inline float stored_then_bf16(const std::string& dt, float f) {
    float v = f;
    if (dt == "F16") v = rad_f16_to_f32(rad_f32_to_f16(f));
    else if (dt == "BF16") v = rad_bf16_to_f32(rad_f32_to_bf16(f));
    return rad_bf16_to_f32(rad_f32_to_bf16(v));
}

inline void put(std::vector<uint8_t>* b, const std::string& dt, float f) {
    if (dt == "F32") {
        uint8_t x[4]; std::memcpy(x, &f, 4); b->insert(b->end(), x, x + 4);
    } else {
        const uint16_t h = dt == "F16" ? rad_f32_to_f16(f) : rad_f32_to_bf16(f);
        uint8_t x[2]; std::memcpy(x, &h, 2); b->insert(b->end(), x, x + 2);
    }
}

inline void write_safetensors_raw(const std::string& path, const rad::Json& header,
                                  const std::vector<const std::vector<uint8_t>*>& chunks) {
    std::string s = header.dump();
    while (s.size() % 8) s += ' ';
    std::ofstream f(path, std::ios::binary);
    const uint64_t n = s.size();
    f.write((const char*)&n, 8);
    f.write(s.data(), (std::streamsize)s.size());
    for (const auto* c : chunks) f.write((const char*)c->data(), (std::streamsize)c->size());
}

}  /* namespace rad_loratest */

#endif  /* RAD_TEST_LORA_FIXTURE_H */
