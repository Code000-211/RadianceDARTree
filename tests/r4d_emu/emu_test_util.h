/* emu_test_util.h -- shared RadTensor, RadParam, bf16 fixture, and rel_l2 checker helpers for
 * tests/r4d_emu/test_*.cpp. */
#ifndef RAD_TEST_EMU_TEST_UTIL_H
#define RAD_TEST_EMU_TEST_UTIL_H

#include "rad_abi.h"
#include "rad_plugin.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>

namespace emu_test {

inline RadTensor tens(void* p, uint32_t dt, std::vector<int64_t> shape,
                      std::vector<int64_t> stride = {}) {
    RadTensor t{};
    t.data = p;
    t.dtype = dt;
    t.rank = (uint32_t)shape.size();
    if (stride.empty()) {
        int64_t st = 1;
        for (int i = (int)shape.size() - 1; i >= 0; --i) {
            t.shape[i] = shape[i];
            t.stride[i] = st;
            st *= shape[i];
        }
    } else {
        for (size_t i = 0; i < shape.size(); ++i) {
            t.shape[i] = shape[i];
            t.stride[i] = stride[i];
        }
    }
    return t;
}

inline RadTensor tens(void* p, uint32_t dt, std::vector<int64_t> shape, int64_t ld) {
    RadTensor t = tens(p, dt, std::move(shape));
    if (ld && t.rank == 2) t.stride[0] = ld;
    return t;
}

inline RadTensor view(void* p, uint32_t dt, std::vector<int64_t> shape,
                      std::vector<int64_t> strides) {
    return tens(p, dt, std::move(shape), std::move(strides));
}

inline RadTensor mat(void* d, uint32_t dt, int64_t r, int64_t c, int64_t pitch) {
    RadTensor t{};
    t.data = d;
    t.dtype = dt;
    t.rank = 2;
    t.shape[0] = r;
    t.shape[1] = c;
    t.stride[0] = pitch;
    t.stride[1] = 1;
    return t;
}

inline RadTensor rows(void* p, uint32_t dt, int64_t M, int64_t n, int64_t ld) {
    return mat(p, dt, M, n, ld);
}

inline RadTensor vec(void* d, uint32_t dt, int64_t n) {
    RadTensor t{};
    t.data = d;
    t.dtype = dt;
    t.rank = 1;
    t.shape[0] = n;
    t.stride[0] = 1;
    return t;
}

inline RadParam pint(const char* k, int64_t v) {
    RadParam p{};
    p.key = k;
    p.kind = RAD_P_INT;
    p.ival = v;
    return p;
}

inline RadParam pf64(const char* k, double v) {
    RadParam p{};
    p.key = k;
    p.kind = RAD_P_F64;
    p.dval = v;
    return p;
}

inline RadParam pstr(const char* k, const char* v) {
    RadParam p{};
    p.key = k;
    p.kind = RAD_P_STR;
    p.sval = v;
    return p;
}

struct Params {
    std::vector<RadParam> p;
    void i(const char* k, long long v) { p.push_back(pint(k, (int64_t)v)); }
    void f(const char* k, double v) { p.push_back(pf64(k, v)); }
    void d(const char* k, double v) { p.push_back(pf64(k, v)); }
    void str(const char* k, const char* v) { p.push_back(pstr(k, v)); }
};

template <class Gen>
inline std::vector<uint16_t> bfv(size_t n, float sc, std::vector<float>* f, Gen&& nrm) {
    std::vector<uint16_t> b(n);
    f->resize(n);
    for (size_t i = 0; i < n; ++i) {
        b[i] = rad_f32_to_bf16(nrm() * sc);
        (*f)[i] = rad_bf16_to_f32(b[i]);
    }
    return b;
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed = 1) : s(seed ? seed : 1) {}
    uint64_t u64() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 2685821657736338717ULL;
    }
    float uniform() { return (float)((u64() >> 40) * (1.0 / 16777216.0)); }
    float normal() {
        const float u1 = std::max(uniform(), 1e-7f);
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * uniform());
    }
};

inline int launch(int (*fn)(const RadArgs*, RadStream), std::vector<RadTensor> ts,
                  std::vector<RadParam> ps, RadStream stream = nullptr) {
    RadArgs a{};
    a.t = ts.data(); a.n_t = (int)ts.size();
    a.p = ps.data(); a.n_p = (int)ps.size();
    return fn(&a, stream);
}

/* rel_l2 and the worst element relative to the reference's scale. */
inline bool close(const char* what, const std::vector<double>& ref,
                  const std::vector<float>& got, double tol, int width = 44) {
    double se = 0, sr = 0, worst = 0, scale = 1e-30;
    long nan = 0;
    for (double r : ref) scale = std::max(scale, std::fabs(r));
    for (size_t i = 0; i < ref.size(); ++i) {
        if (std::isnan(got[i])) { ++nan; continue; }
        const double e = std::fabs((double)got[i] - ref[i]);
        se += e * e;
        sr += ref[i] * ref[i];
        worst = std::max(worst, e / scale);
    }
    const double rel = std::sqrt(se / std::max(sr, 1e-30));
    const bool ok = nan == 0 && rel < tol && worst < 8 * tol;
    std::printf("  %-*s rel_l2 %.2e  worst %.2e  nan %ld  %s\n",
                width, what, rel, worst, nan, ok ? "PASS" : "FAIL");
    return ok;
}

}  /* namespace emu_test */

#endif  /* RAD_TEST_EMU_TEST_UTIL_H */
