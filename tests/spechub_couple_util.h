/* spechub_couple_util.h -- shared probability & target-law helpers for spechub coupling tests. */
#ifndef RAD_TEST_SPECHUB_COUPLE_UTIL_H
#define RAD_TEST_SPECHUB_COUPLE_UTIL_H

#include "rad_sample.h"
#include "rad_spechub.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace rad_couple {

/* Upper tail of a chi-square with k degrees of freedom (Wilson-Hilferty). */
inline double chi2_tail(double x, int k) {
    if (k <= 0) return 1.0;
    const double z = (std::cbrt(x / k) - (1 - 2.0 / (9 * k))) / std::sqrt(2.0 / (9 * k));
    return 0.5 * std::erfc(z / std::sqrt(2.0));
}

/* FP64 softmax over live candidate ids at finite values, indexed by token id. */
inline std::vector<double> target_law(const std::vector<int32_t>& ids, const std::vector<float>& v,
                                      int vocab) {
    std::vector<double> P((size_t)vocab, 0.0);
    float top = -INFINITY;
    for (size_t j = 0; j < ids.size(); ++j)
        if (ids[j] >= 0 && v[j] > top) top = v[j];
    double s = 0;
    for (size_t j = 0; j < ids.size(); ++j)
        if (ids[j] >= 0 && v[j] != -INFINITY) {
            const double w = std::exp((double)v[j] - top);
            P[(size_t)ids[j]] += w;
            s += w;
        }
    for (double& p : P) p /= s;
    return P;
}

/* Decaying non-uniform target candidate plane over ids [0, n). */
inline void target_plane(int n, std::vector<int32_t>* ids, std::vector<float>* val) {
    ids->clear();
    val->clear();
    for (int i = 0; i < n; ++i) {
        ids->push_back(i);
        val->push_back(-0.15f * (float)i);
    }
}

/* Sampler candidate plane: temperature, top-k, top-p; dropped entries as (-1, -inf). */
inline void cut_plane(const std::vector<float>& l, float temp, int top_k, float top_p,
                      std::vector<int32_t>* ids, std::vector<float>* v) {
    const int n = (int)l.size();
    std::vector<int> ord((size_t)n);
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(),
              [&](int a, int b) { return l[a] > l[b] || (l[a] == l[b] && a < b); });
    const int k = top_k > 0 && top_k < n ? top_k : n;
    ids->assign((size_t)n, -1);
    v->assign((size_t)n, -INFINITY);
    for (int i = 0; i < k; ++i) {
        (*ids)[(size_t)i] = ord[(size_t)i];
        (*v)[(size_t)i]   = l[ord[(size_t)i]] / temp;
    }
    if (top_p < 1.0f) {
        const float mx = (*v)[0];
        float sum = 0;
        for (int i = 0; i < k; ++i) sum += std::exp((*v)[(size_t)i] - mx);
        float cum = 0;
        int cut = k;
        for (int i = 0; i < k; ++i) {
            cum += std::exp((*v)[(size_t)i] - mx) / sum;
            if (cum >= top_p) { cut = i + 1; break; }
        }
        for (int i = cut; i < k; ++i) { (*ids)[(size_t)i] = -1; (*v)[(size_t)i] = -INFINITY; }
    }
}

/* f32 inverse-CDF pick matching sample_pick. */
inline int32_t f32_pick(const std::vector<int32_t>& ids, const std::vector<float>& v,
                        uint64_t seed, uint64_t pos) {
    float mx = -INFINITY, sum = 0;
    for (size_t i = 0; i < ids.size(); ++i) if (ids[i] >= 0) mx = std::max(mx, v[i]);
    for (size_t i = 0; i < ids.size(); ++i) if (ids[i] >= 0) sum += std::exp(v[i] - mx);
    const float u = rad_sample_uniform01(seed ^ RAD_SAMPLE_KEY_PICK, pos);
    float cum = 0;
    int32_t last = -1;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] < 0) continue;
        if (v[i] > -INFINITY) last = ids[i];
        cum += std::exp(v[i] - mx) / sum;
        if (u < cum) return ids[i];
    }
    return last;
}

}  /* namespace rad_couple */

#endif  /* RAD_TEST_SPECHUB_COUPLE_UTIL_H */
