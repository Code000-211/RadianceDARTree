/* mtp_law_util.h -- shared toy autoregressive law for mtp_block_test and mtp_rrs_test. */
#ifndef RAD_TEST_MTP_LAW_UTIL_H
#define RAD_TEST_MTP_LAW_UTIL_H

#include "rad_mtp_rrs.h"
#include "rad_spechub.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace rad_mtptest {

constexpr int V = 12;   /* larger than the head's top 8: target has mass off Q's support */

inline uint64_t H(uint64_t a) { return rad_mtp_rrs_mix(a); }

struct Law {
    int32_t pid[V];  float pval[V];  int pn = 0;
    double  p[V];
    int32_t qid[8];  float qval[8];
};

inline Law law_at(uint64_t prefix_hash, double head_noise, double sharp = 1.0) {
    Law L;
    float lt[V], lq[V];
    for (int i = 0; i < V; ++i) {
        lt[i] = (float)sharp * ((float)((H(prefix_hash * 131 + (uint64_t)i * 977 + 1) >> 40) % 3000) / 1000.0f - 1.5f);
        const float nz = (float)((H(prefix_hash * 257 + (uint64_t)i * 331 + 7) >> 40) % 3000) / 1000.0f - 1.5f;
        lq[i] = 0.75f * lt[i] + (float)(head_noise * sharp) * nz;
    }
    const uint64_t h = H(prefix_hash + 99);
    const int drop = h % 3 == 0 ? (int)((h >> 8) % V) : -1;
    double z = 0;
    for (int i = 0; i < V; ++i) { L.p[i] = 0; if (i != drop) { L.pid[L.pn] = i; L.pval[L.pn++] = lt[i]; } }
    for (int j = 0; j < L.pn; ++j) z += std::exp((double)L.pval[j]);
    for (int j = 0; j < L.pn; ++j) L.p[L.pid[j]] = std::exp((double)L.pval[j]) / z;
    int ord[V];
    for (int i = 0; i < V; ++i) ord[i] = i;
    std::stable_sort(ord, ord + V, [&](int a, int b) { return lq[a] > lq[b]; });
    for (int i = 0; i < 8; ++i) { L.qid[i] = ord[i]; L.qval[i] = lq[ord[i]]; }
    return L;
}

inline uint64_t child_hash(uint64_t ph, int tok) { return H(ph * 1000003ull + (uint64_t)tok + 17); }

inline int sample_law(const Law& L, uint64_t seed, uint64_t pos, uint64_t key) {
    double u = rad_spechub_uniform(seed, pos, key);
    int last = 0;
    for (int i = 0; i < V; ++i) {
        if (L.p[i] <= 0) continue;
        last = i;
        u -= L.p[i];
        if (u < 0) return i;
    }
    return last;
}

inline RadMtpCoupleDraw make_draw(uint64_t seed, uint64_t base) {
    RadMtpCoupleDraw d{};
    d.seed = seed; d.base = base; d.seq = 1; d.card = 0; d.mode = 1;
    return d;
}

}  /* namespace rad_mtptest */

#endif  /* RAD_TEST_MTP_LAW_UTIL_H */
