/* r3d_sample_topk_ab -- sample_topk against itself, byte for byte, and against a host oracle.
 *
 *   r3d_sample_topk_ab <libr3d.so> [<libr3d-old.so>] [<case-name substring>]
 *
 * The optional third argument runs only the cases whose name contains it, which is how a single
 * shape was hammered while the select's shared-memory handoff was being debugged.
 *
 * The first library is the one under test. With a second it is the "old" library, and every case
 * must reproduce the old one's cand_idx / cand_val / pairs planes byte for byte -- the claim that
 * the radix select's set is the pool pass's set. The exception is a row holding +infinity: the pool
 * pass drops those logits (it returns the best finite values instead), so the +infinity cases
 * are held to the oracle only. With one library the same cases are only held to
 * the oracle.
 *
 * Every case also has a host oracle: the k best (value descending, column ascending) of the row's
 * non-NaN logits, computed on the CPU by sorting, with the same holes the kernel writes. A/B
 * equality alone would pass two libraries that are wrong the same way (the reason this file exists
 * rather than trusting rad-kbench).
 *
 * The cases are the decode shapes the Ling-3.0 tiny model issues -- n_vocab 157184, M 1 and 2, a
 * 1024-wide candidate buffer -- at top_k 0 (the whole width, the eval harness's default request),
 * 1024, 64, 40, 17, 1 and 300, over logits that stress the order: random values, exact ties across
 * the k boundary, a whole row of one value, -0.0 beside +0.0 at the boundary, masked (-inf)
 * tails, +infinity scattered and +infinity in more than k columns, scattered NaNs, and a NaN first element (the reference's seed quirk). Pitched operands
 * (lg_ld, ci_ld, cv_ld, pairs_ld above their extents), an unaligned logits base, and a nonzero
 * vocab_off are covered too, and `pairs` is tested present and absent.
 *
 * Timing: hipEvent, 50 calls a case, for both libraries. It is a wall-clock comparison of the op,
 * not a claim about a step.
 *
 * Build (in the ROCm 10.1 image, against the installed radiance):
 *   clang++ -O2 -std=c++17 tests/r3d_sample_topk_ab.cpp -I <prefix>/include/radiance \
 *       --offload-arch=gfx1100 -lamdhip64 -ldl -o r3d_sample_topk_ab
 */
#include <hip/hip_runtime.h>

#include "rad_sample.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

namespace {

[[noreturn]] void die(const char* what) {
    std::fprintf(stderr, "r3d_sample_topk_ab: %s\n", what);
    std::exit(2);
}

void hip_check(hipError_t s, const char* what) {
    if (s != hipSuccess) {
        std::fprintf(stderr, "r3d_sample_topk_ab: %s: %s\n", what, hipGetErrorString(s));
        std::exit(2);
    }
}

struct TopkFnSig {
    using Fn = int (*)(long lg, long params, long ci, long cv, long pairs, int M, int n_vocab,
                       int n_cand, long long lg_ld, long long ci_ld, long long cv_ld,
                       long long pairs_ld, int vocab_off, long stream);
};

struct Lib {
    void* h = nullptr;
    TopkFnSig::Fn topk = nullptr;
};

Lib load(const char* path) {
    Lib l;
    l.h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!l.h) die(dlerror());
    l.topk = reinterpret_cast<TopkFnSig::Fn>(dlsym(l.h, "r3d_sample_topk"));
    if (!l.topk) die("the plugin does not export r3d_sample_topk");
    return l;
}

/* xorshift64, so a case is the same on every run and on every library. */
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint64_t next() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return s;
    }
    double unit() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }
    float uniform(float a, float b) { return a + (float)unit() * (b - a); }
    uint32_t bits() { return (uint32_t)(next() >> 32); }
};

enum Pattern {
    P_RANDOM,       /* a softmax-like spread of distinct values */
    P_UNIFORM_BITS, /* random finite f32 bit patterns: every exponent, both signs */
    P_TIES,         /* values from a small set: exact ties everywhere */
    P_TIES_AT_K,    /* the top 2k values are one single value */
    P_ONE_VALUE,    /* the whole row is 0.75 */
    P_ZEROS,        /* -0.0 and +0.0 at the boundary */
    P_MASKED,       /* a finite head, -infinity tail */
    P_NAN_SCATTER,  /* NaNs everywhere but the first element, plenty of real values left */
    P_NAN_FIRST,    /* the reference's seed quirk */
    P_POSINF,       /* a few +infinity values scattered through a finite row */
    P_POSINF_AT_K,  /* +infinity in more than k columns, with NaNs and -infinity among them */
};

const char* pattern_name(Pattern p) {
    switch (p) {
        case P_RANDOM: return "random";
        case P_UNIFORM_BITS: return "uniform-bits";
        case P_TIES: return "ties";
        case P_TIES_AT_K: return "ties-at-k";
        case P_ONE_VALUE: return "one-value";
        case P_ZEROS: return "zeros";
        case P_MASKED: return "masked";
        case P_NAN_SCATTER: return "nan-scatter";
        case P_NAN_FIRST: return "nan-first";
        case P_POSINF: return "posinf";
        case P_POSINF_AT_K: return "posinf-at-k";
    }
    return "?";
}

void fill(std::vector<float>& row, Pattern p, uint64_t seed, uint32_t k) {
    Rng rng(seed);
    const size_t n = row.size();
    switch (p) {
        case P_RANDOM:
            for (size_t i = 0; i < n; ++i) {
                /* A spread with a heavy head: sum of two uniforms, then a wide scale. */
                row[i] = (rng.uniform(-1.0f, 1.0f) + rng.uniform(-1.0f, 1.0f)) * rng.uniform(0.5f, 6.0f);
            }
            break;
        case P_UNIFORM_BITS:
            for (size_t i = 0; i < n; ++i) {
                uint32_t u = rng.bits() & 0x7f7fffffu;   /* finite: no all-ones exponent */
                if (rng.bits() & 1u) u |= 0x80000000u;   /* and a random sign */
                std::memcpy(&row[i], &u, 4);
            }
            break;
        case P_TIES: {
            static const float v[] = { -0.0f, 0.0f, 0.5f, 1.25f, 2.0f, 3.5f, 7.0f, -1.0f, 100.0f };
            for (size_t i = 0; i < n; ++i) row[i] = v[rng.bits() % (sizeof(v) / sizeof(v[0]))];
            break;
        }
        case P_TIES_AT_K:
            for (size_t i = 0; i < n; ++i) row[i] = -5.0f;
            for (size_t i = 0; i < 2 * (size_t)k + 333 && i < n; ++i) row[i] = 2.5f;
            break;
        case P_ONE_VALUE:
            for (size_t i = 0; i < n; ++i) row[i] = 0.75f;
            break;
        case P_ZEROS:
            for (size_t i = 0; i < n; ++i) {
                /* The first k+17 columns alternate -0.0 and +0.0 above everything else. */
                if (i < (size_t)k + 17) row[i] = (i & 1u) ? 0.0f : -0.0f;
                else row[i] = -rng.uniform(1.0f, 4.0f);
            }
            break;
        case P_MASKED:
            for (size_t i = 0; i < n; ++i)
                row[i] = i < (size_t)k + 700 ? rng.uniform(-3.0f, 3.0f) : -INFINITY;
            break;
        case P_NAN_SCATTER:
            for (size_t i = 0; i < n; ++i) {
                row[i] = rng.uniform(-2.0f, 2.0f);
                if (i > 0 && (rng.bits() & 0x3ffu) == 0) row[i] = NAN;
            }
            break;
        case P_NAN_FIRST:
            for (size_t i = 0; i < n; ++i) row[i] = rng.uniform(-2.0f, 2.0f);
            row[0] = NAN;
            break;
        case P_POSINF:
            for (size_t i = 0; i < n; ++i) {
                row[i] = rng.uniform(-2.0f, 2.0f);
                if ((rng.bits() & 0x1fffu) == 0) row[i] = INFINITY;
            }
            row[n - 1] = INFINITY;              /* and one in the last column */
            break;
        case P_POSINF_AT_K:
            for (size_t i = 0; i < n; ++i) {
                row[i] = rng.uniform(-2.0f, 2.0f);
                if (i % 97 == 3) row[i] = INFINITY;        /* ~1620 of them in a 157184 row */
                else if (i > 0 && i % 211 == 5) row[i] = NAN;
                else if (i % 13 == 7) row[i] = -INFINITY;
            }
            break;
    }
}

struct Pair {
    float v;
    uint32_t i;
};

/* (-value, +column), the reference's total order. NaN is not in the set; -0.0 == +0.0 falls to
 * the column. */
bool ref_better(const Pair& a, const Pair& b) {
    return a.v > b.v || (a.v == b.v && a.i < b.i);
}

struct Expect {
    std::vector<int32_t> ci;
    std::vector<float> cv;
};

/* The host oracle: the k best of the row, holes after them, exactly the planes sample_topk owns. */
Expect oracle(const std::vector<float>& lg, int32_t k, int32_t n_cand, int32_t vocab_off,
              std::vector<int32_t>* pp) {
    Expect e;
    e.ci.assign((size_t)n_cand, -1);
    e.cv.assign((size_t)n_cand, -INFINITY);
    if (pp) {
        pp->assign((size_t)2 * n_cand, -1);
        for (int32_t r = 0; r < n_cand; ++r) (*pp)[2 * r + 1] = (int32_t)0xff800000u;
    }

    if (lg[0] != lg[0]) {                       /* the seed quirk: k copies of (column 0, NaN) */
        for (int32_t r = 0; r < k; ++r) {
            e.ci[r] = 0;
            e.cv[r] = lg[0];
            if (pp) {
                (*pp)[2 * r] = vocab_off;
                std::memcpy(&(*pp)[2 * r + 1], &lg[0], 4);
            }
        }
        return e;
    }

    std::vector<Pair> all;
    all.reserve(lg.size());
    for (size_t i = 0; i < lg.size(); ++i)
        if (lg[i] == lg[i]) all.push_back(Pair{ lg[i], (uint32_t)i });
    const int32_t take = (int32_t)std::min<size_t>((size_t)k, all.size());
    if (take > 0) {
        std::partial_sort(all.begin(), all.begin() + take, all.end(), ref_better);
        for (int32_t r = 0; r < take; ++r) {
            e.ci[r] = (int32_t)all[r].i;
            e.cv[r] = all[r].v;
            if (pp) {
                (*pp)[2 * r] = (int32_t)(all[r].i + (uint32_t)vocab_off);
                std::memcpy(&(*pp)[2 * r + 1], &all[r].v, 4);
            }
        }
    }
    return e;
}

/* ------------------------------------------------------------------ the case machinery */

struct Case {
    const char* name;
    Pattern pat[2];
    int nrow;
    int32_t n_vocab;
    int32_t n_cand;
    int32_t top_k;
    int32_t vocab_off;
    bool pairs;
    long long lg_ld_extra;   /* added to n_vocab */
    long long cand_ld_extra; /* added to n_cand, for ci/cv/pairs pitches */
    long long lg_base_off;   /* elements to offset the logits base by (alignment) */
};

long g_pass = 0, g_fail = 0;
const char* g_cur = "";
bool g_case_bad = false;

void check_bytes(const char* what, const void* a, const void* b, size_t n) {
    if (std::memcmp(a, b, n) != 0) {
        ++g_fail;
        g_case_bad = true;
        const uint8_t* x = (const uint8_t*)a;
        const uint8_t* y = (const uint8_t*)b;
        size_t at = 0;
        while (at < n && x[at] == y[at]) ++at;
        std::fprintf(stderr, "FAIL %s: %s differs at byte %zu (of %zu)\n", g_cur, what, at, n);
    } else {
        ++g_pass;
    }
}

/* Both libraries on one case, plus the oracle, plus timing. */
void run_case(const Case& cs, const Lib& newlib, const Lib* oldlib) {
    g_cur = cs.name;
    const int32_t M = cs.nrow;
    const long long lg_ld = cs.n_vocab + cs.lg_ld_extra;
    const long long ci_ld = cs.n_cand + cs.cand_ld_extra;
    const long long cv_ld = ci_ld;
    const long long pairs_ld = 2 * (long long)cs.n_cand + cs.cand_ld_extra;
    const int32_t k = cs.top_k <= 0 || cs.top_k > cs.n_cand ? cs.n_cand : cs.top_k;

    /* Host logits, one pattern a row. */
    std::vector<std::vector<float>> rows((size_t)M);
    std::vector<float> lg((size_t)M * lg_ld + cs.lg_base_off, -12345.0f);
    for (int r = 0; r < M; ++r) {
        rows[r].resize((size_t)cs.n_vocab);
        fill(rows[r], cs.pat[r], 0x1234567ull + 977ull * (uint64_t)r, (uint32_t)k);
        std::copy(rows[r].begin(), rows[r].end(), lg.begin() + cs.lg_base_off + (size_t)r * lg_ld);
    }
    std::vector<RadSampleParams> pr((size_t)M);
    std::memset(pr.data(), 0, pr.size() * sizeof(RadSampleParams));
    for (int r = 0; r < M; ++r) { pr[r].top_k = cs.top_k; pr[r].temp = 1.0f; }

    const size_t ci_n = (size_t)M * ci_ld, cv_n = (size_t)M * cv_ld;
    const size_t pr_n = cs.pairs ? (size_t)M * pairs_ld : 0;

    std::vector<int32_t> h_ci(ci_n), h_ci2(ci_n), h_pp(pr_n), h_pp2(pr_n);
    std::vector<float> h_cv(cv_n), h_cv2(cv_n);
    for (size_t i = 0; i < ci_n; ++i) { h_ci[i] = 0x5a5a5a5a; h_ci2[i] = 0x5a5a5a5a; }
    for (size_t i = 0; i < cv_n; ++i) { h_cv[i] = -777.0f; h_cv2[i] = -777.0f; }
    for (size_t i = 0; i < pr_n; ++i) { h_pp[i] = 0x5a5a5a5a; h_pp2[i] = 0x5a5a5a5a; }

    float* d_lg = nullptr; float* d_pr = nullptr;
    int32_t* d_ci[2] = { nullptr, nullptr }; float* d_cv[2] = { nullptr, nullptr };
    int32_t* d_pp[2] = { nullptr, nullptr };
    hip_check(hipMalloc(&d_lg, lg.size() * 4), "hipMalloc lg");
    hip_check(hipMalloc(&d_pr, pr.size() * sizeof(RadSampleParams)), "hipMalloc params");
    for (int w = 0; w < 2; ++w) {
        hip_check(hipMalloc(&d_ci[w], std::max<size_t>(ci_n, 1) * 4), "hipMalloc ci");
        hip_check(hipMalloc(&d_cv[w], std::max<size_t>(cv_n, 1) * 4), "hipMalloc cv");
        if (cs.pairs) hip_check(hipMalloc(&d_pp[w], std::max<size_t>(pr_n, 1) * 4), "hipMalloc pairs");
        hip_check(hipMemset(d_ci[w], 0x5a, std::max<size_t>(ci_n, 1) * 4), "memset ci");
        hip_check(hipMemset(d_cv[w], 0xa5, std::max<size_t>(cv_n, 1) * 4), "memset cv");
        if (cs.pairs) hip_check(hipMemset(d_pp[w], 0x5a, std::max<size_t>(pr_n, 1) * 4), "memset p");
    }
    hip_check(hipMemcpy(d_lg, lg.data(), lg.size() * 4, hipMemcpyHostToDevice), "copy lg");
    hip_check(hipMemcpy(d_pr, pr.data(), pr.size() * sizeof(RadSampleParams),
                        hipMemcpyHostToDevice), "copy params");

    const long long lg_addr = (long long)(uintptr_t)(d_lg + cs.lg_base_off);
    auto call = [&](const Lib& lib, int w) {
        return lib.topk(lg_addr, (long)(uintptr_t)d_pr, (long)(uintptr_t)d_ci[w],
                        (long)(uintptr_t)d_cv[w],
                        cs.pairs ? (long)(uintptr_t)d_pp[w] : 0, M, cs.n_vocab, cs.n_cand, lg_ld,
                        ci_ld, cv_ld, cs.pairs ? pairs_ld : 0, cs.vocab_off, 0);
    };

    g_case_bad = false;
    const int rc_new = call(newlib, 0);
    int rc_old = 0;
    if (rc_new != 0) { ++g_fail; std::fprintf(stderr, "FAIL %s: new returned %d\n", g_cur, rc_new); }
    if (oldlib) {
        rc_old = call(*oldlib, 1);
        if (rc_old != 0) { ++g_fail; std::fprintf(stderr, "FAIL %s: old returned %d\n", g_cur, rc_old); }
    }
    hip_check(hipDeviceSynchronize(), "sync");
    hip_check(hipMemcpy(h_ci.data(), d_ci[0], ci_n * 4, hipMemcpyDeviceToHost), "copy ci");
    hip_check(hipMemcpy(h_cv.data(), d_cv[0], cv_n * 4, hipMemcpyDeviceToHost), "copy cv");
    if (cs.pairs)
        hip_check(hipMemcpy(h_pp.data(), d_pp[0], pr_n * 4, hipMemcpyDeviceToHost), "copy pairs");
    if (oldlib) {
        hip_check(hipMemcpy(h_ci2.data(), d_ci[1], ci_n * 4, hipMemcpyDeviceToHost), "copy ci2");
        hip_check(hipMemcpy(h_cv2.data(), d_cv[1], cv_n * 4, hipMemcpyDeviceToHost), "copy cv2");
        if (cs.pairs)
            hip_check(hipMemcpy(h_pp2.data(), d_pp[1], pr_n * 4, hipMemcpyDeviceToHost), "copy p2");
        /* The pool pass seeds its threshold from the row and never admits +infinity, so a row
         * that holds one has no old answer to match: those cases are held to the oracle alone. */
        bool posinf = false;
        for (int r = 0; r < M; ++r)
            posinf |= cs.pat[r] == P_POSINF || cs.pat[r] == P_POSINF_AT_K;
        if (!posinf) {
            check_bytes("cand_idx (old)", h_ci.data(), h_ci2.data(), ci_n * 4);
            check_bytes("cand_val (old)", h_cv.data(), h_cv2.data(), cv_n * 4);
            if (cs.pairs) check_bytes("pairs (old)", h_pp.data(), h_pp2.data(), pr_n * 4);
        }
    }

    /* The oracle, on the same planes (pitched rows are compared row by row). */
    for (int r = 0; r < M; ++r) {
        std::vector<int32_t> op;
        const Expect e = oracle(rows[r], k, cs.n_cand, cs.vocab_off, cs.pairs ? &op : nullptr);
        check_bytes("cand_idx (oracle)", h_ci.data() + (size_t)r * ci_ld, e.ci.data(),
                    (size_t)cs.n_cand * 4);
        check_bytes("cand_val (oracle)", h_cv.data() + (size_t)r * cv_ld, e.cv.data(),
                    (size_t)cs.n_cand * 4);
        if (cs.pairs)
            check_bytes("pairs (oracle)", h_pp.data() + (size_t)r * pairs_ld, op.data(),
                        (size_t)2 * cs.n_cand * 4);
    }

    /* Timing: 50 back-to-back calls, one event pair. */
    const int iters = 50;
    auto time_it = [&](const Lib& lib, int w) {
        hipEvent_t a, b;
        hip_check(hipEventCreate(&a), "event");
        hip_check(hipEventCreate(&b), "event");
        for (int i = 0; i < 10; ++i) call(lib, w);          /* warm */
        hip_check(hipEventRecord(a), "record");
        for (int i = 0; i < iters; ++i) call(lib, w);
        hip_check(hipEventRecord(b), "record");
        hip_check(hipEventSynchronize(b), "sync");
        float ms = 0.0f;
        hip_check(hipEventElapsedTime(&ms, a, b), "elapsed");
        hip_check(hipEventDestroy(a), "destroy");
        hip_check(hipEventDestroy(b), "destroy");
        return (double)ms * 1000.0 / iters;
    };
    if (g_case_bad) {
        /* First 6 candidates of the two libraries and, as an int view, the expected row. */
        std::printf("  new ci/cv:");
        for (int i = 0; i < 6; ++i) std::printf(" (%d, %.9g)", h_ci[i], (double)h_cv[i]);
        std::printf("\n");
        if (oldlib) {
            std::printf("  old ci/cv:");
            for (int i = 0; i < 6; ++i) std::printf(" (%d, %.9g)", h_ci2[i], (double)h_cv2[i]);
            std::printf("\n");
        }
        std::printf("  oracle  :");
        {
            const Expect e = oracle(rows[0], k, cs.n_cand, cs.vocab_off, nullptr);
            for (int i = 0; i < 6; ++i) std::printf(" (%d, %.9g)", e.ci[i], (double)e.cv[i]);
        }
        std::printf("\n");
        std::fflush(stdout);
    }

    const double us_new = time_it(newlib, 0);
    double us_old = 0.0;
    if (oldlib) us_old = time_it(*oldlib, 1);

    std::printf("%-34s M=%d vocab=%d cand=%d k=%-4d pairs=%d off=%-5d | new %8.2f us%s%s\n",
                cs.name, M, cs.n_vocab, cs.n_cand, k, (int)cs.pairs, cs.vocab_off, us_new,
                oldlib ? " | old " : "", oldlib ? std::to_string(us_old).c_str() : "");
    std::fflush(stdout);

    hip_check(hipFree(d_lg), "free");
    hip_check(hipFree(d_pr), "free");
    for (int w = 0; w < 2; ++w) {
        hip_check(hipFree(d_ci[w]), "free");
        hip_check(hipFree(d_cv[w]), "free");
        if (cs.pairs) hip_check(hipFree(d_pp[w]), "free");
    }
}

int device_is_gfx1100() {
    hipDeviceProp_t p{};
    if (hipGetDeviceProperties(&p, 0) != hipSuccess) return 0;
    return std::strncmp(p.gcnArchName, "gfx1100", 7) == 0;
}

}  /* namespace */

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                     "usage: r3d_sample_topk_ab <libr3d.so> [<libr3d-old.so>] [<case substring>]\n");
        return 2;
    }
    if (!device_is_gfx1100()) {
        std::fprintf(stderr, "r3d_sample_topk_ab: not a gfx1100 card; skipping\n");
        return 77;
    }
    const Lib newlib = load(argv[1]);
    Lib oldlib;
    if (argc > 2) oldlib = load(argv[2]);
    hip_check(hipSetDevice(0), "set device");

    const int32_t NV = 157184, NC = 1024;
    const Case cases[] = {
        /* The decode shapes the engine sends: M 1 and 2, the full 1024-wide set and the narrow ones. */
        { "random k=whole",     { P_RANDOM, P_RANDOM }, 1, NV, NC, 0,    0, true, 0, 0, 0 },
        { "random k=whole M=2", { P_RANDOM, P_UNIFORM_BITS }, 2, NV, NC, 0, 0, true, 0, 0, 0 },
        { "random k=1024",      { P_RANDOM, P_RANDOM }, 1, NV, NC, 1024, 0, true, 0, 0, 0 },
        { "random k=64",        { P_RANDOM, P_RANDOM }, 1, NV, NC, 64,   0, true, 0, 0, 0 },
        { "random k=40",        { P_RANDOM, P_RANDOM }, 1, NV, NC, 40,   0, true, 0, 0, 0 },
        { "random k=17",        { P_RANDOM, P_RANDOM }, 1, NV, NC, 17,   0, true, 0, 0, 0 },
        { "random k=1",         { P_RANDOM, P_RANDOM }, 1, NV, NC, 1,    0, true, 0, 0, 0 },
        { "random k=300 M=2",   { P_RANDOM, P_MASKED }, 2, NV, NC, 300,  0, true, 0, 0, 0 },
        /* The order's corners. */
        { "uniform-bits k=whole", { P_UNIFORM_BITS, P_UNIFORM_BITS }, 1, NV, NC, 0, 0, true, 0, 0, 0 },
        { "ties k=whole",       { P_TIES, P_TIES }, 1, NV, NC, 0,   0, true, 0, 0, 0 },
        { "ties k=40",          { P_TIES, P_TIES }, 1, NV, NC, 40,  0, true, 0, 0, 0 },
        { "ties-at-k k=whole",  { P_TIES_AT_K, P_TIES_AT_K }, 1, NV, NC, 0,  0, true, 0, 0, 0 },
        { "ties-at-k k=64",     { P_TIES_AT_K, P_TIES_AT_K }, 1, NV, NC, 64, 0, true, 0, 0, 0 },
        { "one-value k=whole",  { P_ONE_VALUE, P_ONE_VALUE }, 1, NV, NC, 0,  0, true, 0, 0, 0 },
        { "one-value k=1",      { P_ONE_VALUE, P_ONE_VALUE }, 1, NV, NC, 1,  0, true, 0, 0, 0 },
        { "zeros k=whole",      { P_ZEROS, P_ZEROS }, 1, NV, NC, 0,   0, true, 0, 0, 0 },
        { "zeros k=40",         { P_ZEROS, P_ZEROS }, 1, NV, NC, 40,  0, true, 0, 0, 0 },
        { "masked k=whole",     { P_MASKED, P_MASKED }, 1, NV, NC, 0, 0, true, 0, 0, 0 },
        { "nan-scatter k=whole", { P_NAN_SCATTER, P_NAN_SCATTER }, 1, NV, NC, 0, 0, true, 0, 0, 0 },
        { "nan-first k=whole",  { P_NAN_FIRST, P_NAN_FIRST }, 1, NV, NC, 0, 0, true, 0, 0, 0 },
        { "nan-first k=40",     { P_NAN_FIRST, P_NAN_FIRST }, 1, NV, NC, 40, 0, true, 0, 0, 0 },
        { "posinf k=whole",     { P_POSINF, P_POSINF }, 1, NV, NC, 0, 0, true, 0, 0, 0 },
        { "posinf k=1",         { P_POSINF, P_POSINF }, 1, NV, NC, 1, 0, true, 0, 0, 0 },
        { "posinf-at-k k=whole", { P_POSINF_AT_K, P_POSINF_AT_K }, 1, NV, NC, 0, 0, true, 0, 0, 0 },
        { "posinf-at-k k=40 M=2", { P_POSINF_AT_K, P_POSINF }, 2, NV, NC, 40, 0, true, 0, 0, 0 },
        /* Geometry: pitches, an unaligned base, vocab_off, and no pairs plane. */
        { "pitched k=whole",    { P_RANDOM, P_RANDOM }, 1, NV, NC, 0, 0, true, 64, 24, 0 },
        { "pitched M=2 k=40",   { P_TIES, P_RANDOM }, 2, NV, NC, 40, 0, true, 8, 8, 0 },
        { "unaligned k=whole",  { P_RANDOM, P_RANDOM }, 1, NV, NC, 0, 0, true, 0, 0, 1 },
        { "no pairs k=whole",   { P_TIES, P_TIES }, 1, NV, NC, 0, 0, false, 0, 0, 0 },
        { "vocab_off k=whole",  { P_RANDOM, P_RANDOM }, 1, NV, NC, 0, 1234, true, 0, 0, 0 },
        { "narrow buffer k=16", { P_TIES, P_TIES }, 1, NV, 16, 0, 0, true, 0, 0, 0 },
        { "narrow buffer k=40", { P_RANDOM, P_RANDOM }, 1, NV, 40, 40, 0, true, 0, 0, 0 },
    };

    const char* only = argc > 3 ? argv[3] : nullptr;
    for (const Case& cs : cases) {
        if (only && !std::strstr(cs.name, only)) continue;
        run_case(cs, newlib, argc > 2 ? &oldlib : nullptr);
    }

    std::printf("\n%d PASS, %d FAIL\n", (int)g_pass, (int)g_fail);
    std::printf("%s: %d failure(s)\n", g_fail ? "FAIL" : "PASS", (int)g_fail);
    return g_fail ? 1 : 0;
}
