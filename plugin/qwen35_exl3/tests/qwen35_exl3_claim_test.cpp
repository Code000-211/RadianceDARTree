/* qwen35_exl3_claim_test.cpp -- the (arch_id, quant) pair each .so claims, read through the two ABI calls the
 * loader makes (core/plugin/loader.cpp: rad_arch_id, rad_arch_quant). The pair is the selection key: the
 * recipe's `--set quantization_config.quant_method=exl3` makes the container's descriptor `exl3`, and this
 * pair is what rad-convert and the engine select on. A container whose descriptor no plugin claims is
 * refused by name before anything is written (core/build/startup.cpp). */
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <string>

namespace {

int FAILS = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        ++FAILS;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

/* The claim of one .so, by the same two symbols the loader reads. */
void claims(const std::string& so, const char* want_id, const char* want_quant) {
    void* h = dlopen(so.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        std::fprintf(stderr, "%s: %s\n", so.c_str(), dlerror());
        exit(2);
    }
    const auto id_fn = reinterpret_cast<const char* (*)()>(dlsym(h, "rad_arch_id"));
    const auto q_fn = reinterpret_cast<const char* (*)()>(dlsym(h, "rad_arch_quant"));
    check(id_fn != nullptr, "rad_arch_id");
    check(q_fn != nullptr, "rad_arch_quant");
    if (id_fn) check(std::string(id_fn()) == want_id, "rad_arch_id");
    if (q_fn) check(std::string(q_fn()) == want_quant, "rad_arch_quant");
    dlclose(h);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s qwen35_exl3.so qwen35moe_exl3.so\n", argv[0]);
        return 2;
    }
    claims(argv[1], "qwen35", "exl3");
    claims(argv[2], "qwen35moe", "exl3");
    if (FAILS) {
        std::fprintf(stderr, "%d check(s) failed\n", FAILS);
        return 1;
    }
    return 0;
}
