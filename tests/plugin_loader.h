/* plugin_loader.h -- shared test helper for loading kernel plugin op schemas via dlopen. */
#ifndef RAD_TEST_PLUGIN_LOADER_H
#define RAD_TEST_PLUGIN_LOADER_H

#include "rad_abi.h"

#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <initializer_list>
#include <map>
#include <stdexcept>
#include <string>

struct OpSpec {
    int n_operands = 0, n_req_operands = 0, n_required = 0, w_req = 0, w_max = 0, n_tab = 0;
};

struct LoadedSchemas {
    std::map<std::string, OpSpec> ops;
    bool r4d = false;
};

inline LoadedSchemas load_kernel_schemas(
    std::initializer_list<const char*> libs = { "libr4d.so", "libgeneric.so", "libref.so" }) {
    LoadedSchemas s;
    const char* home = std::getenv("RADIANCE_HOME");
    if (!home) return s;
    for (const char* lib : libs) {
        const std::string path = std::string(home) + "/kernels/" + lib;
        void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h) continue;
        auto count = (int (*)(void))dlsym(h, "rad_kernel_schema_count");
        auto at    = (const RadOpSchema* (*)(int))dlsym(h, "rad_kernel_schema_at");
        if (!count || !at) continue;
        for (int i = 0; i < count(); ++i) {
            const RadOpSchema* sc = at(i);
            if (!sc || !sc->op || s.ops.count(sc->op)) continue;
            OpSpec spec;
            spec.n_operands = sc->n_operands;
            for (int k = 0; sc->operands && k < sc->n_operands; ++k) {
                if (!sc->operands[k].optional) spec.n_req_operands = k + 1;
                if (sc->operands[k].role == RAD_OPD_WTAB) {
                    ++spec.n_tab;
                } else if (sc->operands[k].role == RAD_OPD_WEIGHT) {
                    ++spec.w_max;
                    if (!sc->operands[k].optional) ++spec.w_req;
                }
            }
            spec.n_required = spec.n_req_operands;
            s.ops[sc->op] = spec;
        }
        if (!std::strcmp(lib, "libr4d.so")) s.r4d = true;
    }
    return s;
}

inline const LoadedSchemas& loaded_schemas() {
    static const LoadedSchemas s = load_kernel_schemas();
    return s;
}

inline std::map<std::string, const RadOpSchema*> load_raw_schemas(const char* lib_name) {
    std::map<std::string, const RadOpSchema*> out;
    const char* home = std::getenv("RADIANCE_HOME");
    if (!home) return out;
    const std::string path = std::string(home) + "/kernels/" + lib_name;
    void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) return out;
    auto count = (int (*)(void))dlsym(h, "rad_kernel_schema_count");
    auto at    = (const RadOpSchema* (*)(int))dlsym(h, "rad_kernel_schema_at");
    if (count && at)
        for (int i = 0; i < count(); ++i)
            if (const RadOpSchema* sc = at(i); sc && sc->op) out[sc->op] = sc;
    return out;
}

/* RAII kernel plugin loader with automatic sibling libgeneric.so fallback for row() lookup. */
struct KernelPlugin {
    void* handle = nullptr;
    void* h_gen  = nullptr;
    int (*count)() = nullptr;
    const RadKernelInfo* (*at)(int) = nullptr;
    int (*gen_count)() = nullptr;
    const RadKernelInfo* (*gen_at)(int) = nullptr;

    KernelPlugin() = default;
    KernelPlugin(const KernelPlugin&) = delete;
    KernelPlugin& operator=(const KernelPlugin&) = delete;

    static std::string kernel_path(const char* name) {
        const char* home = std::getenv("RADIANCE_HOME");
        return std::string(home ? home : "") + "/kernels/" + name + ".so";
    }

    bool open(const char* path, bool load_generic = true) {
        if (!path || !*path) return false;
        handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!handle) return false;
        count = (int (*)())dlsym(handle, "rad_kernel_count");
        at    = (const RadKernelInfo* (*)(int))dlsym(handle, "rad_kernel_at");
        if (load_generic) {
            const std::string p(path);
            const size_t sl = p.find_last_of('/');
            const std::string gp =
                (sl == std::string::npos ? std::string() : p.substr(0, sl + 1)) + "libgeneric.so";
            if ((h_gen = dlopen(gp.c_str(), RTLD_NOW | RTLD_LOCAL))) {
                gen_count = (int (*)())dlsym(h_gen, "rad_kernel_count");
                gen_at    = (const RadKernelInfo* (*)(int))dlsym(h_gen, "rad_kernel_at");
            }
        }
        return count && at;
    }

    bool open_named(const char* name, bool load_generic = true) {
        return open(kernel_path(name).c_str(), load_generic);
    }

    void open_or_throw(const char* path, bool load_generic = true) {
        if (!open(path, load_generic)) {
            const char* err = dlerror();
            throw std::runtime_error(err ? err : std::string("failed to open ") + (path ? path : ""));
        }
    }

    void open_named_or_throw(const char* name, bool load_generic = true) {
        if (!open_named(name, load_generic)) {
            const char* err = dlerror();
            throw std::runtime_error(err ? err : std::string("failed to open ") + (name ? name : ""));
        }
    }

    bool open_raw(const char* path) {
        if (!path || !*path) return false;
        handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        return handle != nullptr;
    }

    template <class Fn>
    Fn sym(const char* name) const {
        return handle ? reinterpret_cast<Fn>(dlsym(handle, name)) : nullptr;
    }

    template <class Pred>
    const RadKernelInfo* find_if(Pred&& pred) const {
        if (count && at)
            for (int i = 0; i < count(); ++i) {
                const RadKernelInfo* r = at(i);
                if (r && pred(r)) return r;
            }
        if (gen_count && gen_at)
            for (int i = 0; i < gen_count(); ++i) {
                const RadKernelInfo* r = gen_at(i);
                if (r && pred(r)) return r;
            }
        return nullptr;
    }

    const RadKernelInfo* row(const char* name) const {
        return find_if([name](const RadKernelInfo* r) {
            return r->name && std::strcmp(r->name, name) == 0;
        });
    }

    const RadKernelInfo* row_or_throw(const char* name, const char* op = nullptr,
                                      bool require_device_launch = false) const {
        const RadKernelInfo* k = find_if([name, op, require_device_launch](const RadKernelInfo* r) {
            if (!r->name || std::strcmp(r->name, name) != 0) return false;
            if (op && (!r->op || std::strcmp(r->op, op) != 0)) return false;
            if (require_device_launch && (r->domain != RAD_DOMAIN_DEVICE || !r->launch)) return false;
            return true;
        });
        if (!k) throw std::runtime_error(std::string("missing catalogue row: ") + name);
        return k;
    }

    ~KernelPlugin() {
        if (h_gen) dlclose(h_gen);
        if (handle) dlclose(handle);
    }
};

#endif  /* RAD_TEST_PLUGIN_LOADER_H */
