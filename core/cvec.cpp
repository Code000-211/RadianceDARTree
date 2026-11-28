/* cvec.cpp -- loading and validating a GGUF control vector (core/cvec.h). The reader is
 * core/text/gguf.cpp, which maps the file and sizes its tensors. */
#include "cvec.h"
#include "rad_core.h"

#include "text/gguf.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sys/stat.h>
#include <unistd.h>

#include "util/json.h"

namespace rad {
namespace {

/* FNV-1a, continued from `h`. */
uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

/* FNV-1a over the table, so two different vectors never share a cache partition. */
uint64_t hash_table(const ControlVector& cv) {
    uint64_t h = fnv(cv.dir.data(), cv.dir.size() * sizeof(float));
    h = fnv(cv.scales.data(), cv.scales.size() * sizeof(float), h);
    return h ? h : 1ull;
}

}  /* namespace */

std::string control_vector_sidecar_path(const std::string& model_path) {
    const size_t slash = model_path.find_last_of("/\\");
    const size_t dot   = model_path.find_last_of('.');
    const bool has_ext = dot != std::string::npos && (slash == std::string::npos || dot > slash);
    return (has_ext ? model_path.substr(0, dot) : model_path) + ".control-vector.gguf";
}

namespace {

bool file_present(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    return f.tellg() > 0;
}

}  /* namespace */

int control_vector_discover(const std::string& model_path, const std::string& arch,
                            const std::string& radiance_home, std::string* found,
                            std::string* tried) {
    if (!found) return RAD_E_INVAL;
    found->clear();
    if (tried) tried->clear();

    std::vector<std::string> cand;
    const size_t slash = model_path.find_last_of("/\\");
    const std::string dir = slash == std::string::npos ? std::string(".") : model_path.substr(0, slash);
    if (!model_path.empty()) {
        cand.push_back(control_vector_sidecar_path(model_path));
        /* One file for a directory of containers: each quant of the family shares the directions,
         * since the file names the architecture and its width, not the quantisation. */
        cand.push_back(dir + "/control-vector.gguf");
    }
    if (!arch.empty() && !radiance_home.empty()) {
        size_t at = 0;
        while (at <= radiance_home.size()) {
            const size_t colon = radiance_home.find(':', at);
            const std::string home = radiance_home.substr(
                at, colon == std::string::npos ? std::string::npos : colon - at);
            if (!home.empty())
                cand.push_back(home + "/vectors/" + arch + "-control-vector.gguf");
            if (colon == std::string::npos) break;
            at = colon + 1;
        }
    }

    for (const std::string& p : cand) {
        if (tried) {
            if (!tried->empty()) *tried += ", ";
            *tried += p;
        }
        if (file_present(p)) { *found = p; return RAD_OK; }
    }
    return RAD_OK;
}


const char* control_vector_mode_name(CvecMode m) {
    return m == CvecMode::Add ? "add" : "project";
}

bool control_vector_mode_parse(const std::string& s, CvecMode* out) {
    if (s == "project") { if (out) *out = CvecMode::Project; return true; }
    if (s == "add")     { if (out) *out = CvecMode::Add;     return true; }
    return false;
}

/* The package's own JSON beside the vector (`<stem>.json`), the only place the operation's
 * parameters are stated: `{"mode": "project", "scale": 1.0, "layer_range": [4, 44]}` for the
 * published Flash-Next vector. Absent, the defaults apply. A file that is not JSON or names a mode
 * other than `project` or `add` is refused. */
namespace {

struct PackageJson {
    int      first = 0, last = -1;   /* -1: not stated */
    float    scale = 1.0f;
    CvecMode mode  = CvecMode::Project;
};

int read_package_json(const std::string& gguf_path, PackageJson* out, std::string* why) {
    *out = PackageJson{};
    std::string stem = gguf_path;
    const size_t dot = stem.find_last_of('.');
    const size_t slash = stem.find_last_of("/\\");
    if (dot != std::string::npos && (slash == std::string::npos || dot > slash))
        stem = stem.substr(0, dot);
    const std::string path = stem + ".json";
    std::ifstream f(path);
    if (!f) return RAD_OK;
    try {
        const Json j = Json::parse(f);
        if (const auto m = j.find("mode"); m != j.end()) {
            if (!m->is_string() || !control_vector_mode_parse(m->get<std::string>(), &out->mode)) {
                *why = "control vector " + path + ": mode '" +
                       (m->is_string() ? m->get<std::string>() : m->dump()) +
                       "'; only 'project' and 'add' are implemented";
                return RAD_E_UNSUPPORTED;
            }
        }
        if (const auto r = j.find("layer_range"); r != j.end() && r->is_array() && r->size() == 2 &&
                                                  (*r)[0].is_number_integer() &&
                                                  (*r)[1].is_number_integer()) {
            out->first = (*r)[0].get<int>();
            out->last  = (*r)[1].get<int>();
        }
        if (const auto s = j.find("scale"); s != j.end() && s->is_number())
            out->scale = (float) s->get<double>();
    } catch (const std::exception& e) {
        *why = "control vector " + path + ": not readable JSON (" + e.what() + ")";
        return RAD_E_INVAL;
    }
    return RAD_OK;
}

}  /* namespace */

namespace {

/* Validate an open container and keep its directions. `path` names it in messages; `pj` is the
 * package's JSON, or its defaults, and `pj_why` why it was refused ("" when it was not). `upload`
 * adds the checks for bytes an admin request brought: plain-decimal tensor names, and lengths
 * that stay finite in f32. A file the deployment found for itself is read as it always was. */
int read_vector(const GgufFile& f, const std::string& path, const PackageJson& pj,
                const std::string& pj_why, bool upload, const std::string& arch, int64_t n_embd,
                int64_t n_model_layers, const CvecTune& tune, ControlVector* out,
                std::string* err) {
    const auto fail = [err](const std::string& why) {
        if (err) *err = why;
        return RAD_E_INVAL;
    };
    std::string a;
    if (!f.get_str("general.architecture", &a) || a != "controlvector")
        return fail("control vector " + path + ": general.architecture is '" + a +
                    "', not 'controlvector' -- this is not a control vector");

    /* The hint is optional in llama.cpp's generator, but when a file states one it must be this
     * model's architecture: a direction is a basis vector inferred from that architecture's
     * residual stream, and nothing else. */
    std::string hint;
    if (f.get_str("controlvector.model_hint", &hint) && !hint.empty() && !arch.empty() &&
        hint != arch)
        return fail("control vector " + path + ": the vector is for architecture '" + hint +
                    "', this container is '" + arch + "' -- a direction from another model's "
                    "residual basis would move hidden states along a meaningless axis");

    /* The file's directions: direction.<l>, one dimensional, F32, n_embd wide. Anything else is
     * refused rather than skipped, because a quietly missing layer is a differently steered model. */
    int64_t n_dir = 0, dir_first = -1, dir_last = -1;
    for (const GgufTensor& t : f.tensors()) {
        if (t.name.rfind("direction.", 0) != 0)
            return fail("control vector " + path + ": tensor '" + t.name +
                        "' is not a direction.<layer> entry");
        /* An upload's names are plain decimal and nothing else: "direction.07" or "direction.7x"
         * would be counted as layer 7 here and never found by that name below. */
        const std::string num = t.name.substr(std::min<size_t>(10, t.name.size()));
        const bool plain = !num.empty() && num.size() <= 9 && !(num.size() > 1 && num[0] == '0') &&
                           num.find_first_not_of("0123456789") == std::string::npos;
        int64_t layer = 0;
        bool numbered = !upload || plain;
        if (numbered) {
            try {
                layer = std::stoll(num);
            } catch (...) {
                numbered = false;
            }
        }
        if (!numbered)
            return fail("control vector " + path + ": tensor name '" + t.name +
                        "' does not end in a layer number");
        /* 1 .. n_layers-1: the table is indexed by layer (row 0 is unused, the format carrying no
         * direction for it), so direction.<n_layers> would write one row past it. */
        if (layer < 1 || layer >= n_model_layers)
            return fail("control vector " + path + ": direction." + std::to_string(layer) +
                        " is outside this model's " + std::to_string(n_model_layers) + " layers");
        if (t.n_dims != 1 || t.ne[0] != n_embd)
            return fail("control vector " + path + ": " + t.name + " is shape [" +
                        std::to_string(t.ne[0]) + "] with rank " + std::to_string(t.n_dims) +
                        "; this model's residual streams are " + std::to_string(n_embd) +
                        " wide and a direction is one row of that");
        if (gguf_to_rad_dtype(t.ggml_type) != RAD_F32)
            return fail("control vector " + path + ": " + t.name +
                        " is not F32 -- only an f32 direction is read");
        if (dir_first < 0 || layer < dir_first) dir_first = layer;
        if (layer > dir_last)                  dir_last  = layer;
        ++n_dir;
    }
    if (n_dir == 0) return fail("control vector " + path + ": the file holds no directions");

    /* The package's parameters: its JSON, else every direction the file carries at scale 1, as
     * llama.cpp applies a control vector given no layer range. The caller's own come first. */
    if (!pj_why.empty()) return fail(pj_why);
    int first = pj.first, last = pj.last;
    float scale = pj.scale;
    CvecMode mode = pj.mode;
    if (last < 0) { first = (int) dir_first; last = (int) dir_last; }
    if (tune.first) first = *tune.first;
    if (tune.last) last = *tune.last;
    if (tune.strength) scale = *tune.strength;
    if (tune.mode) mode = *tune.mode;
    if (first < 1 || last < first)
        return fail("control vector " + path + ": the layer range " + std::to_string(first) + ":" +
                    std::to_string(last) + " is empty");
    if (last >= n_model_layers)
        return fail("control vector " + path + ": the layer range " + std::to_string(first) + ":" +
                    std::to_string(last) + " runs past this model's " +
                    std::to_string(n_model_layers) + " layers");
    if (mode == CvecMode::Project) {
        if (!(scale > 0.0f) || !std::isfinite(scale))
            return fail("control vector " + path + ": its scale is not a positive number");
    } else {
        if (scale == 0.0f || !std::isfinite(scale))
            return fail("control vector " + path + ": its scale must be a finite nonzero number");
    }

    out->n_embd = n_embd;
    /* Indexed by layer: rows 0..n_layers-1. Row 0 stays zero, the format carrying no direction
     * for layer 0, and every row a model can name exists. */
    out->n_layers = n_model_layers;
    out->n_dirs = n_dir;
    out->first = first;
    out->last = last;
    out->user_scale = scale;
    out->mode = mode;
    out->path = path;
    out->dir.assign((size_t) (out->n_layers * n_embd), 0.0f);
    out->scales.assign((size_t) out->n_layers, 0.0f);
    out->norms.assign((size_t) out->n_layers, 0.0f);

    double worst = 0.0;
    for (int64_t l = 1; l <= n_model_layers; ++l) {
        const GgufTensor* t = f.tensor("direction." + std::to_string(l));
        if (!t) continue;
        const float* d = (const float*) f.tensor_data(*t);
        if (!d) return fail("control vector " + path + ": " + t->name + " lies outside the file");

        std::vector<float> row((size_t) n_embd);
        std::memcpy(row.data(), d, (size_t) n_embd * sizeof(float));
        double nn = 0.0;
        for (int64_t i = 0; i < n_embd; ++i)
            nn += (double) row[(size_t) i] * (double) row[(size_t) i];
        const double norm = std::sqrt(nn);
        if (!(norm > 0.0) || !std::isfinite(norm))
            return fail("control vector " + path + ": " + t->name + " has no direction");

        float* dst = &out->dir[(size_t) (l * n_embd)];
        const float inv = (float) (1.0 / norm);
        bool finite = std::isfinite((float) norm) && std::isfinite((float) norm * scale);
        for (int64_t i = 0; i < n_embd; ++i) {
            dst[i] = row[(size_t) i] * inv;
            finite = finite && std::isfinite(dst[i]);
        }
        if (upload && !finite)
            return fail("control vector " + path + ": " + t->name +
                        " has a length this format's f32 cannot normalise");
        out->norms[(size_t) l] = (float) norm;
        /* Zero outside the range: a layer is steered exactly when its scale is nonzero
         * (abi/rad_builder.h, RadControlVector), and a file carries directions for layers the
         * package's JSON leaves out. The row is kept so a range change needs no new upload. */
        out->scales[(size_t) l] = (l >= first && l <= last) ? (float) norm * scale : 0.0f;

        /* A layer inside the range with no direction would silently be unsteered. */
        if (l >= first && l <= last) worst = std::max(worst, std::fabs(norm - 1.0));
    }
    for (int64_t l = first; l <= last; ++l)
        if (out->scales[(size_t) l] == 0.0f)
            return fail("control vector " + path + ": the range " + std::to_string(first) + ":" +
                        std::to_string(last) + " includes layer " + std::to_string(l) +
                        ", which has no direction in the file");

    if (mode == CvecMode::Project && worst > 1e-2)
        RAD_WARN("control vector: %s: the directions are not unit-normalised (worst |norm - 1| "
                 "= %.4f); each is divided by its own norm, so the operation is unchanged",
                 path.c_str(), worst);
    return RAD_OK;
}

}  /* namespace */

int control_vector_load(const std::string& path, const std::string& arch, int64_t n_embd,
                        int64_t n_model_layers, ControlVector* out, std::string* err,
                        const CvecTune& tune) {
    if (!out) return RAD_E_INVAL;
    *out = ControlVector{};
    GgufFile f;
    if (f.open(path.c_str()) != RAD_OK) {
        if (err) *err = "control vector " + path + ": cannot read it as a GGUF container";
        return RAD_E_INVAL;
    }
    PackageJson pj;
    std::string why;
    if (read_package_json(path, &pj, &why) == RAD_OK) why.clear();
    return read_vector(f, path, pj, why, false, arch, n_embd, n_model_layers, tune, out, err);
}

namespace {

std::string strength_rule(CvecMode mode = CvecMode::Project) {
    const std::string cap = std::to_string((int) kCvecMaxStrength);
    return mode == CvecMode::Add
        ? "an uploaded additive strength must be nonzero and between -" + cap + " and " + cap
        : "an uploaded strength must be above 0 and at most " + cap;
}

int load_buffer(std::vector<uint8_t> bytes, const std::string& label, const PackageJson& pj,
                const std::string& arch, int64_t n_embd, int64_t n_model_layers,
                const CvecTune& tune, ControlVector* out, std::string* err) {
    if ((int64_t) bytes.size() > kCvecUploadMaxBytes) {
        if (err) *err = "control vector " + label + ": larger than " +
                        std::to_string(kCvecUploadMaxBytes >> 20) + " MiB";
        return RAD_E_INVAL;
    }
    GgufFile f;
    if (f.open_memory(std::move(bytes), label) != RAD_OK) {
        if (err) *err = "control vector " + label + ": cannot read it as a GGUF container";
        return RAD_E_INVAL;
    }
    RAD_TRY(read_vector(f, label, pj, std::string(), true, arch, n_embd, n_model_layers, tune, out,
                        err));
    if (!(std::fabs(out->user_scale) <= kCvecMaxStrength)) {
        if (err) *err = "control vector " + label + ": " + strength_rule(out->mode);
        return RAD_E_INVAL;
    }
    return RAD_OK;
}

}  /* namespace */

int control_vector_load_bytes(std::vector<uint8_t> bytes, const std::string& label,
                              const std::string& arch, int64_t n_embd, int64_t n_model_layers,
                              ControlVector* out, std::string* err, const CvecTune& tune) {
    if (!out) return RAD_E_INVAL;
    *out = ControlVector{};
    return load_buffer(std::move(bytes), label, PackageJson{}, arch, n_embd, n_model_layers, tune,
                       out, err);
}

int control_vector_load_upload(const std::string& path, const std::string& arch, int64_t n_embd,
                               int64_t n_model_layers, ControlVector* out, std::string* err,
                               const CvecTune& tune) {
    if (!out) return RAD_E_INVAL;
    *out = ControlVector{};
    const auto fail = [err, &path](const std::string& why) {
        if (err) *err = "control vector " + path + ": " + why;
        return RAD_E_INVAL;
    };
    /* Non-blocking, so a FIFO is refused below rather than waited on. */
    const int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) return fail(std::string("cannot open it: ") + std::strerror(errno));
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        return fail("not a regular file");
    }
    if (st.st_size <= 0 || st.st_size > kCvecUploadMaxBytes) {
        ::close(fd);
        return fail("its size is not between 1 byte and " +
                    std::to_string(kCvecUploadMaxBytes >> 20) + " MiB");
    }
    std::vector<uint8_t> bytes((size_t) st.st_size);
    size_t at = 0;
    while (at < bytes.size()) {
        const ssize_t n = ::read(fd, bytes.data() + at, bytes.size() - at);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        at += (size_t) n;
    }
    ::close(fd);
    if (at != bytes.size()) return fail("it could not be read whole");
    /* A JSON beside it that is no regular file would block the read as well. */
    std::string stem = path;
    const size_t dot = stem.find_last_of('.'), slash = stem.find_last_of("/\\");
    if (dot != std::string::npos && (slash == std::string::npos || dot > slash))
        stem = stem.substr(0, dot);
    struct stat js{};
    if (::stat((stem + ".json").c_str(), &js) == 0 &&
        (!S_ISREG(js.st_mode) || js.st_size > kCvecUploadMaxBytes))
        return fail("the JSON beside it is not a small regular file");
    PackageJson pj;
    std::string why;
    if (read_package_json(path, &pj, &why) != RAD_OK) {
        if (err) *err = why;
        return RAD_E_INVAL;
    }
    return load_buffer(std::move(bytes), path, pj, arch, n_embd, n_model_layers, tune, out, err);
}

RadControlVector control_vector_view(const ControlVector& cv, const float* dir_device) {
    RadControlVector v{};
    v.dir = dir_device;
    v.scales = cv.scales.data();
    v.n_embd = cv.n_embd;
    v.n_layers = cv.n_layers;
    return v;
}

const float* control_vector_upload(const ControlVector& cv, int rank) {
    if (!cv.loaded()) return nullptr;
    const int64_t bytes = (int64_t) cv.dir.size() * 4;
    void* d = rad_dev_alloc(bytes, RAD_MEM_DEVICE);
    if (!d) {
        RAD_ERR("control vector: rank %d: could not allocate %.2f MiB on the card for the "
                "directions", rank, (double) bytes / (1024.0 * 1024.0));
        return nullptr;
    }
    RadStream s = nullptr;
    if (rad_stream_create(&s, 0) < 0) {
        rad_dev_free(d, RAD_MEM_DEVICE);
        return nullptr;
    }
    const int rc = rad_memcpy_async(d, cv.dir.data(), bytes, s);
    rad_stream_sync(s);
    rad_stream_destroy(s);
    if (rc < 0) {
        RAD_ERR("control vector: rank %d: uploading the directions failed: %s", rank,
                rad_dev_last_error());
        rad_dev_free(d, RAD_MEM_DEVICE);
        return nullptr;
    }
    return (const float*) d;
}

uint64_t control_vector_salt(const ControlVector& cv) {
    if (!cv.loaded()) return 0;
    uint64_t h = hash_table(cv);
    if (cv.mode == CvecMode::Add) h = fnv("add", 3, h);
    return h | 1ull;
}

uint64_t control_vector_combine_salt(uint64_t first, uint64_t second) {
    if (second == 0) return first;
    uint64_t h = fnv(&first, sizeof(first));
    h = fnv(&second, sizeof(second), h);
    h = fnv("stack2", 6, h);
    return h | 1ull;
}

int control_vector_check_kernels(const Program& p, std::string* why, uint64_t required) {
    for (size_t i = 1; i < p.ops.size(); ++i) {
        const OpInfo& oi = p.ops[i];
        if (oi.op != "hc_project") continue;
        for (const Band& b : oi.bands)
            for (const Resolved& r : b.dom) {
                if (!r.row || !r.row->info ||
                    (r.row->info->capabilities & required) == required)
                    continue;
                if (why) {
                    const uint64_t miss = required & ~r.row->info->capabilities;
                    *why = std::string("kernel '") + r.row->info->name + "' of '" + r.row->plugin +
                           (miss & RAD_KERNEL_CAP_CVEC_ROW_OFFSET
                                ? "' does not take a per-row direction offset, so it would project "
                                  "every slot along slot 0; build the kernel libraries with this "
                                  "engine"
                                : "' does not support additive control-vector steering; build the "
                                  "kernel libraries with this engine");
                }
                return RAD_E_UNSUPPORTED;
            }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ slots */
std::vector<float> control_vector_base_scales(const ControlVector& cv) {
    std::vector<float> base = cv.scales;
    for (float& b : base)
        b = b == 0.0f ? 1.0f : std::fabs(b);
    if (!base.empty()) base[0] = 0.0f;
    return base;
}

int control_vector_fold(const ControlVector& cv, std::vector<float>* rows, std::string* err,
                        const std::vector<float>* base) {
    const auto fail = [err](const std::string& why) {
        if (err) *err = why;
        return RAD_E_INVAL;
    };
    if (!cv.loaded() || (int64_t) cv.norms.size() != cv.n_layers ||
        (int64_t) cv.dir.size() != cv.n_layers * cv.n_embd ||
        (base && (int64_t) base->size() != cv.n_layers))
        return fail("control vector: no directions to fold");
    const float strength = cv.user_scale;
    if (cv.mode == CvecMode::Project) {
        if (!(strength > 0.0f) || !std::isfinite(strength))
            return fail("control vector: its scale is not a positive number");
    } else {
        if (strength == 0.0f || !std::isfinite(strength))
            return fail("control vector: its scale must be a finite nonzero number");
    }
    if (cv.first < 1 || cv.last < cv.first || cv.last >= cv.n_layers)
        return fail("control vector: the layer range " + std::to_string(cv.first) + ":" +
                    std::to_string(cv.last) + " is empty or outside layers 1.." +
                    std::to_string(cv.n_layers - 1));
    rows->assign(cv.dir.size(), 0.0f);
    for (int64_t l = cv.first; l <= cv.last; ++l) {
        const float norm = cv.norms[(size_t) l];
        if (norm == 0.0f)
            return fail("control vector: the range includes layer " + std::to_string(l) +
                        ", which has no direction in the file");
        const float b = base ? (*base)[(size_t) l] : 1.0f;
        /* Project appears quadratically (sqrt), add appears linearly (signed). */
        const float g = cv.mode == CvecMode::Add ? (norm * strength) / b
                                                 : std::sqrt((norm * strength) / b);
        if (!std::isfinite(g) || (cv.mode == CvecMode::Project ? !(g > 0.0f) : g == 0.0f))
            return fail("control vector: layer " + std::to_string(l) + "'s scale is out of range");
        for (int64_t i = 0; i < cv.n_embd; ++i)
            (*rows)[(size_t) (l * cv.n_embd + i)] = cv.dir[(size_t) (l * cv.n_embd + i)] * g;
    }
    return RAD_OK;
}

bool control_vector_name_ok(const std::string& name) {
    if (name.empty() || name.size() > 64) return false;
    for (const char c : name)
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
              c == '.' || c == '_' || c == '-'))
            return false;
    return name != "true" && name != "false" && name != "on" && name != "off";
}

struct CvecSlots::State {
    struct Slot {
        std::string   name;           /* "": free */
        ControlVector cv;             /* the directions kept for a re-tune */
        uint64_t      salt = 0;
        int           refs = 0;
        bool          busy = false;   /* being written */
        bool          failed = false;
    };
    std::mutex              change;   /* one install, re-tune or removal at a time */
    mutable std::mutex      mu;       /* everything below */
    std::condition_variable cv;       /* a slot stopped being busy, or the table closed */
    std::vector<Slot>       slots;
    std::string             arch;
    int64_t                 n_embd = 0, n_layers = 0;
    std::vector<float>      base;             /* the table's scale per layer */
    bool                    allow_add = true; /* kernels advertise RAD_KERNEL_CAP_CVEC_ADD */
    bool                    closed = false;

    int find(const std::string& name) const {
        for (size_t i = 0; i < slots.size(); ++i)
            if (!slots[i].name.empty() && slots[i].name == name) return (int) i;
        return -1;
    }

    /* The write of a validated vector into `slot`, which the caller found free to change and holds
     * `change` for. `lk` holds `mu` on entry and exit. */
    int write_slot(std::unique_lock<std::mutex>& lk, int slot, const std::string& name,
                   const ControlVector& next, const std::vector<float>& rows,
                   const Writer& write, std::string* err) {
        Slot& x = slots[(size_t) slot];
        const bool fresh = x.name.empty();
        x.name = name;
        x.busy = true;                /* from here a request naming it waits */
        lk.unlock();
        int rc = RAD_E_DEVICE;
        try {
            rc = write(slot, rows, err);
        } catch (const std::exception& e) {
            if (err) *err = std::string("control vector: writing the slot failed: ") + e.what();
        }
        ControlVector keep;
        uint64_t salt = 0;
        if (rc == RAD_OK) {
            keep = next;
            salt = fnv(base.data(), base.size() * sizeof(float),
                       fnv(rows.data(), rows.size() * sizeof(float)));
            if (next.mode == CvecMode::Add) salt = fnv("add", 3, salt);
            salt |= 1ull;
        }
        lk.lock();
        x.busy = false;
        if (rc == RAD_OK) {
            x.cv = std::move(keep);
            x.salt = salt;
            x.failed = false;
        } else if (rc == RAD_E_STATE) {
            if (fresh) x = Slot{};    /* nothing was written: as it was */
        } else {
            x.failed = true;
            x.salt = 0;
            RAD_ERR("control vector: slot %d ('%s') could not be written and is unusable until it "
                    "is uploaded again or deleted", slot, name.c_str());
        }
        cv.notify_all();
        return rc;
    }

    /* Why slot `i` may not be changed now, as RAD_E_STATE, else RAD_OK. Under `mu`. */
    int changeable(int i, std::string* err) const {
        const Slot& x = slots[(size_t) i];
        if (closed) {
            if (err) *err = "the engine is stopping";
            return RAD_E_STATE;
        }
        if (x.refs > 0) {
            if (err) *err = "control vector '" + x.name + "' is in use by " +
                            std::to_string(x.refs) + " request" + (x.refs == 1 ? "" : "s") +
                            " (running or queued); retry when they have finished";
            return RAD_E_STATE;
        }
        return RAD_OK;
    }
};

bool CvecSlots::fits(int n, int64_t n_layers, int64_t n_embd) {
    if (n < 1 || n > kCvecMaxSlots || n_layers < 1 || n_embd < 1) return false;
    int64_t block = 0, all = 0;
    if (__builtin_mul_overflow(n_layers, n_embd, &block) ||
        __builtin_mul_overflow(block, (int64_t) n, &all))
        return false;
    return all <= (int64_t) INT32_MAX - 1;
}

CvecSlots::CvecSlots(int n, const std::string& arch, int64_t n_embd, int64_t n_layers,
                     std::vector<float> base_scales, bool allow_add)
    : s_(std::make_shared<State>()) {
    s_->slots.resize(fits(n, n_layers, n_embd) ? (size_t) n : 0);
    s_->arch = arch;
    s_->n_embd = n_embd;
    s_->n_layers = n_layers;
    s_->allow_add = allow_add;
    if (base_scales.empty() && !s_->slots.empty()) {
        base_scales.assign((size_t) n_layers, 1.0f);
        base_scales[0] = 0.0f;
    }
    s_->base = std::move(base_scales);
}

int     CvecSlots::size() const { return (int) s_->slots.size(); }
int64_t CvecSlots::block_elems() const { return s_->n_layers * s_->n_embd; }
int64_t CvecSlots::n_embd() const { return s_->n_embd; }
int64_t CvecSlots::n_layers() const { return s_->n_layers; }
const std::string& CvecSlots::arch() const { return s_->arch; }
void CvecSlots::set_allow_add(bool ok) {
    std::lock_guard<std::mutex> lk(s_->mu);
    s_->allow_add = ok;
}
bool CvecSlots::allow_add() const {
    std::lock_guard<std::mutex> lk(s_->mu);
    return s_->allow_add;
}

int CvecSlots::seed(const std::string& name, const ControlVector& cv, std::string* err) {
    return install(name, cv, [](int, const std::vector<float>&, std::string*) { return RAD_OK; },
                   err);
}

int CvecSlots::acquire(const std::string& name, Lease* out, std::string* err,
                       std::chrono::milliseconds wait) {
    *out = Lease{};
    const auto until = std::chrono::steady_clock::now() + wait;
    std::shared_ptr<State> s = s_;
    int slot = -1;
    uint64_t salt = 0;
    CvecMode mode = CvecMode::Project;
    {
        std::unique_lock<std::mutex> lk(s->mu);
        for (;;) {
            if (s->closed) {
                if (err) *err = "the engine is stopping";
                return RAD_E_STATE;
            }
            slot = s->find(name);
            if (slot < 0) {
                if (err) *err = "no control vector named '" + name + "' is loaded";
                return RAD_E_NOTFOUND;
            }
            const State::Slot& x = s->slots[(size_t) slot];
            if (!x.busy) {
                if (x.failed) {
                    if (err) *err = "control vector '" + name + "' is unusable: its last upload "
                                    "failed; upload it again";
                    return RAD_E_STATE;
                }
                break;
            }
            if (std::chrono::steady_clock::now() >= until) {
                if (err) *err = "control vector '" + name + "' is being changed; retry";
                return RAD_E_STATE;
            }
            s->cv.wait_until(lk, until);
        }
        State::Slot& x = s->slots[(size_t) slot];
        ++x.refs;
        salt = x.salt;
        mode = x.cv.mode;
    }
    out->slot = slot;
    out->offset = (int32_t) ((int64_t) slot * block_elems());
    out->salt = salt;
    out->mode = mode;
    /* Made outside the lock: the deleter takes it, and runs at once if the allocation fails. The
     * pointer is not null, so that a held claim tests true (Scheduler::add_locked asks). */
    out->hold = std::shared_ptr<void>(s.get(), [s, slot](void*) {
        std::lock_guard<std::mutex> lk(s->mu);
        --s->slots[(size_t) slot].refs;
    });
    return RAD_OK;
}

int CvecSlots::install(const std::string& name, const ControlVector& cv, const Writer& write,
                       std::string* err) {
    if (!control_vector_name_ok(name)) {
        if (err) *err = kCvecNameRule;
        return RAD_E_INVAL;
    }
    if (cv.n_embd != s_->n_embd || cv.n_layers != s_->n_layers) {
        if (err) *err = "control vector: its shape is not this model's";
        return RAD_E_INVAL;
    }
    if (cv.mode == CvecMode::Add && !allow_add()) {
        if (err) *err = "additive control-vector steering is not supported by the loaded kernel "
                        "libraries; rebuild the kernel plugins with this engine";
        return RAD_E_UNSUPPORTED;
    }
    std::vector<float> rows;
    if (const int rc = control_vector_fold(cv, &rows, err, &s_->base); rc != RAD_OK) return rc;
    std::lock_guard<std::mutex> one(s_->change);
    std::unique_lock<std::mutex> lk(s_->mu);
    int slot = s_->find(name);
    if (slot < 0) {
        for (size_t i = 0; i < s_->slots.size() && slot < 0; ++i)
            if (s_->slots[i].name.empty()) slot = (int) i;
        if (slot < 0) {
            if (err) *err = "all " + std::to_string(s_->slots.size()) + " control-vector slots "
                            "are taken (--control-vector-slots); delete one or replace one by name";
            return RAD_E_FULL;
        }
    }
    if (const int rc = s_->changeable(slot, err); rc != RAD_OK) return rc;
    return s_->write_slot(lk, slot, name, cv, rows, write, err);
}

int CvecSlots::retune(const std::string& name, const CvecTune& tune, const Writer& write,
                      std::string* err) {
    std::lock_guard<std::mutex> one(s_->change);
    std::unique_lock<std::mutex> lk(s_->mu);
    const int slot = s_->find(name);
    if (slot < 0) {
        if (err) *err = "no control vector named '" + name + "' is loaded";
        return RAD_E_NOTFOUND;
    }
    if (const int rc = s_->changeable(slot, err); rc != RAD_OK) return rc;
    if (s_->slots[(size_t) slot].failed) {
        if (err) *err = "control vector '" + name + "' is unusable: its last upload failed; "
                        "upload it again";
        return RAD_E_STATE;
    }
    ControlVector next = s_->slots[(size_t) slot].cv;
    if (tune.first) next.first = *tune.first;
    if (tune.last) next.last = *tune.last;
    if (tune.mode) next.mode = *tune.mode;
    if (tune.strength) next.user_scale = *tune.strength;
    if (next.mode == CvecMode::Add && !s_->allow_add) {
        if (err) *err = "additive control-vector steering is not supported by the loaded kernel "
                        "libraries; rebuild the kernel plugins with this engine";
        return RAD_E_UNSUPPORTED;
    }
    if (tune.strength) {
        const float s = *tune.strength;
        const bool ok = next.mode == CvecMode::Add
                            ? (s != 0.0f && std::isfinite(s) && std::fabs(s) <= kCvecMaxStrength)
                            : (s > 0.0f && std::isfinite(s) && s <= kCvecMaxStrength);
        if (!ok) {
            if (err) *err = "control vector '" + name + "': " + strength_rule(next.mode);
            return RAD_E_INVAL;
        }
    }
    std::vector<float> rows;
    if (const int rc = control_vector_fold(next, &rows, err, &s_->base); rc != RAD_OK) return rc;
    for (int64_t l = 0; l < next.n_layers; ++l)
        next.scales[(size_t) l] = (l >= next.first && l <= next.last)
                                      ? next.norms[(size_t) l] * next.user_scale : 0.0f;
    return s_->write_slot(lk, slot, name, next, rows, write, err);
}

int CvecSlots::enable_default(std::atomic<bool>* flag, std::string* err) {
    std::lock_guard<std::mutex> lk(s_->mu);
    const int i = s_->find(kCvecDefaultSlot);
    const char* why = s_->closed                      ? "the engine is stopping"
                      : i < 0                         ? "the default control-vector slot is empty; "
                                                        "upload a vector named 'default' first"
                      : s_->slots[(size_t) i].busy    ? "the default control-vector slot is being "
                                                        "changed; retry"
                      : s_->slots[(size_t) i].failed  ? "the last upload of the default "
                                                        "control-vector slot failed; upload it again"
                                                      : nullptr;
    if (why) {
        if (err) *err = why;
        return RAD_E_STATE;
    }
    flag->store(true);
    return RAD_OK;
}

int CvecSlots::remove(const std::string& name, std::string* err,
                      const std::atomic<bool>* default_on) {
    std::lock_guard<std::mutex> one(s_->change);
    std::lock_guard<std::mutex> lk(s_->mu);
    const int slot = s_->find(name);
    if (slot < 0) {
        if (err) *err = "no control vector named '" + name + "' is loaded";
        return RAD_E_NOTFOUND;
    }
    if (const int rc = s_->changeable(slot, err); rc != RAD_OK) return rc;
    /* Under the mutex enable_default holds, so the default is never on with its slot deleted. */
    if (name == kCvecDefaultSlot && default_on && default_on->load()) {
        if (err) *err = "control vector '" + name + "' serves the runtime default, which is on; "
                        "turn it off (POST /admin/control-vector {\"enabled\": false}) before "
                        "deleting it";
        return RAD_E_STATE;
    }
    s_->slots[(size_t) slot] = State::Slot{};
    s_->cv.notify_all();
    return RAD_OK;
}

bool CvecSlots::has(const std::string& name) const {
    std::lock_guard<std::mutex> lk(s_->mu);
    return s_->find(name) >= 0;
}

int CvecSlots::in_use(const std::string& name) const {
    std::lock_guard<std::mutex> lk(s_->mu);
    const int i = s_->find(name);
    return i < 0 ? 0 : s_->slots[(size_t) i].refs;
}

bool CvecSlots::info(const std::string& name, int* first, int* last, float* strength,
                     std::string* source, CvecMode* mode) const {
    std::lock_guard<std::mutex> lk(s_->mu);
    const int i = s_->find(name);
    if (i < 0 || s_->slots[(size_t) i].failed || !s_->slots[(size_t) i].cv.loaded()) return false;
    const ControlVector& cv = s_->slots[(size_t) i].cv;
    *first = cv.first;
    *last = cv.last;
    *strength = cv.user_scale;
    *source = cv.path;
    if (mode) *mode = cv.mode;
    return true;
}

std::string CvecSlots::json() const {
    std::lock_guard<std::mutex> lk(s_->mu);
    Json o;
    o["slots"] = (int) s_->slots.size();
    o["default_name"] = kCvecDefaultSlot;
    Json list = Json::array();
    for (size_t i = 0; i < s_->slots.size(); ++i) {
        const State::Slot& x = s_->slots[i];
        if (x.name.empty()) continue;
        Json e;
        e["slot"] = (int) i;
        e["name"] = x.name;
        e["state"] = x.busy ? "changing" : x.failed ? "failed" : "ready";
        e["in_use"] = x.refs;
        if (x.cv.loaded() && !x.failed) {
            e["mode"] = control_vector_mode_name(x.cv.mode);
            e["first"] = x.cv.first;
            e["last"] = x.cv.last;
            e["strength"] = x.cv.user_scale;
            e["directions"] = x.cv.n_dirs;
            e["source"] = x.cv.path;
            e["salt"] = fmt("%016llx", (unsigned long long) x.salt);
        }
        list.push_back(std::move(e));
    }
    o["vectors"] = std::move(list);
    return o.dump();
}

void CvecSlots::close() {
    std::lock_guard<std::mutex> lk(s_->mu);
    s_->closed = true;
    s_->cv.notify_all();
}

}  /* namespace rad */
