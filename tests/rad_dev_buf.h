/* rad_dev_buf.h -- host+device RadTensor buffer over rad_dev_alloc / rad_memcpy_async. */
#ifndef RAD_TEST_RAD_DEV_BUF_H
#define RAD_TEST_RAD_DEV_BUF_H

#include "rad_abi.h"
#include "rad_device.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

inline bool rad_has_device() {
    RadDeviceProps p{};
    return rad_dev_props(0, &p) == RAD_OK && !p.is_host_backend && rad_dev_set(0) == RAD_OK;
}

inline RadTensor rad_tensor(void* data, uint32_t dtype, std::initializer_list<int64_t> shape,
                            std::initializer_list<int64_t> stride = {}) {
    RadTensor t{};
    t.data  = data;
    t.dtype = dtype;
    t.rank  = (uint32_t)shape.size();
    size_t i = 0;
    for (int64_t d : shape) t.shape[i++] = d;
    if (stride.size() == shape.size()) {
        size_t j = 0;
        for (int64_t s : stride) t.stride[j++] = s;
    } else {
        int64_t acc = 1;
        for (int j = (int)t.rank - 1; j >= 0; --j) { t.stride[j] = acc; acc *= t.shape[j]; }
    }
    return t;
}

inline RadTensor rad_tensor_2d(void* data, uint32_t dtype, int64_t rows, int64_t cols,
                               int64_t pitch = 0) {
    return rad_tensor(data, dtype, { rows, cols }, { pitch ? pitch : cols, 1 });
}

inline RadParam rad_pint(const char* k, int64_t v)     { RadParam p{}; p.key = k; p.kind = RAD_P_INT; p.ival = v; return p; }
inline RadParam rad_pstr(const char* k, const char* v) { RadParam p{}; p.key = k; p.kind = RAD_P_STR; p.sval = v; return p; }
inline RadParam rad_pf64(const char* k, double v)      { RadParam p{}; p.key = k; p.kind = RAD_P_F64; p.dval = v; return p; }

inline int rad_launch(int (*fn)(const RadArgs*, RadStream), std::vector<RadTensor> tv,
                      std::vector<RadParam> pv, RadStream stream = nullptr) {
    RadArgs a{};
    a.t = tv.data(); a.n_t = (int)tv.size();
    a.p = pv.data(); a.n_p = (int)pv.size();
    return fn(&a, stream);
}

struct RadDevScratch {
    void*   data  = nullptr;
    int64_t bytes = 0;
    explicit RadDevScratch(int64_t nbytes) : bytes(nbytes) {
        data = rad_dev_alloc(nbytes > 0 ? nbytes : 16, RAD_MEM_DEVICE);
        if (!data) throw std::bad_alloc();
    }
    ~RadDevScratch() { if (data) rad_dev_free(data, RAD_MEM_DEVICE); }
    RadDevScratch(const RadDevScratch&) = delete;
    RadDevScratch& operator=(const RadDevScratch&) = delete;
    int upload(const void* src, int64_t n, RadStream s) const {
        return rad_memcpy_async(data, src, n, s);
    }
    int download(void* dst, int64_t n, RadStream s) const {
        return rad_memcpy_async(dst, data, n, s);
    }
};

struct RadDevPool {
    std::vector<void*> alloc;
    void* put(const void* host, size_t bytes, RadStream s) {
        void* d = rad_dev_alloc((int64_t)(bytes ? bytes : 1), RAD_MEM_DEVICE);
        if (!d) throw std::bad_alloc();
        alloc.push_back(d);
        if (host && bytes) {
            const int rc = rad_memcpy_async(d, host, (int64_t)bytes, s);
            if (rc != RAD_OK) throw std::runtime_error("upload: " + std::to_string(rc));
        }
        return d;
    }
    ~RadDevPool() { for (void* p : alloc) rad_dev_free(p, RAD_MEM_DEVICE); }
};

struct RadStreamGuard {
    RadStream stream = nullptr;
    RadStreamGuard() {
        const int rc = rad_stream_create(&stream, 0);
        if (rc != RAD_OK) throw std::runtime_error("create stream: " + std::to_string(rc));
    }
    ~RadStreamGuard() { if (stream) rad_stream_destroy(stream); }
    RadStreamGuard(const RadStreamGuard&) = delete;
    RadStreamGuard& operator=(const RadStreamGuard&) = delete;
    operator RadStream() const { return stream; }
};

struct RadDevVec {
    void* data = nullptr;
    template <class Value>
    RadDevVec(const std::vector<Value>& host, RadStream stream)
        : data(rad_dev_alloc((int64_t)(host.size() * sizeof(Value)), RAD_MEM_DEVICE)) {
        if (!data) throw std::bad_alloc();
        const int rc = rad_memcpy_async(data, host.data(), (int64_t)(host.size() * sizeof(Value)), stream);
        if (rc != RAD_OK) {
            rad_dev_free(data, RAD_MEM_DEVICE);
            data = nullptr;
            throw std::runtime_error("upload: " + std::to_string(rc));
        }
    }
    ~RadDevVec() { if (data) rad_dev_free(data, RAD_MEM_DEVICE); }
    RadDevVec(const RadDevVec&) = delete;
    RadDevVec& operator=(const RadDevVec&) = delete;
};

struct RadDevBuf {
    std::vector<uint8_t> host;
    void* dev = nullptr;
    RadTensor t{};

    RadDevBuf(uint32_t dtype, std::vector<int64_t> shape, size_t elem, size_t pad = 16) {
        t.dtype = dtype;
        t.rank = (uint32_t)shape.size();
        int64_t n = 1;
        for (size_t i = 0; i < shape.size(); ++i) { t.shape[i] = shape[i]; n *= shape[i]; }
        int64_t acc = 1;
        for (int i = (int)shape.size() - 1; i >= 0; --i) { t.stride[i] = acc; acc *= shape[i]; }
        host.assign((size_t)n * elem + pad, 0);
    }

    RadDevBuf(uint32_t dtype, int64_t rows, int64_t cols, size_t elem)
        : RadDevBuf(dtype, { rows, cols }, elem, 0) {}

    ~RadDevBuf() { if (dev) rad_dev_free(dev, RAD_MEM_DEVICE); }
    RadDevBuf(const RadDevBuf&) = delete;
    RadDevBuf& operator=(const RadDevBuf&) = delete;
    RadDevBuf(RadDevBuf&& o) noexcept : host(std::move(o.host)), dev(o.dev), t(o.t) { o.dev = nullptr; }
    RadDevBuf& operator=(RadDevBuf&& o) noexcept {
        if (this != &o) {
            if (dev) rad_dev_free(dev, RAD_MEM_DEVICE);
            host = std::move(o.host);
            dev = o.dev;
            t = o.t;
            o.dev = nullptr;
        }
        return *this;
    }

    RadDevBuf clone_host() const {
        RadDevBuf c(t.dtype, {}, 1, 0);
        c.t = t;
        c.host = host;
        return c;
    }

    RadTensor on_host() { RadTensor x = t; x.data = host.data(); return x; }

    RadTensor up(RadStream s) {
        if (!dev) dev = rad_dev_alloc((int64_t)host.size(), RAD_MEM_DEVICE);
        rad_memcpy_async(dev, host.data(), (int64_t)host.size(), s);
        RadTensor x = t;
        x.data = dev;
        return x;
    }

    RadTensor on_dev(RadStream s) { return up(s); }

    void down(RadStream s) { rad_memcpy_async(host.data(), dev, (int64_t)host.size(), s); }
    void fetch(RadStream s) { down(s); }
};

#endif  /* RAD_TEST_RAD_DEV_BUF_H */
