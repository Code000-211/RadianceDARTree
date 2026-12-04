/* decision_e2e.h -- the radiance binary on a free loopback port and plain HTTP calls to it, for
 * end-to-end tests (engine_e2e_test.cpp, clef_decision_test.cpp, laya_decision_test.cpp).
 *
 * The server runs on the host backend with the reference kernels unless the arguments name other
 * libraries (or Server::serving is set). RAD_E2E_SERVER and RAD_E2E_HOME come from
 * tests/CMakeLists.txt.
 */
#pragma once

#include "rad_test.h"
#include "e2e_config.h"
#include "tiny_model.h"

#include "util/json.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>

#include <cerrno>
#include <condition_variable>
#include <cstring>
#include <fstream>
#include <mutex>
#include <thread>

namespace decision_e2e {

using json = rad::Json;   /* the request order, which Laya reads */

/* The host backend with a fixed device size, and OpenMP that sleeps between parallel regions, so
 * concurrent test binaries do not starve each other. */
inline std::vector<std::string> engine_env(const std::vector<std::string>& more = {},
                                           int host_vram_mib = 1024) {
    std::vector<std::string> e = { "ROCR_VISIBLE_DEVICES=99",
                                   "RADIANCE_HOST_VRAM_MIB=" + std::to_string(host_vram_mib),
                                   "OMP_WAIT_POLICY=passive", "OMP_NUM_THREADS=2",
                                   std::string("RADIANCE_HOME=") + RAD_E2E_HOME };
    e.insert(e.end(), more.begin(), more.end());
    return e;
}

/* libref alone unless the arguments name other libraries. An op resolving to a reference library
 * is refused without the debug flag, so it is passed whenever libref is loaded; a list without
 * libref runs as a deployment does, and the gate holds it to that. */
inline std::vector<std::string> engine_argv(const std::string& model,
                                            const std::vector<std::string>& args) {
    std::vector<std::string> a = { RAD_E2E_SERVER, "--model", model };
    bool kernels = false, ref = true;
    for (size_t i = 0; i < args.size(); ++i)
        if (args[i] == "--kernels") {
            kernels = true;
            ref = i + 1 < args.size() && args[i + 1].find("libref") != std::string::npos;
        }
    if (!kernels) { a.push_back("--kernels"); a.push_back("libref"); }
    if (ref) a.push_back("--debug-accept-reference-kernels");
    a.insert(a.end(), args.begin(), args.end());
    return radtest::config_argv(a);
}

/* As a deployment runs: the arguments as given, so a reference library serves nothing. */
inline std::vector<std::string> serving_argv(const std::string& model,
                                             const std::vector<std::string>& args) {
    std::vector<std::string> a = { RAD_E2E_SERVER, "--model", model };
    a.insert(a.end(), args.begin(), args.end());
    return radtest::config_argv(a);
}

/* The last `n` lines of a child's log, for a failure message. */
inline std::string tail(const std::string& log, int n = 14) {
    size_t at = log.size();
    for (int i = 0; i <= n && at != std::string::npos && at > 0; ++i) at = log.rfind('\n', at - 1);
    return at == std::string::npos || at >= log.size() ? log : log.substr(at + 1);
}

/* A server on a free loopback port. Its output is drained on a thread so it never blocks on a full
 * pipe; start() returns once the transport reports the port it bound. */
struct Server {
    tiny::Child child;
    std::thread drain;
    std::mutex mu;
    std::condition_variable cv;
    std::string log;
    bool eof = false;
    int port = 0;
    bool quiet = false;   /* a start that fails is expected: print nothing */
    bool serving = false; /* serving_argv: no reference library unless the arguments name one */
    int host_vram_mib = 1024;

    bool start(const std::string& model, const std::vector<std::string>& args,
               const std::vector<std::string>& env = {}) {
        std::vector<std::string> a = { "--host", "127.0.0.1", "--port", "0",
                                       "--http-threads", "4" };
        a.insert(a.end(), args.begin(), args.end());
        if (!child.start(serving ? serving_argv(model, a) : engine_argv(model, a),
                         engine_env(env, host_vram_mib)))
            return false;
        return listening();
    }

    /* A whole configuration file, for a process of several models. */
    bool start_yaml(const std::string& yaml, const std::vector<std::string>& env = {}) {
        static int seq = 0;
        const std::string path = radtest::tmp_path("fleet." + std::to_string(seq++) + ".yaml");
        std::ofstream(path) << yaml;
        if (!child.start({ RAD_E2E_SERVER, "--config", path }, engine_env(env, host_vram_mib)))
            return false;
        return listening();
    }

    /* Drains the child's output and waits for the listen line; the port it names. */
    bool listening() {
        drain = std::thread([this] {
            char buf[4096];
            for (;;) {
                const ssize_t n = ::read(child.fd, buf, sizeof buf);
                if (n < 0 && errno == EINTR) continue;
                std::lock_guard<std::mutex> lk(mu);
                if (n <= 0) { eof = true; cv.notify_all(); return; }
                log.append(buf, (size_t)n);
                cv.notify_all();
            }
        });
        static const std::string kTag = "listening on http://127.0.0.1:";
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return eof || log.find(kTag) != std::string::npos; });
        const size_t at = log.find(kTag);
        if (at != std::string::npos) port = std::atoi(log.c_str() + at + kTag.size());
        if (port <= 0 && !quiet)
            fprintf(stderr, "    the server did not start:\n%s\n", tail(log).c_str());
        return port > 0;
    }

    /* SIGTERM drains and exits 0. The exit status; a second call returns it again. Afterwards
     * output() holds everything the server wrote. */
    int exit_status = -1;
    int stop() {
        if (child.pid <= 0) return exit_status;
        kill(child.pid, SIGTERM);
        if (drain.joinable()) drain.join();
        close(child.fd);
        child.fd = -1;
        std::string rest;
        exit_status = child.wait(&rest);
        return exit_status;
    }

    std::string output() {
        std::lock_guard<std::mutex> lk(mu);
        return log;
    }

    ~Server() {
        if (child.pid > 0) kill(child.pid, SIGKILL);
        if (drain.joinable()) drain.join();
    }
};

/* One request on its own loopback connection, sent and not yet read, so several can be in flight
 * at once. A request that gets no response says why in `why`. */
struct Call {
    int fd = -1;
    std::string why;
    bool fail(const char* what) {
        why = std::string(what) + ": " + std::strerror(errno);
        return false;
    }
    bool send(int port, const char* method, const std::string& path, const std::string& body) {
        fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (fd < 0) return fail("socket");
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_port = htons((uint16_t)port);
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        if (connect(fd, (sockaddr*)&a, sizeof a) != 0) return fail("connect");
        std::string req = std::string(method) + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n" +
                          "Connection: close\r\nContent-Type: application/json\r\n" +
                          "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
        for (size_t off = 0; off < req.size();) {
            const ssize_t n = ::send(fd, req.data() + off, req.size() - off, MSG_NOSIGNAL);
            if (n <= 0) return fail("send");
            off += (size_t)n;
        }
        return true;
    }
    /* The status and the body; the server closes the connection after it. */
    int read(std::string* body) {
        std::string raw;
        char buf[16384];
        int err = 0;
        for (;;) {
            const ssize_t n = ::recv(fd, buf, sizeof buf, 0);
            if (n < 0 && errno == EINTR) continue;
            if (n < 0) err = errno;
            if (n <= 0) break;
            raw.append(buf, (size_t)n);
        }
        close(fd);
        fd = -1;
        const size_t h = raw.find("\r\n\r\n");
        if (raw.compare(0, 9, "HTTP/1.1 ") != 0 || h == std::string::npos) {
            why = "no response: " + std::to_string(raw.size()) + " byte(s) before the server " +
                  (err ? std::string("reset the connection (") + std::strerror(err) + ")"
                       : std::string("closed it"));
            return -1;
        }
        std::string head = raw.substr(0, h), rest = raw.substr(h + 4);
        for (char& c : head) c = (char)std::tolower((unsigned char)c);
        if (head.find("transfer-encoding: chunked") != std::string::npos) {
            std::string out;
            for (size_t at = 0;;) {
                const size_t eol = rest.find("\r\n", at);
                if (eol == std::string::npos) break;
                const size_t n = std::strtoul(rest.c_str() + at, nullptr, 16);
                if (n == 0) break;
                out += rest.substr(eol + 2, n);
                at = eol + 2 + n + 2;
            }
            rest = out;
        }
        *body = rest;
        return std::atoi(raw.c_str() + 9);
    }
    ~Call() { if (fd >= 0) close(fd); }
};

inline json call(int port, const char* method, const std::string& path, const json& body, int* status) {
    Call c;
    std::string out;
    const int st = c.send(port, method, path, body.is_null() ? "" : body.dump()) ? c.read(&out) : -1;
    *status = st;
    if (st < 0) fprintf(stderr, "    %s %s: %s\n", method, path.c_str(), c.why.c_str());
    return json::parse(out, nullptr, false);
}

inline uint64_t fnv1a_bytes(const std::string& bytes) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (unsigned char c : bytes) h = (h ^ c) * 0x100000001b3ull;
    return h;
}

inline uint64_t fnv1a(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::string bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return fnv1a_bytes(bytes);
}

inline std::string hex16(uint64_t v) {
    char s[24];
    std::snprintf(s, sizeof s, "%016llx", (unsigned long long)v);
    return s;
}

}  /* namespace decision_e2e */
