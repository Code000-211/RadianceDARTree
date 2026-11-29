/* front_test.cpp -- the listener in front of every model (core/server/front.h).
 *
 *   Read     a request's model comes from the query, a form field, or the body's top-level
 *            string, found without parsing the body
 *   Merged   several models' metrics are one exposition, each family declared once
 *   Reads    what the dashboard polls is told apart from requests for work
 *   Jobs     a finished job is answered by its id with no model, until it expires or is deleted
 *
 * Most cases dispatch in process; discovery activity also uses a loopback listener.
 */
#include "server_fakes.h"
#include "cpp-httplib/httplib.h"

#include "server/front.h"

#include <condition_variable>
#include <ctime>
#include <algorithm>
#include <mutex>
#include <string>
#include <vector>

using namespace rad;
using namespace rad::server;

TEST(the_top_level_model_string_is_found_without_a_parse) {
    size_t b = 0, e = 0;
    const std::string body =
        R"({"messages":[{"role":"user","content":"say \"model\": no"}],"n":2,"x":{"model":"inner"},)"
        R"( "model" : "qwen:sql", "stream": true})";
    CHECK(json_top_string(body, "model", &b, &e));
    CHECK_EQ(body.substr(b, e - b), "qwen:sql");
    CHECK(!json_top_string(R"({"messages":[]})", "model", &b, &e));
    CHECK(!json_top_string(R"({"model": 3})", "model", &b, &e));
    CHECK(!json_top_string(R"([{"model":"x"}])", "model", &b, &e));
    CHECK(!json_top_string(R"({"model":"unterminated)", "model", &b, &e));
}

TEST(a_request_names_its_model_by_query_form_or_body) {
    HttpRequest q;
    q.body = R"({"model":"a"})";
    CHECK_EQ(Front::requested_model(q), "a");
    q.query["model"] = "b";
    CHECK_EQ(Front::requested_model(q), "b");
    HttpRequest f;
    f.form.push_back(FormPart{ "model", "", "", "whisper" });
    CHECK_EQ(Front::requested_model(f), "whisper");
    HttpRequest esc;
    esc.body = R"({"model":"a\u002db"})";
    CHECK_EQ(Front::requested_model(esc), "a-b");
    CHECK_EQ(Front::requested_model(HttpRequest{}), "");
}

TEST(the_dashboards_reads_do_not_count_as_wanting_a_model) {
    HttpRequest q;
    for (const char* path : { "/stats", "/sessions", "/graph", "/server_info", "/admin/control-vector" }) {
        q.path = path;
        q.method = "GET";
        CHECK(Front::dashboard_read(q));
        /* The router dispatches a doubled or trailing slash to the same route; so must the
         * read's exemption, or the read wakes a model for a slash. */
        q.path = std::string("/") + path;
        CHECK(Front::dashboard_read(q));
        q.path = std::string(path) + "/";
        CHECK(Front::dashboard_read(q));
    }
    q.path = "/admin/control-vector";
    q.method = "POST";
    CHECK(!Front::dashboard_read(q));
    q.path = "/v1/chat/completions";
    CHECK(!Front::dashboard_read(q));
    q.method = "GET";
    q.path = "/v1/videos/abc";
    CHECK(!Front::dashboard_read(q));
}

/* The set that must not wake a model for a caller its handler will refuse: exactly the routes
 * Server::register_routes guards with local_operator keyless, and nothing beside them. */
TEST(guarded_routes_are_the_local_operator_ones) {
    /* guarded_route reads the front's own copied routes, so the decision is made by an
     * instance's matcher -- a Front with no models installed still carries the full route table
     * (its prototype does), which is exactly the set whose handlers guard. */
    Front f(TransportOptions{}, 0);
    HttpRequest q;
    q.method = "GET";    q.path = "/diagnostics";          CHECK(f.guarded_route(q));
    /* The router collapses "//x" and "x/" into "/x" (split_path, http.cpp) -- the guard sees
     * the same path the handler reaches, or a slash buys the wake the guard denies. */
    q.path = "//diagnostics";                              CHECK(f.guarded_route(q));
    q.path = "/diagnostics/";                              CHECK(f.guarded_route(q));
    q.method = "POST";   q.path = "/reset_prefix_cache";   CHECK(f.guarded_route(q));
    q.path = "/admin/control-vector";                      CHECK(f.guarded_route(q));
    q.method = "GET";    q.path = "/admin/control-vector"; CHECK(f.guarded_route(q));
    q.method = "DELETE"; q.path = "/sessions";             CHECK(f.guarded_route(q));
    /* The :label form is registered and guarded next to it (server.cpp); the front must not
     * wake a model for a stranger's DELETE /sessions/whatever either. */
    q.path = "/sessions/abc";                              CHECK(f.guarded_route(q));
    q.method = "POST";   q.path = "/v1/load_lora_adapter"; CHECK(f.guarded_route(q));
    q.path = "/v1/unload_lora_adapter";                    CHECK(f.guarded_route(q));
    /* The rest is unguarded: the open dashboard reads stay as they are, and inference keeps
     * waking its model for whoever asks -- that is what a keyless box is for. */
    q.method = "GET";    q.path = "/sessions";             CHECK(!f.guarded_route(q));
    q.path = "/stats";                                     CHECK(!f.guarded_route(q));
    q.method = "POST";   q.path = "/v1/chat/completions";  CHECK(!f.guarded_route(q));
    q.method = "GET";    q.path = "/v1/models";            CHECK(!f.guarded_route(q));
    /* Shapes the :label pattern cannot match are no route at all, so they wake nothing -- but a
     * trailing slash is not such a shape: the router collapses it to the guarded bare route. */
    q.method = "DELETE"; q.path = "/sessions/";            CHECK(f.guarded_route(q));
    q.path = "/sessions/a/b";                              CHECK(!f.guarded_route(q));
}

TEST(slot_changes_do_not_bring_a_model_back_but_an_upload_does) {
    Front f(TransportOptions{}, 0);
    f.add("test-model", {}, 20, false);
    int asked = 0;
    f.set_demand([&](const std::string&) { ++asked; });
    const auto send = [&f](const char* method, const std::string& path) {
        HttpRequest q;
        q.method = method;
        q.path = path;
        q.query["model"] = "test-model";
        q.body = R"({"strength":1})";
        q.headers["Content-Type"] = "application/json";
        return f.forward(std::move(q));
    };
    for (const auto& [method, path] : { std::pair<const char*, const char*>
             { "GET", "/admin/control-vectors" },
             { "POST", "/admin/control-vectors/b" },
             { "DELETE", "/admin/control-vectors/b" },
             { "DELETE", "//admin/control-vectors/b/" } }) {
        const HttpResponse r = send(method, path);
        CHECK_EQ(r.status, 409);
        CHECK(r.body.find("model_not_open") != std::string::npos);
    }
    CHECK(send("DELETE", "/admin/control-vectors/b").body.find("an upload does") !=
          std::string::npos);
    CHECK_EQ(asked, 0);
    HttpRequest q;
    q.method = "POST";
    q.path = "/admin/control-vectors";
    CHECK(f.guarded_route(q));
    CHECK(!Front::dashboard_read(q));
    CHECK_EQ(send("POST", "/admin/control-vectors").status, 503);
    CHECK(asked > 0);
}

/* A model that is not open refuses a request before loading for it. Without slots a string
 * `control_vector` is one of those refusals, as it always was; with them the name is the loaded
 * server's to judge. */
TEST(a_slot_name_wakes_only_a_model_configured_with_slots) {
    for (const bool slots : { false, true }) {
        Front f(TransportOptions{}, 0);
        f.add("test-model", {}, 20, false, {}, slots);
        int asked = 0;
        f.set_demand([&](const std::string&) { ++asked; });
        const auto send = [&f](const char* value) {
            HttpRequest q;
            q.method = "POST";
            q.path = "/v1/chat/completions";
            q.body = std::string(R"({"model":"test-model","messages":[],"control_vector":)") +
                     value + "}";
            q.headers["Content-Type"] = "application/json";
            return f.forward(std::move(q)).status;
        };
        CHECK_EQ(send("7"), 400);
        CHECK_EQ(asked, 0);
        CHECK_EQ(send("\"b\""), slots ? 503 : 400);
        CHECK_EQ(asked > 0, slots);
        f.update("test-model", {}, 20, false, !slots);
        CHECK_EQ(send("\"b\""), slots ? 400 : 503);
    }
}

/* An open model's server answers its own slot routes, the model named by the query. */
TEST(slot_routes_reach_the_named_models_server) {
    FakeCvecSlots cv;
    Fixture model(Fixture::Tweak{ [&](ServerOptions&, Deps& d) { cv.wire(d); } });
    Front f(TransportOptions{}, 0);
    f.add("test-model", {}, 100, false);
    f.attach("test-model", {}, model.srv.get());
    HttpRequest q;
    q.method = "POST";
    q.path = "/admin/control-vectors";
    q.query = { { "model", "test-model" }, { "name", "x" }, { "first", "1" }, { "last", "3" } };
    q.headers["Content-Type"] = "application/octet-stream";
    q.body = "GGUF";
    CHECK_EQ(f.forward(q).status, 200);
    CHECK_EQ(cv.called, std::string("upload"));
    q = HttpRequest{};
    q.method = "DELETE";
    q.path = "/admin/control-vectors/b";
    q.query["model"] = "test-model";
    CHECK_EQ(f.forward(q).status, 200);
    CHECK_EQ(cv.called, std::string("remove"));
    CHECK_EQ(cv.name, std::string("b"));
    q.method = "GET";
    q.path = "/admin/control-vectors";
    CHECK(Front::dashboard_read(q));
    {
        const HttpResponse l = f.forward(q);       /* holds its lease while it lives */
        CHECK_EQ(l.status, 200);
        CHECK(l.body.find("\"vectors\"") != std::string::npos);
    }
    CHECK(f.detach("test-model", 1000));
}

TEST(a_finished_job_is_answered_by_its_id_with_no_model) {
    Front f(TransportOptions{}, 0);
    const int64_t later = (int64_t)std::time(nullptr) + 100;
    int asked = 0;
    const Handler answer = [&](const HttpRequest&) { ++asked; return HttpResponse::json_body(200, "{}"); };
    f.keep_job("video_a", later, 8, answer);
    f.keep_job("shape_b", later, 8, answer);
    HttpRequest q;
    q.method = "GET";
    q.path = "/v1/videos/video_a";
    CHECK(f.kept_job(q) != nullptr);
    q.path = "/v1/videos/video_a/content";
    CHECK(f.kept_job(q) != nullptr);
    q.path = "/status/shape_b";
    CHECK(f.kept_job(q) != nullptr);
    /* Another job, a prefix of the id, and a route that names no job. */
    q.path = "/v1/videos/video_b";
    CHECK(f.kept_job(q) == nullptr);
    q.path = "/v1/videos/video_";
    CHECK(f.kept_job(q) == nullptr);
    q.path = "/v1/chat/completions";
    CHECK(f.kept_job(q) == nullptr);
    /* A delete is answered once and forgets it. */
    q.method = "DELETE";
    q.path = "/v1/videos/video_a";
    const Handler del = f.kept_job(q);
    CHECK(del != nullptr);
    CHECK_EQ(del(q).status, 200);
    CHECK_EQ(asked, 1);
    q.method = "GET";
    CHECK(f.kept_job(q) == nullptr);
}

TEST(kept_jobs_expire_and_the_oldest_go_past_the_count) {
    Front f(TransportOptions{}, 0);
    const int64_t now = (int64_t)std::time(nullptr);
    const Handler answer = [](const HttpRequest&) { return HttpResponse::json_body(200, "{}"); };
    HttpRequest q;
    q.method = "GET";
    f.keep_job("old", now - 1, 8, answer);
    q.path = "/v1/videos/old";
    CHECK(f.kept_job(q) == nullptr);
    f.keep_job("a", now + 100, 2, answer);
    f.keep_job("b", now + 100, 2, answer);
    f.keep_job("c", now + 100, 2, answer);
    q.path = "/v1/videos/a";
    CHECK(f.kept_job(q) == nullptr);
    q.path = "/v1/videos/b";
    CHECK(f.kept_job(q) != nullptr);
    q.path = "/v1/videos/c";
    CHECK(f.kept_job(q) != nullptr);
}

TEST(metrics_from_several_models_declare_each_family_once) {
    const std::string a =
        "# HELP rad_requests_total Requests.\n# TYPE rad_requests_total counter\n"
        "rad_requests_total{model_name=\"a\"} 3\n"
        "# HELP rad_step_seconds Step time.\n# TYPE rad_step_seconds histogram\n"
        "rad_step_seconds_bucket{model_name=\"a\",le=\"0.1\"} 1\nrad_step_seconds_sum{model_name=\"a\"} 0.05\n";
    const std::string b =
        "# HELP rad_requests_total Requests.\n# TYPE rad_requests_total counter\n"
        "rad_requests_total{model_name=\"b\"} 5\n";
    const std::string m = merge_metrics({ a, b });
    CHECK_EQ(m,
             "# HELP rad_requests_total Requests.\n# TYPE rad_requests_total counter\n"
             "rad_requests_total{model_name=\"a\"} 3\nrad_requests_total{model_name=\"b\"} 5\n"
             "# HELP rad_step_seconds Step time.\n# TYPE rad_step_seconds histogram\n"
             "rad_step_seconds_bucket{model_name=\"a\",le=\"0.1\"} 1\n"
             "rad_step_seconds_sum{model_name=\"a\"} 0.05\n");
}


/* Exercise the public routes: both cards and collection reads retain the server while they
 * inspect it, but only a request for work changes its idle clock and use count. */
TEST(model_discovery_does_not_restart_the_idle_clock) {
    Fixture model;
    TransportOptions options;
    options.host = "127.0.0.1";
    options.port = 0;
    std::atomic<bool> held_during_description{ false };
    struct Listener {
        Front front;
        std::thread thread;
        explicit Listener(const TransportOptions& options) : front(options, 0) {}
        ~Listener() { front.stop(); if (thread.joinable()) thread.join(); }
    } listener(options);
    Front& front = listener.front;
    front.add("test-model", {}, 100, false);
    front.attach("test-model", {}, model.srv.get());
    front.set_describe([&front, &held_during_description](const std::string& name) {
        held_during_description.store(front.activity(name).leases == 1);
        return std::string("{}");
    });
    listener.thread = std::thread([&] { front.run(); });
    for (int i = 0; i < 200 && !front.port(); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    REQUIRE(front.port() > 0);
    httplib::Client client("127.0.0.1", front.port());
    client.set_read_timeout(2, 0);
    const auto before = front.activity("test-model");
    for (const char* path : { "/v1/models", "/models", "/v1/models/test-model" }) {
        const auto response = client.Get(path);
        CHECK(response != nullptr);
        if (!response) continue;
        CHECK_EQ(response->status, 200);
        const json card = json::parse(response->body, nullptr, false);
        CHECK(card.is_object());
        if (std::string(path) == "/v1/models/test-model")
            CHECK_EQ(card.value("id", ""), "test-model");
        else {
            CHECK(card.contains("data"));
            if (card.contains("data")) {
                CHECK(!card["data"].empty());
                if (!card["data"].empty()) CHECK_EQ(card["data"][0].value("id", ""), "test-model");
            }
        }
        const auto after = front.activity("test-model");
        CHECK_EQ(after.uses, before.uses);
        CHECK_EQ(after.last_used_ns, before.last_used_ns);
        CHECK_EQ(after.leases, 0);
    }
    CHECK(held_during_description.load());
    const auto response = client.Post("/v1/completions",
        R"({"model":"test-model","prompt":"hello","max_tokens":2})", "application/json");
    CHECK(response != nullptr);
    if (response) CHECK_EQ(response->status, 200);
    const auto after_work = front.activity("test-model");
    CHECK_EQ(after_work.uses, before.uses + 1);
    CHECK(after_work.last_used_ns >= before.last_used_ns);
    CHECK_EQ(after_work.leases, 0);
}

/* A virtual id (§8.5) is not a model: it routes to whichever member answers, refuses reads
 * without waking one, and its card describes the member it routes to. */
TEST(a_virtual_id_routes_to_the_resident_member) {
    Fixture flashnext(Fixture::Tweak{[](ServerOptions& o, Deps&) { o.model_id = "flashnext"; }});
    Fixture qwen(Fixture::Tweak{[](ServerOptions& o, Deps&) { o.model_id = "qwen"; }});
    TransportOptions options;
    options.host = "127.0.0.1";
    options.port = 0;
    struct Listener {
        Front front;
        std::thread thread;
        explicit Listener(const TransportOptions& o) : front(o, 0) {}
        ~Listener() { front.stop(); if (thread.joinable()) thread.join(); }
    } listener(options);
    Front& front = listener.front;
    std::mutex dm;
    std::vector<std::string> demanded;
    front.set_demand([&](const std::string& n) {
        std::lock_guard<std::mutex> lk(dm);
        demanded.push_back(n);
    });
    front.add("flashnext", {}, 300, false);
    front.add("qwen", {}, 300, false);
    front.add("coding", {"assist"}, 300, false, {"flashnext", "qwen"});
    listener.thread = std::thread([&] { front.run(); });
    for (int i = 0; i < 200 && !front.port(); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    CHECK(front.port() > 0);
    if (front.port() <= 0) return;
    httplib::Client client("127.0.0.1", front.port());
    client.set_read_timeout(10, 0);

    /* Cold: a request naming the virtual id asks for the front of the pool and waits on it;
     * the timeout names both the id and the member. */
    auto r = client.Post("/v1/completions", R"({"model":"coding","prompt":"hello","max_tokens":2})",
                         "application/json");
    CHECK(r != nullptr);
    if (r) CHECK_EQ(r->status, 503);
    if (r) CHECK(r->body.find("routes to 'flashnext'") != std::string::npos);
    {
        std::lock_guard<std::mutex> lk(dm);
        CHECK(!demanded.empty());
        if (!demanded.empty()) CHECK_EQ(demanded.front(), "flashnext");
        demanded.clear();   /* what comes next must ask for nothing */
    }
    /* Reads do not wake a model, and say so through the routing. */
    const auto cold_health = client.Get("/health?model=coding");
    CHECK(cold_health != nullptr);
    if (cold_health) {
        CHECK_EQ(cold_health->status, 503);
        const json j = json::parse(cold_health->body, nullptr, false);
        CHECK_EQ(j.value("model", ""), "flashnext");
        CHECK_EQ(j.value("via", ""), "coding");
    }
    const auto cards = client.Get("/v1/models");
    CHECK(cards != nullptr);
    if (cards) {
        const json data = json::parse(cards->body)["data"];
        const json* coding = nullptr;
        for (const json& c : data)
            if (c.value("id", "") == "coding") coding = &c;
        CHECK(coding != nullptr);
        if (coding) {
            CHECK(coding->value("virtual", false));
            CHECK_EQ(coding->value("routes_to", ""), "flashnext");
            CHECK_EQ(coding->value("state", ""), "cold");
        }
    }
    {
        std::lock_guard<std::mutex> lk(dm);
        CHECK(demanded.empty());   /* the reads above woke nothing */
    }
    /* The single card of a virtual id describes the member it routes to, under the name that
     * was asked -- cold as well as resident (§8.5). */
    const auto cold_card = client.Get("/v1/models/coding");
    CHECK(cold_card != nullptr);
    if (cold_card) {
        CHECK_EQ(cold_card->status, 200);
        const json j = json::parse(cold_card->body, nullptr, false);
        CHECK_EQ(j.value("id", ""), "coding");
        CHECK(j.value("virtual", false));
        CHECK_EQ(j.value("routes_to", ""), "flashnext");
        CHECK_EQ(j.value("state", ""), "cold");
    }
    /* An alias asked of the same cold card is answered under the alias: this card is the
     * fleet's own answer, so §8.5's kept-id promise covers it as it covers the list. */
    const auto cold_alias = client.Get("/v1/models/assist");
    CHECK(cold_alias != nullptr);
    if (cold_alias) {
        CHECK_EQ(cold_alias->status, 200);
        const json j = json::parse(cold_alias->body, nullptr, false);
        CHECK_EQ(j.value("id", ""), "assist");
        CHECK(j.value("virtual", false));
        CHECK_EQ(j.value("routes_to", ""), "flashnext");
    }

    front.attach("qwen", {}, qwen.srv.get());
    /* The resident member answers -- under its own name: the body named `coding`, the server
     * serves `qwen`, and the adapter-less rewrite is what made them meet. */
    r = client.Post("/v1/completions", R"({"model":"coding","prompt":"hello","max_tokens":2})",
                    "application/json");
    CHECK(r != nullptr);
    if (r) CHECK_EQ(r->status, 200);
    if (r) {
        const json done = json::parse(r->body, nullptr, false);
        CHECK_EQ(done.value("model", ""), "qwen");
    }
    /* The alias of the virtual id routes the same request; the card now says resident. */
    r = client.Post("/v1/completions", R"({"model":"assist","prompt":"hello","max_tokens":2})",
                    "application/json");
    CHECK(r != nullptr);
    if (r) CHECK_EQ(r->status, 200);
    /* The alias was rewritten too: the answer names the member, not the alias asked. */
    if (r) CHECK_EQ(json::parse(r->body, nullptr, false).value("model", ""), "qwen");
    const auto warm_cards = client.Get("/v1/models");
    if (warm_cards) {
        const json data = json::parse(warm_cards->body)["data"];
        const json* coding = nullptr;
        for (const json& c : data)
            if (c.value("id", "") == "coding") coding = &c;
        CHECK(coding != nullptr);
        if (coding) {
            CHECK(coding->value("virtual", false));
            CHECK_EQ(coding->value("routes_to", ""), "qwen");
            CHECK_EQ(coding->value("state", ""), "resident");
        }
    }
    /* Once a member is resident the reads route through it: health answers through the member
     * and still says which id was asked; the single card keeps the markers. */
    const auto warm_health = client.Get("/health?model=coding");
    CHECK(warm_health != nullptr);
    if (warm_health) {
        CHECK_EQ(warm_health->status, 200);
        const json j = json::parse(warm_health->body, nullptr, false);
        CHECK_EQ(j.value("via", ""), "coding");
    }
    const auto warm_card = client.Get("/v1/models/coding");
    CHECK(warm_card != nullptr);
    if (warm_card) {
        CHECK_EQ(warm_card->status, 200);
        const json j = json::parse(warm_card->body, nullptr, false);
        CHECK_EQ(j.value("id", ""), "coding");
        CHECK(j.value("virtual", false));
        CHECK_EQ(j.value("routes_to", ""), "qwen");
    }
    /* The member's own name keeps its force-load semantics: flashnext is cold and naming it
     * demands flashnext, not the resident qwen. */
    {
        std::lock_guard<std::mutex> lk(dm);
        demanded.clear();
    }
    r = client.Post("/v1/completions", R"({"model":"flashnext","prompt":"hello","max_tokens":2})",
                    "application/json");
    CHECK(r != nullptr);
    if (r) CHECK_EQ(r->status, 503);
    {
        std::lock_guard<std::mutex> lk(dm);
        CHECK(!demanded.empty());
        if (!demanded.empty()) CHECK_EQ(demanded.front(), "flashnext");
    }
}

/* The pool is a preference order: its front answers among co-resident members, demand steps
 * over a failed preference whose retry is pending, and an all-failed pool refuses by its front. */
TEST(a_virtual_id_follows_the_pool_preference_order) {
    Fixture flashnext(Fixture::Tweak{[](ServerOptions& o, Deps&) { o.model_id = "flashnext"; }});
    Fixture qwen(Fixture::Tweak{[](ServerOptions& o, Deps&) { o.model_id = "qwen"; }});
    TransportOptions options;
    options.host = "127.0.0.1";
    options.port = 0;
    struct Listener {
        Front front;
        std::thread thread;
        explicit Listener(const TransportOptions& o) : front(o, 0) {}
        ~Listener() { front.stop(); if (thread.joinable()) thread.join(); }
    } listener(options);
    Front& front = listener.front;
    std::mutex dm;
    std::vector<std::string> demanded;
    front.set_demand([&](const std::string& n) {
        std::lock_guard<std::mutex> lk(dm);
        demanded.push_back(n);
    });
    front.add("flashnext", {}, 300, false);
    front.add("qwen", {}, 300, false);
    front.add("coding", {}, 300, false, {"flashnext", "qwen"});
    listener.thread = std::thread([&] { front.run(); });
    for (int i = 0; i < 200 && !front.port(); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    CHECK(front.port() > 0);
    if (front.port() <= 0) return;
    httplib::Client client("127.0.0.1", front.port());
    client.set_read_timeout(10, 0);

    /* Co-resident members: qwen opened first, yet flashnext -- the front of the pool -- takes the
     * request the moment it is open too. */
    front.attach("qwen", {}, qwen.srv.get());
    front.attach("flashnext", {}, flashnext.srv.get());
    auto r = client.Post("/v1/completions", R"({"model":"coding","prompt":"hello","max_tokens":2})",
                         "application/json");
    CHECK(r != nullptr);
    if (r) CHECK_EQ(r->status, 200);
    if (r) CHECK_EQ(json::parse(r->body, nullptr, false).value("model", ""), "flashnext");

    /* A failed front is not demanded while its retry is pending: the request asks the next
     * preference and waits on it instead. */
    CHECK(front.detach("flashnext", 5000));
    front.fail("flashnext", "boom", 60000);
    CHECK(front.detach("qwen", 5000));
    {
        std::lock_guard<std::mutex> lk(dm);
        demanded.clear();
    }
    r = client.Post("/v1/completions", R"({"model":"coding","prompt":"hello","max_tokens":2})",
                    "application/json");
    CHECK(r != nullptr);
    if (r) CHECK_EQ(r->status, 503);
    if (r) CHECK(r->body.find("routes to 'qwen'") != std::string::npos);
    {
        std::lock_guard<std::mutex> lk(dm);
        CHECK(std::find(demanded.begin(), demanded.end(), "qwen") != demanded.end());
        CHECK(std::find(demanded.begin(), demanded.end(), "flashnext") == demanded.end());
    }
    /* Every preference failed within its window: the refusal names the front of the pool and
     * carries its Retry-After -- demand stays quiet until a retry opens. */
    front.fail("qwen", "boom", 60000);
    {
        std::lock_guard<std::mutex> lk(dm);
        demanded.clear();
    }
    r = client.Post("/v1/completions", R"({"model":"coding","prompt":"hello","max_tokens":2})",
                    "application/json");
    CHECK(r != nullptr);
    if (r) CHECK_EQ(r->status, 503);
    if (r) CHECK(r->body.find("routes to 'flashnext'") != std::string::npos);
    if (r) CHECK(r->has_header("Retry-After"));
    {
        std::lock_guard<std::mutex> lk(dm);
        CHECK(demanded.empty());
    }
}

/* A request that joined a member loading follows the handover: whichever member opens first
 * answers it (§8.5), and it is never left waiting on the one that lost the race. */
TEST(a_request_joins_a_loading_member_and_follows_the_first_to_open) {
    Fixture flashnext(Fixture::Tweak{[](ServerOptions& o, Deps&) { o.model_id = "flashnext"; }});
    Fixture qwen(Fixture::Tweak{[](ServerOptions& o, Deps&) { o.model_id = "qwen"; }});
    TransportOptions options;
    options.host = "127.0.0.1";
    options.port = 0;
    struct Listener {
        Front front;
        std::thread thread;
        explicit Listener(const TransportOptions& o) : front(o, 0) {}
        ~Listener() { front.stop(); if (thread.joinable()) thread.join(); }
    } listener(options);
    Front& front = listener.front;
    std::mutex dm;
    std::condition_variable dcv;
    std::vector<std::string> demanded;
    front.set_demand([&](const std::string& n) {
        {
            std::lock_guard<std::mutex> lk(dm);
            demanded.push_back(n);
        }
        dcv.notify_all();
    });
    front.add("flashnext", {}, 10000, false);
    front.add("qwen", {}, 10000, false);
    front.add("coding", {}, 10000, false, {"flashnext", "qwen"});
    listener.thread = std::thread([&] { front.run(); });
    for (int i = 0; i < 200 && !front.port(); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    CHECK(front.port() > 0);
    if (front.port() <= 0) return;
    httplib::Client client("127.0.0.1", front.port());
    client.set_read_timeout(30, 0);
    httplib::Result answer;
    std::thread worker([&] {
        answer = client.Post("/v1/completions", R"({"model":"coding","prompt":"hello","max_tokens":2})",
                             "application/json");
    });
    /* Wait for the request to ask for its member: the demand is its arrival signal. (Not a poll
     * that holds the lock across its sleep -- that starves the demanding thread's lock.) */
    bool arrived = false;
    {
        std::unique_lock<std::mutex> lk(dm);
        arrived = dcv.wait_for(lk, std::chrono::seconds(10), [&] { return !demanded.empty(); });
    }
    CHECK(arrived);
    if (arrived) {
        CHECK_EQ(demanded.front(), "flashnext");   /* it asked for the preferred member */
        /* Another request brings qwen up first while flashnext still waits for room: the
         * waiting request re-routes onto the member that opened, rather than sitting through
         * the preferred member's slower load. */
        front.loading("qwen");
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        front.attach("qwen", {}, qwen.srv.get());
    }
    worker.join();
    CHECK(answer != nullptr);
    if (answer) {
        CHECK_EQ(answer->status, 200);
        const json done = json::parse(answer->body, nullptr, false);
        CHECK_EQ(done.value("model", ""), "qwen");   /* it rode the member that opened first */
    }
}

/* A reload that drops a virtual id removes the name while a request still waits through it:
 * the removal drains behind that wait -- the routing it reads is never freed underneath -- and
 * the request completes on the member it was waiting for. */
TEST(removing_a_virtual_id_drains_behind_a_request_waiting_through_it) {
    Fixture qwen(Fixture::Tweak{[](ServerOptions& o, Deps&) { o.model_id = "qwen"; }});
    TransportOptions options;
    options.host = "127.0.0.1";
    options.port = 0;
    struct Listener {
        Front front;
        std::thread thread;
        explicit Listener(const TransportOptions& o) : front(o, 0) {}
        ~Listener() { front.stop(); if (thread.joinable()) thread.join(); }
    } listener(options);
    Front& front = listener.front;
    std::mutex dm;
    std::condition_variable dcv;
    std::vector<std::string> demanded;
    front.set_demand([&](const std::string& n) {
        {
            std::lock_guard<std::mutex> lk(dm);
            demanded.push_back(n);
        }
        dcv.notify_all();
    });
    front.add("qwen", {}, 10000, false);
    front.add("coding", {}, 10000, false, {"qwen"});
    listener.thread = std::thread([&] { front.run(); });
    for (int i = 0; i < 200 && !front.port(); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    CHECK(front.port() > 0);
    if (front.port() <= 0) return;
    httplib::Client client("127.0.0.1", front.port());
    client.set_read_timeout(30, 0);
    httplib::Result answer;
    std::thread worker([&] {
        answer = client.Post("/v1/completions", R"({"model":"coding","prompt":"hello","max_tokens":2})",
                             "application/json");
    });
    bool arrived = false;
    {
        std::unique_lock<std::mutex> lk(dm);
        arrived = dcv.wait_for(lk, std::chrono::seconds(10), [&] { return !demanded.empty(); });
    }
    CHECK(arrived);
    if (!arrived) {
        /* Stop first: cutting the listener ends the blocked Post, so the worker can be joined
         * while `client` and `answer` are still alive. */
        front.stop();
        worker.join();
        return;
    }
    /* The reload drops the id mid-wait. The entered flag says the reloader got to the call:
     * the wait has been counted on the virtual name since before the demand fired, so a
     * draining remove cannot return before the attach below no matter how it is scheduled. */
    std::atomic<bool> removed{false};
    std::mutex rm;
    std::condition_variable rcv;
    bool entered = false;
    std::thread reloader([&] {
        {
            std::lock_guard<std::mutex> lk(rm);
            entered = true;
        }
        rcv.notify_all();
        front.remove("coding");
        removed.store(true);
    });
    {
        std::unique_lock<std::mutex> lk(rm);
        CHECK(rcv.wait_for(lk, std::chrono::seconds(10), [&] { return entered; }));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    CHECK(!removed.load());   /* it drains behind the request that waits through the name */
    front.attach("qwen", {}, qwen.srv.get());   /* the member opens and the wait ends */
    worker.join();
    CHECK(answer != nullptr);
    if (answer) {
        CHECK_EQ(answer->status, 200);
        const json done = json::parse(answer->body, nullptr, false);
        CHECK_EQ(done.value("model", ""), "qwen");
    }
    reloader.join();
    CHECK(removed.load());
    /* The dropped id answers 404 to the next request; the member keeps serving its own name. */
    const auto gone = client.Post("/v1/completions",
                                  R"({"model":"coding","prompt":"hello","max_tokens":2})",
                                  "application/json");
    CHECK(gone != nullptr);
    if (gone) CHECK_EQ(gone->status, 404);
    CHECK(!front.is_virtual("coding"));
}

/* `virtual:tail` and `alias:tail` are the member's adapter: it is acquired on the member's
 * server under the tail's own name, and the lease is counted under that member's adapter
 * exactly as `member:tail` would be. */
TEST(an_adapter_named_through_a_virtual_id_is_counted_on_the_member) {
    std::mutex gm;
    std::string acquired;
    Fixture qwen(Fixture::Tweak{[&](ServerOptions& o, Deps&) {
        o.model_id = "qwen";
        o.lora_names = [] { return std::vector<std::string>{"sql"}; };
        o.lora_acquire = [&](const std::string& m, int32_t*, uint64_t*, std::shared_ptr<void>*) {
            if (m != "sql") return (int)RAD_E_INVAL;
            std::lock_guard<std::mutex> lk(gm);
            acquired = m;
            return (int)RAD_OK;
        };
        o.lora_load = [](const std::string&, const std::string&, std::string* e) {
            *e = "the fake loads nothing"; return (int)RAD_E_INVAL;
        };
    }});
    TransportOptions options;
    options.host = "127.0.0.1";
    options.port = 0;
    struct Listener {
        Front front;
        std::thread thread;
        explicit Listener(const TransportOptions& o) : front(o, 0) {}
        ~Listener() { front.stop(); if (thread.joinable()) thread.join(); }
    } listener(options);
    Front& front = listener.front;
    front.add("qwen", {}, 10000, false);
    front.add("coding", {"assist"}, 10000, false, {"qwen"});
    front.attach("qwen", {}, qwen.srv.get());
    listener.thread = std::thread([&] { front.run(); });
    for (int i = 0; i < 200 && !front.port(); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    CHECK(front.port() > 0);
    if (front.port() <= 0) return;
    httplib::Client client("127.0.0.1", front.port());
    client.set_read_timeout(30, 0);
    /* The fake scheduler takes requests and leaves them for the test: the request rests inside
     * the member with its lease held, which is when the front's books can be read. */
    qwen.sched.manual = true;
    /* The request is submitted on a front thread, which holds the fake scheduler's lock while
     * it records `seen`; read the count through that same lock. */
    auto seen_n = [&] {
        std::lock_guard<std::mutex> lk(qwen.sched.mu);
        return qwen.sched.seen.size();
    };
    auto probe = [&](const std::string& body, size_t expect_seen) {
        httplib::Result answer;
        std::thread worker([&] {
            answer = client.Post("/v1/completions", body, "application/json");
        });
        const bool got = eventually([&] { return seen_n() == expect_seen; });
        CHECK(got);
        {
            std::lock_guard<std::mutex> lk(gm);
            CHECK_EQ(acquired, "sql");   /* the member is asked for `sql`, not `coding:sql` */
        }
        /* The lease is booked on the member's adapter -- the whole point of the extraction. */
        CHECK_EQ(front.adapter_leases("qwen", "sql"), 1);
        /* Only release a request that arrived: otherwise the Post times out and fails its own
         * checks instead of taking a dangling sink. */
        if (got) qwen.sched.finish(seen_n() - 1, Finish::Stop);
        worker.join();
        CHECK(answer != nullptr);
        if (answer) CHECK_EQ(answer->status, 200);
        /* An adapter request is served under the tail -- the member-side spelling base's own
         * splice always produced. All three request spellings must land identically. */
        if (answer)
            CHECK_EQ(json::parse(answer->body, nullptr, false).value("model", ""), "sql");
    };
    probe(R"({"model":"coding:sql","prompt":"hello","max_tokens":2})", 1);   /* the virtual name */
    probe(R"({"model":"assist:sql","prompt":"hello","max_tokens":2})", 2); /* and its alias */
    /* The member's own `base:adapter` spelling rides the same extractor on the legacy path:
     * same acquired tail, same lease booking, byte-for-byte what it was before virtual ids. */
    probe(R"({"model":"qwen:sql","prompt":"hello","max_tokens":2})", 3);
    qwen.sched.manual = false;
    CHECK_EQ(front.adapter_leases("qwen", "sql"), 0);   /* every lease was given back */
}

TEST(health_error_detail_is_gated_behind_operator_rule) {
    TransportOptions options;
    options.host = "127.0.0.1";
    options.port = 0;
    options.api_key = "k";
    struct Listener {
        Front front;
        std::thread thread;
        explicit Listener(const TransportOptions& o) : front(o, 0) {}
        ~Listener() { front.stop(); if (thread.joinable()) thread.join(); }
    } listener(options);
    Front& front = listener.front;
    front.add("m", {}, 300, false);
    front.fail("m", "internal detail", 60000);
    front.set_operator_rule([](const HttpRequest& q) {
        return q.authenticated || q.raw_peer.empty();
    });
    listener.thread = std::thread([&] { front.run(); });
    for (int i = 0; i < 200 && !front.port(); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    REQUIRE(front.port() > 0);

    httplib::Client client("127.0.0.1", front.port());
    client.set_read_timeout(2, 0);

    /* Unauthenticated /health?model=m must NOT leak internal error detail. */
    {
        const auto r = client.Get("/health?model=m");
        REQUIRE(r != nullptr);
        CHECK_EQ(r->status, 503);
        const json j = json::parse(r->body, nullptr, false);
        REQUIRE(j.is_object());
        CHECK(!j.contains("error"));
    }
    /* Authenticated /health?model=m exposes the operator error detail. */
    {
        const httplib::Headers hdr = { { "Authorization", "Bearer k" } };
        const auto r = client.Get("/health?model=m", hdr);
        REQUIRE(r != nullptr);
        CHECK_EQ(r->status, 503);
        const json j = json::parse(r->body, nullptr, false);
        REQUIRE(j.is_object());
        CHECK_EQ(j.value("error", ""), std::string("internal detail"));
    }
    /* Keyless local_operator rule with cross-origin header hides detail too. */
    front.set_operator_rule([](const HttpRequest& q) {
        return local_operator(q, "127.0.0.1", {});
    });
    {
        const httplib::Headers hdr = { { "Origin", "http://evil.test" } };
        const auto r = client.Get("/health?model=m", hdr);
        REQUIRE(r != nullptr);
        CHECK_EQ(r->status, 503);
        const json j = json::parse(r->body, nullptr, false);
        REQUIRE(j.is_object());
        CHECK(!j.contains("error"));
    }
}

RAD_TEST_MAIN()
