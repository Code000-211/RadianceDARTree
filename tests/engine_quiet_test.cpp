#include "rad_test.h"
#include "engine_priv.h"
#include <future>
#include <chrono>
#include <cstring>
namespace rad {
struct EngineQuietTestAccess {
    static int init(Engine& e) { auto r=std::make_unique<Engine::Rank>(); CtxDesc d;d.program=&r->program;RAD_TRY(r->ctx.init(d));e.ranks_.push_back(std::move(r));return RAD_OK; }
    static bool quiet_pending(Engine& e) { return e.quiet_pending_.load(); }
    static const void* callback(Engine& e) { std::lock_guard<std::mutex> lock(e.quiet_mu_); return e.quiet_fn_; }
    static void service_quiet(Engine& e) { e.quiet_service(); }
    static void stop_quiet(Engine& e) { e.stopping_.store(true);e.quiet_cv_.notify_all(); }
    /* --control-vector-slots over a model of 4 layers, 8 wide. */
    static int slots_bringup(Engine& e, const std::string& file) {
        e.meta_.arch_id = "qwen4exp";
        e.meta_.n_layers = 4;
        e.meta_.n_embd = 8;
        return e.cvec_slots_bringup(file, "nowhere");
    }
    static CvecSlots& slots(Engine& e) { return *e.cvec_slots_; }
    static const ControlVector& table(Engine& e) { return e.cvec_; }
    /* The rank's copy of the table, as declare uploads it. */
    static const float* upload_table(Engine& e) {
        e.cvec_views_.assign(1, control_vector_view(e.cvec_, nullptr));
        e.cvec_views_[0].dir = control_vector_upload(e.cvec_, 0);
        return e.cvec_views_[0].dir;
    }
    static CvecSlots::Writer writer(Engine& e) { return e.cvec_writer(); }
    static void serving(Engine& e, bool on) { e.serving_.store(on); }
    static void parked(Engine& e, bool on) { e.parked_.store(on); }
    static void parking(Engine& e, bool on) { e.hold_req_.store(on); }
};
}
using rad::Engine;
using Access=rad::EngineQuietTestAccess;
TEST(concurrent_quiet_callers_keep_their_own_callbacks) {
    Engine e(rad::Config{});
    REQUIRE_EQ(Access::init(e), RAD_OK);
    std::atomic<int> callbacks{0};
    std::promise<void> second_started;
    std::future<int> first, second;
    struct StopBeforeJoining {
        Engine& engine;
        ~StopBeforeJoining() { Access::stop_quiet(engine); }
    } cleanup{e};
    const auto wait_for = [](auto ready) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!ready() && std::chrono::steady_clock::now() < deadline)
            std::this_thread::yield();
        return ready();
    };
    first = std::async(std::launch::async, [&] {
        return e.run_quiet([&] { callbacks.fetch_add(1); return 11; });
    });
    REQUIRE(wait_for([&] { return Access::quiet_pending(e); }));
    const void* first_callback = Access::callback(e);
    second = std::async(std::launch::async, [&] {
        second_started.set_value();
        return e.run_quiet([&] { callbacks.fetch_add(1); return 22; });
    });
    REQUIRE(second_started.get_future().wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    /* Give the contender a scheduling interval: it must not replace the first callback while
     * that callback's caller waits on the condition variable. */
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    CHECK(Access::callback(e) == first_callback);

    Access::service_quiet(e);
    REQUIRE(wait_for([&] { return first.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }));
    CHECK_EQ(first.get(), 11);
    REQUIRE(wait_for([&] { return Access::quiet_pending(e); }));
    Access::service_quiet(e);
    REQUIRE(wait_for([&] { return second.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }));
    CHECK_EQ(second.get(), 22);
    CHECK_EQ(callbacks.load(), 2);
}
namespace {

rad::Config slot_config(const char* def) {
    rad::Config c;
    c.control_vector_slots = 2;
    c.control_vector = def;
    return c;
}

/* Directions of the basis vector `axis` at every layer above 0. */
rad::ControlVector basis(int axis) {
    rad::ControlVector cv;
    cv.n_embd = 8;
    cv.n_layers = 4;
    cv.first = 1;
    cv.last = 3;
    cv.dir.assign(32, 0.0f);
    for (int l = 1; l < 4; ++l) cv.dir[(size_t) (l * 8 + axis)] = 1.0f;
    cv.norms = { 0.0f, 1.0f, 1.0f, 1.0f };
    cv.scales = cv.norms;
    return cv;
}

}  // namespace

TEST(slots_start_empty_unless_the_default_is_to_start_on) {
    Engine on(slot_config("on"));
    CHECK_EQ(Access::slots_bringup(on, ""), (int) RAD_E_NOTFOUND);
    Engine off(slot_config("off"));
    REQUIRE_EQ(Access::slots_bringup(off, ""), (int) RAD_OK);
    CHECK_EQ(Access::slots(off).size(), 2);
    CHECK(!Access::slots(off).has(rad::kCvecDefaultSlot));
    CHECK_EQ(Access::table(off).dir.size(), (size_t) 64);
    CHECK_EQ(Access::table(off).scales[0], 0.0f);
    CHECK_EQ(Access::table(off).scales[3], 1.0f);
}

TEST(a_slot_write_reaches_the_card_only_from_a_serving_engine) {
    Engine e(slot_config("off"));
    REQUIRE_EQ(Access::init(e), RAD_OK);
    REQUIRE_EQ(Access::slots_bringup(e, ""), (int) RAD_OK);
    const float* card = Access::upload_table(e);
    REQUIRE(card != nullptr);
    rad::CvecSlots& slots = Access::slots(e);
    const std::vector<float> empty(64, 0.0f);
    const auto untouched = [&] {
        return std::memcmp(card, empty.data(), 64 * sizeof(float)) == 0 &&
               Access::table(e).dir == empty && !slots.has("a");
    };
    std::string why;
    /* Not serving yet, parked, resting for a park, stopping: refused, nothing written, no slot
     * taken. None of these waits for a step boundary. */
    CHECK_EQ(slots.install("a", basis(0), Access::writer(e), &why), (int) RAD_E_STATE);
    CHECK(untouched());
    Access::serving(e, true);
    Access::parked(e, true);
    CHECK_EQ(slots.install("a", basis(0), Access::writer(e), &why), (int) RAD_E_STATE);
    CHECK(why.find("parked") != std::string::npos);
    CHECK(untouched());
    Access::parked(e, false);
    Access::parking(e, true);
    CHECK_EQ(slots.install("a", basis(0), Access::writer(e), &why), (int) RAD_E_STATE);
    CHECK(untouched());
    Access::parking(e, false);

    /* A serving engine: the copy runs at the step loop's quiet point, into the slot's block. */
    const auto install = [&](const char* name, int axis) {
        return std::async(std::launch::async, [&, name, axis] {
            std::string err;
            return slots.install(name, basis(axis), Access::writer(e), &err);
        });
    };
    const auto pending = [&] {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!Access::quiet_pending(e) && std::chrono::steady_clock::now() < deadline)
            std::this_thread::yield();
        return Access::quiet_pending(e);
    };
    for (const auto& [name, axis] : { std::pair<const char*, int>{ "a", 2 }, { "b", 5 } }) {
        auto done = install(name, axis);
        const bool waiting = pending();
        if (waiting) Access::service_quiet(e);
        else Access::stop_quiet(e);
        REQUIRE(waiting);
        CHECK_EQ(done.get(), (int) RAD_OK);
    }
    std::vector<float> want(64, 0.0f);
    for (int l = 1; l < 4; ++l) {
        want[(size_t) (l * 8 + 2)] = 1.0f;
        want[(size_t) (32 + l * 8 + 5)] = 1.0f;
    }
    CHECK_EQ(std::memcmp(card, want.data(), 64 * sizeof(float)), 0);
    CHECK(Access::table(e).dir == want);

    /* A stop while the write waits for its step boundary: nothing is written, and the slot keeps
     * what it held. */
    const std::string before = slots.json();
    auto done = install("a", 7);
    const bool waiting = pending();
    Access::stop_quiet(e);
    REQUIRE(waiting);
    CHECK_EQ(done.get(), (int) RAD_E_STATE);
    CHECK_EQ(std::memcmp(card, want.data(), 64 * sizeof(float)), 0);
    CHECK(Access::table(e).dir == want);
    CHECK_EQ(slots.json(), before);
    /* And one already stopping is refused at once. */
    CHECK_EQ(slots.install("b", basis(1), Access::writer(e), &why), (int) RAD_E_STATE);
    CHECK_EQ(slots.json(), before);
}

TEST(the_default_slot_is_not_deleted_while_the_default_is_on) {
    Engine e(slot_config("off"));
    REQUIRE_EQ(Access::slots_bringup(e, ""), (int) RAD_OK);
    std::string why;
    REQUIRE_EQ(Access::slots(e).seed(rad::kCvecDefaultSlot, basis(0), &why), (int) RAD_OK);
    e.set_cvec_default(true);
    CHECK_EQ(e.cvec_remove(rad::kCvecDefaultSlot, &why), (int) RAD_E_STATE);
    CHECK(why.find("runtime default") != std::string::npos);
    CHECK(Access::slots(e).has(rad::kCvecDefaultSlot));
    CHECK(e.cvec_default_on());
    e.set_cvec_default(false);
    CHECK_EQ(e.cvec_remove(rad::kCvecDefaultSlot, &why), (int) RAD_OK);
}

RAD_TEST_MAIN()
