/* chatparse_test_util.h -- shared ChatFormat / ReplyParser test fixtures. */
#ifndef RAD_TEST_CHATPARSE_TEST_UTIL_H
#define RAD_TEST_CHATPARSE_TEST_UTIL_H

#include "rad_test.h"
#include "text/chatfmt.h"
#include "text/chatparse.h"
#include "util/json.h"

#include <algorithm>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace rad_chattest {

inline const rad::Json& sample_tools() {
    static const rad::Json t = rad::Json::parse(R"([
      {"type":"function","function":{"name":"weather","parameters":{"type":"object",
       "properties":{"city":{"type":"string"},"days":{"type":"integer"},
                     "verbose":{"type":"boolean"},"units":{"type":"array","items":{"type":"string"}}}}}},
      {"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{}}}}
    ])");
    return t;
}

inline rad::ChatFormat format_from_abi(const RadChatFormat* abi) {
    rad::ChatFormat f;
    std::string why;
    CHECK_OK(rad::chat_format_from_abi(abi, &f, &why));
    CHECK_OK(rad::chat_format_check(f, &why));
    return f;
}

inline std::shared_ptr<const rad::ReplyParser>
make_parser(const rad::ChatFormat& f, const std::string& prefix = "",
            const rad::Json* tools = nullptr, bool extract_reasoning = true,
            std::vector<std::string> terminators = {}) {
    std::string why;
    std::shared_ptr<const rad::ReplyFormat> rf;
    std::shared_ptr<const rad::ReplyParser> p;
    CHECK_OK(rad::ReplyFormat::compile(f, &rf, &why));
    rad::ReplyOptions opts;
    opts.generation_prompt = prefix;
    opts.tools             = tools;
    opts.extract_reasoning = extract_reasoning;
    opts.terminators       = std::move(terminators);
    if (rf) CHECK_OK(rad::ReplyParser::create(rf, opts, &p, &why));
    return p;
}

inline void check_one_byte_stream(const rad::ReplyParser& p, const std::string& s,
                                  const rad::ReplyMessage& expected) {
    auto stream = p.open();
    for (char c : s) stream->feed(std::string_view(&c, 1), nullptr);
    stream->finish(nullptr);
    const rad::ReplyMessage& got = stream->message();
    CHECK_EQ(got.reasoning, expected.reasoning);
    CHECK_EQ(got.content, expected.content);
    REQUIRE_EQ(got.calls.size(), expected.calls.size());
    for (size_t i = 0; i < got.calls.size(); ++i) {
        CHECK_EQ(got.calls[i].name, expected.calls[i].name);
        CHECK_EQ(got.calls[i].arguments, expected.calls[i].arguments);
        CHECK(got.calls[i].closed);
    }
}

inline std::string read_text_file(const std::string& path) {
    std::ifstream f(path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

inline rad::Json keys_sorted(const rad::Json& v) {
    if (v.is_array()) {
        rad::Json out = rad::Json::array();
        for (const rad::Json& e : v) out.push_back(keys_sorted(e));
        return out;
    }
    if (!v.is_object()) return v;
    std::vector<std::pair<std::string, rad::Json>> m;
    for (auto it = v.begin(); it != v.end(); ++it) m.emplace_back(it.key(), keys_sorted(it.value()));
    std::sort(m.begin(), m.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    return rad::Json(rad::Json::object_t(std::move(m)));
}

}  /* namespace rad_chattest */

#endif  /* RAD_TEST_CHATPARSE_TEST_UTIL_H */
