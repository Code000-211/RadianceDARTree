/* ERNIE-5.5's reply format: <ernie:think>...</ernie:think> and <ernie:tool_call><invoke>. */
#pragma once
#include "rad_builder.h"

namespace ernie55 {

inline const RadChatFormat* ernie55_chat_format() {
    static const char* const triggers[] = { "<ernie:tool_call>" };
    static const RadChatFormat f = [] {
        RadChatFormat x{};
        x.struct_size = sizeof(x);
        x.name = "plugin:ernie55";
        x.reasoning_open = "<ernie:think>";
        x.reasoning_close = "</ernie:think>";
        x.reasoning_breaks = triggers;
        x.n_reasoning_breaks = 1;
        x.reasoning_in_prompt = RAD_CHAT_THINK_FROM_PROMPT;
        x.section_open = "<ernie:tool_call>";
        x.section_close = "</ernie:tool_call>";
        x.name_prefix = "<invoke name=\"";
        x.name_suffix = "\">";
        x.call_end = "</invoke>";
        x.arg_prefix = "<parameter name=\"";
        x.arg_name_suffix = "\">";
        x.arg_value_suffix = "</parameter>";
        x.string_value = RAD_CHAT_VALUE_RAW;
        x.other_value = RAD_CHAT_VALUE_JSON;
        x.value_newlines = 0;
        x.triggers = triggers;
        x.n_triggers = 1;
        x.args_form = RAD_CHAT_ARGS_TAGGED;
        return x;
    }();
    return &f;
}

}  /* namespace ernie55 */
