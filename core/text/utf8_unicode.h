/* utf8_unicode.h -- small UTF-8 Unicode classification/trim helpers backed by core/text/tokenizer.cpp.
 *
 * Quarantines vendor/llama/src/unicode.h behind a clean header so callers outside core/text/
 * (such as core/server/) never include llama.cpp's unicode header directly or transitively.
 */
#pragma once

#include <string>
#include <string_view>

namespace rad {

/* Trim leading and trailing Unicode whitespace (matching Python's str.strip(), including
 * ASCII 0x1C..0x1F) from a UTF-8 string. */
std::string utf8_trim_unicode(std::string_view s);

/* True iff `s` decodes to exactly one Unicode letter codepoint (Python's len(s) == 1 && s.isalpha()). */
bool utf8_is_single_letter(std::string_view s);

}  /* namespace rad */
