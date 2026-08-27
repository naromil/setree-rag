#pragma once

// Shared UTF-8 sanitizer + truncator for setr-inspect (CLI and host).
// Single source of truth for apps/inspect/inspect.cpp and apps/inspect/host.cpp
// — previously duplicated verbatim and already diverging. Keeps the inspect app
// self-contained (ADR-0007: apps are wiring points, no cross-app helper).

#include <cstddef>
#include <string>

namespace setr::inspect {

// Replaces every invalid UTF-8 sequence with U+FFFD (EF BF BD) so the result
// is always valid UTF-8 for nlohmann::json::dump (which rejects invalid
// UTF-8 with type_error.316). Boundary Parse step for arbitrary DB bytes.
std::string sanitize_utf8(const std::string &s);

// Truncates `s` to `n` bytes (n==0 disables) with a trailing ellipsis, but
// never splits a UTF-8 codepoint: the sanitized prefix is cut back to the
// previous character boundary when n lands inside a multi-byte sequence.
std::string truncate_text(const std::string &s, std::size_t n);

}  // namespace setr::inspect
