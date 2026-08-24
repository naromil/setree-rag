#include "stub_llm.hpp"

#include <cctype>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace setr::bench {

namespace {

// The summarize prompt's per-child line shape (summarize_subtree.cpp
// build_user_content): "Child <n>: <text>". Returns the <text> portion, or
// nullopt when the line is not a child line.
std::optional<std::string_view> child_text(std::string_view line) {
    constexpr std::string_view kPrefix = "Child ";
    if (line.size() < kPrefix.size() + 2 || line.substr(0, kPrefix.size()) != kPrefix) {
        return std::nullopt;
    }
    std::size_t i = kPrefix.size();
    while (i < line.size() && std::isdigit(static_cast<unsigned char>(line[i]))) {
        ++i;
    }
    if (i == kPrefix.size() || i + 1 >= line.size() || line[i] != ':' || line[i + 1] != ' ') {
        return std::nullopt;
    }
    return line.substr(i + 2);
}

// The summarize prompt's closing line shape: "Budget: children total ≈ <M>
// tokens; your summary must be ≤ <B> tokens." — the context clause keeps the
// sent children total M_sent, the requirement clause states the effective budget B = min(M_sent,
// summary_token_cap). Returns the parsed M, or nullopt when the line is not
// the budget line. A budget line that carries no number throws — the prompt
// shape changed.
std::optional<std::size_t> budget_m(std::string_view line) {
    constexpr std::string_view kPrefix = "Budget: children total";
    if (line.size() < kPrefix.size() || line.substr(0, kPrefix.size()) != kPrefix) {
        return std::nullopt;
    }
    std::size_t i = kPrefix.size();
    while (i < line.size() && !std::isdigit(static_cast<unsigned char>(line[i]))) {
        ++i;
    }
    if (i == line.size()) {
        throw std::logic_error(
            "StubLlm: budget line carries no number — the summarize prompt shape changed");
    }
    std::size_t m = 0;
    while (i < line.size() && std::isdigit(static_cast<unsigned char>(line[i]))) {
        m = m * 10 + static_cast<std::size_t>(line[i] - '0');
        ++i;
    }
    return m;
}

}  // namespace

maintain::ChatResult StubLlm::complete(const maintain::ChatParams &params) const {
    ++call_count_;

    // Guard: the summarize prompt's user content is always messages[1] — the first
    // call is exactly system + user, and the (E4) re-prompt appends an assistant
    // message + a new user reminder (messages[2], messages[3]) while leaving
    // messages[1] as the original user content (summarize_subtree.cpp). A missing
    // user message means the prompt shape changed — fail loud instead of guessing
    // at a draft.
    if (params.messages.size() < 2) {
        throw std::logic_error(
            "StubLlm: expected a system+user prompt — the summarize prompt shape changed");
    }
    const std::string &user = params.messages[1].content;

    std::size_t m = 0;
    std::string joined;
    bool saw_child = false;
    std::size_t start = 0;
    while (start <= user.size()) {
        const std::size_t nl = user.find('\n', start);
        std::string_view line(user.data() + start,
                              (nl == std::string::npos ? user.size() : nl) - start);
        if (!line.empty() && line.back() == '\r') {
            line.remove_suffix(1);
        }
        if (const std::optional<std::string_view> text = child_text(line); text.has_value()) {
            saw_child = true;
            if (!joined.empty()) {
                joined += ' ';
            }
            joined.append(*text);
        } else if (const std::optional<std::size_t> budget = budget_m(line); budget.has_value()) {
            m = *budget;
        }
        if (nl == std::string::npos) {
            break;
        }
        start = nl + 1;
    }
    if (!saw_child) {
        throw std::logic_error(
            "StubLlm: prompt has no \"Child N: …\" line — the summarize prompt shape changed");
    }
    if (m == 0) {
        throw std::logic_error(
            "StubLlm: prompt has no \"Budget: children total ≈ M\" line — the summarize "
            "prompt shape changed");
    }

    // (Soft output budget, mirroring summarize_subtree.cpp): the stub drafts to
    // the effective budget min(M, summary_token_cap_) — the same figure the
    // prompt's requirement clause states (output_budget); with the benchmark's
    // ship-default cap wired (kDefaultSummaryTokenCap) this equals the
    // summarizer's output_budget exactly.
    const std::size_t output_budget =
        summary_token_cap_ > 0 && summary_token_cap_ < m ? summary_token_cap_ : m;

    // (E4) cap: 4·output_budget−12 chars ⇒ estimate_tokens ≤ output_budget−3 <
    // output_budget, so the draft always passes the budget check and the
    // re-prompt never fires (a known e2e lesson: identical drafts would
    // degenerate loss/fidelity; different child sets → different joined texts →
    // different drafts).
    const std::size_t cap = (output_budget > 3) ? (4 * output_budget - 12) : 0;
    // Tiny budgets (≤ 3 tokens) cap at 0 and yield an empty draft; unreachable at the shipped
    // kDefaultSummaryTokenCap = 100.
    if (joined.size() > cap) {
        joined.resize(cap);
    }
    maintain::ChatResult result;
    result.content = std::move(joined);
    return result;
}

}  // namespace setr::bench
