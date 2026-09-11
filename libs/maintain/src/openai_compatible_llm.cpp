// OpenAiCompatibleLlm — local OpenAI-compatible REST TargetLLM (slice 4a).
//
// One generic complete() (M1) speaking the OpenAI chat-completions wire format:
//   POST {base_url}/chat/completions
//   body:  {"model", "messages", "temperature"} — NEVER a max_tokens key: the
//          length constraint is a SOFT ask in the prompt and the ALGORITHM is
//          the only truncator; the wire never caps output (ADR-0011 amendment).
//   hdrs:  Content-Type: application/json [+ Authorization: Bearer <key> iff set]
//
// The whole-request timeout (timeout_s, CURLOPT_TIMEOUT_MS) is a WALL-CLOCK
// bound on one request — it bounds TIME, never SIZE: a response that takes
// longer than timeout_s trips CURLE_OPERATION_TIMEDOUT and follows the retry
// path below; output length is governed solely by the algorithm (E4,
// ADR-0012 §2), never by this bound.
//
// Retry policy (E2), owned entirely here — callers see success-or-throw:
//   * retry ONLY on CURLE_COULDNT_CONNECT, CURLE_OPERATION_TIMEDOUT, HTTP 5xx
//   * permanent (throw immediately): HTTP 4xx and malformed response JSON
//   * bounded by config_.max_retries total attempts; backoff 250/500/1000ms
//
// libcurl's automatic global init (>= 7.84) is relied upon; this TU never calls
// curl_global_init/cleanup so a library instance can't tear down another user's
// global state on destruction.

#include "setr/maintain/openai_compatible_llm.hpp"

#include <array>
#include <cassert>
#include <chrono>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

#include <curl/curl.h>
#include <nlohmann/json.hpp>
namespace setr::maintain {
namespace {

using json = nlohmann::json;

constexpr std::array<long, 3> kBackoffMs{250, 500, 1000};  // per retry: 1st 250, 2nd 500, 3rd+ 1000

// Per-thread libcurl easy handle: lazily created on the thread's first use, reused
// across all complete() calls on that thread, and freed exactly once at thread
// exit. This destructor is the ONLY place a handle is ever cleaned up — the class
// owns no handle, so destroying an instance on one thread can't disturb another
// thread's in-flight or future calls.
struct ThreadLocalCurlContext {
    CURL *handle{nullptr};
    std::string response_body;  // scratch buffer fed by curl's write callback

    ~ThreadLocalCurlContext() {
        if (handle != nullptr) {
            curl_easy_cleanup(handle);
        }
    }
};

// Returns the calling thread's curl context, creating its easy handle on first use
// (Parse, Don't Validate: a returned context is guaranteed to carry a live handle,
// so callers never re-check). Fail fast, fail loud: init failure throws immediately.
ThreadLocalCurlContext &thread_curl_context() {
    thread_local ThreadLocalCurlContext context;
    if (context.handle == nullptr) {
        context.handle = curl_easy_init();
        if (context.handle == nullptr) {
            throw std::runtime_error(
                "OpenAiCompatibleLlm: curl_easy_init failed (no easy handle available)");
        }
    }
    return context;
}

// curl write callback: appends every received chunk to the scratch response buffer.
// noexcept — std::string::append can throw; catch and return 0 to signal curl failure
// without propagating an exception across the C callback boundary (UB otherwise).
std::size_t on_write(char *data, std::size_t size, std::size_t nmemb, void *userdata) noexcept {
    auto *buf = static_cast<std::string *>(userdata);
    try {
        buf->append(data, size * nmemb);
    } catch (...) {
        return 0;
    }
    return size * nmemb;
}

std::string endpoint_url(const std::string &base_url) {
    std::string url = base_url;
    if (!url.empty() && url.back() == '/') {
        url.pop_back();  // base_url documented without a trailing slash; tolerate one
    }
    return url + "/chat/completions";
}

// A transient failure is one worth retrying (E2): connect refused/aborted or a read
// timeout at transport level, or any HTTP 5xx server error. (http_code >= 500
// already implies a non-zero response code, so no separate code != 0 check is
// needed.)
bool is_transient(CURLcode result, long http_code) {
    if (result == CURLE_COULDNT_CONNECT || result == CURLE_OPERATION_TIMEDOUT) {
        return true;
    }
    return http_code >= 500;
}

std::string describe_failure(CURLcode result, long http_code, const std::string &http_body) {
    std::string msg;
    if (result != CURLE_OK) {
        msg += std::string("libcurl error (") + std::string(curl_easy_strerror(result)) + ")";
    }
    if (http_code != 0) {
        if (!msg.empty()) {
            msg += "; ";
        }
        msg += "HTTP " + std::to_string(http_code);
    }
    // OpenAI-compatible servers return an "error" object in the body; surface a short
    // excerpt of it (bounded) so failures are descriptive, not opaque.
    const std::size_t excerpt_len = 300;
    if (!http_body.empty()) {
        msg += "; response body: ";
        msg += http_body.substr(0, excerpt_len);
        if (http_body.size() > excerpt_len) {
            msg += "...";
        }
    }
    return msg;
}

void sleep_backoff(int retry_number) {
    // retry_number < 1 is unreachable: callers only pass `attempt` (1..max_attempts-1).
    assert(retry_number >= 1 && "sleep_backoff: retry_number must be >= 1");
    if (retry_number < 1) {
        return;
    }
    const std::size_t idx = (retry_number <= 3) ? static_cast<std::size_t>(retry_number - 1) : 2;
    std::this_thread::sleep_for(std::chrono::milliseconds(kBackoffMs[idx]));
}
// RAII for a curl_slist header chain: freed on scope exit whether complete() returns
// or throws, so no manual free is needed on any path.
struct CurlSlistGuard {
    curl_slist *list{nullptr};
    ~CurlSlistGuard() {
        if (list != nullptr) {
            curl_slist_free_all(list);
        }
    }
};

// Boundary parse (Parse, Don't Validate): checks the HTTP response's shape ONCE here
// and hands a trusted ChatResult to the caller. Any malformed/missing field is a
// permanent, immediate std::runtime_error — response parsing is never retried.
ChatResult parse_response(const std::string &body) {
    json doc;
    try {
        doc = json::parse(body);
    } catch (const json::parse_error &e) {
        throw std::runtime_error("malformed JSON from Target LLM: " + std::string(e.what()));
    }

    const bool well_formed =
        doc.is_object() && doc.contains("choices") && doc["choices"].is_array() &&
        !doc["choices"].empty() && doc["choices"][0].is_object() &&
        doc["choices"][0].contains("message") && doc["choices"][0]["message"].is_object() &&
        doc["choices"][0]["message"].contains("content") &&
        doc["choices"][0]["message"]["content"].is_string();
    if (!well_formed) {
        throw std::runtime_error(
            "malformed Target LLM response: missing choices[0].message.content");
    }

    ChatResult result;
    result.content = doc["choices"][0]["message"]["content"].get<std::string>();
    // `reasoning_content` is OPTIONAL: reasoning models expose their chain of
    // thought under it, plain models omit it. Missing or non-string -> stays
    // empty; only `content` is required by the wire contract, so an absent
    // reasoning field is never an error.
    const json &message = doc["choices"][0]["message"];
    if (message.contains("reasoning_content") && message["reasoning_content"].is_string()) {
        result.reasoning = message["reasoning_content"].get<std::string>();
    }
    return result;
}

json serialize_request(const ChatParams &params, const std::string &model) {
    json request;
    if (!model.empty()) {
        request["model"] = model;  // empty model => omit, let the endpoint default
    }
    json messages = json::array();
    for (const ChatMessage &message : params.messages) {
        messages.push_back({{"role", message.role}, {"content", message.content}});
    }
    request["messages"] = std::move(messages);
    request["temperature"] = params.temperature;
    return request;
}

}  // namespace

OpenAiCompatibleLlm::OpenAiCompatibleLlm(OpenAiCompatibleLlmConfig config, long timeout_s)
    : config_(std::move(config)), timeout_s_(timeout_s) {
    if (config_.base_url.empty()) {
        throw std::invalid_argument("OpenAiCompatibleLlmConfig::base_url is required (e.g. "
                                    "\"http://localhost:8080/v1\")");
    }
    // Fail fast on a non-positive timeout: CURLOPT_TIMEOUT_MS 0 would silently
    // mean "never time out", so the invalid state is rejected here, at the
    // boundary, instead of disabling the wall-clock bound deep in complete().
    if (timeout_s_ < 1) {
        throw std::invalid_argument("OpenAiCompatibleLlm timeout_s must be >= 1 (got " +
                                    std::to_string(timeout_s_) + ")");
    }
    // Fail fast on curl init: create the constructing thread's handle NOW, so a
    // broken curl environment surfaces at construction, not on the first call.
    // (The constructing thread is the one that calls complete() first in serial
    // usage; other threads lazily create their own on first use.)
    (void)thread_curl_context();
}

OpenAiCompatibleLlm::~OpenAiCompatibleLlm() = default;  // owns no curl handle; the
                                                        // per-thread contexts clean
                                                        // themselves up at thread exit

ChatResult OpenAiCompatibleLlm::complete(const ChatParams &params) const {
    ThreadLocalCurlContext &context = thread_curl_context();
    CURL *const handle = context.handle;

    const std::string url = endpoint_url(config_.base_url);
    // UTF-8 policy at the wire boundary: message content is the knowledge base's
    // own text (node summaries and assertions) and is only as valid as its
    // source — a Latin-1-sourced corpus carries mojibake. nlohmann's strict dump
    // raises type_error.316 on invalid UTF-8, and that is NOT a
    // std::runtime_error, so it would escape the per-node isolation in the
    // maintenance pass and abort the whole pass (one corrupt node text would
    // stop every summarization). Replacing each invalid sequence with U+FFFD is
    // the only representable answer on a JSON text wire; valid UTF-8 is passed
    // through byte-identically.
    const std::string body =
        serialize_request(params, config_.model)
            .dump(-1, ' ', /*ensure_ascii=*/false, json::error_handler_t::replace);
    CurlSlistGuard headers;
    headers.list = curl_slist_append(nullptr, "Content-Type: application/json");
    if (headers.list == nullptr) {
        throw std::runtime_error("OpenAiCompatibleLlm: out of memory building request headers");
    }
    if (!config_.api_key.empty()) {
        curl_slist *with_auth =
            curl_slist_append(headers.list, ("Authorization: Bearer " + config_.api_key).c_str());
        if (with_auth == nullptr) {
            throw std::runtime_error("OpenAiCompatibleLlm: out of memory building request headers");
        }
        headers.list = with_auth;
    }

    curl_easy_setopt(handle, CURLOPT_URL, url.c_str());
    curl_easy_setopt(handle, CURLOPT_POST, 1L);
    curl_easy_setopt(handle, CURLOPT_COPYPOSTFIELDS, body.c_str());  // copied by libcurl
    curl_easy_setopt(handle, CURLOPT_HTTPHEADER, headers.list);
    curl_easy_setopt(handle, CURLOPT_TIMEOUT_MS, timeout_s_ * 1000L);
    curl_easy_setopt(handle, CURLOPT_CONNECTTIMEOUT_MS, 10L * 1000L);
    curl_easy_setopt(handle, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(handle, CURLOPT_WRITEFUNCTION, on_write);
    curl_easy_setopt(handle, CURLOPT_WRITEDATA, std::addressof(context.response_body));

    const int max_attempts = (config_.max_retries < 1) ? 1 : config_.max_retries;
    for (int attempt = 1; attempt <= max_attempts; ++attempt) {
        context.response_body.clear();
        const CURLcode result = curl_easy_perform(handle);
        long http_code = 0;  // per-attempt: no stale code from a previous try
        (void)curl_easy_getinfo(handle, CURLINFO_RESPONSE_CODE, &http_code);

        if (result == CURLE_OK && http_code >= 200 && http_code < 300) {
            return parse_response(context.response_body);  // headers freed by the RAII guard
        }

        const bool last_attempt = (attempt == max_attempts);
        if (is_transient(result, http_code) && !last_attempt) {
            sleep_backoff(attempt);
            continue;  // retry: same handle, same URL/headers; only the buffer is re-cleared
        }

        const std::string excerpt =
            result == CURLE_OK ? context.response_body : std::string{};  // HTTP-level failure
        throw std::runtime_error("OpenAiCompatibleLlm::complete failed after " +
                                 std::to_string(attempt) +
                                 " attempt(s): " + describe_failure(result, http_code, excerpt));
    }
    // Unreachable: every path in the loop either returns or throws. Keep assert for
    // debug builds; terminate in release if ever reached.
    assert(false && "OpenAiCompatibleLlm::complete retry loop fell through");
    std::terminate();
}

}  // namespace setr::maintain
