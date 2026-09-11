// OpenAiCompatibleLlm tests (slice 4a) — TargetLLM abstract interface + the local
// OpenAI-compatible REST client.
//
// Zero-dependency assert harness (mirrors tests/core/main.cpp): CHECK macro + main
// returning failure. No real LLM is ever contacted; instead an in-process minimal
// TCP server (POSIX sockets, no subprocess, no network beyond loopback) listens on
// 127.0.0.1:<ephemeral-port>, captures the incoming request, and replies with a
// canned OpenAI chat-completions response. This exercises the REAL wire contract:
// request path/method, header presence per api_key, model-field omission per config,
// and response extraction — all against libcurl, inside ctest.
//
// The server serves a deterministic script of responses (one per accepted
// connection), so retry behavior is observable: a 4xx/permanent failure yields
// exactly one request, a 5xx yields up to max_retries requests.

// NOLINTNEXTLINE(misc-include-cleaner) -- htonl/ntohs live in arpa/inet.h per POSIX
#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
// NOLINTNEXTLINE(misc-include-cleaner) -- timeval lives in sys/time.h per POSIX
#include <sys/time.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "harness.hpp"
#include "setr/maintain/openai_compatible_llm.hpp"
#include "setr/maintain/target_llm.hpp"

namespace maintain = setr::maintain;
namespace json_ns = nlohmann;

namespace {

// --- In-process mock HTTP server ----------------------------------------------------
//
// Binds 127.0.0.1:<ephemeral> in the constructor (test thread), then serves a script
// of canned responses from a background thread. Every accepted connection is parsed
// at the boundary into a CapturedRequest (Parse, Don't Validate) so tests can assert
// on the exact request libcurl sent.

struct CapturedRequest {
    std::string method;
    std::string path;
    std::string body;
    std::string authorization;  // full "Bearer <key>" line value, empty when absent
};

struct MockResponse {
    int status{200};
    std::string reason{"OK"};
    std::string content_type{"application/json"};
    std::string body;
    // Transport-timeout tests: the handler sleeps this long AFTER reading (and
    // capturing) the request and BEFORE writing the response, so a stalled
    // server still shows up in the capture while its reply arrives past the
    // client's wall-clock bound. Zero = reply immediately (unchanged).
    std::chrono::milliseconds delay{0};
};

class MockServer {
  public:
    // Binds + listens NOW (so port() is valid and no accept race), then serves one
    // connection per entry in `responses` (in order) on a background thread. Each
    // accepted connection is handled on its own thread, so several clients can be
    // in flight simultaneously; every handler thread is joined before the
    // destructor returns.
    explicit MockServer(std::vector<MockResponse> responses);
    ~MockServer();

    MockServer(const MockServer &) = delete;
    MockServer &operator=(const MockServer &) = delete;

    int port() const { return port_; }

    // Blocks (bounded) until `n` requests are captured, returning them. This is the
    // serve-thread -> test-thread memory barrier; every test reads captures only here.
    std::vector<CapturedRequest> wait_for_requests(std::size_t n);

  private:
    void serve_loop();
    void handle_connection(int conn, const MockResponse &response);

    int listen_fd_{-1};
    int port_{0};
    std::vector<MockResponse> responses_;
    std::mutex mutex_;
    std::condition_variable captured_;
    std::vector<CapturedRequest> requests_;
    std::atomic<bool> stop_{false};
    std::thread thread_;
};

namespace mock {

[[noreturn]] void socket_error(const char *what) {
    throw std::runtime_error(std::string("mock server: ") + what + " (errno " +
                             std::to_string(errno) + ")");
}

void close_fd(int &fd) {
    if (fd >= 0) {
        ::close(fd);
        fd = -1;
    }
}

bool send_all(int fd, const std::string &data) {
    std::size_t sent = 0;
    while (sent < data.size()) {
        const ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, MSG_NOSIGNAL);
        if (n <= 0) {
            return false;
        }
        sent += static_cast<std::size_t>(n);
    }
    return true;
}

std::string build_response(const MockResponse &r) {
    std::string resp = "HTTP/1.1 " + std::to_string(r.status) + " " + r.reason + "\r\n";
    resp += "Content-Type: " + r.content_type + "\r\n";
    resp += "Content-Length: " + std::to_string(r.body.size()) + "\r\n";
    resp += "Connection: close\r\n";
    resp += "\r\n";
    resp += r.body;
    return resp;
}

// Lower-cases and returns the value of the header named `want` (or empty).
std::string header_value(const std::string &headers, const std::string &want) {
    std::size_t pos = 0;
    while (pos <= headers.size()) {
        const std::size_t eol = headers.find("\r\n", pos);
        std::string line =
            headers.substr(pos, (eol == std::string::npos ? headers.size() : eol) - pos);
        const std::size_t colon = line.find(':');
        if (colon != std::string::npos) {
            const std::string name = line.substr(0, colon);
            std::string value = line.substr(colon + 1);
            while (!value.empty() && value.front() == ' ') {
                value.erase(value.begin());
            }
            std::string lower_name;
            for (char c : name) {
                lower_name += static_cast<char>((c >= 'A' && c <= 'Z') ? c - 'A' + 'a' : c);
            }
            if (lower_name == want) {
                return value;
            }
        }
        if (eol == std::string::npos) {
            break;
        }
        pos = eol + 2;
    }
    return "";
}

// Reads one full HTTP request off the socket, parsing it at the boundary. Returns
// false (connection dropped / oversized) on any transport failure.
bool read_request(int fd, CapturedRequest &out) {
    const std::size_t kMaxRequest = 1u << 20;
    std::string raw;
    std::array<char, 4096> buf{};

    std::size_t header_end = std::string::npos;
    while (header_end == std::string::npos) {
        if (raw.size() > kMaxRequest) {
            return false;
        }
        const ssize_t n = ::recv(fd, buf.data(), buf.size(), 0);
        if (n <= 0) {
            return false;
        }
        raw.append(buf.data(), static_cast<std::size_t>(n));
        header_end = raw.find("\r\n\r\n");
    }
    if (raw.size() > kMaxRequest) {
        return false;
    }

    const std::string head = raw.substr(0, header_end);
    std::string body = raw.substr(header_end + 4);

    // Request line: "METHOD SP TARGET SP HTTP/1.1".
    const std::size_t first_space = head.find(' ');
    const std::size_t second_space =
        (first_space == std::string::npos) ? std::string::npos : head.find(' ', first_space + 1);
    if (first_space == std::string::npos || second_space == std::string::npos) {
        return false;
    }
    out.method = head.substr(0, first_space);
    out.path = head.substr(first_space + 1, second_space - (first_space + 1));

    const std::string headers_block = head.substr(second_space + 1);
    const std::string content_length_str = header_value(headers_block, "content-length");
    std::size_t content_length = 0;
    if (!content_length_str.empty()) {
        content_length = static_cast<std::size_t>(std::stoul(content_length_str, nullptr, 10));
    }
    if (!header_value(headers_block, "expect").empty()) {
        (void)send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n");
    }

    while (body.size() < content_length) {
        const ssize_t n = ::recv(fd, buf.data(), buf.size(), 0);
        if (n <= 0) {
            return false;
        }
        body.append(buf.data(), static_cast<std::size_t>(n));
    }
    out.body = body.substr(0, content_length);
    out.authorization = header_value(headers_block, "authorization");
    return true;
}

}  // namespace mock

MockServer::MockServer(std::vector<MockResponse> responses) : responses_(std::move(responses)) {
    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) {
        mock::socket_error("socket()");
    }
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = 0;  // 0 -> OS picks an ephemeral port
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    int reuse = 1;
    (void)::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
    if (::bind(listen_fd_, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) {
        mock::close_fd(listen_fd_);
        mock::socket_error("bind()");
    }
    socklen_t addr_len = sizeof(addr);
    if (::getsockname(listen_fd_, reinterpret_cast<sockaddr *>(&addr), &addr_len) < 0) {
        mock::close_fd(listen_fd_);
        mock::socket_error("getsockname()");
    }
    port_ = static_cast<int>(ntohs(addr.sin_port));
    if (::listen(listen_fd_, 16) < 0) {
        mock::close_fd(listen_fd_);
        mock::socket_error("listen()");
    }
    thread_ = std::thread([this] { serve_loop(); });
}

MockServer::~MockServer() {
    stop_ = true;
    mock::close_fd(listen_fd_);  // unblocks poll(); serve_loop exits on the next tick
    if (thread_.joinable()) {
        thread_.join();
    }
}

std::vector<CapturedRequest> MockServer::wait_for_requests(std::size_t n) {
    std::unique_lock<std::mutex> lock(mutex_);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    captured_.wait_until(lock, deadline, [&] { return requests_.size() >= n || stop_.load(); });
    return requests_;
}

void MockServer::serve_loop() {
    std::vector<std::thread> handlers;
    handlers.reserve(responses_.size());
    for (const MockResponse &response_script : responses_) {
        // Poll for an incoming connection with a short tick so destructor's
        // stop_ flag is honored promptly. A poll timeout (pr==0) is NOT a failure:
        // it just means no connection has arrived yet, so keep waiting.
        while (true) {
            if (stop_.load()) {
                break;
            }
            pollfd pfd{listen_fd_, POLLIN, 0};
            const int pr = ::poll(&pfd, 1, 50);
            if (pr < 0 && errno == EINTR) {
                continue;
            }
            if (pr < 0 || (pfd.revents & POLLERR) || (pfd.revents & POLLHUP) ||
                (pfd.revents & POLLNVAL)) {
                break;  // listen socket is gone (stopped)
            }
            if (pr > 0 && (pfd.revents & POLLIN)) {
                break;  // connection ready to accept
            }
        }
        if (stop_.load()) {
            break;  // destructor asked to stop: serve no more connections
        }

        sockaddr_in peer{};
        socklen_t peer_len = sizeof(peer);
        int conn = ::accept(listen_fd_, reinterpret_cast<sockaddr *>(&peer), &peer_len);
        if (conn < 0) {
            break;  // listen socket is gone (stopped)
        }

        // Serve each connection on its own handler thread so concurrent clients
        // never block each other. The k-th scripted response goes to the k-th
        // ACCEPTED connection (not the k-th request), preserving the sequential
        // script semantics of the single-threaded loop for the retry tests. The
        // handler body is exception-proofed: read_request can throw on a
        // malformed request (std::stoul), and an uncaught exception in a
        // std::thread would call std::terminate.
        handlers.emplace_back([this, conn, response = response_script] {
            try {
                handle_connection(conn, response);
            } catch (const std::exception &e) {
                std::fprintf(stderr, "mock server: connection handler failed: %s\n", e.what());
                int fd = conn;  // lambda captures are const; close_fd needs int&
                mock::close_fd(fd);
            }
        });
    }

    // All responses served (or the server stopped): wait for every in-flight
    // handler, so the destructor can tear down with no detached threads.
    for (std::thread &handler : handlers) {
        handler.join();
    }
}

void MockServer::handle_connection(int conn, const MockResponse &response) {
    // A half-open peer (connected but never sending) must not hang the
    // destructor, which joins every handler thread: bound recv/send so a
    // stalled connection is dropped after kIoTimeout instead of blocking
    // forever. Well-behaved clients are unaffected (they send promptly).
    const timeval kIoTimeout{5, 0};
    (void)::setsockopt(conn, SOL_SOCKET, SO_RCVTIMEO, &kIoTimeout, sizeof(kIoTimeout));
    (void)::setsockopt(conn, SOL_SOCKET, SO_SNDTIMEO, &kIoTimeout, sizeof(kIoTimeout));

    CapturedRequest req;
    const bool parsed = mock::read_request(conn, req);
    if (parsed) {
        std::lock_guard<std::mutex> lock(mutex_);
        requests_.push_back(std::move(req));
        captured_.notify_all();
    }
    if (response.delay.count() > 0) {
        std::this_thread::sleep_for(response.delay);
    }
    (void)mock::send_all(conn, mock::build_response(response));
    mock::close_fd(conn);
}

// --- Test helpers -------------------------------------------------------------------

// A loopback port with nothing listening (bind an ephemeral socket, note its port,
// close it). Connecting there yields CURLE_COULDNT_CONNECT for the retry-path test.
int dead_port() {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        return 0;
    }
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = 0;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) {
        ::close(fd);
        return 0;
    }
    socklen_t len = sizeof(addr);
    if (::getsockname(fd, reinterpret_cast<sockaddr *>(&addr), &len) < 0) {
        ::close(fd);
        return 0;
    }
    const int port = static_cast<int>(ntohs(addr.sin_port));
    ::close(fd);
    return port;
}

MockResponse ok_response(std::string content) {
    MockResponse r;
    r.status = 200;
    r.body = "{\"id\":\"cmpl-test\",\"object\":\"chat.completion\",\"created\":0,"
             "\"model\":\"mock\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\","
             "\"content\":\"" +
             std::move(content) + "\"},\"finish_reason\":\"stop\"}]}";
    return r;
}

// A canned chat-completions response whose assistant message ALSO carries
// `reasoning_content` — the shape a reasoning model (deepseek-v4-flash, ollama
// qwen3) returns. `finish_reason` is "length" because a reasoning model that
// saturates max_tokens is exactly the case these tests pin.
MockResponse reasoning_response(std::string content, std::string reasoning) {
    MockResponse r;
    r.status = 200;
    r.body = "{\"id\":\"cmpl-test\",\"object\":\"chat.completion\",\"created\":0,"
             "\"model\":\"mock\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\","
             "\"content\":\"" +
             std::move(content) + "\",\"reasoning_content\":\"" + std::move(reasoning) +
             "\"},\"finish_reason\":\"length\"}]}";
    return r;
}

MockResponse error_response(int status, std::string reason, std::string message) {
    MockResponse r;
    r.status = status;
    r.reason = std::move(reason);
    r.body = "{\"error\":{\"message\":\"" + std::move(message) + "\",\"type\":\"mock_error\"}}";
    return r;
}

maintain::ChatParams sample_params() {
    maintain::ChatParams params;
    params.messages = {{"system", "You are the offset-aware summarizer."},
                       {"user", "Summarize this subtree."}};
    params.temperature = 0.7F;
    return params;
}

maintain::OpenAiCompatibleLlmConfig client_config(const MockServer &server,
                                                  maintain::OpenAiCompatibleLlmConfig base) {
    base.base_url = "http://127.0.0.1:" + std::to_string(server.port()) + "/v1";
    return base;
}

bool throws_runtime_error(const std::function<maintain::ChatResult()> &call, std::string &message) {
    try {
        (void)call();
    } catch (const std::runtime_error &e) {
        message = e.what();
        return true;
    }
    return false;
}

// --- Tests --------------------------------------------------------------------------

void run_config_validation() {
    // Empty base_url must fail fast with std::invalid_argument (locked design).
    {
        bool threw = false;
        try {
            maintain::OpenAiCompatibleLlm llm(maintain::OpenAiCompatibleLlmConfig{});
            (void)llm;
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        CHECK(threw, "empty base_url must throw std::invalid_argument", "config");
    }
    // A valid config (empty api_key/model) must construct without touching the network.
    {
        maintain::OpenAiCompatibleLlmConfig cfg;
        cfg.base_url = "http://127.0.0.1:1/v1";
        bool constructed = true;
        try {
            maintain::OpenAiCompatibleLlm llm(cfg);
            (void)llm;
        } catch (...) {
            constructed = false;
        }
        CHECK(constructed, "valid base_url must construct (no network touched)", "config");
    }
    // timeout_s < 1 must fail fast with std::invalid_argument: CURLOPT_TIMEOUT_MS
    // 0 would silently mean "never time out" (locked design, ctor guard).
    {
        maintain::OpenAiCompatibleLlmConfig cfg;
        cfg.base_url = "http://127.0.0.1:1/v1";
        bool threw = false;
        try {
            maintain::OpenAiCompatibleLlm llm(cfg, /*timeout_s=*/0);
            (void)llm;
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        CHECK(threw, "timeout_s = 0 must throw std::invalid_argument", "config");
    }
    // The positive control: timeout_s = 1 (the minimum legal value) constructs.
    {
        maintain::OpenAiCompatibleLlmConfig cfg;
        cfg.base_url = "http://127.0.0.1:1/v1";
        bool constructed = true;
        try {
            maintain::OpenAiCompatibleLlm llm(cfg, /*timeout_s=*/1);
            (void)llm;
        } catch (...) {
            constructed = false;
        }
        CHECK(constructed, "timeout_s = 1 must construct (minimum legal bound)", "config");
    }
}

void run_golden_extract_and_request_shape() {
    MockServer server({ok_response("Hello from the mock LLM")});
    maintain::OpenAiCompatibleLlmConfig base;
    base.api_key = "secret-key";
    base.model = "qwen2.5-7b";
    base.max_retries = 1;
    maintain::OpenAiCompatibleLlm llm(client_config(server, base), /*timeout_s=*/5);

    const maintain::ChatResult res = llm.complete(sample_params());
    CHECK(res.content == "Hello from the mock LLM",
          "complete() must extract choices[0].message.content", "golden");

    const std::vector<CapturedRequest> reqs = server.wait_for_requests(1);
    CHECK(reqs.size() == 1, "exactly one request served", "golden");
    const CapturedRequest &req = reqs[0];
    CHECK(req.method == "POST", "request method must be POST", "golden");
    CHECK(req.path == "/v1/chat/completions", "request path must be {base_url}/chat/completions",
          "golden");
    CHECK(req.authorization == "Bearer secret-key",
          "non-empty api_key must send Authorization: Bearer <key>", "golden");

    const json_ns::json body = json_ns::json::parse(req.body);
    CHECK(body["model"] == "qwen2.5-7b", "model field must carry the configured model", "golden");
    CHECK(body["messages"][0]["role"] == "system" &&
              body["messages"][0]["content"] == "You are the offset-aware summarizer." &&
              body["messages"][1]["role"] == "user" &&
              body["messages"][1]["content"] == "Summarize this subtree.",
          "messages must round-trip role/content pairs in order", "golden");
    CHECK(std::fabs(body["temperature"].get<double>() - 0.7) < 1e-6,
          "temperature must be serialized", "golden");
    CHECK(!body.contains("max_tokens"),
          "the request body must NOT carry a max_tokens key (no wire cap)", "golden");
}

// A knowledge-base text is only as valid as its source: a Latin-1-sourced corpus
// carries mojibake. The request serializer must never fail on the PAYLOAD —
// nlohmann's strict dump raises type_error.316 on invalid UTF-8, and that is NOT
// a std::runtime_error, so it would escape the maintenance pass's per-node
// isolation and abort the whole pass (one corrupt node text would stop every
// summarization). The invalid sequence is replaced by U+FFFD, which is the only
// representable answer on a JSON text wire.
void run_invalid_utf8_payload_serializes() {
    MockServer server({ok_response("ok")});
    maintain::OpenAiCompatibleLlmConfig base;
    base.max_retries = 1;
    maintain::OpenAiCompatibleLlm llm(client_config(server, base), /*timeout_s=*/5);

    // 0xE9 begins a 3-byte sequence and 0x20 is not a continuation byte.
    maintain::ChatParams params;
    params.messages = {{"system", "sys"},
                       {"user", std::string("Child 1: hi \xE9\x20 there\nbudget: 3")}};
    bool threw = false;
    std::string message;
    try {
        const maintain::ChatResult res = llm.complete(params);
        CHECK(res.content == "ok", "a mojibake payload must still complete", "utf8-complete");
    } catch (const std::exception &e) {
        threw = true;
        message = e.what();
    }
    CHECK(!threw, ("a payload with invalid UTF-8 must not fail the request: " + message).c_str(),
          "utf8-no-throw");

    const std::vector<CapturedRequest> reqs = server.wait_for_requests(1);
    CHECK(reqs.size() == 1, "the mojibake request must reach the wire", "utf8-sent");
    if (reqs.size() != 1) {
        return;
    }
    // A strict parse of the bytes actually sent: it fails on invalid UTF-8, so
    // this proves the wire body is well-formed. (nlohmann validates the input
    // encoding of a std::string source.)
    bool parsed = false;
    json_ns::json body;
    try {
        body = json_ns::json::parse(reqs[0].body);
        parsed = true;
    } catch (const std::exception &) {
    }
    CHECK(parsed, "the request body on the wire must be valid UTF-8 JSON", "utf8-valid");
    if (!parsed) {
        return;
    }
    const std::string sent = body["messages"][1]["content"].get<std::string>();
    CHECK(sent.find("\xEF\xBF\xBD") != std::string::npos,
          "the invalid byte must be replaced by U+FFFD, not dropped or fatal", "utf8-replaced");
    CHECK(sent.find("hi ") != std::string::npos && sent.find("budget: 3") != std::string::npos,
          "the valid text around the corrupt byte must survive unchanged", "utf8-surrounding");
}

void run_serialize_omits_max_tokens() {
    // THE wire-contract pin (user-mandated): the client NEVER sends a hard
    // max_tokens in the request body — the length constraint is ONLY the soft
    // ask in the prompt, and the ALGORITHM is the only truncator. ChatParams
    // no longer even carries a max_tokens member; the body is
    // model/messages/temperature and nothing else.
    MockServer server({ok_response("ok")});
    maintain::OpenAiCompatibleLlmConfig base;
    base.model = "wire-model";
    base.max_retries = 1;
    maintain::OpenAiCompatibleLlm llm(client_config(server, base));

    (void)llm.complete(sample_params());  // the full ChatParams surface: model/messages/temperature

    const std::vector<CapturedRequest> reqs = server.wait_for_requests(1);
    CHECK(reqs.size() == 1, "exactly one request served", "no-max-tokens");
    const json_ns::json body = json_ns::json::parse(reqs[0].body);
    CHECK(!body.contains("max_tokens"),
          "the request body must NOT contain a max_tokens key (soft-ask contract)",
          "no-max-tokens");
    CHECK(body.contains("model") && body["model"] == "wire-model",
          "the model field must still be serialized", "no-max-tokens");
    CHECK(body.contains("messages") && body["messages"].is_array() && body["messages"].size() == 2,
          "the messages field must still be serialized", "no-max-tokens");
    CHECK(body.contains("temperature"), "the temperature field must still be serialized",
          "no-max-tokens");
}

void run_reasoning_content_capture() {
    // A reasoning model's response carries message.reasoning_content alongside
    // content: both must land in the ChatResult.
    {
        MockServer server({reasoning_response("the visible summary", "some thinking")});
        maintain::OpenAiCompatibleLlmConfig base;
        base.max_retries = 1;
        maintain::OpenAiCompatibleLlm llm(client_config(server, base));

        const maintain::ChatResult res = llm.complete(sample_params());
        CHECK(res.content == "the visible summary",
              "content must be extracted as before when reasoning_content is present", "reasoning");
        CHECK(res.reasoning == "some thinking",
              "reasoning_content must be captured into ChatResult::reasoning", "reasoning");
    }

    // A non-reasoning model's response has no reasoning_content at all: content
    // still parses, reasoning stays empty (missing field is NOT an error).
    {
        MockServer server({ok_response("plain answer")});
        maintain::OpenAiCompatibleLlmConfig base;
        base.max_retries = 1;
        maintain::OpenAiCompatibleLlm llm(client_config(server, base));

        const maintain::ChatResult res = llm.complete(sample_params());
        CHECK(res.content == "plain answer",
              "content must still parse when reasoning_content is absent", "reasoning");
        CHECK(res.reasoning.empty(),
              "a missing reasoning_content must yield an empty reasoning string", "reasoning");
    }

    // A reasoning model that burned max_tokens on thinking: content "" with the
    // chain of thought preserved in reasoning_content. Blank content is handled by
    // the summarizer's single identical-request retry; reasoning_content capture is
    // for diagnostics only, never summary text.
    {
        MockServer server({reasoning_response("", "deep thinking that consumed the budget")});
        maintain::OpenAiCompatibleLlmConfig base;
        base.max_retries = 1;
        maintain::OpenAiCompatibleLlm llm(client_config(server, base));

        const maintain::ChatResult res = llm.complete(sample_params());
        CHECK(res.content.empty(),
              "empty content must be accepted (finish_reason length, not an error)", "reasoning");
        CHECK(res.reasoning == "deep thinking that consumed the budget",
              "reasoning must be captured even when content is empty", "reasoning");
    }
}

void run_no_auth_and_model_omitted() {
    MockServer server({ok_response("ok")});
    maintain::OpenAiCompatibleLlmConfig base;
    base.max_retries = 1;  // empty api_key + empty model
    maintain::OpenAiCompatibleLlm llm(client_config(server, base));

    const maintain::ChatResult res = llm.complete(sample_params());
    CHECK(res.content == "ok", "complete() must still extract content without auth", "no-auth");

    const std::vector<CapturedRequest> reqs = server.wait_for_requests(1);
    CHECK(reqs.size() == 1, "exactly one request served", "no-auth");
    CHECK(reqs[0].authorization.empty(), "empty api_key must NOT send an Authorization header",
          "no-auth");
    const json_ns::json body = json_ns::json::parse(reqs[0].body);
    CHECK(!body.contains("model"), "empty model must omit the model field", "no-auth");
}

void run_http_400_throws_no_retry() {
    MockServer server({error_response(400, "Bad Request", "you did it wrong")});
    maintain::OpenAiCompatibleLlmConfig base;
    base.max_retries = 3;  // even with retries available, 4xx must not retry
    maintain::OpenAiCompatibleLlm llm(client_config(server, base));

    std::string message;
    CHECK(throws_runtime_error([&] { return llm.complete(sample_params()); }, message),
          "HTTP 400 must throw std::runtime_error", "4xx-no-retry");
    CHECK(message.find("400") != std::string::npos, "error must mention the HTTP status",
          "4xx-no-retry");
    const std::vector<CapturedRequest> reqs = server.wait_for_requests(1);
    CHECK(reqs.size() == 1, "HTTP 4xx is permanent: exactly one request, no retry", "4xx-no-retry");
}

void run_5xx_retries_then_success() {
    MockServer server(
        {error_response(500, "Internal Server Error", "boom"), ok_response("recovered")});
    maintain::OpenAiCompatibleLlmConfig base;
    base.max_retries = 3;
    maintain::OpenAiCompatibleLlm llm(client_config(server, base));

    const maintain::ChatResult res = llm.complete(sample_params());
    CHECK(res.content == "recovered", "5xx must retry (backoff) then succeed on the next attempt",
          "5xx-retry");
    const std::vector<CapturedRequest> reqs = server.wait_for_requests(2);
    CHECK(reqs.size() == 2, "5xx followed by 2xx => two requests total", "5xx-retry");
}

void run_5xx_exhausts_retries_throws() {
    MockServer server({error_response(500, "Internal Server Error", "boom"),
                       error_response(500, "Internal Server Error", "boom"),
                       error_response(500, "Internal Server Error", "boom")});
    maintain::OpenAiCompatibleLlmConfig base;
    base.max_retries = 3;
    maintain::OpenAiCompatibleLlm llm(client_config(server, base));

    std::string message;
    CHECK(throws_runtime_error([&] { return llm.complete(sample_params()); }, message),
          "persistent 5xx must throw std::runtime_error after retries exhausted", "5xx-exhausted");
    CHECK(message.find('3') != std::string::npos, "error must report the attempt count",
          "5xx-exhausted");
    const std::vector<CapturedRequest> reqs = server.wait_for_requests(3);
    CHECK(reqs.size() == 3, "three attempts total must be served for a persistent 5xx",
          "5xx-exhausted");
}

void run_malformed_json_throws_no_retry() {
    MockResponse malformed;
    malformed.status = 200;
    malformed.body = "this is { definitely not json";
    MockServer server({malformed});
    maintain::OpenAiCompatibleLlmConfig base;
    base.max_retries = 3;
    maintain::OpenAiCompatibleLlm llm(client_config(server, base));

    std::string message;
    CHECK(throws_runtime_error([&] { return llm.complete(sample_params()); }, message),
          "malformed response JSON must throw std::runtime_error", "malformed");
    const std::vector<CapturedRequest> reqs = server.wait_for_requests(1);
    CHECK(reqs.size() == 1, "malformed JSON is permanent: exactly one request, no retry",
          "malformed");
}

void run_connection_refused_retries_then_throws() {
    const int dead = dead_port();
    CHECK(dead > 0, "dead_port must yield an ephemeral port", "conn-refused");
    maintain::OpenAiCompatibleLlmConfig base;
    base.base_url = "http://127.0.0.1:" + std::to_string(dead) + "/v1";
    base.max_retries = 2;
    maintain::OpenAiCompatibleLlm llm(base);

    std::string message;
    CHECK(throws_runtime_error([&] { return llm.complete(sample_params()); }, message),
          "connection refused (CURLE_COULDNT_CONNECT) must retry then throw", "conn-refused");
    CHECK(message.find("attempt") != std::string::npos, "error message must describe the failure",
          "conn-refused");
}

void run_short_timeout_times_out() {
    // The transport timeout is a WALL-CLOCK bound (CURLOPT_TIMEOUT_MS), not a
    // size bound: a server that stalls past the configured 1s bound must trip
    // CURLE_OPERATION_TIMEDOUT, retry (transient), and finally throw once the
    // bounded retries are exhausted — with no max_tokens anywhere on the wire.
    std::vector<MockResponse> slow;
    slow.reserve(3);
    for (int i = 0; i < 3; ++i) {
        MockResponse stalled = ok_response("too late");
        stalled.delay = std::chrono::seconds(2);
        slow.push_back(std::move(stalled));
    }
    MockServer server(std::move(slow));
    maintain::OpenAiCompatibleLlmConfig base;
    base.max_retries = 3;
    maintain::OpenAiCompatibleLlm llm(client_config(server, base), /*timeout_s=*/1);

    std::string message;
    CHECK(throws_runtime_error([&] { return llm.complete(sample_params()); }, message),
          "a response slower than the 1s transport bound must throw after retry exhaustion",
          "short-timeout");
    CHECK(message.find("attempt") != std::string::npos,
          "the error must describe the failed attempts", "short-timeout");
    const std::vector<CapturedRequest> reqs = server.wait_for_requests(3);
    CHECK(reqs.size() == 3,
          "a timed-out attempt is transient: all 3 attempts must reach the server",
          "short-timeout");
}

// Runs `calls_per_thread` complete() calls on `worker_count` threads and reports
// any exception that escapes. `call(i)` is invoked once per iteration with the
// per-thread call index, so a worker can alternate between callables on EVERY
// call — the shared per-thread curl handle is exercised across both instances.
// Callers then assert on the captured requests.
void run_workers(std::size_t worker_count, std::size_t calls_per_thread,
                 const std::function<maintain::ChatResult(std::size_t)> &call,
                 std::atomic<int> &failures, const char *tag) {
    std::vector<std::thread> workers;
    workers.reserve(worker_count);
    for (std::size_t w = 0; w < worker_count; ++w) {
        workers.emplace_back([&] {
            for (std::size_t i = 0; i < calls_per_thread; ++i) {
                try {
                    (void)call(i);
                } catch (const std::exception &e) {
                    std::fprintf(stderr, "  %s worker call failed: %s\n", tag, e.what());
                    failures.fetch_add(1);
                }
            }
        });
    }
    for (std::thread &worker : workers) {
        worker.join();
    }
}

void run_concurrent_complete_many_threads() {
    // One instance, 8 threads x 25 calls = 200 concurrent calls against one server.
    constexpr std::size_t kThreads = 8;
    constexpr std::size_t kCallsPerThread = 25;
    std::vector<MockResponse> responses;
    responses.reserve(kThreads * kCallsPerThread);
    for (std::size_t i = 0; i < kThreads * kCallsPerThread; ++i) {
        responses.push_back(ok_response("concurrent-" + std::to_string(i)));
    }
    MockServer server(std::move(responses));
    maintain::OpenAiCompatibleLlmConfig base;
    base.api_key = "concurrent-key";
    base.model = "concurrent-model";
    base.max_retries = 1;
    maintain::OpenAiCompatibleLlm llm(client_config(server, base), /*timeout_s=*/30);

    std::atomic<int> failures{0};
    run_workers(
        kThreads, kCallsPerThread, [&](std::size_t) { return llm.complete(sample_params()); },
        failures, "concurrent");
    CHECK(failures.load() == 0, "all 200 concurrent complete() calls must succeed", "concurrent");

    const std::vector<CapturedRequest> reqs = server.wait_for_requests(200);
    CHECK(reqs.size() == 200, "server must capture all 200 concurrent requests", "concurrent");
    for (const CapturedRequest &req : reqs) {
        CHECK(req.method == "POST", "concurrent request method must be POST", "concurrent");
        CHECK(req.path == "/v1/chat/completions",
              "concurrent request path must be {base_url}/chat/completions", "concurrent");
        CHECK(req.authorization == "Bearer concurrent-key",
              "concurrent requests must carry the instance's Authorization header", "concurrent");
        const json_ns::json body = json_ns::json::parse(req.body);
        CHECK(body["model"] == "concurrent-model",
              "concurrent requests must carry the instance's model field", "concurrent");
    }
}

void run_concurrent_instances_no_leak() {
    // Two instances with DIFFERENT configs hammered concurrently, each worker
    // ALTERNATING instances on every call (i % 2): the same thread's shared
    // per-thread curl handle is rebound between the two instances back-to-back.
    // Every request captured on server A must still carry A's key/model and
    // every request on server B must carry B's — a "set options once, never
    // rebind" regression on the shared handle would leak the previous
    // instance's Authorization/model into the next call and fail here.
    //
    // 2 * kThreadsPerInstance workers x kCallsPerThread alternating calls land
    // exactly kTotal requests on EACH server (half the calls go to A, half to
    // B) — the same 4-threads-x-10-calls-per-instance traffic as before.
    constexpr std::size_t kThreadsPerInstance = 4;
    constexpr std::size_t kCallsPerThread = 10;
    constexpr std::size_t kTotal = kThreadsPerInstance * kCallsPerThread;

    std::vector<MockResponse> responses_a;
    std::vector<MockResponse> responses_b;
    responses_a.reserve(kTotal);
    responses_b.reserve(kTotal);
    for (std::size_t i = 0; i < kTotal; ++i) {
        responses_a.push_back(ok_response("a-" + std::to_string(i)));
        responses_b.push_back(ok_response("b-" + std::to_string(i)));
    }
    MockServer server_a(std::move(responses_a));
    MockServer server_b(std::move(responses_b));

    maintain::OpenAiCompatibleLlmConfig cfg_a;
    cfg_a.api_key = "key-A";
    cfg_a.model = "model-a";
    cfg_a.max_retries = 1;
    maintain::OpenAiCompatibleLlm llm_a(client_config(server_a, cfg_a), /*timeout_s=*/30);

    maintain::OpenAiCompatibleLlmConfig cfg_b;
    cfg_b.api_key = "key-B";
    cfg_b.model = "model-b";
    cfg_b.max_retries = 1;
    maintain::OpenAiCompatibleLlm llm_b(client_config(server_b, cfg_b), /*timeout_s=*/30);

    std::atomic<int> failures{0};
    run_workers(
        2 * kThreadsPerInstance, kCallsPerThread,
        [&](std::size_t i) {
            return (i % 2 == 0) ? llm_a.complete(sample_params()) : llm_b.complete(sample_params());
        },
        failures, "cross-instance");
    CHECK(failures.load() == 0, "all concurrent complete() calls on both instances must succeed",
          "cross-instance");

    const std::vector<CapturedRequest> reqs_a = server_a.wait_for_requests(kTotal);
    CHECK(reqs_a.size() == kTotal, "server A must capture all its requests", "cross-instance");
    for (const CapturedRequest &req : reqs_a) {
        CHECK(req.authorization == "Bearer key-A",
              "server A must see exactly key-A's Authorization header", "cross-instance");
        const json_ns::json body = json_ns::json::parse(req.body);
        CHECK(body["model"] == "model-a", "server A must see exactly model-a in the request body",
              "cross-instance");
    }

    const std::vector<CapturedRequest> reqs_b = server_b.wait_for_requests(kTotal);
    CHECK(reqs_b.size() == kTotal, "server B must capture all its requests", "cross-instance");
    for (const CapturedRequest &req : reqs_b) {
        CHECK(req.authorization == "Bearer key-B",
              "server B must see exactly key-B's Authorization header", "cross-instance");
        const json_ns::json body = json_ns::json::parse(req.body);
        CHECK(body["model"] == "model-b", "server B must see exactly model-b in the request body",
              "cross-instance");
    }
}

}  // namespace

// NOLINTNEXTLINE(bugprone-exception-escape) -- test main throws by design
int main() {
    run_config_validation();
    run_golden_extract_and_request_shape();
    run_invalid_utf8_payload_serializes();
    run_serialize_omits_max_tokens();
    run_reasoning_content_capture();
    run_no_auth_and_model_omitted();
    run_http_400_throws_no_retry();
    run_5xx_retries_then_success();
    run_5xx_exhausts_retries_throws();
    run_malformed_json_throws_no_retry();
    run_connection_refused_retries_then_throws();
    run_short_timeout_times_out();
    run_concurrent_complete_many_threads();
    run_concurrent_instances_no_leak();

    if (g_failures == 0) {
        std::printf("setr-maintain-test: ALL CHECKS PASSED\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "setr-maintain-test: %d CHECK(S) FAILED\n", g_failures);
    return EXIT_FAILURE;
}
