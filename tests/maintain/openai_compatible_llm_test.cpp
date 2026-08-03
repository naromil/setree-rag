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

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <condition_variable>
#include <chrono>
#include <cmath>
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

#include "tree_rag/maintain/openai_compatible_llm.hpp"
#include "tree_rag/maintain/target_llm.hpp"

namespace maintain = tree_rag::maintain;
namespace json_ns = nlohmann;

namespace {

int g_failures = 0;
#define CHECK(cond, msg, tag)                                                           \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            ++g_failures;                                                               \
            std::fprintf(stderr, "  FAIL: %s | %s\n", (msg), (tag));                    \
        }                                                                               \
    } while (0)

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
};

class MockServer {
   public:
    // Binds + listens NOW (so port() is valid and no accept race), then serves one
    // connection per entry in `responses` (in order) on a background thread.
    explicit MockServer(std::vector<MockResponse> responses);
    ~MockServer();

    MockServer(const MockServer&) = delete;
    MockServer& operator=(const MockServer&) = delete;

    int port() const { return port_; }

    // Blocks (bounded) until `n` requests are captured, returning them. This is the
    // serve-thread -> test-thread memory barrier; every test reads captures only here.
    std::vector<CapturedRequest> wait_for_requests(std::size_t n);

   private:
    void serve_loop();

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

[[noreturn]] void socket_error(const char* what) {
    throw std::runtime_error(std::string("mock server: ") + what + " (errno " +
                             std::to_string(errno) + ")");
}

void close_fd(int& fd) {
    if (fd >= 0) {
        ::close(fd);
        fd = -1;
    }
}

bool send_all(int fd, const std::string& data) {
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

std::string build_response(const MockResponse& r) {
    std::string resp = "HTTP/1.1 " + std::to_string(r.status) + " " + r.reason + "\r\n";
    resp += "Content-Type: " + r.content_type + "\r\n";
    resp += "Content-Length: " + std::to_string(r.body.size()) + "\r\n";
    resp += "Connection: close\r\n";
    resp += "\r\n";
    resp += r.body;
    return resp;
}

// Lower-cases and returns the value of the header named `want` (or empty).
std::string header_value(const std::string& headers, const std::string& want) {
    std::size_t pos = 0;
    while (pos <= headers.size()) {
        const std::size_t eol = headers.find("\r\n", pos);
        std::string line = headers.substr(
            pos, (eol == std::string::npos ? headers.size() : eol) - pos);
        const std::size_t colon = line.find(':');
        if (colon != std::string::npos) {
            const std::string name = line.substr(0, colon);
            std::string value = line.substr(colon + 1);
            while (!value.empty() && value.front() == ' ') {
                value.erase(value.begin());
            }
            std::string lower_name;
            for (char c : name) {
                lower_name += static_cast<char>(
                    (c >= 'A' && c <= 'Z') ? c - 'A' + 'a' : c);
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
bool read_request(int fd, CapturedRequest& out) {
    const std::size_t kMaxRequest = 1u << 20;
    std::string raw;
    char buf[4096];

    std::size_t header_end = std::string::npos;
    while (header_end == std::string::npos) {
        if (raw.size() > kMaxRequest) {
            return false;
        }
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) {
            return false;
        }
        raw.append(buf, static_cast<std::size_t>(n));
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
        (first_space == std::string::npos) ? std::string::npos
                                           : head.find(' ', first_space + 1);
    if (first_space == std::string::npos || second_space == std::string::npos) {
        return false;
    }
    out.method = head.substr(0, first_space);
    out.path = head.substr(first_space + 1, second_space - (first_space + 1));

    const std::string headers_block = head.substr(second_space + 1);
    const std::string content_length_str = header_value(headers_block, "content-length");
    std::size_t content_length = 0;
    if (!content_length_str.empty()) {
        content_length = static_cast<std::size_t>(
            std::stoul(content_length_str, nullptr, 10));
    }
    if (!header_value(headers_block, "expect").empty()) {
        (void)send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n");
    }

    while (body.size() < content_length) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) {
            return false;
        }
        body.append(buf, static_cast<std::size_t>(n));
    }
    out.body = body.substr(0, content_length);
    out.authorization = header_value(headers_block, "authorization");
    return true;
}

}  // namespace mock

MockServer::MockServer(std::vector<MockResponse> responses)
    : responses_(std::move(responses)) {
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
    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        mock::close_fd(listen_fd_);
        mock::socket_error("bind()");
    }
    socklen_t addr_len = sizeof(addr);
    if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &addr_len) < 0) {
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
    captured_.wait_until(lock, deadline, [&] {
        return requests_.size() >= n || stop_.load();
    });
    return requests_;
}

void MockServer::serve_loop() {
    for (std::size_t i = 0; i < responses_.size(); ++i) {
        // Poll for an incoming connection with a short tick so destructor's
        // stop_ flag is honored promptly. A poll timeout (pr==0) is NOT a failure:
        // it just means no connection has arrived yet, so keep waiting.
        while (true) {
            if (stop_.load()) {
                return;
            }
            pollfd pfd{listen_fd_, POLLIN, 0};
            const int pr = ::poll(&pfd, 1, 50);
            if (pr < 0 && errno == EINTR) {
                continue;
            }
            if (pr < 0 || (pfd.revents & POLLERR) || (pfd.revents & POLLHUP)) {
                return;  // listen socket is gone (stopped)
            }
            if (pr > 0 && (pfd.revents & POLLIN)) {
                break;  // connection ready to accept
            }
        }

        sockaddr_in peer{};
        socklen_t peer_len = sizeof(peer);
        int conn = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&peer), &peer_len);
        if (conn < 0) {
            return;
        }

        CapturedRequest req;
        const bool parsed = mock::read_request(conn, req);
        if (parsed) {
            std::lock_guard<std::mutex> lock(mutex_);
            requests_.push_back(std::move(req));
            captured_.notify_all();
        }
        (void)mock::send_all(conn, mock::build_response(responses_[i]));
        mock::close_fd(conn);
    }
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
    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        ::close(fd);
        return 0;
    }
    socklen_t len = sizeof(addr);
    if (::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) < 0) {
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
    r.body =
        "{\"id\":\"cmpl-test\",\"object\":\"chat.completion\",\"created\":0,"
        "\"model\":\"mock\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\","
        "\"content\":\"" +
        std::move(content) +
        "\"},\"finish_reason\":\"stop\"}]}";
    return r;
}

MockResponse error_response(int status, std::string reason, std::string message) {
    MockResponse r;
    r.status = status;
    r.reason = std::move(reason);
    r.body = "{\"error\":{\"message\":\"" + std::move(message) +
             "\",\"type\":\"mock_error\"}}";
    return r;
}

maintain::ChatParams sample_params() {
    maintain::ChatParams params;
    params.messages = {{"system", "You are the offset-aware summarizer."},
                       {"user", "Summarize this subtree."}};
    params.temperature = 0.7F;
    params.max_tokens = 256;
    return params;
}

maintain::OpenAiCompatibleLlmConfig client_config(const MockServer& server,
                                                  maintain::OpenAiCompatibleLlmConfig base) {
    base.base_url = "http://127.0.0.1:" + std::to_string(server.port()) + "/v1";
    return base;
}

bool throws_runtime_error(std::function<maintain::ChatResult()> call, std::string& message) {
    try {
        (void)call();
    } catch (const std::runtime_error& e) {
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
        } catch (const std::invalid_argument&) {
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
}

void run_golden_extract_and_request_shape() {
    MockServer server({ok_response("Hello from the mock LLM")});
    maintain::OpenAiCompatibleLlmConfig base;
    base.api_key = "secret-key";
    base.model = "qwen2.5-7b";
    base.timeout_s = 5;
    base.max_retries = 1;
    maintain::OpenAiCompatibleLlm llm(client_config(server, base));

    const maintain::ChatResult res = llm.complete(sample_params());
    CHECK(res.content == "Hello from the mock LLM",
          "complete() must extract choices[0].message.content", "golden");

    const std::vector<CapturedRequest> reqs = server.wait_for_requests(1);
    CHECK(reqs.size() == 1, "exactly one request served", "golden");
    const CapturedRequest& req = reqs[0];
    CHECK(req.method == "POST", "request method must be POST", "golden");
    CHECK(req.path == "/v1/chat/completions",
          "request path must be {base_url}/chat/completions", "golden");
    CHECK(req.authorization == "Bearer secret-key",
          "non-empty api_key must send Authorization: Bearer <key>", "golden");

    const json_ns::json body = json_ns::json::parse(req.body);
    CHECK(body["model"] == "qwen2.5-7b", "model field must carry the configured model",
          "golden");
    CHECK(body["messages"][0]["role"] == "system" &&
              body["messages"][0]["content"] == "You are the offset-aware summarizer." &&
              body["messages"][1]["role"] == "user" &&
              body["messages"][1]["content"] == "Summarize this subtree.",
          "messages must round-trip role/content pairs in order", "golden");
    CHECK(std::fabs(body["temperature"].get<double>() - 0.7) < 1e-6,
          "temperature must be serialized", "golden");
    CHECK(body["max_tokens"] == 256, "max_tokens must be serialized", "golden");
}

void run_no_auth_and_model_omitted() {
    MockServer server({ok_response("ok")});
    maintain::OpenAiCompatibleLlmConfig base;
    base.max_retries = 1;  // empty api_key + empty model
    maintain::OpenAiCompatibleLlm llm(client_config(server, base));

    const maintain::ChatResult res = llm.complete(sample_params());
    CHECK(res.content == "ok", "complete() must still extract content without auth",
          "no-auth");

    const std::vector<CapturedRequest> reqs = server.wait_for_requests(1);
    CHECK(reqs.size() == 1, "exactly one request served", "no-auth");
    CHECK(reqs[0].authorization.empty(),
          "empty api_key must NOT send an Authorization header", "no-auth");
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
    CHECK(message.find("400") != std::string::npos,
          "error must mention the HTTP status", "4xx-no-retry");
    const std::vector<CapturedRequest> reqs = server.wait_for_requests(1);
    CHECK(reqs.size() == 1, "HTTP 4xx is permanent: exactly one request, no retry",
          "4xx-no-retry");
}

void run_5xx_retries_then_success() {
    MockServer server({error_response(500, "Internal Server Error", "boom"),
                       ok_response("recovered")});
    maintain::OpenAiCompatibleLlmConfig base;
    base.max_retries = 3;
    maintain::OpenAiCompatibleLlm llm(client_config(server, base));

    const maintain::ChatResult res = llm.complete(sample_params());
    CHECK(res.content == "recovered",
          "5xx must retry (backoff) then succeed on the next attempt", "5xx-retry");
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
          "persistent 5xx must throw std::runtime_error after retries exhausted",
          "5xx-exhausted");
    CHECK(message.find("3") != std::string::npos,
          "error must report the attempt count", "5xx-exhausted");
    const std::vector<CapturedRequest> reqs = server.wait_for_requests(3);
    CHECK(reqs.size() == 3,
          "three attempts total must be served for a persistent 5xx", "5xx-exhausted");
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
    CHECK(reqs.size() == 1,
          "malformed JSON is permanent: exactly one request, no retry", "malformed");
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
          "connection refused (CURLE_COULDNT_CONNECT) must retry then throw",
          "conn-refused");
    CHECK(message.find("attempt") != std::string::npos,
          "error message must describe the failure", "conn-refused");
}

}  // namespace

int main() {
    run_config_validation();
    run_golden_extract_and_request_shape();
    run_no_auth_and_model_omitted();
    run_http_400_throws_no_retry();
    run_5xx_retries_then_success();
    run_5xx_exhausts_retries_throws();
    run_malformed_json_throws_no_retry();
    run_connection_refused_retries_then_throws();

    if (g_failures == 0) {
        std::printf("tree-rag-maintain-test: ALL CHECKS PASSED\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "tree-rag-maintain-test: %d CHECK(S) FAILED\n", g_failures);
    return EXIT_FAILURE;
}
