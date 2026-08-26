// HTTP host server for setr-inspect (Phase 2). Loopback-only (127.0.0.1),
// thread-per-connection, Connection: close, no keep-alive. The route contract
// below is what the embedded page in web_page.hpp consumes — the page and the
// server were specified together and must not drift apart.
//
// Socket machinery (accept loop, registry, timeouts, handler threads) is
// modeled on the MockServer in tests/maintain/openai_compatible_llm_test.cpp:
// POSIX sockets + poll + std::thread, SO_RCVTIMEO/SO_SNDTIMEO on every accepted
// socket, and a hard cap of kMaxConnections concurrent handlers.

// NOLINTNEXTLINE(misc-include-cleaner) -- htonl/ntohs live in arpa/inet.h per POSIX
#include <arpa/inet.h>
// NOLINTNEXTLINE(misc-include-cleaner) -- fcntl/FD_CLOEXEC live in fcntl.h per POSIX
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
// NOLINTNEXTLINE(misc-include-cleaner) -- timeval lives in sys/time.h per POSIX
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "host.hpp"
#include "web_page.hpp"

namespace setr::inspect {

namespace {

// Hard cap on concurrent in-flight connections; overflow gets an immediate 503.
constexpr std::size_t kMaxConnections = 64;
// listen(2) backlog; generous so the cap, not the kernel, is the throttle.
constexpr int kBacklog = 64;
// Transport bound for recv/send on every accepted socket: a stalled client is
// dropped after this instead of hanging a handler thread forever.
constexpr timeval kIoTimeout{5, 0};
// Bound on a single request's header block (slowloris defense).
constexpr std::size_t kMaxRequestBytes = 64u * 1024u;

// JSON API responses always carry this content type.
constexpr const char *kJsonContentType = "application/json; charset=utf-8";
constexpr const char *kHtmlContentType = "text/html; charset=utf-8";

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

// Bounds recv/send on an accepted socket (mirrors the MockServer).
void set_io_timeouts(int fd) {
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &kIoTimeout, sizeof(kIoTimeout));
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &kIoTimeout, sizeof(kIoTimeout));
}

// Parses a decimal size >= min_value, conversion-clean under -Wconversion/
// -Wsign-conversion (mirrors apps/mcp-server/main.cpp::parse_size and
// apps/inspect/inspect.cpp::parse_size — each TU owns its copy).
bool parse_uint(std::string_view text, std::size_t min_value, std::size_t &out) {
    // Fail fast on a leading sign: strtoull("-1") succeeds as ULLONG_MAX without
    // setting errno, silently becoming the max size instead of a 400.
    if (text.empty() || text.front() == '-' || text.front() == '+') {
        return false;
    }
    std::string owned(text);
    char *end = nullptr;
    errno = 0;
    const unsigned long long value = std::strtoull(owned.c_str(), &end, 10);
    if (errno == ERANGE) {
        return false;  // overflow clamped to ULLONG_MAX; reject garbage at the boundary
    }
    if (end == owned.c_str() || *end != '\0') {
        return false;
    }
    const unsigned long long size_max =
        static_cast<unsigned long long>(std::numeric_limits<std::size_t>::max());
    if (value < static_cast<unsigned long long>(min_value) || value > size_max) {
        return false;
    }
    out = static_cast<std::size_t>(value);
    return true;
}

// Replaces every invalid UTF-8 sequence in `s` with U+FFFD (EF BF BD) so the
// result is always valid UTF-8. This is the boundary Parse step for
// arbitrary DB bytes before they ever reach nlohmann::json::dump(), which
// rejects invalid UTF-8 with type_error.316.
std::string sanitize_utf8(const std::string &s) {
    std::string out;
    out.reserve(s.size());
    for (std::size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c <= 0x7Fu) {
            out.push_back(static_cast<char>(c));
            ++i;
            continue;
        }
        if (c >= 0xC2u && c <= 0xDFu) {
            if (i + 1 < s.size() && (static_cast<unsigned char>(s[i + 1]) & 0xC0u) == 0x80u) {
                out.push_back(s[i]);
                out.push_back(s[i + 1]);
                i += 2;
                continue;
            }
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        if (c == 0xE0u) {
            if (i + 2 < s.size() && static_cast<unsigned char>(s[i + 1]) >= 0xA0u &&
                static_cast<unsigned char>(s[i + 1]) <= 0xBFu &&
                (static_cast<unsigned char>(s[i + 2]) & 0xC0u) == 0x80u) {
                out.append(s.substr(i, 3));
                i += 3;
                continue;
            }
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        if (c >= 0xE1u && c <= 0xECu) {
            if (i + 2 < s.size() && (static_cast<unsigned char>(s[i + 1]) & 0xC0u) == 0x80u &&
                (static_cast<unsigned char>(s[i + 2]) & 0xC0u) == 0x80u) {
                out.append(s.substr(i, 3));
                i += 3;
                continue;
            }
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        if (c == 0xEDu) {
            if (i + 2 < s.size() && static_cast<unsigned char>(s[i + 1]) >= 0x80u &&
                static_cast<unsigned char>(s[i + 1]) <= 0x9Fu &&
                (static_cast<unsigned char>(s[i + 2]) & 0xC0u) == 0x80u) {
                out.append(s.substr(i, 3));
                i += 3;
                continue;
            }
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        if (c >= 0xEEu && c <= 0xEFu) {
            if (i + 2 < s.size() && (static_cast<unsigned char>(s[i + 1]) & 0xC0u) == 0x80u &&
                (static_cast<unsigned char>(s[i + 2]) & 0xC0u) == 0x80u) {
                out.append(s.substr(i, 3));
                i += 3;
                continue;
            }
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        if (c == 0xF0u) {
            if (i + 3 < s.size() && static_cast<unsigned char>(s[i + 1]) >= 0x90u &&
                static_cast<unsigned char>(s[i + 1]) <= 0xBFu &&
                (static_cast<unsigned char>(s[i + 2]) & 0xC0u) == 0x80u &&
                (static_cast<unsigned char>(s[i + 3]) & 0xC0u) == 0x80u) {
                out.append(s.substr(i, 4));
                i += 4;
                continue;
            }
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        if (c >= 0xF1u && c <= 0xF3u) {
            if (i + 3 < s.size() && (static_cast<unsigned char>(s[i + 1]) & 0xC0u) == 0x80u &&
                (static_cast<unsigned char>(s[i + 2]) & 0xC0u) == 0x80u &&
                (static_cast<unsigned char>(s[i + 3]) & 0xC0u) == 0x80u) {
                out.append(s.substr(i, 4));
                i += 4;
                continue;
            }
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        if (c == 0xF4u) {
            if (i + 3 < s.size() && static_cast<unsigned char>(s[i + 1]) >= 0x80u &&
                static_cast<unsigned char>(s[i + 1]) <= 0x8Fu &&
                (static_cast<unsigned char>(s[i + 2]) & 0xC0u) == 0x80u &&
                (static_cast<unsigned char>(s[i + 3]) & 0xC0u) == 0x80u) {
                out.append(s.substr(i, 4));
                i += 4;
                continue;
            }
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        out.append("\xEF\xBF\xBD");
        ++i;
    }
    return out;
}

// Truncates `s` to `n` bytes (n==0 disables) with a trailing ellipsis, but
// never splits a UTF-8 codepoint: the sanitized prefix is cut back to the
// previous character boundary when n lands inside a multi-byte sequence.
std::string truncate_text(const std::string &s, std::size_t n) {
    const std::string clean = sanitize_utf8(s);
    if (n == 0 || clean.size() <= n) {
        return clean;
    }
    std::size_t cut = n;
    while (cut > 0 && cut < clean.size() &&
           (static_cast<unsigned char>(clean[cut]) & 0xC0u) == 0x80u) {
        --cut;
    }
    return clean.substr(0, cut) + "...";
}

// First occurrence of `name` in the parsed query; absent when never sent.
std::optional<std::string_view> query_value(const HttpRequest &req, std::string_view name) {
    for (const QueryParam &param : req.query) {
        if (param.key == name) {
            return std::string_view(param.value);
        }
    }
    return std::nullopt;
}

// One flat row shape shared by /api/flat and /api/top.
nlohmann::json row_json(const NodeInfo &info, std::size_t truncate) {
    nlohmann::json row;
    row["id"] = info.id;
    row["type"] = info.is_leaf ? "leaf" : "internal";
    row["loss"] = info.loss;
    row["fidelity_norm"] = info.fidelity_norm;
    if (info.faithfulness.has_value()) {
        row["faithfulness"] = *info.faithfulness;
    } else {
        row["faithfulness"] = nullptr;
    }
    row["depth"] = info.depth;
    row["arity"] = info.arity;
    row["text"] = truncate_text(info.text, truncate);
    return row;
}

// The node object for `id` via the format_json seam (its node-only branch),
// re-parsed so the server and the CLI render nodes identically.
nlohmann::json node_json(const Inspection &ins, std::uint64_t id, bool full_vectors) {
    return nlohmann::json::parse(format_json(ins, full_vectors, id))["node"];
}

// --- responses -----------------------------------------------------------------

// Assembles one full HTTP/1.1 response; Connection: close is always set and the
// socket is closed by the caller after sending (no keep-alive).
std::string build_response(int status, const char *reason, const char *content_type,
                           const std::string &body) {
    std::string response = "HTTP/1.1 " + std::to_string(status) + " " + reason + "\r\n";
    response += "Content-Type: " + std::string(content_type) + "\r\n";
    response += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    response += "X-Content-Type-Options: nosniff\r\n";
    response += "Connection: close\r\n";
    response += "\r\n";
    response += body;
    return response;
}

std::string json_response(const nlohmann::json &body) {
    return build_response(200, "OK", kJsonContentType, body.dump());
}

std::string error_response(int status, const std::string &message) {
    nlohmann::json body;
    body["error"] = message;
    return build_response(status,
                          status == 400   ? "Bad Request"
                          : status == 404 ? "Not Found"
                          : status == 503 ? "Service Unavailable"
                                          : "Internal Server Error",
                          kJsonContentType, body.dump());
}

std::string not_found_response() {
    return error_response(404, "not found");
}

// --- request parsing -----------------------------------------------------------

// Reads one request header block off the socket (bounded to kMaxRequestBytes)
// and parses it at the boundary into a trusted HttpRequest.
enum class ReadStatus { Ok, Malformed, TransportError };

ReadStatus read_request(int fd, HttpRequest &out) {
    std::string raw;
    std::array<char, 4096> buf{};

    std::size_t header_end = std::string::npos;
    while (header_end == std::string::npos) {
        if (raw.size() > kMaxRequestBytes) {
            return ReadStatus::Malformed;
        }
        const ssize_t n = ::recv(fd, buf.data(), buf.size(), 0);
        if (n <= 0) {
            return ReadStatus::TransportError;  // 0 = peer closed; -1 = timeout/error
        }
        raw.append(buf.data(), static_cast<std::size_t>(n));
        header_end = raw.find("\r\n\r\n");
    }
    if (raw.size() > kMaxRequestBytes) {
        return ReadStatus::Malformed;
    }

    // Request line: "METHOD SP TARGET SP HTTP/1.1" (the trailing version token
    // is not validated — the target is what routing needs).
    const std::string head = raw.substr(0, header_end);
    const std::size_t first_space = head.find(' ');
    const std::size_t second_space =
        (first_space == std::string::npos) ? std::string::npos : head.find(' ', first_space + 1);
    if (first_space == std::string::npos || second_space == std::string::npos) {
        return ReadStatus::Malformed;
    }
    out.method = head.substr(0, first_space);
    const std::string target = head.substr(first_space + 1, second_space - (first_space + 1));

    const std::size_t query_start = target.find('?');
    out.path = target.substr(0, query_start);
    if (query_start != std::string::npos) {
        // Split the query on '&' then '='; a pair without '=' carries an empty
        // value. Unknown parameters are ignored downstream.
        const std::string query_string = target.substr(query_start + 1);
        std::size_t pos = 0;
        while (pos <= query_string.size()) {
            const std::size_t amp = query_string.find('&', pos);
            const std::string pair = query_string.substr(
                pos, (amp == std::string::npos ? query_string.size() : amp) - pos);
            if (!pair.empty()) {
                const std::size_t eq = pair.find('=');
                QueryParam param;
                param.key = pair.substr(0, eq);
                param.value = (eq == std::string::npos) ? std::string() : pair.substr(eq + 1);
                out.query.push_back(std::move(param));
            }
            if (amp == std::string::npos) {
                break;
            }
            pos = amp + 1;
        }
    }
    return ReadStatus::Ok;
}

}  // namespace

// --- server lifecycle ------------------------------------------------------------

HostServer::HostServer(std::shared_ptr<Inspection> initial, HostOptions opts,
                       std::function<Inspection()> reload)
    : snapshot_(std::move(initial)), opts_(opts), reload_(std::move(reload)) {
    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) {
        throw std::runtime_error("setr-inspect host: socket() failed (errno " +
                                 std::to_string(errno) + ")");
    }
    // FD_CLOEXEC on the listen socket: the forked xdg-open child (open_url)
    // must never inherit it.
    if (::fcntl(listen_fd_, F_SETFD, FD_CLOEXEC) < 0) {
        const int saved_errno = errno;
        ::close(listen_fd_);
        listen_fd_ = -1;
        throw std::runtime_error("setr-inspect host: fcntl(FD_CLOEXEC) failed (errno " +
                                 std::to_string(saved_errno) + ")");
    }
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(opts_.port);  // 0 -> OS picks an ephemeral port
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    int reuse = 1;
    (void)::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
    if (::bind(listen_fd_, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) {
        const int saved_errno = errno;
        ::close(listen_fd_);
        listen_fd_ = -1;
        throw std::runtime_error(
            "setr-inspect host: cannot bind 127.0.0.1:" + std::to_string(opts_.port) + " (errno " +
            std::to_string(saved_errno) + ") — try --port 0");
    }
    socklen_t addr_len = sizeof(addr);
    if (::getsockname(listen_fd_, reinterpret_cast<sockaddr *>(&addr), &addr_len) < 0) {
        const int saved_errno = errno;
        ::close(listen_fd_);
        listen_fd_ = -1;
        throw std::runtime_error("setr-inspect host: getsockname() failed (errno " +
                                 std::to_string(saved_errno) + ")");
    }
    bound_port_ = ntohs(addr.sin_port);
    if (::listen(listen_fd_, kBacklog) < 0) {
        const int saved_errno = errno;
        ::close(listen_fd_);
        listen_fd_ = -1;
        throw std::runtime_error("setr-inspect host: listen() failed (errno " +
                                 std::to_string(saved_errno) + ")");
    }
}

HostServer::~HostServer() {
    request_stop();
    join_handlers();
    close_fd(listen_fd_);
}

void HostServer::open_url() {
    // The URL lives on this frame's stack: after fork() the child owns a
    // complete copy of this frame, so the parent returning (and destroying its
    // copy) cannot invalidate the pointer the child passes to execlp.
    char url[64] = {};
    std::snprintf(url, sizeof(url), "http://127.0.0.1:%u/", static_cast<unsigned int>(bound_port_));
    const pid_t pid = ::fork();
    if (pid < 0) {
        std::fprintf(stderr, "setr-inspect: warning: fork failed (%s)\n", std::strerror(errno));
        return;
    }
    if (pid == 0) {
        // Child: async-signal-safe code only — execlp, then _exit (never
        // exit(), which would flush stdio and run atexit handlers of the
        // parent's address space).
        ::execlp("xdg-open", "xdg-open", url, static_cast<char *>(nullptr));
        ::_exit(127);
    }
    // Parent: fire and forget; the child detaches via exec (or _exit).
}

void HostServer::request_stop() {
    stop_.store(true);
    // shutdown under the registry lock: no unregister/close/register can
    // interleave, so every fd here is a live, registered connection — and the
    // only action is shutdown, never close.
    std::lock_guard<std::mutex> lock(registry_mutex_);
    for (const int fd : connections_) {
        (void)::shutdown(fd, SHUT_RDWR);
    }
}

void HostServer::run(const volatile std::sig_atomic_t *external_stop) {
    while (!stop_.load() && (external_stop == nullptr || *external_stop == 0)) {
        pollfd pfd{listen_fd_, POLLIN, 0};
        const int pr = ::poll(&pfd, 1, 100);
        if (pr < 0 && errno == EINTR) {
            continue;  // re-check the stop flags on the next tick
        }
        if (pr < 0 || (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) {
            break;  // listen socket is gone (stopped)
        }
        if (pr == 0 || !(pfd.revents & POLLIN)) {
            continue;  // tick with no connection ready
        }

        sockaddr_in peer{};
        socklen_t peer_len = sizeof(peer);
        int conn = ::accept(listen_fd_, reinterpret_cast<sockaddr *>(&peer), &peer_len);
        if (conn < 0) {
            if (errno == EINTR || errno == EAGAIN) {
                continue;
            }
            break;  // listen socket is gone (stopped)
        }
        set_io_timeouts(conn);

        // Hard cap: serve the 503 inline and close — never spawn. Draining
        // whatever the client already sent (non-blocking, bounded) keeps
        // close() from forcing RST via unread receive data, which would
        // discard the 503 just written.
        if (!register_connection(conn)) {
            (void)send_all(conn, error_response(503, "server busy"));
            // Drain until the peer's buffered data is exhausted (EAGAIN) or a
            // generous total cap is hit — never a fixed 16KB floor — so the
            // close() below cannot force RST via unread receive data and
            // discard the 503 just written.
            constexpr std::size_t kDrainCap = 64u * 1024u;
            std::array<char, 4096> drain{};
            std::size_t drained = 0;
            while (drained < kDrainCap) {
                const ssize_t n = ::recv(conn, drain.data(), drain.size(), MSG_DONTWAIT);
                if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                    break;  // nothing more buffered: safe to close
                }
                if (n <= 0) {
                    break;  // EOF or transport error: nothing more coming
                }
                drained += static_cast<std::size_t>(n);
            }
            close_fd(conn);
            continue;
        }

        try {
            std::lock_guard<std::mutex> lock(handlers_mutex_);
            handlers_.emplace_back([this, conn] {
                try {
                    handle_connection(conn);
                } catch (const std::exception &e) {
                    std::fprintf(stderr, "setr-inspect: connection handler failed: %s\n", e.what());
                    unregister_connection(conn);
                    int fd = conn;  // lambda captures are const; close_fd needs int&
                    close_fd(fd);
                }
            });
        } catch (...) {
            unregister_connection(conn);
            close_fd(conn);
            throw;  // fail loud: no thread to serve this connection
        }
    }

    // Stop accepting, unblock and join every handler, then close the listen
    // socket on THIS thread — never inside a handler (fd-reuse race).
    request_stop();
    join_handlers();
    close_fd(listen_fd_);
}

// --- snapshot ---------------------------------------------------------------------

std::shared_ptr<const Inspection> HostServer::snapshot() const {
    std::lock_guard<std::mutex> lock(snapshot_mutex_);
    return snapshot_;
}

void HostServer::swap_snapshot(Inspection fresh) {
    std::lock_guard<std::mutex> lock(snapshot_mutex_);
    snapshot_ = std::make_shared<const Inspection>(std::move(fresh));
}

// --- connection handling -----------------------------------------------------------

bool HostServer::register_connection(int conn) {
    std::lock_guard<std::mutex> lock(registry_mutex_);
    if (connections_.size() >= kMaxConnections) {
        return false;
    }
    connections_.push_back(conn);
    return true;
}

void HostServer::unregister_connection(int conn) {
    std::lock_guard<std::mutex> lock(registry_mutex_);
    const auto it = std::find(connections_.begin(), connections_.end(), conn);
    if (it != connections_.end()) {
        connections_.erase(it);
    }
}

void HostServer::join_handlers() {
    std::vector<std::thread> handlers;
    {
        std::lock_guard<std::mutex> lock(handlers_mutex_);
        handlers.swap(handlers_);
    }
    for (std::thread &handler : handlers) {
        if (handler.joinable()) {
            handler.join();
        }
    }
}

void HostServer::handle_connection(int conn) {
    HttpRequest request;
    const ReadStatus status = read_request(conn, request);
    if (status == ReadStatus::Ok) {
        (void)send_all(conn, dispatch(request));
    } else if (status == ReadStatus::Malformed) {
        (void)send_all(conn, error_response(400, "malformed request"));
    }
    // TransportError (peer closed or timed out): nothing sensible to say.
    unregister_connection(conn);
    close_fd(conn);
}

// --- routing -------------------------------------------------------------------

// The route contract consumed by the embedded page (web_page.hpp). Every
// request handler snapshots the Inspection once and serves entirely from that
// copy — a concurrent reload can never tear a request.
std::string HostServer::dispatch(const HttpRequest &req) {
    try {
        if (req.method == "POST") {
            if (req.path == "/api/reload") {
                return handle_reload();
            }
            return not_found_response();
        }
        if (req.method != "GET") {
            return not_found_response();  // no 405: every other method is 404
        }
        if (req.path == "/") {
            return build_response(200, "OK", kHtmlContentType, std::string(kWebPage));
        }
        if (req.path == "/api/stats") {
            const std::shared_ptr<const Inspection> ins = snapshot();
            nlohmann::json body;
            body["node_count"] = ins->node_count;
            body["leaf_count"] = ins->leaf_count;
            body["internal_count"] = ins->internal_count;
            body["max_depth"] = ins->max_depth;
            body["max_arity"] = ins->max_arity;
            body["root_id"] = ins->root_id;
            body["loss_baseline"] = ins->loss_baseline;
            body["fidelity_baseline"] = ins->fidelity_baseline;
            body["defaults_in_effect"] = ins->defaults_in_effect;
            body["warnings"] = ins->warnings;
            return json_response(body);
        }
        if (req.path == "/api/root") {
            const std::shared_ptr<const Inspection> ins = snapshot();
            nlohmann::json body;
            body["node"] = ins->node_count == 0
                               ? nlohmann::json(nullptr)
                               : node_json(*ins, ins->root_id, /*full_vectors=*/false);
            return json_response(body);
        }
        if (req.path == "/api/flat") {
            return route_flat(req);
        }
        if (req.path == "/api/top") {
            return route_top(req);
        }
        if (req.path == "/api/json") {
            return route_json(req);
        }
        if (req.path.starts_with("/api/node/")) {
            return route_node(req);
        }
        return not_found_response();
    } catch (const std::exception &e) {
        return error_response(500, e.what());
    } catch (...) {
        return error_response(500, "internal error");
    }
}

std::string HostServer::handle_reload() {
    try {
        swap_snapshot(reload_());
    } catch (const std::exception &e) {
        // The old snapshot is kept: swap_snapshot never ran.
        return error_response(500, e.what());
    }
    nlohmann::json body;
    body["ok"] = true;
    return json_response(body);
}

std::string HostServer::route_node(const HttpRequest &req) {
    constexpr std::string_view kPrefix = "/api/node/";
    constexpr std::string_view kChildrenSuffix = "/children";
    std::string id_text = req.path.substr(kPrefix.size());
    const bool children_route = id_text.ends_with(kChildrenSuffix);
    if (children_route) {
        id_text.resize(id_text.size() - kChildrenSuffix.size());
    }

    std::size_t id_parsed = 0;
    if (!parse_uint(id_text, /*min_value=*/0, id_parsed)) {
        return error_response(400, "invalid node id " + id_text);
    }
    const std::uint64_t id = static_cast<std::uint64_t>(id_parsed);

    const std::shared_ptr<const Inspection> ins = snapshot();
    const auto found = std::find_if(ins->nodes.begin(), ins->nodes.end(),
                                    [id](const NodeInfo &info) { return info.id == id; });
    if (found == ins->nodes.end()) {
        return error_response(404, "unknown node id " + std::to_string(id));
    }

    nlohmann::json body;
    if (children_route) {
        // Node object for every child, built through the same format_json seam
        // (no full vectors on children — own_embedding only via full=1).
        body["node_id"] = id;
        body["children"] = nlohmann::json::array();
        for (const std::uint64_t child_id : found->child_ids) {
            body["children"].push_back(node_json(*ins, child_id, /*full_vectors=*/false));
        }
    } else {
        const bool full_vectors = query_value(req, "full") == "1";
        body["node"] = node_json(*ins, id, full_vectors);
    }
    return json_response(body);
}

std::string HostServer::route_flat(const HttpRequest &req) {
    const std::optional<std::string_view> truncate_value = query_value(req, "truncate");
    std::size_t truncate = 60;  // CLI default
    if (truncate_value.has_value() && !parse_uint(*truncate_value, /*min_value=*/0, truncate)) {
        return error_response(400, "invalid truncate value");
    }

    const std::shared_ptr<const Inspection> ins = snapshot();
    nlohmann::json body;
    body["truncate"] = truncate;
    body["rows"] = nlohmann::json::array();
    for (const NodeInfo &info : ins->nodes) {
        body["rows"].push_back(row_json(info, truncate));
    }
    return json_response(body);
}

std::string HostServer::route_top(const HttpRequest &req) {
    const std::optional<std::string_view> by_value = query_value(req, "by");
    if (!by_value.has_value() ||
        (*by_value != "loss" && *by_value != "fidelity" && *by_value != "faithfulness")) {
        return error_response(400, "invalid by value");
    }
    const std::optional<std::string_view> n_value = query_value(req, "n");
    std::size_t n = 0;
    if (!n_value.has_value() || !parse_uint(*n_value, /*min_value=*/1, n)) {
        return error_response(400, "invalid n value");
    }

    const std::shared_ptr<const Inspection> ins = snapshot();
    TopBy by = TopBy::Loss;
    if (*by_value == "fidelity") {
        by = TopBy::Fidelity;
    } else if (*by_value == "faithfulness") {
        by = TopBy::Faithfulness;
    }
    nlohmann::json body;
    body["by"] = *by_value;
    body["n"] = n;
    body["rows"] = nlohmann::json::array();
    for (const std::size_t index : top_indices(*ins, by, n)) {
        body["rows"].push_back(row_json(ins->nodes[index], /*truncate=*/60));
    }
    return json_response(body);
}

std::string HostServer::route_json(const HttpRequest &req) {
    const std::optional<std::string_view> full_value = query_value(req, "full");
    bool full_vectors = false;
    if (full_value.has_value()) {
        if (*full_value == "1") {
            full_vectors = true;
        } else if (*full_value != "0") {
            return error_response(400, "invalid full value");
        }
    }

    // Byte-identical to the CLI's --json output: the same seam, same dump.
    const std::shared_ptr<const Inspection> ins = snapshot();
    return build_response(200, "OK", kJsonContentType,
                          format_json(*ins, full_vectors, std::nullopt));
}

}  // namespace setr::inspect
