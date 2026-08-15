#pragma once

// HTTP host server for setr-inspect (Phase 2): serves the embedded web page and
// the JSON inspection API over loopback. Zero new dependencies — POSIX sockets,
// std::thread, and nlohmann only, modeled on the MockServer precedent in
// tests/maintain/openai_compatible_llm_test.cpp. The server owns a snapshot of
// the Inspection (shared_ptr swapped atomically under a mutex on reload) so a
// concurrent reload can never tear a request.

#include <atomic>
#include <csignal>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "inspect.hpp"

namespace setr::inspect {

// Host-mode options carried into the server (mirrors Options.port/open_browser).
struct HostOptions {
    std::uint16_t port;
    bool open_browser;
};

// One decoded query parameter ("name=value" pair from the request target).
struct QueryParam {
    std::string key;
    std::string value;
};

// A request parsed at the boundary (Parse, Don't Validate): dispatch() only ever
// sees this trusted shape, never raw socket bytes.
struct HttpRequest {
    std::string method;
    std::string path;  // request target without the query string
    std::vector<QueryParam> query;
};

// Loopback HTTP server (127.0.0.1 only). Binds + listens in the constructor;
// serves thread-per-connection from run() until a stop is requested.
class HostServer {
  public:
    // Binds 127.0.0.1:<opts.port> (port 0 = ephemeral) and starts listening.
    // Throws std::runtime_error on bind failure, naming the port. `reload`
    // rebuilds the Inspection from the store and must never return an error
    // path that does not throw (it is called as-is by POST /api/reload).
    HostServer(std::shared_ptr<Inspection> initial, HostOptions opts,
               std::function<Inspection()> reload);
    ~HostServer();

    HostServer(const HostServer &) = delete;
    HostServer &operator=(const HostServer &) = delete;

    // The port the server actually bound — supports --port 0 (ephemeral).
    std::uint16_t bound_port() const noexcept { return bound_port_; }

    // Opens http://127.0.0.1:<bound_port>/ in the system browser via
    // fork()+execlp("xdg-open"). The child runs only async-signal-safe code and
    // _exit(127)s on exec failure — never exit(). The parent never waits. A
    // fork failure prints a warning and continues. MUST be called before run()
    // spawns any threads (fork of a multi-threaded process is only safe when
    // the child immediately execs).
    void open_url();

    // Sets the internal stop flag and shutdown(SHUT_RDWR)s every registered
    // connection socket (unblocks blocked recv). Never closes fds.
    void request_stop();

    // Accept loop with a ~100ms poll tick; each tick honors the internal stop
    // flag and *external_stop when given. On stop: stops accepting, joins all
    // connection handler threads, closes the listen socket on THIS thread
    // (never inside a handler — fd-reuse race), and returns.
    void run(const volatile std::sig_atomic_t *external_stop = nullptr);

  private:
    std::shared_ptr<const Inspection> snapshot() const;
    void swap_snapshot(Inspection fresh);
    std::string dispatch(const HttpRequest &req);
    std::string handle_reload();
    std::string route_node(const HttpRequest &req);
    std::string route_flat(const HttpRequest &req);
    std::string route_top(const HttpRequest &req);
    std::string route_json(const HttpRequest &req);
    void handle_connection(int conn);
    bool register_connection(int conn);
    void unregister_connection(int conn);
    void join_handlers();

    // The Inspection snapshot, swapped atomically under snapshot_mutex_ on
    // reload; handlers copy the shared_ptr once and serve from that copy.
    mutable std::mutex snapshot_mutex_;
    std::shared_ptr<const Inspection> snapshot_;

    HostOptions opts_;
    std::function<Inspection()> reload_;

    int listen_fd_{-1};
    std::uint16_t bound_port_{0};
    std::atomic<bool> stop_{false};

    // Registry of in-flight connection sockets (for request_stop shutdown).
    std::mutex registry_mutex_;
    std::vector<int> connections_;

    // Handler threads joined at stop (never detached).
    std::mutex handlers_mutex_;
    std::vector<std::thread> handlers_;
};

}  // namespace setr::inspect
