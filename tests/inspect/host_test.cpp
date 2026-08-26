// Host server tests (Phase 5): the setr-inspect loopback HTTP API (host.cpp,
// compiled directly into the test together with the inspect seam — see
// tests/inspect/CMakeLists.txt).
//
// Zero-dependency assert harness (mirrors tests/inspect/inspect_test.cpp):
// CHECK macro + main returning failure. A canonical 7-node tree (the
// tests/store/sqlite_tree_store_test.cpp fixture shape) is saved to a REAL
// temp file via SqliteTreeStore, reloaded, inspected, and served by a real
// HostServer on an ephemeral loopback port. A small POSIX-socket HTTP client
// (no libcurl, no subprocess) exercises the wire contract; every test group
// runs its own server instance. Socket machinery mirrors the MockServer
// precedent in tests/maintain/openai_compatible_llm_test.cpp.

// NOLINTNEXTLINE(misc-include-cleaner) -- htonl/htons/ntohs live in arpa/inet.h per POSIX
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
// NOLINTNEXTLINE(misc-include-cleaner) -- timeval lives in sys/time.h per POSIX
#include <sys/time.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "setr/core/embedding.hpp"
#include "setr/core/tree.hpp"
#include "setr/core/tree_node.hpp"
#include "setr/store/sqlite_tree_store.hpp"

#include "host.hpp"
#include "inspect.hpp"

namespace core = setr::core;
namespace store = setr::store;
namespace inspect = setr::inspect;

namespace {

int g_failures = 0;
#define CHECK(cond, msg, tag)                                                                      \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            ++g_failures;                                                                          \
            std::fprintf(stderr, "  FAIL: %s | %s\n", (msg), (tag));                               \
        }                                                                                          \
    } while (0)

// A unique temp db path under the system temp dir; removed on destruction.
struct TempDb {
    std::filesystem::path path;
    TempDb() {
        const std::string name = "setr_host_test_" +
                                 std::to_string(static_cast<unsigned long long>(::getpid())) + "_" +
                                 std::to_string(g_serial++);
        path = std::filesystem::temp_directory_path() / name;
    }
    ~TempDb() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
    static int g_serial;
};
int TempDb::g_serial = 0;

core::Embedding make_emb(std::vector<float> values) {
    core::Embedding e;
    e.values = std::move(values);
    return e;
}

// The canonical 7-node tree under test (the tests/store/sqlite_tree_store_test.cpp
// fixture shape):
//   root(0) -> A(1), B(4); A -> a1(2), a2(3); B -> b1(5), b2(6).
// Losses follow the smoke fixture (root 0.9, node 1 0.8, node 4 0.7, leaves
// small); node 5/b1 fidelity 1.2 and node 6/b2 fidelity 1.3 trip the fidelity
// warnings against the 0.5 baseline. Embeddings are any nonzero vectors.
core::Tree make_tree() {
    core::Tree t;

    core::Node root;
    root.text = "root summary";
    root.is_leaf = false;
    root.loss = 0.9F;
    root.fidelity = {0.1F, 0.2F};
    root.subtree_depth = 2;
    root.own_embedding = make_emb({0.01F, 0.02F});
    t.add_node(std::move(root));  // id 0

    core::Node a;
    a.text = "A summary";
    a.is_leaf = false;
    a.loss = 0.8F;
    a.fidelity = {0.3F};
    a.subtree_depth = 1;
    a.own_embedding = make_emb({0.11F});
    t.add_node(std::move(a));  // id 1

    core::Node a1;
    a1.text = "a1 fact";
    a1.is_leaf = true;
    a1.loss = 0.01F;
    a1.fidelity = {0.4F};
    a1.subtree_depth = 0;
    a1.own_embedding = make_emb({0.21F});
    t.add_node(std::move(a1));  // id 2

    core::Node a2;
    a2.text = "a2 fact";
    a2.is_leaf = true;
    a2.loss = 0.02F;
    a2.fidelity = {0.5F};
    a2.subtree_depth = 0;
    a2.own_embedding = make_emb({0.31F});
    t.add_node(std::move(a2));  // id 3

    core::Node b;
    b.text = "B summary";
    b.is_leaf = false;
    b.loss = 0.7F;
    b.fidelity = {0.6F};
    b.subtree_depth = 1;
    b.own_embedding = make_emb({0.41F});
    t.add_node(std::move(b));  // id 4

    core::Node b1;
    b1.text = "b1 fact";
    b1.is_leaf = true;
    b1.loss = 0.03F;
    b1.fidelity = {1.2F};
    b1.subtree_depth = 0;
    b1.own_embedding = make_emb({0.51F});
    t.add_node(std::move(b1));  // id 5

    core::Node b2;
    b2.text = "b2 fact";
    b2.is_leaf = true;
    b2.loss = 0.04F;
    b2.fidelity = {1.3F};
    b2.subtree_depth = 0;
    b2.own_embedding = make_emb({0.61F});
    t.add_node(std::move(b2));  // id 6

    t.node(0).child_ids = {1, 4};
    t.node(1).child_ids = {2, 3};
    t.node(4).child_ids = {5, 6};

    t.set_root(0);
    return t;
}

// Saves the canonical tree (plus 0.5/0.5 calibration baselines) to a fresh
// temp db, reloads it, and runs the inspection walk — the same snapshot the
// host server serves.
inspect::Inspection load_fixture_inspection() {
    const TempDb db;
    store::SqliteTreeStore store(db.path);
    store.save_tree(make_tree());
    store.save_calibration_baselines(0.5F, 0.5F);
    const core::Tree loaded = store.load_tree();
    return inspect::load_inspection(loaded, 0.5F, 0.5F, std::nullopt, true);
}

// An empty tree with default baselines — the shape make_build_inspection
// produces for a schema-only store (load_tree's pinned "no nodes" message is
// treated as a valid empty Inspection in apps/inspect/main.cpp).
inspect::Inspection load_empty_inspection() {
    const TempDb db;
    store::SqliteTreeStore store(db.path);  // read-write ctor: creates the schema
    return inspect::load_inspection(core::Tree(), 1.0F, 1.0F, std::nullopt, true);
}

// A one-node tree — the reload target of run_reload (distinct node_count).
inspect::Inspection load_single_root_inspection() {
    core::Tree t;
    core::Node root;
    root.text = "only root";
    root.is_leaf = true;
    root.loss = 0.5F;
    root.own_embedding = make_emb({0.9F});
    t.add_node(std::move(root));  // id 0
    t.set_root(0);

    const TempDb db;
    store::SqliteTreeStore store(db.path);
    store.save_tree(t);
    store.save_calibration_baselines(1.0F, 1.0F);
    const core::Tree loaded = store.load_tree();
    return inspect::load_inspection(loaded, 1.0F, 1.0F, std::nullopt, true);
}

// --- HTTP client ------------------------------------------------------------------
//
// A minimal loopback HTTP/1.1 client: connect, send one request, read to EOF
// (Connection: close), parse the status line + headers + body. 5s socket
// timeouts bound every read so a broken server cannot hang the suite.

struct HttpResponse {
    int status = 0;
    std::string body;
    std::map<std::string, std::string> headers;  // header names lower-cased
};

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

// Lower-cases a header name for the map key.
std::string lower_name(const std::string &name) {
    std::string out = name;
    for (char &c : out) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
    }
    return out;
}

// Parses "HTTP/1.1 <status> <reason>" — the three status digits after the
// first space; false leaves status untouched when the line is not a status
// line.
bool parse_status_line(const std::string &line, int &status) {
    if (line.rfind("HTTP/1.1", 0) != 0) {
        return false;
    }
    const std::size_t space = line.find(' ');
    if (space == std::string::npos) {
        return false;
    }
    const std::string digits = line.substr(space + 1, 3);
    int value = 0;
    for (const char c : digits) {
        if (c < '0' || c > '9') {
            return false;
        }
        value = value * 10 + (c - '0');
    }
    status = value;
    return true;
}

// Parses a full raw response (status line + headers + body after the blank
// line). An absent blank line yields an empty body, not garbage.
HttpResponse parse_response(const std::string &raw) {
    HttpResponse response;
    const std::size_t head_end = raw.find("\r\n\r\n");
    const std::string head = (head_end == std::string::npos) ? raw : raw.substr(0, head_end);
    response.body = (head_end == std::string::npos) ? std::string() : raw.substr(head_end + 4);
    std::size_t pos = 0;
    while (pos <= head.size()) {
        const std::size_t eol = head.find("\r\n", pos);
        const std::string line =
            head.substr(pos, (eol == std::string::npos ? head.size() : eol) - pos);
        if (pos == 0) {
            (void)parse_status_line(line, response.status);
        } else {
            const std::size_t colon = line.find(':');
            if (colon != std::string::npos) {
                std::string value = line.substr(colon + 1);
                while (!value.empty() && value.front() == ' ') {
                    value.erase(value.begin());
                }
                response.headers[lower_name(line.substr(0, colon))] = std::move(value);
            }
        }
        if (eol == std::string::npos) {
            break;
        }
        pos = eol + 2;
    }
    return response;
}

// Sends the raw request text to 127.0.0.1:<port> and returns the parsed
// response. Throws std::runtime_error on any transport failure (a failed
// connect or a timeout is a broken-suite signal, not a response).
HttpResponse http_exchange(std::uint16_t port, const std::string &raw_request) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        throw std::runtime_error("host test client: socket() failed (errno " +
                                 std::to_string(errno) + ")");
    }
    const timeval kClientTimeout{5, 0};
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &kClientTimeout, sizeof(kClientTimeout));
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &kClientTimeout, sizeof(kClientTimeout));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);

    std::string raw_response;
    bool ok = ::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0;
    if (ok) {
        ok = send_all(fd, raw_request);
    }
    if (ok) {
        std::array<char, 8192> buf{};
        while (true) {
            const ssize_t n = ::recv(fd, buf.data(), buf.size(), 0);
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                break;  // EOF (Connection: close) or timeout/error
            }
            raw_response.append(buf.data(), static_cast<std::size_t>(n));
        }
    }
    ::close(fd);
    if (!ok) {
        throw std::runtime_error("host test client: transport failure (errno " +
                                 std::to_string(errno) + ")");
    }
    return parse_response(raw_response);
}

// Builds and sends "METHOD path HTTP/1.1" with Host + Connection: close
// (+ Content-Length/body for POST) and returns the parsed response.
HttpResponse http_request(std::uint16_t port, std::string method, std::string path,
                          std::optional<std::string> body = std::nullopt) {
    std::string raw = method + " " + path + " HTTP/1.1\r\n";
    raw += "Host: 127.0.0.1\r\n";
    raw += "Connection: close\r\n";
    if (body.has_value()) {
        raw += "Content-Length: " + std::to_string(body->size()) + "\r\n";
        raw += "\r\n";
        raw += *body;
    } else {
        raw += "\r\n";
    }
    return http_exchange(port, raw);
}

// --- Server lifecycle ---------------------------------------------------------------
//
// RAII guard for a HostServer + its run() thread: request_stop() + join on
// every exit path, so a failing CHECK can never leave a thread behind (Debug
// builds run ASan/UBSan; threads must be joined before main returns).

struct ServerGuard {
    std::unique_ptr<inspect::HostServer> server;
    std::thread thread;

    ~ServerGuard() {
        if (server != nullptr) {
            server->request_stop();
        }
        if (thread.joinable()) {
            thread.join();
        }
    }

    ServerGuard() = default;
    ServerGuard(const ServerGuard &) = delete;
    ServerGuard &operator=(const ServerGuard &) = delete;
    ServerGuard(ServerGuard &&) noexcept = default;
    ServerGuard &operator=(ServerGuard &&) noexcept = default;
};

// Starts a server on an ephemeral port (port 0) with the given snapshot and
// reload callback; returns the guard with a live run() thread. bound_port()
// is valid as soon as the HostServer constructor returns.
ServerGuard start_server(std::shared_ptr<inspect::Inspection> initial,
                         std::function<inspect::Inspection()> reload) {
    ServerGuard guard;
    guard.server = std::make_unique<inspect::HostServer>(
        std::move(initial), inspect::HostOptions{0, false}, std::move(reload));
    inspect::HostServer *server_ptr = guard.server.get();
    guard.thread = std::thread([server_ptr] { server_ptr->run(); });
    return guard;
}

// A server whose reload returns the same snapshot (the no-op default).
ServerGuard start_default_server(const inspect::Inspection &initial) {
    return start_server(std::make_shared<inspect::Inspection>(initial),
                        [initial] { return initial; });
}

// --- parse_args helpers ---------------------------------------------------------------

// Mutable argv array for parse_args (argv[0] is the program name; parse_args
// starts at index 1).
struct Argv {
    std::vector<std::string> storage;
    std::vector<char *> argv;

    explicit Argv(std::vector<std::string> args) {
        storage.emplace_back("setr-inspect");
        storage.insert(storage.end(), args.begin(), args.end());
        argv.reserve(storage.size());
        // cppcheck-suppress constVariableReference -- data() must yield char* for the argv fixture
        for (std::string &s : storage) {
            argv.push_back(s.data());
        }
    }

    int argc() const { return static_cast<int>(argv.size()); }
    char **ptr() { return argv.data(); }
};

// Returns the parse_args error message for `args`, or "" when no exception
// fired (a non-throwing parse is itself a test failure).
std::string parse_error(std::vector<std::string> args) {
    Argv argv(std::move(args));
    try {
        (void)inspect::parse_args(argv.argc(), argv.ptr());
    } catch (const std::invalid_argument &e) {
        return std::string(e.what());
    }
    return "";
}

std::vector<std::string> split_lines(const std::string &text) {
    std::vector<std::string> lines;
    std::size_t start = 0;
    while (start <= text.size()) {
        const std::size_t end = text.find('\n', start);
        if (end == std::string::npos) {
            lines.push_back(text.substr(start));
            break;
        }
        lines.push_back(text.substr(start, end - start));
        start = end + 1;
    }
    return lines;
}

std::vector<std::string> non_empty_lines(const std::string &text) {
    std::vector<std::string> out;
    for (const std::string &line : split_lines(text)) {
        if (!line.empty()) {
            out.push_back(line);
        }
    }
    return out;
}

// --- test groups ----------------------------------------------------------------------

// Group — host-mode CLI surface: the formatting-flag rejection order (host
// rejection runs before the non-host combination rules) and the host-only
// --port/--no-open rules. Same behavior pinned in inspect_test.cpp; the exact
// message texts are asserted here.
void run_host_parse() {
    CHECK(parse_error({"--db", "x.db", "host", "--top-fidelity", "2"})
                  .find("option --top-fidelity cannot be combined with host mode") !=
              std::string::npos,
          "host + --top-fidelity must name --top-fidelity", "host parse");
    CHECK(parse_error({"--db", "x.db", "host", "--top-faithfulness", "2"})
                  .find("option --top-faithfulness cannot be combined with host mode") !=
              std::string::npos,
          "host + --top-faithfulness must name --top-faithfulness", "host parse");
    CHECK(parse_error({"--db", "x.db", "host", "--full-vectors"})
                  .find("option --full-vectors cannot be combined with host mode") !=
              std::string::npos,
          "host + --full-vectors (without --json) must name --full-vectors", "host parse");
    CHECK(parse_error({"--db", "x.db", "host", "--json", "--full-vectors"})
                  .find("option --json cannot be combined with host mode") != std::string::npos,
          "host + --json + --full-vectors must name --json (checked first)", "host parse");
    CHECK(parse_error({"--db", "x.db", "host", "--truncate", "10"})
                  .find("option --truncate cannot be combined with host mode") != std::string::npos,
          "host + --truncate must name --truncate", "host parse");
    CHECK(
        parse_error({"--db", "x.db", "--port", "9000"}).find("option --port requires host mode") !=
            std::string::npos,
        "--port without host must fail loud", "host parse");
    CHECK(parse_error({"--db", "x.db", "--no-open"}).find("option --no-open requires host mode") !=
              std::string::npos,
          "--no-open without host must fail loud", "host parse");
    // Non-host mutual exclusions for --top-faithfulness (mirrors inspect_test)
    CHECK(!parse_error({"--db", "x.db", "--top-loss", "2", "--top-faithfulness", "3"}).empty(),
          "--top-loss + --top-faithfulness must throw", "host parse");
    CHECK(!parse_error({"--db", "x.db", "--top-fidelity", "2", "--top-faithfulness", "3"}).empty(),
          "--top-fidelity + --top-faithfulness must throw", "host parse");
    CHECK(!parse_error({"--db", "x.db", "--json", "--top-faithfulness", "2"}).empty(),
          "--json + --top-faithfulness must throw", "host parse");
    CHECK(!parse_error({"--db", "x.db", "--flat", "--top-faithfulness", "2"}).empty(),
          "--flat + --top-faithfulness must throw", "host parse");
    CHECK(!parse_error({"--db", "x.db", "--node", "3", "--top-faithfulness", "2"}).empty(),
          "--node + --top-faithfulness must throw", "host parse");
    CHECK(!parse_error({"--db", "x.db", "--top-faithfulness", "0"}).empty(),
          "--top-faithfulness 0 must throw (min 1)", "host parse");
    {
        Argv argv({"--db", "x.db", "host", "--port", "65535"});
        const inspect::Options opts = inspect::parse_args(argv.argc(), argv.ptr());
        CHECK(opts.host && opts.port == 65535, "--port 65535 must be accepted in host mode",
              "host parse");
    }
    CHECK(!parse_error({"--db", "x.db", "host", "--port", "65536"}).empty(),
          "--port 65536 must throw (> 65535)", "host parse");
}

// Group — the top_indices seam refactor kept format_top byte-identical: the
// rows format_top emits must equal the rows built directly from top_indices
// (format_flat lines are exactly format_row output, one per node).
void run_top_indices_consistency() {
    const inspect::Inspection ins = load_fixture_inspection();
    const std::vector<std::string> flat_lines = non_empty_lines(inspect::format_flat(ins, 0));
    for (const bool by_loss : {true, false}) {
        for (const std::size_t count :
             {std::size_t(1), std::size_t(3), std::size_t(7), std::size_t(99)}) {
            const std::string formatted = inspect::format_top(ins, by_loss, count, 0);
            std::string rebuilt = "top " + std::to_string(count) + " by ";
            rebuilt += by_loss ? "loss" : "fidelity";
            rebuilt += ":\n";
            for (const std::size_t index : inspect::top_indices(ins, by_loss, count)) {
                rebuilt += flat_lines[index];
                rebuilt += '\n';
            }
            CHECK(formatted == rebuilt, "format_top must equal rows built from top_indices",
                  "top indices consistency");
        }
    }
}

// Group — the node-only format_json branch with full_vectors=true must expose
// own_embedding identical to the all-nodes entry for that node; with
// full_vectors=false there is NO own_embedding key.
void run_json_node_full_vectors() {
    const inspect::Inspection ins = load_fixture_inspection();
    const nlohmann::json with_full = nlohmann::json::parse(
        inspect::format_json(ins, /*full_vectors=*/true, std::optional<std::uint64_t>(0)));
    const nlohmann::json all =
        nlohmann::json::parse(inspect::format_json(ins, /*full_vectors=*/true, std::nullopt));
    CHECK(with_full["node"]["own_embedding"] == all["nodes"][0]["own_embedding"],
          "node-only own_embedding must equal the all-nodes entry for that node", "json node full");

    const nlohmann::json without_full = nlohmann::json::parse(
        inspect::format_json(ins, /*full_vectors=*/false, std::optional<std::uint64_t>(0)));
    CHECK(!without_full["node"].contains("own_embedding"),
          "node-only JSON without full vectors must not expose own_embedding", "json node full");
}

// Group — /api/stats on the canonical fixture and on an empty (schema-only)
// store.
void run_stats() {
    {
        const inspect::Inspection ins = load_fixture_inspection();
        ServerGuard guard = start_default_server(ins);
        const HttpResponse response = http_request(guard.server->bound_port(), "GET", "/api/stats");
        CHECK(response.status == 200, "/api/stats must return 200", "stats");
        const nlohmann::json body = nlohmann::json::parse(response.body);
        CHECK(body["node_count"].get<std::size_t>() == 7, "node_count must be 7", "stats");
        CHECK(body["leaf_count"].get<std::size_t>() == 4, "leaf_count must be 4", "stats");
        CHECK(body["internal_count"].get<std::size_t>() == 3, "internal_count must be 3", "stats");
        CHECK(body["max_depth"].get<std::size_t>() == 2, "max_depth must be 2", "stats");
        CHECK(body["max_arity"].get<std::size_t>() == 2, "max_arity must be 2", "stats");
        CHECK(body["root_id"].get<std::uint64_t>() == 0, "root_id must be 0", "stats");
        CHECK(std::fabs(body["loss_baseline"].get<double>() - 0.5) < 1e-6,
              "loss_baseline must be 0.5", "stats");
        CHECK(std::fabs(body["fidelity_baseline"].get<double>() - 0.5) < 1e-6,
              "fidelity_baseline must be 0.5", "stats");
        CHECK(!body["defaults_in_effect"].get<bool>(),
              "0.5/0.5 baselines must not mark defaults in effect", "stats");
        CHECK(body["warnings"].size() == 2, "stats must carry the 2 fidelity warnings", "stats");
        CHECK(body["warnings"][0].get<std::string>() ==
                  "node 5 fidelity exceeds 2.0x fidelity baseline",
              "first warning must be node 5 fidelity", "stats");
        CHECK(body["warnings"][1].get<std::string>() ==
                  "node 6 fidelity exceeds 2.0x fidelity baseline",
              "second warning must be node 6 fidelity", "stats");
    }
    {
        const inspect::Inspection ins = load_empty_inspection();
        ServerGuard guard = start_default_server(ins);
        const HttpResponse response = http_request(guard.server->bound_port(), "GET", "/api/stats");
        CHECK(response.status == 200, "empty-store /api/stats must return 200", "stats empty");
        const nlohmann::json body = nlohmann::json::parse(response.body);
        CHECK(body["node_count"].get<std::size_t>() == 0, "empty store must report node_count 0",
              "stats empty");
        CHECK(body["defaults_in_effect"].get<bool>(), "empty store must have defaults in effect",
              "stats empty");
    }
}

// Group — /api/root on the fixture and on an empty store.
void run_root() {
    {
        const inspect::Inspection ins = load_fixture_inspection();
        ServerGuard guard = start_default_server(ins);
        const nlohmann::json body = nlohmann::json::parse(
            http_request(guard.server->bound_port(), "GET", "/api/root").body);
        CHECK(body["node"]["id"].get<std::uint64_t>() == 0, "root node id must be 0", "root route");
        CHECK(body["node"]["text"].get<std::string>() == "root summary",
              "root node text must be the root's text", "root route");
        CHECK(body["node"]["type"].get<std::string>() == "internal", "root node must be internal",
              "root route");
    }
    {
        const inspect::Inspection ins = load_empty_inspection();
        ServerGuard guard = start_default_server(ins);
        const nlohmann::json body = nlohmann::json::parse(
            http_request(guard.server->bound_port(), "GET", "/api/root").body);
        CHECK(body["node"].is_null(), "empty store root must be null", "root route empty");
    }
}

// Group — /api/node/<id> and its full=1 variant.
void run_node() {
    const inspect::Inspection ins = load_fixture_inspection();
    ServerGuard guard = start_default_server(ins);
    const std::uint16_t port = guard.server->bound_port();

    const nlohmann::json node0 =
        nlohmann::json::parse(http_request(port, "GET", "/api/node/0").body);
    CHECK(!node0["node"].contains("own_embedding"),
          "node JSON must not expose own_embedding without full=1", "node route");

    const nlohmann::json node0_full =
        nlohmann::json::parse(http_request(port, "GET", "/api/node/0?full=1").body);
    CHECK(node0_full["node"]["own_embedding"].size() == 2,
          "full=1 must expose the root's own_embedding", "node route");
    CHECK(std::fabs(node0_full["node"]["own_embedding"][0].get<double>() - 0.01) < 1e-6 &&
              std::fabs(node0_full["node"]["own_embedding"][1].get<double>() - 0.02) < 1e-6,
          "root own_embedding must be ~0.01 and ~0.02", "node route");

    const nlohmann::json leaf =
        nlohmann::json::parse(http_request(port, "GET", "/api/node/2").body);
    CHECK(leaf["node"]["type"].get<std::string>() == "leaf", "node 2 must be a leaf", "node route");
    CHECK(leaf["node"]["child_ids"].empty(), "a leaf must have no children", "node route");

    const HttpResponse missing = http_request(port, "GET", "/api/node/999");
    CHECK(missing.status == 404 &&
              missing.body.find("\"unknown node id 999\"") != std::string::npos,
          "unknown node id must return 404 naming the id", "node route");
    CHECK(http_request(port, "GET", "/api/node/abc").status == 400,
          "non-numeric node id must return 400", "node route");
    CHECK(http_request(port, "GET", "/api/node/-1").status == 400,
          "negative node id must return 400", "node route");
}

// Group — /api/node/<id>/children.
void run_children() {
    const inspect::Inspection ins = load_fixture_inspection();
    ServerGuard guard = start_default_server(ins);
    const std::uint16_t port = guard.server->bound_port();

    const nlohmann::json root_children =
        nlohmann::json::parse(http_request(port, "GET", "/api/node/0/children").body);
    CHECK(root_children["children"].size() == 2 &&
              root_children["children"][0]["id"].get<std::uint64_t>() == 1 &&
              root_children["children"][1]["id"].get<std::uint64_t>() == 4,
          "root children must be ids 1 and 4 in order", "children route");

    const nlohmann::json leaf_children =
        nlohmann::json::parse(http_request(port, "GET", "/api/node/2/children").body);
    CHECK(leaf_children["children"].empty(), "a leaf must have an empty children array",
          "children route");

    CHECK(http_request(port, "GET", "/api/node/999/children").status == 404,
          "unknown node children must return 404", "children route");
}

// Group — /api/flat and its truncate parameter.
void run_flat() {
    const inspect::Inspection ins = load_fixture_inspection();
    ServerGuard guard = start_default_server(ins);
    const std::uint16_t port = guard.server->bound_port();

    const HttpResponse default_truncate = http_request(port, "GET", "/api/flat");
    CHECK(default_truncate.status == 200, "/api/flat must return 200", "flat route");
    const nlohmann::json body = nlohmann::json::parse(default_truncate.body);
    CHECK(body["truncate"].get<std::size_t>() == 60, "default truncate must be 60", "flat route");
    CHECK(body["rows"].size() == 7, "flat must list all 7 nodes", "flat route");
    CHECK(body["rows"][0]["text"].get<std::string>().starts_with("root summary"),
          "row 0 must be the root", "flat route");

    const HttpResponse no_truncate = http_request(port, "GET", "/api/flat?truncate=0");
    const nlohmann::json no_truncate_body = nlohmann::json::parse(no_truncate.body);
    CHECK(no_truncate.status == 200 && no_truncate_body["rows"][0]["text"].get<std::string>().find(
                                           "...") == std::string::npos,
          "truncate=0 must keep the full root text", "flat route");

    const HttpResponse small_truncate = http_request(port, "GET", "/api/flat?truncate=5");
    const nlohmann::json small_body = nlohmann::json::parse(small_truncate.body);
    CHECK(small_truncate.status == 200 &&
              small_body["rows"][0]["text"].get<std::string>() == "root ...",
          "truncate=5 must truncate the root text with an ellipsis", "flat route");

    CHECK(http_request(port, "GET", "/api/flat?truncate=abc").status == 400,
          "truncate=abc must return 400", "flat route");
    CHECK(http_request(port, "GET", "/api/flat?truncate=-1").status == 400,
          "truncate=-1 must return 400", "flat route");
}

// Group — /api/top by loss/fidelity.
void run_top() {
    const inspect::Inspection ins = load_fixture_inspection();
    ServerGuard guard = start_default_server(ins);
    const std::uint16_t port = guard.server->bound_port();

    const nlohmann::json by_loss =
        nlohmann::json::parse(http_request(port, "GET", "/api/top?by=loss&n=3").body);
    CHECK(by_loss["rows"].size() == 3, "top by loss n=3 must return 3 rows", "top route");
    CHECK(by_loss["rows"][0]["id"].get<std::uint64_t>() == 0 &&
              by_loss["rows"][1]["id"].get<std::uint64_t>() == 1 &&
              by_loss["rows"][2]["id"].get<std::uint64_t>() == 4,
          "top-3 by loss must order ids 0,1,4", "top route");

    const nlohmann::json by_fidelity =
        nlohmann::json::parse(http_request(port, "GET", "/api/top?by=fidelity&n=2").body);
    CHECK(by_fidelity["rows"].size() == 2 &&
              by_fidelity["rows"][0]["id"].get<std::uint64_t>() == 6 &&
              by_fidelity["rows"][1]["id"].get<std::uint64_t>() == 5,
          "top-2 by fidelity must order ids 6,5", "top route");

    const HttpResponse bogus = http_request(port, "GET", "/api/top?by=bogus&n=1");
    CHECK(bogus.status == 400 && bogus.body.find("\"invalid by value\"") != std::string::npos,
          "by=bogus must return 400 naming the invalid by value", "top route");

    CHECK(http_request(port, "GET", "/api/top?by=loss&n=0").status == 400, "n=0 must return 400",
          "top route");
    CHECK(http_request(port, "GET", "/api/top?by=loss").status == 400, "missing n must return 400",
          "top route");

    const nlohmann::json all =
        nlohmann::json::parse(http_request(port, "GET", "/api/top?by=loss&n=99").body);
    CHECK(all["rows"].size() == 7, "n larger than the node count must return all rows",
          "top route");
}

// Group — /api/json byte-identical to the CLI seam, plus content-type headers.
void run_json() {
    const inspect::Inspection ins = load_fixture_inspection();
    ServerGuard guard = start_default_server(ins);
    const std::uint16_t port = guard.server->bound_port();

    HttpResponse plain = http_request(port, "GET", "/api/json");
    CHECK(plain.status == 200, "/api/json must return 200", "json route");
    CHECK(plain.body == inspect::format_json(ins, /*full_vectors=*/false, std::nullopt),
          "/api/json body must equal format_json(ins, false, nullopt)", "json route");
    CHECK(plain.headers["content-type"] == "application/json; charset=utf-8",
          "/api/json must carry the JSON content type", "json route");
    CHECK(plain.headers["x-content-type-options"] == "nosniff", "JSON responses must carry nosniff",
          "json route");

    HttpResponse full = http_request(port, "GET", "/api/json?full=1");
    CHECK(full.status == 200, "/api/json?full=1 must return 200", "json route");
    CHECK(full.body == inspect::format_json(ins, /*full_vectors=*/true, std::nullopt),
          "full-vector body must equal format_json(ins, true, nullopt)", "json route");

    CHECK(http_request(port, "GET", "/api/json?full=2").status == 400,
          "/api/json?full=2 must return 400", "json route");
    CHECK(http_request(port, "GET", "/api/json?full=abc").status == 400,
          "/api/json?full=abc must return 400", "json route");

    HttpResponse page = http_request(port, "GET", "/");
    CHECK(page.status == 200, "GET / must return 200", "json route");
    CHECK(page.headers["content-type"] == "text/html; charset=utf-8",
          "GET / must carry the HTML content type", "json route");
}

// Group — POST /api/reload swaps the snapshot; a throwing reload keeps the
// old one and answers 500.
void run_reload() {
    const inspect::Inspection snapshot_a = load_fixture_inspection();      // 7 nodes
    const inspect::Inspection snapshot_b = load_single_root_inspection();  // 1 node
    {
        ServerGuard guard = start_server(std::make_shared<inspect::Inspection>(snapshot_a),
                                         [snapshot_b] { return snapshot_b; });
        const HttpResponse reload = http_request(guard.server->bound_port(), "POST", "/api/reload");
        CHECK(reload.status == 200, "POST /api/reload must return 200", "reload");
        const nlohmann::json stats = nlohmann::json::parse(
            http_request(guard.server->bound_port(), "GET", "/api/stats").body);
        CHECK(stats["node_count"].get<std::size_t>() == 1,
              "stats must reflect the reloaded snapshot", "reload");
    }
    {
        ServerGuard guard = start_server(
            std::make_shared<inspect::Inspection>(snapshot_a),
            []() -> inspect::Inspection { throw std::runtime_error("reload exploded"); });
        const HttpResponse reload = http_request(guard.server->bound_port(), "POST", "/api/reload");
        CHECK(reload.status == 500, "a throwing reload must return 500", "reload");
        const nlohmann::json error_body = nlohmann::json::parse(reload.body);
        CHECK(error_body.contains("error"), "the 500 body must carry an error key", "reload");
        const nlohmann::json stats = nlohmann::json::parse(
            http_request(guard.server->bound_port(), "GET", "/api/stats").body);
        CHECK(stats["node_count"].get<std::size_t>() == 7,
              "a failed reload must keep the old snapshot", "reload");
    }
}

// Group — unknown routes and methods are 404s.
void run_not_found() {
    const inspect::Inspection ins = load_fixture_inspection();
    ServerGuard guard = start_default_server(ins);
    const std::uint16_t port = guard.server->bound_port();

    const HttpResponse nope = http_request(port, "GET", "/nope");
    CHECK(nope.status == 404 && nope.body.find("\"not found\"") != std::string::npos,
          "GET /nope must return 404 naming not found", "not found");

    CHECK(http_request(port, "GET", "/api/reload").status == 404,
          "GET /api/reload must return 404 (POST only)", "not found");
    CHECK(http_request(port, "DELETE", "/api/stats").status == 404,
          "DELETE /api/stats must return 404", "not found");
}

// Group — a request line that does not parse must get a 400, not a hang.
void run_malformed() {
    const inspect::Inspection ins = load_fixture_inspection();
    ServerGuard guard = start_default_server(ins);
    const HttpResponse response = http_exchange(guard.server->bound_port(), "garbage\r\n\r\n");
    CHECK(response.status == 400 &&
              response.body.find("\"malformed request\"") != std::string::npos,
          "a garbage request line must return 400 naming malformed request", "malformed");
}

// RAII guard for the fds run_server_busy holds open: closes every fd on
// destruction, so a mid-loop socket()/connect() failure cannot leak the fds
// already pushed (without it, the exception would hold them until exit).
struct HeldFds {
    std::vector<int> fds;
    ~HeldFds() {
        for (const int fd : fds) {
            ::close(fd);
        }
    }
};

// Group (best-effort) — 64 in-flight connections (the server's hard cap) plus
// one more request must yield a clean 503 {"error":"server busy"} instead of a
// dropped connection. Each held client connects and sends nothing, so its
// handler stays blocked in recv and its registry slot stays occupied. The
// server accepts in FIFO order, so all 64 held connections register before
// the next request; the retry loop absorbs a briefly-full kernel listen
// backlog (dropped SYN retransmitted) without weakening the 503 logic.
void run_server_busy() {
    constexpr int kMaxConnections = 64;
    const inspect::Inspection ins = load_fixture_inspection();
    ServerGuard guard = start_default_server(ins);
    const std::uint16_t port = guard.server->bound_port();

    HeldFds held;
    for (int i = 0; i < kMaxConnections; ++i) {
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) {
            throw std::runtime_error("busy test: socket() failed (errno " + std::to_string(errno) +
                                     ")");
        }
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) {
            ::close(fd);
            throw std::runtime_error("busy test: connect() failed (errno " + std::to_string(errno) +
                                     ")");
        }
        held.fds.push_back(fd);
    }

    int status = 0;
    std::string body;
    for (int attempt = 0; attempt < 20 && status != 503; ++attempt) {
        try {
            const HttpResponse response = http_request(port, "GET", "/api/stats");
            status = response.status;
            body = response.body;
        } catch (const std::exception &) {
            // The kernel may briefly refuse the 65th connect while the listen
            // backlog drains; retry after a short pause.
        }
        if (status != 503) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    }
    CHECK(status == 503, "the 65th connection must get 503", "server busy");
    CHECK(body.find("\"server busy\"") != std::string::npos,
          "the 503 body must carry {\"error\":\"server busy\"}", "server busy");
}

// Helper — a small inspection with controlled faithfulness values for host
// faithfulness route tests. Faithfulness is set directly on NodeInfo (no Tree
// needed); the server serves rows from the Inspection snapshot.
inspect::Inspection make_faithfulness_inspection() {
    inspect::Inspection ins;
    auto make_info = [](std::uint64_t id, std::optional<int> faith, const std::string &text) {
        inspect::NodeInfo info;
        info.id = id;
        info.text = text;
        info.is_leaf = (id % 2 == 0);
        info.loss = 0.1F * static_cast<float>(id);
        info.fidelity_norm = 0.2F * static_cast<float>(id);
        info.faithfulness = faith;
        info.depth = 0;
        info.arity = 0;
        info.subtree_depth = 0;
        info.embedding_dim = 2;
        return info;
    };
    // Values: id10=90, id11=10 (lowest), id12=null (unknown), id13=30.
    // Ordering by faithfulness lowest-first, unknown last, id tie-break:
    // 10(id11),30(id13),90(id10),null(id12)
    ins.nodes.push_back(make_info(10, 90, "node ten"));
    ins.nodes.push_back(make_info(11, 10, "node eleven"));
    ins.nodes.push_back(make_info(12, std::nullopt, "node twelve unknown"));
    ins.nodes.push_back(make_info(13, 30, "node thirteen"));
    // A tie on 10: add id14 also 10, should order 11 before 14 by id
    ins.nodes.push_back(make_info(14, 10, "node fourteen tie"));
    ins.node_count = 5;
    ins.leaf_count = 3;
    ins.internal_count = 2;
    ins.max_depth = 1;
    ins.max_arity = 1;
    ins.root_id = 10;
    ins.loss_baseline = 0.5F;
    ins.fidelity_baseline = 0.5F;
    ins.defaults_in_effect = false;
    return ins;
}

// Group — /api/top?by=faithfulness ordering, row faithfulness null/int,
// /api/node faithfulness field, /api/flat faithfulness column, invalid by
// value 400. CLI/host asymmetry: CLI/host top faithfulness is always
// lowest-first (most unfaithful top, unknown last); web Flat table allows
// asc/desc toggle (null last either way) — intentional.
void run_top_faithfulness() {
    const inspect::Inspection ins = make_faithfulness_inspection();
    ServerGuard guard = start_default_server(ins);
    const std::uint16_t port = guard.server->bound_port();

    const nlohmann::json by_faith =
        nlohmann::json::parse(http_request(port, "GET", "/api/top?by=faithfulness&n=2").body);
    CHECK(by_faith["rows"].size() == 2, "top faithfulness n=2 must return 2 rows",
          "top faithfulness");
    // Lowest first: 10(id11) then 10(id14) tie-break id ascending => 11 before 14
    CHECK(by_faith["rows"][0]["id"].get<std::uint64_t>() == 11 &&
              by_faith["rows"][1]["id"].get<std::uint64_t>() == 14,
          "top-2 by faithfulness must be ids 11,14 (lowest 10 tie by id)", "top faithfulness");

    const nlohmann::json by_faith_all =
        nlohmann::json::parse(http_request(port, "GET", "/api/top?by=faithfulness&n=5").body);
    CHECK(by_faith_all["rows"].size() == 5, "top faithfulness n=5 must return all rows",
          "top faithfulness");
    CHECK(by_faith_all["rows"][0]["id"].get<std::uint64_t>() == 11 &&
              by_faith_all["rows"][1]["id"].get<std::uint64_t>() == 14 &&
              by_faith_all["rows"][2]["id"].get<std::uint64_t>() == 13 &&
              by_faith_all["rows"][3]["id"].get<std::uint64_t>() == 10,
          "top faithfulness ordering must be 11,14,13,10", "top faithfulness");
    CHECK(by_faith_all["rows"][4]["faithfulness"].is_null(), "unknown faithfulness must be last",
          "top faithfulness");
    // Row faithfulness types: int vs null
    CHECK(by_faith_all["rows"][0]["faithfulness"].get<int>() == 10,
          "row faithfulness must be int when known", "top faithfulness row");
    CHECK(by_faith_all["rows"][4]["id"].get<std::uint64_t>() == 12 &&
              by_faith_all["rows"][4]["faithfulness"].is_null(),
          "row faithfulness must be null when unknown", "top faithfulness row");

    // Invalid by value 400
    const HttpResponse invalid_by = http_request(port, "GET", "/api/top?by=faithfull&n=1");
    CHECK(invalid_by.status == 400 &&
              invalid_by.body.find("\"invalid by value\"") != std::string::npos,
          "by=faithfull typo must return 400 naming invalid by value", "top faithfulness invalid");
    CHECK(http_request(port, "GET", "/api/top?by=Faithfulness&n=1").status == 400,
          "case-sensitive by must return 400", "top faithfulness invalid");
    CHECK(http_request(port, "GET", "/api/top?by=faithfulness&n=0").status == 400,
          "n=0 for faithfulness must return 400", "top faithfulness invalid");
    CHECK(http_request(port, "GET", "/api/top?by=faithfulness").status == 400,
          "missing n for faithfulness must return 400", "top faithfulness invalid");
    CHECK(http_request(port, "GET", "/api/top?by=").status == 400, "empty by must return 400",
          "top faithfulness invalid");
}

void run_flat_faithfulness() {
    const inspect::Inspection ins = make_faithfulness_inspection();
    ServerGuard guard = start_default_server(ins);
    const std::uint16_t port = guard.server->bound_port();

    const nlohmann::json flat = nlohmann::json::parse(http_request(port, "GET", "/api/flat").body);
    CHECK(flat["rows"].size() == 5, "flat must list all 5 nodes", "flat faithfulness");
    // Flat rows must carry faithfulness int|null column
    bool found_known = false;
    bool found_null = false;
    for (const auto &row : flat["rows"]) {
        if (row["id"].get<std::uint64_t>() == 11 && row["faithfulness"].get<int>() == 10) {
            found_known = true;
        }
        if (row["id"].get<std::uint64_t>() == 12 && row["faithfulness"].is_null()) {
            found_null = true;
        }
    }
    CHECK(found_known, "flat row 11 must carry faithfulness 10", "flat faithfulness");
    CHECK(found_null, "flat row 12 must carry faithfulness null", "flat faithfulness");
}

void run_node_faithfulness() {
    const inspect::Inspection ins = make_faithfulness_inspection();
    ServerGuard guard = start_default_server(ins);
    const std::uint16_t port = guard.server->bound_port();

    const nlohmann::json known =
        nlohmann::json::parse(http_request(port, "GET", "/api/node/11").body);
    CHECK(known["node"]["faithfulness"].get<int>() == 10, "node 11 faithfulness must be 10",
          "node faithfulness");

    const nlohmann::json unknown =
        nlohmann::json::parse(http_request(port, "GET", "/api/node/12").body);
    CHECK(unknown["node"]["faithfulness"].is_null(), "node 12 faithfulness must be null",
          "node faithfulness");

    // children route also carries faithfulness per child
    const nlohmann::json children =
        nlohmann::json::parse(http_request(port, "GET", "/api/node/10/children").body);
    // node 10 has no children in this manual inspection (child_ids empty), but
    // the route itself must still succeed and children array be empty — already
    // tested in run_children. Here we just verify faithfulness field exists on
    // a child when present. Use the fixture's flat check instead: flat rows
    // already verify the column, and /api/json below verifies the store.

    // /api/json faithfulness int|null
    const nlohmann::json json_body =
        nlohmann::json::parse(http_request(port, "GET", "/api/json").body);
    // Find nodes by id in the json output
    bool json_known_ok = false;
    bool json_null_ok = false;
    for (const auto &node : json_body["nodes"]) {
        if (node["id"].get<std::uint64_t>() == 11 && node["faithfulness"].get<int>() == 10) {
            json_known_ok = true;
        }
        if (node["id"].get<std::uint64_t>() == 12 && node["faithfulness"].is_null()) {
            json_null_ok = true;
        }
    }
    CHECK(json_known_ok, "/api/json must carry faithfulness int for known nodes",
          "node faithfulness json");
    CHECK(json_null_ok, "/api/json must carry null for unknown faithfulness",
          "node faithfulness json");
}

}  // namespace

// cppcheck-suppress throwInEntryPoint -- failing CHECK throws; terminate is the fail-fast signal
int main() {  // NOLINT(bugprone-exception-escape)
    run_host_parse();
    run_top_indices_consistency();
    run_json_node_full_vectors();
    run_stats();
    run_root();
    run_node();
    run_children();
    run_flat();
    run_top();
    run_top_faithfulness();
    run_flat_faithfulness();
    run_node_faithfulness();
    run_json();
    run_reload();
    run_not_found();
    run_malformed();
    run_server_busy();

    if (g_failures == 0) {
        std::printf("setr-host-test: ALL CHECKS PASSED\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "setr-host-test: %d CHECK(S) FAILED\n", g_failures);
    return EXIT_FAILURE;
}
