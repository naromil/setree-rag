// JSON-RPC 2.0 protocol tests for the MCP layer (slice B4).
//
// Zero-dependency assert harness (mirrors tests/core/main.cpp): CHECK macro + main
// returning failure. The McpServer is driven DIRECTLY through handle_line with raw
// JSON strings — no subprocess, no network. Fake tools are registered with an
// "echo" handler (schema: required string prompt, optional integer budget) plus a
// small zoo of throwing handlers covering the documented exception allowlist.
//
// Every error-object assertion also pins the message text: the JSON-RPC 2.0
// standard strings ("Parse error", "Invalid Request", "Method not found",
// "Invalid params", "Internal error") are contract, never paraphrased.

#include <cstdio>
#include <cstdlib>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

#include "tree_rag/mcp/mcp_server.hpp"

namespace mcp = tree_rag::mcp;

namespace {

int g_failures = 0;
#define CHECK(cond, msg, tag)                                                           \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            ++g_failures;                                                               \
            std::fprintf(stderr, "  FAIL: %s | %s\n", (msg), (tag));                    \
        }                                                                               \
    } while (0)

// -----------------------------------------------------------------------------------
// Harness helpers
// -----------------------------------------------------------------------------------

// Sends one raw line and parses the response; asserts a response was produced.
nlohmann::json send(mcp::McpServer& server, std::string_view line, const char* tag) {
    const std::optional<std::string> response = server.handle_line(line);
    CHECK(response.has_value(), "expected a response line", tag);
    if (!response.has_value()) {
        return nlohmann::json();
    }
    return nlohmann::json::parse(*response);
}

// Sends one raw line and asserts NO response (notification silence).
void send_expect_silence(mcp::McpServer& server, std::string_view line, const char* tag) {
    const std::optional<std::string> response = server.handle_line(line);
    CHECK(!response.has_value(), "notifications must never produce a response", tag);
}

// Asserts the response is an error object with the pinned message text.
void expect_error(const nlohmann::json& response, int code, const std::string& message,
                  const char* tag) {
    CHECK(response.contains("error"), "expected an error object", tag);
    CHECK(!response.contains("result"), "an error response must not carry a result", tag);
    CHECK(response["error"]["code"] == code,
          "error code mismatch (see tag)", tag);
    CHECK(response["error"]["message"] == message,
          "error message must carry the pinned standard text", tag);
}

// Asserts the response is a success result.
void expect_result(const nlohmann::json& response, const char* tag) {
    CHECK(response.contains("result"), "expected a result object", tag);
    CHECK(!response.contains("error"), "a result response must not carry an error", tag);
}

// -----------------------------------------------------------------------------------
// Fixture: a server with the fake tool zoo
// -----------------------------------------------------------------------------------

mcp::McpServer make_server() {
    mcp::McpServer server(mcp::McpServerInfo{"tree-rag-mcp-test", "0.0.0"});

    // "echo": the canonical schema-shaped tool (required string prompt, optional
    // integer budget). The handler echoes the validated prompt back.
    server.register_tool(
        "echo", "Echoes the prompt back.",
        nlohmann::json({{"type", "object"},
                        {"properties",
                         {{"prompt", {{"type", "string"}}},
                          {"budget", {{"type", "integer"}}}}},
                        {"required", {"prompt"}}}),
        [](const nlohmann::json& arguments) -> mcp::McpToolResult {
            return mcp::McpToolResult{arguments.at("prompt").get<std::string>(), false};
        });

    // "noargs": a tool with no declared properties; calls without an arguments
    // member must still dispatch.
    server.register_tool(
        "noargs", "Takes no arguments.",
        nlohmann::json({{"type", "object"}, {"properties", nlohmann::json::object()}}),
        [](const nlohmann::json&) -> mcp::McpToolResult {
            return mcp::McpToolResult{"noargs-ok", false};
        });

    // The documented-exception zoo: each handler throws one allowlisted type and
    // the dispatch layer must convert it to an isError tool result.
    server.register_tool(
        "throws-invalid", "Throws std::invalid_argument.",
        nlohmann::json({{"type", "object"}, {"properties", nlohmann::json::object()}}),
        [](const nlohmann::json&) -> mcp::McpToolResult {
            throw std::invalid_argument("boom-invalid");
        });
    server.register_tool(
        "throws-runtime", "Throws std::runtime_error.",
        nlohmann::json({{"type", "object"}, {"properties", nlohmann::json::object()}}),
        [](const nlohmann::json&) -> mcp::McpToolResult {
            throw std::runtime_error("boom-runtime");
        });
    server.register_tool(
        "throws-logic", "Throws std::logic_error.",
        nlohmann::json({{"type", "object"}, {"properties", nlohmann::json::object()}}),
        [](const nlohmann::json&) -> mcp::McpToolResult {
            throw std::logic_error("boom-logic");
        });

    // An exception OUTSIDE the allowlist -> -32603 Internal error.
    struct UnexpectedError : std::exception {};
    server.register_tool(
        "throws-unexpected", "Throws an undocumented exception type.",
        nlohmann::json({{"type", "object"}, {"properties", nlohmann::json::object()}}),
        [](const nlohmann::json&) -> mcp::McpToolResult {
            throw UnexpectedError{};
        });

    return server;
}

// -----------------------------------------------------------------------------------
// (a) initialize handshake + version negotiation
// -----------------------------------------------------------------------------------

void run_initialize_handshake() {
    mcp::McpServer server = make_server();

    // A well-formed initialize: the negotiated protocolVersion echoes the client's
    // requested version (the one supported version), capabilities carry an empty
    // tools object, serverInfo carries the announced identity, id echoed.
    const nlohmann::json init = send(
        server,
        R"({"jsonrpc":"2.0","id":7,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{}}})",
        "init");
    expect_result(init, "init");
    CHECK(init["result"]["protocolVersion"] == "2025-06-18",
          "the supported version must be echoed back", "init");
    CHECK(init["result"]["capabilities"]["tools"].is_object() &&
              init["result"]["capabilities"]["tools"].empty(),
          "capabilities must advertise an empty tools object", "init");
    CHECK(init["result"]["serverInfo"]["name"] == "tree-rag-mcp-test" &&
              init["result"]["serverInfo"]["version"] == "0.0.0",
          "serverInfo must announce the configured name/version", "init");
    CHECK(init["id"] == 7, "the numeric request id must be echoed", "init");

    // Version negotiation: an unsupported requested version is answered with the
    // server's own supported version (the spec's negotiation — the client is
    // expected to switch to it), never an error.
    const nlohmann::json old_version = send(
        server,
        R"({"jsonrpc":"2.0","id":8,"method":"initialize","params":{"protocolVersion":"2024-11-05"}})",
        "init unsupported version");
    expect_result(old_version, "init unsupported version");
    CHECK(old_version["result"]["protocolVersion"] == "2025-06-18",
          "an unsupported requested version must be answered with the server's "
          "supported version",
          "init unsupported version");
    CHECK(old_version["id"] == 8, "the id must be echoed on dispatch results",
          "init unsupported version");

    // A missing protocolVersion is not a negotiable initialize: -32602.
    const nlohmann::json no_version = send(
        server,
        R"({"jsonrpc":"2.0","id":9,"method":"initialize","params":{}})",
        "init missing version");
    expect_error(no_version, mcp::kInvalidParams, "Invalid params",
                 "init missing version");

    // Non-object params: -32602.
    const nlohmann::json non_object_params = send(
        server,
        R"({"jsonrpc":"2.0","id":10,"method":"initialize","params":[]})",
        "init non-object params");
    expect_error(non_object_params, mcp::kInvalidParams, "Invalid params",
                 "init non-object params");
}

// -----------------------------------------------------------------------------------
// (b) notifications are silent; ping; tools/list
// -----------------------------------------------------------------------------------

void run_notifications_and_builtins() {
    mcp::McpServer server = make_server();

    // The initialized notification must never produce a response.
    send_expect_silence(server,
                        R"({"jsonrpc":"2.0","method":"notifications/initialized"})",
                        "initialized notification");

    // ping -> result {} with the id echoed (string id here).
    const nlohmann::json pong = send(
        server, R"({"jsonrpc":"2.0","id":"abc","method":"ping"})", "ping");
    expect_result(pong, "ping");
    CHECK(pong["result"].is_object() && pong["result"].empty(),
          "ping must return an empty result object", "ping");
    CHECK(pong["id"] == "abc", "the string request id must be echoed", "ping");

    // A non-conforming id (object) cannot be echoed — JSON-RPC §5.1 limits ids
    // to String/Number/Null: the request still dispatches, the response carries
    // id null.
    const nlohmann::json non_conforming_id = send(
        server, R"({"jsonrpc":"2.0","id":{"a":1},"method":"ping"})",
        "non-conforming id");
    expect_result(non_conforming_id, "non-conforming id");
    CHECK(non_conforming_id["id"].is_null(),
          "a non-conforming id must be answered with id null", "non-conforming id");

    // tools/list: every registered tool with name/description/inputSchema, in
    // registration order; the cursor (if any) is ignored and nextCursor omitted.
    const nlohmann::json listed = send(
        server,
        R"({"jsonrpc":"2.0","id":11,"method":"tools/list","params":{"cursor":"abc"}})",
        "tools/list");
    expect_result(listed, "tools/list");
    CHECK(listed["result"]["tools"].is_array(), "tools must be an array", "tools/list");
    CHECK(listed["result"]["tools"].size() == 6,
          "all six registered tools must be listed", "tools/list");
    CHECK(!listed["result"].contains("nextCursor"),
          "single page: nextCursor must be omitted", "tools/list");
    const nlohmann::json& echo_tool = listed["result"]["tools"][0];
    CHECK(echo_tool["name"] == "echo" && echo_tool["description"] == "Echoes the prompt back.",
          "tools/list must carry the registered name and description", "tools/list");
    CHECK(echo_tool["inputSchema"]["type"] == "object" &&
              echo_tool["inputSchema"]["required"] == nlohmann::json::array({"prompt"}),
          "tools/list must carry the registered inputSchema verbatim", "tools/list");
    CHECK(listed["result"]["tools"][1]["name"] == "noargs",
          "registration order must be preserved", "tools/list");
}

// -----------------------------------------------------------------------------------
// (c) tools/call: success paths, id echoing, isError wrapping
// -----------------------------------------------------------------------------------

void run_tools_call_success_and_exceptions() {
    mcp::McpServer server = make_server();

    // Numeric id echo + text content wrapping.
    const nlohmann::json call_num = send(
        server,
        R"({"jsonrpc":"2.0","id":42,"method":"tools/call","params":{"name":"echo","arguments":{"prompt":"hello world"}}})",
        "call numeric id");
    expect_result(call_num, "call numeric id");
    CHECK(call_num["id"] == 42, "the numeric id must be echoed", "call numeric id");
    CHECK(call_num["result"]["content"][0]["type"] == "text" &&
              call_num["result"]["content"][0]["text"] == "hello world",
          "the result must wrap the handler text in a text content block",
          "call numeric id");
    CHECK(!call_num["result"].contains("isError"),
          "a clean call must not carry isError", "call numeric id");

    // String id echo.
    const nlohmann::json call_str = send(
        server,
        R"({"jsonrpc":"2.0","id":"req-1","method":"tools/call","params":{"name":"echo","arguments":{"prompt":"again"}}})",
        "call string id");
    expect_result(call_str, "call string id");
    CHECK(call_str["id"] == "req-1", "the string id must be echoed", "call string id");
    CHECK(call_str["result"]["content"][0]["text"] == "again",
          "the second call must dispatch its own arguments", "call string id");

    // A tool with no declared properties dispatches with arguments absent.
    const nlohmann::json call_noargs = send(
        server,
        R"({"jsonrpc":"2.0","id":13,"method":"tools/call","params":{"name":"noargs"}})",
        "call noargs");
    expect_result(call_noargs, "call noargs");
    CHECK(call_noargs["result"]["content"][0]["text"] == "noargs-ok",
          "absent arguments must dispatch as an empty object", "call noargs");

    // Documented handler exceptions -> isError tool results with the text.
    const nlohmann::json invalid = send(
        server,
        R"({"jsonrpc":"2.0","id":14,"method":"tools/call","params":{"name":"throws-invalid"}})",
        "handler invalid_argument");
    expect_result(invalid, "handler invalid_argument");
    CHECK(invalid["result"]["isError"] == true,
          "std::invalid_argument must produce an isError tool result",
          "handler invalid_argument");
    CHECK(invalid["result"]["content"][0]["text"] == "boom-invalid",
          "the isError text must carry the exception message",
          "handler invalid_argument");

    const nlohmann::json runtime = send(
        server,
        R"({"jsonrpc":"2.0","id":15,"method":"tools/call","params":{"name":"throws-runtime"}})",
        "handler runtime_error");
    expect_result(runtime, "handler runtime_error");
    CHECK(runtime["result"]["isError"] == true &&
              runtime["result"]["content"][0]["text"] == "boom-runtime",
          "std::runtime_error must produce an isError tool result with the text",
          "handler runtime_error");

    const nlohmann::json logic = send(
        server,
        R"({"jsonrpc":"2.0","id":16,"method":"tools/call","params":{"name":"throws-logic"}})",
        "handler logic_error");
    expect_result(logic, "handler logic_error");
    CHECK(logic["result"]["isError"] == true &&
              logic["result"]["content"][0]["text"] == "boom-logic",
          "std::logic_error must produce an isError tool result with the text",
          "handler logic_error");

    // An undocumented exception type -> -32603 Internal error.
    const nlohmann::json unexpected = send(
        server,
        R"({"jsonrpc":"2.0","id":17,"method":"tools/call","params":{"name":"throws-unexpected"}})",
        "handler unexpected exception");
    expect_error(unexpected, mcp::kInternalError, "Internal error",
                 "handler unexpected exception");
    CHECK(unexpected["id"] == 17, "the id must be echoed on internal errors",
          "handler unexpected exception");
}

// -----------------------------------------------------------------------------------
// (d) tools/call: dispatch-layer validation (-32602) and unknown tool (-32601)
// -----------------------------------------------------------------------------------

void run_tools_call_validation() {
    mcp::McpServer server = make_server();

    // Unknown tool name -> -32601 Method not found.
    const nlohmann::json unknown_tool = send(
        server,
        R"({"jsonrpc":"2.0","id":20,"method":"tools/call","params":{"name":"nope","arguments":{}}})",
        "unknown tool");
    expect_error(unknown_tool, mcp::kMethodNotFound, "Method not found", "unknown tool");

    // name missing -> -32602.
    const nlohmann::json name_missing = send(
        server,
        R"({"jsonrpc":"2.0","id":21,"method":"tools/call","params":{"arguments":{}}})",
        "name missing");
    expect_error(name_missing, mcp::kInvalidParams, "Invalid params", "name missing");

    // name not a string -> -32602.
    const nlohmann::json name_wrong_type = send(
        server,
        R"({"jsonrpc":"2.0","id":22,"method":"tools/call","params":{"name":42,"arguments":{}}})",
        "name non-string");
    expect_error(name_wrong_type, mcp::kInvalidParams, "Invalid params",
                 "name non-string");

    // params non-object (array) -> -32602.
    const nlohmann::json params_array = send(
        server,
        R"({"jsonrpc":"2.0","id":23,"method":"tools/call","params":[]})",
        "params array");
    expect_error(params_array, mcp::kInvalidParams, "Invalid params", "params array");

    // params absent entirely -> -32602 (no name to dispatch on).
    const nlohmann::json params_absent = send(
        server, R"({"jsonrpc":"2.0","id":24,"method":"tools/call"})",
        "params absent");
    expect_error(params_absent, mcp::kInvalidParams, "Invalid params", "params absent");

    // arguments non-object -> -32602.
    const nlohmann::json arguments_string = send(
        server,
        R"({"jsonrpc":"2.0","id":25,"method":"tools/call","params":{"name":"echo","arguments":"x"}})",
        "arguments string");
    expect_error(arguments_string, mcp::kInvalidParams, "Invalid params",
                 "arguments string");

    // Missing required prompt -> -32602 (dispatch, schema-required).
    const nlohmann::json required_missing = send(
        server,
        R"({"jsonrpc":"2.0","id":26,"method":"tools/call","params":{"name":"echo","arguments":{}}})",
        "required missing");
    expect_error(required_missing, mcp::kInvalidParams, "Invalid params",
                 "required missing");

    // Wrong-typed prompt (integer where string required) -> -32602 (dispatch).
    const nlohmann::json prompt_wrong_type = send(
        server,
        R"({"jsonrpc":"2.0","id":27,"method":"tools/call","params":{"name":"echo","arguments":{"prompt":42}}})",
        "prompt wrong type");
    expect_error(prompt_wrong_type, mcp::kInvalidParams, "Invalid params",
                 "prompt wrong type");

    // Wrong-typed budget (string where integer required) -> -32602 (dispatch).
    const nlohmann::json budget_wrong_type = send(
        server,
        R"({"jsonrpc":"2.0","id":28,"method":"tools/call","params":{"name":"echo","arguments":{"prompt":"p","budget":"lots"}}})",
        "budget wrong type");
    expect_error(budget_wrong_type, mcp::kInvalidParams, "Invalid params",
                 "budget wrong type");

    // A fractional number is not an integer in the JSON-Schema subset -> -32602.
    const nlohmann::json budget_fractional = send(
        server,
        R"({"jsonrpc":"2.0","id":29,"method":"tools/call","params":{"name":"echo","arguments":{"prompt":"p","budget":3.5}}})",
        "budget fractional");
    expect_error(budget_fractional, mcp::kInvalidParams, "Invalid params",
                 "budget fractional");

    // Extra unknown properties are ignored (documented): a valid call still runs.
    const nlohmann::json extra_ignored = send(
        server,
        R"({"jsonrpc":"2.0","id":30,"method":"tools/call","params":{"name":"echo","arguments":{"prompt":"p","foo":1,"bar":"x"}}})",
        "extra properties");
    expect_result(extra_ignored, "extra properties");
    CHECK(extra_ignored["result"]["content"][0]["text"] == "p",
          "unknown extra arguments must be ignored", "extra properties");
}

// -----------------------------------------------------------------------------------
// (e) method dispatch: unknown methods, malformed requests, notifications
// -----------------------------------------------------------------------------------

void run_method_dispatch() {
    mcp::McpServer server = make_server();

    // Unknown method with id -> -32601 Method not found.
    const nlohmann::json unknown_method = send(
        server,
        R"({"jsonrpc":"2.0","id":31,"method":"bogus/method","params":{}})",
        "unknown method");
    expect_error(unknown_method, mcp::kMethodNotFound, "Method not found",
                 "unknown method");
    CHECK(unknown_method["id"] == 31, "the id must be echoed on -32601",
          "unknown method");

    // notifications/initialized sent as a REQUEST (with id) -> -32601.
    const nlohmann::json initialized_as_request = send(
        server,
        R"({"jsonrpc":"2.0","id":32,"method":"notifications/initialized"})",
        "initialized with id");
    expect_error(initialized_as_request, mcp::kMethodNotFound, "Method not found",
                 "initialized with id");

    // Id-less KNOWN method (ping as a notification) -> no response.
    send_expect_silence(server, R"({"jsonrpc":"2.0","method":"ping"})",
                        "ping notification");

    // Id-less UNKNOWN method -> no response (notifications are never answered).
    send_expect_silence(server, R"({"jsonrpc":"2.0","method":"bogus/method"})",
                        "unknown method notification");
}

// -----------------------------------------------------------------------------------
// (f) guard-clause order: the -32600 / -32700 family with id null
// -----------------------------------------------------------------------------------

void run_guard_clauses() {
    mcp::McpServer server = make_server();

    // Missing method -> -32600 (id null), even with a present id.
    const nlohmann::json no_method = send(
        server, R"({"jsonrpc":"2.0","id":1})", "missing method");
    expect_error(no_method, mcp::kInvalidRequest, "Invalid Request", "missing method");
    CHECK(no_method["id"].is_null(),
          "guard-clause errors must carry id null", "missing method");

    // Non-string method -> -32600 (id null).
    const nlohmann::json non_string_method = send(
        server, R"({"jsonrpc":"2.0","id":2,"method":42})", "non-string method");
    expect_error(non_string_method, mcp::kInvalidRequest, "Invalid Request",
                 "non-string method");
    CHECK(non_string_method["id"].is_null(),
          "guard-clause errors must carry id null", "non-string method");

    // Malformed JSON -> -32700 (id null).
    const nlohmann::json malformed = send(server, R"({"jsonrpc":"2.0",)", "malformed");
    expect_error(malformed, mcp::kParseError, "Parse error", "malformed");
    CHECK(malformed["id"].is_null(), "parse errors must carry id null", "malformed");

    // Non-object JSON -> -32600 (id null).
    const nlohmann::json non_object = send(server, "[1, 2, 3]", "non-object");
    expect_error(non_object, mcp::kInvalidRequest, "Invalid Request", "non-object");
    CHECK(non_object["id"].is_null(), "non-object must carry id null", "non-object");

    // jsonrpc "1.0" -> -32600 (id null).
    const nlohmann::json wrong_version = send(
        server, R"({"jsonrpc":"1.0","id":3,"method":"ping"})", "jsonrpc 1.0");
    expect_error(wrong_version, mcp::kInvalidRequest, "Invalid Request",
                 "jsonrpc 1.0");
    CHECK(wrong_version["id"].is_null(),
          "wrong jsonrpc must carry id null", "jsonrpc 1.0");

    // Missing jsonrpc member -> -32600.
    const nlohmann::json no_jsonrpc = send(
        server, R"({"id":3,"method":"ping"})", "missing jsonrpc");
    expect_error(no_jsonrpc, mcp::kInvalidRequest, "Invalid Request", "missing jsonrpc");

    // An empty line is a parse error with id null (serve_stdio skips empty lines;
    // direct callers see the error).
    const nlohmann::json empty_line = send(server, "", "empty line");
    expect_error(empty_line, mcp::kParseError, "Parse error", "empty line");
    CHECK(empty_line["id"].is_null(), "empty line must carry id null", "empty line");
}

// -----------------------------------------------------------------------------------
// (g) duplicate registration fails fast
// -----------------------------------------------------------------------------------

void run_duplicate_registration() {
    mcp::McpServer server = make_server();
    bool threw = false;
    try {
        server.register_tool(
            "echo", "duplicate",
            nlohmann::json({{"type", "object"},
                            {"properties", nlohmann::json::object()}}),
            [](const nlohmann::json&) -> mcp::McpToolResult {
                return mcp::McpToolResult{"", false};
            });
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw,
          "registering a duplicate tool name must throw std::invalid_argument",
          "duplicate registration");
}

// -----------------------------------------------------------------------------------
// (h) serve_stdio transport: CRLF tolerance, blank-line skipping, EOF
// -----------------------------------------------------------------------------------

void run_serve_stdio_round_trip() {
    mcp::McpServer server = make_server();
    std::istringstream input(
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}\r\n"
        "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n"
        "\n"
        "{\"jsonrpc\":\"2.0\",\"id\":\"x\",\"method\":\"ping\"}\n");
    std::ostringstream output;
    mcp::serve_stdio(server, input, output);
    const std::string out = output.str();

    // Exactly the two ping responses, in order; the notification and the blank
    // line produced nothing; EOF terminated the loop.
    std::istringstream lines(out);
    std::string first;
    std::string second;
    std::getline(lines, first);
    std::getline(lines, second);
    std::string trailing;
    CHECK(!std::getline(lines, trailing), "serve_stdio must emit exactly two lines",
          "stdio");
    CHECK(first.find("\"id\":1") != std::string::npos &&
              first.find("\"result\":{}") != std::string::npos,
          "first response must be the ping result for id 1", "stdio");
    CHECK(second.find("\"id\":\"x\"") != std::string::npos &&
              second.find("\"result\":{}") != std::string::npos,
          "second response must be the ping result for the string id", "stdio");
    CHECK(first.find('\r') == std::string::npos &&
              second.find('\r') == std::string::npos,
          "CRLF input must not leak '\r' into the responses", "stdio");
}

}  // namespace

int main() {
    run_initialize_handshake();
    run_notifications_and_builtins();
    run_tools_call_success_and_exceptions();
    run_tools_call_validation();
    run_method_dispatch();
    run_guard_clauses();
    run_duplicate_registration();
    run_serve_stdio_round_trip();

    if (g_failures == 0) {
        std::printf("tree-rag-mcp-test: ALL CHECKS PASSED\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "tree-rag-mcp-test: %d CHECK(S) FAILED\n", g_failures);
    return EXIT_FAILURE;
}
