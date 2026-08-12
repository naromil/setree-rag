#pragma once

#include <functional>
#include <istream>
#include <ostream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

namespace tree_rag::mcp {

// JSON-RPC 2.0 error codes (spec §5.1) — the only codes this server emits.
// Every error object carries the pinned standard message text for its code
// ("Parse error", "Invalid Request", "Method not found", "Invalid params",
// "Internal error"); the texts are never paraphrased.
inline constexpr int kParseError = -32700;        // malformed JSON, or an empty line
inline constexpr int kInvalidRequest = -32600;    // not an object / wrong jsonrpc / no method
inline constexpr int kMethodNotFound = -32601;    // unknown method or unknown tool name
inline constexpr int kInvalidParams = -32602;     // params shape or schema-type violations
inline constexpr int kInternalError = -32603;     // a handler threw outside the allowlist

// Identity the server announces in the `initialize` result's serverInfo.
struct McpServerInfo {
    std::string name;
    std::string version;
};

// The single success payload of one tool call (MCP tool result): plain text content
// plus the isError flag. `is_error` marks a HANDLER-level failure (a semantic
// rejection like an empty prompt, or a documented exception) — the call still
// returns a well-formed result, exactly like the MCP protocol prescribes.
struct McpToolResult {
    std::string text;
    bool is_error{false};
};

// The public description of one registered tool — what `tools/list` advertises.
// The handler itself lives privately inside McpServer (parallel to this vector),
// so `tools()` can expose descriptors without leaking the callables.
struct ToolDescriptor {
    std::string name;
    std::string description;
    nlohmann::json input_schema;
};

// A registered tool's implementation. Receives the VALIDATED `arguments` object:
// the dispatch layer has already checked object-ness, property types, and required
// fields against the registered input_schema (see McpServer::handle_line). The
// handler performs ONLY semantic checks (empty prompt, budget < 1, ...) and returns
// an isError tool result for those; it may also throw the documented exception
// types (std::invalid_argument / std::runtime_error / std::logic_error), which the
// dispatch layer converts to isError tool results.
using McpToolHandler = std::function<McpToolResult(const nlohmann::json& arguments)>;

// A protocol-pure JSON-RPC 2.0 server for the MCP stdio transport (slice B4).
//
// The server knows NOTHING about trees, embedders, stores, or LLMs — tools are
// injected via register_tool as plain std::function handlers, so this library
// depends on nlohmann-json only. The v0 tool surface (retrieve, trigger_maintain,
// insert, build, stats) is registered by the app (`apps/mcp-server`, ADR-0007:
// apps are the only wiring points) and tested against this same seam.
//
// ## Protocol surface
//
// The server speaks EXACTLY one protocol version: "2025-06-18" (the MCP revision
// the v0 tool surface is locked to). On `initialize` it answers ANY string
// protocolVersion with its own supported version, per the spec's negotiation —
// only a missing or non-string protocolVersion is -32602 Invalid params.
// Capabilities are `{"tools": {}}`: the entire v0 surface is tool calls.
//
// Built-in methods:
//   * initialize            — protocolVersion negotiation + serverInfo handshake
//   * notifications/initialized — notification only; as a request -> -32601
//   * ping                  — result {}
//   * tools/list            — the registered tools (single page; cursor ignored,
//                             nextCursor intentionally omitted)
//   * tools/call            — dispatch to a registered handler
//
// ## Argument validation (SINGLE-OWNER, per the locked design)
//
// The DISPATCH layer validates `params` shape, `name` presence/type, and the
// `arguments` object against the registered input_schema (object-ness, property
// types, required fields present) -> -32602 on violation. Range checks are NOT
// performed (`minimum` is advisory). Unknown extra properties are ignored.
// The HANDLER performs semantic checks only (empty prompt, budget < 1) and
// reports them as isError tool results.
//
// ## Handler exceptions (the allowlist)
//
// std::invalid_argument, std::runtime_error, and std::logic_error (assemble_context's
// documented corrupt-cut error) become isError tool results carrying the exception
// text; ANY other exception becomes -32603 Internal error.
//
// ## Error-object id
//
// Guard-clause failures (parse error / invalid request: empty line, unparseable
// JSON, non-object, wrong jsonrpc, missing/non-string method) carry id null per
// JSON-RPC 2.0 §5.1; dispatch failures echo the request id (string or number).
class McpServer {
   public:
    // Announces `info` as the server's identity; the supported protocol version is
    // always exactly "2025-06-18".
    explicit McpServer(McpServerInfo info);

    // Registers a tool for tools/list and tools/call. Registration order is the
    // tools/list order. Throws std::invalid_argument on a duplicate tool name
    // (fail fast — two handlers for one name would make dispatch ambiguous).
    void register_tool(std::string name, std::string description,
                       nlohmann::json input_schema, McpToolHandler handler);

    // Processes ONE newline-delimited protocol message and returns the response
    // line, or nullopt for notifications/ignored messages (a message without an
    // `id` is a notification and is NEVER answered, even for unknown methods).
    //
    // Guard-clause order (JSON-RPC 2.0 §5.1, each failure -> the pinned error):
    //   empty line          -> -32700 (id null)
    //   unparseable JSON    -> -32700 (id null)
    //   non-object          -> -32600 (id null)
    //   jsonrpc != "2.0"    -> -32600 (id null)
    //   method missing/non-string -> -32600 (id null)
    //   no id               -> notification: return nullopt
    //   then dispatch (initialize / notifications/initialized / ping /
    //     tools/list / tools/call / unknown method with id -> -32601)
    std::optional<std::string> handle_line(std::string_view line);

    // The registered tool descriptors, in registration order (tools/list order).
    const std::vector<ToolDescriptor>& tools() const { return tools_; }

   private:
    std::optional<std::string> handle_initialize(const nlohmann::json& request,
                                                 const nlohmann::json& id) const;
    std::optional<std::string> handle_tools_list(const nlohmann::json& id) const;
    std::optional<std::string> handle_tools_call(const nlohmann::json& request,
                                                 const nlohmann::json& id) const;
    std::optional<std::size_t> find_tool(const std::string& name) const;

    McpServerInfo info_;
    std::vector<ToolDescriptor> tools_;     // descriptors, in registration order
    std::vector<McpToolHandler> handlers_;  // handlers, parallel to tools_
};

// Serves `server` over a newline-delimited stdio transport until EOF: reads each
// line from `in`, tolerates CRLF (a trailing '\r' is stripped), SKIPS empty lines
// (a direct handle_line("") caller gets the -32700 parse error; the transport
// treats blank lines as noise), feeds the rest to handle_line, and writes every
// response line to `out` followed by '\n' and a flush. Returns on EOF.
void serve_stdio(McpServer& server, std::istream& in, std::ostream& out);

}  // namespace tree_rag::mcp
