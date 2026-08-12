#include "tree_rag/mcp/mcp_server.hpp"

#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace tree_rag::mcp {
namespace {

// The single protocol version this server speaks (MCP 2025-06-18 revision). The
// supported set is EXACTLY this one version: initialize negotiation echoes the
// client's requested version only when it equals this string.
constexpr const char* kSupportedProtocolVersion = "2025-06-18";

// Pinned JSON-RPC 2.0 error message texts (spec §5.1). These exact strings are
// asserted by the protocol tests — they are contract, never paraphrased.
constexpr const char* kParseErrorMessage = "Parse error";
constexpr const char* kInvalidRequestMessage = "Invalid Request";
constexpr const char* kMethodNotFoundMessage = "Method not found";
constexpr const char* kInvalidParamsMessage = "Invalid params";
constexpr const char* kInternalErrorMessage = "Internal error";

std::string error_line(int code, const char* message, const nlohmann::json& id) {
    return nlohmann::json({{"jsonrpc", "2.0"},
                           {"error", {{"code", code}, {"message", message}}},
                           {"id", id}})
        .dump();
}

std::string result_line(nlohmann::json result, const nlohmann::json& id) {
    return nlohmann::json({{"jsonrpc", "2.0"},
                           {"result", std::move(result)},
                           {"id", id}})
        .dump();
}

nlohmann::json tool_result_payload(const McpToolResult& result) {
    nlohmann::json payload;
    payload["content"] = nlohmann::json::array();
    payload["content"].push_back({{"type", "text"}, {"text", result.text}});
    if (result.is_error) {
        payload["isError"] = true;
    }
    return payload;
}

// The JSON-Schema-subset type check performed at the dispatch boundary
// (Parse-Don't-Validate, Law 2): `arguments` must be an object whose present
// properties match the registered input_schema types and whose required fields
// are all present. NO range checks happen here — `minimum` is advisory, and the
// handler owns the semantic checks (empty prompt, budget < 1). Unknown extra
// properties are ignored (documented in the header).
bool matches_schema_type(const nlohmann::json& value, const nlohmann::json& property) {
    const auto type = property.find("type");
    if (type == property.end() || !type->is_string()) {
        return true;  // a schema without a type constraint never rejects
    }
    const std::string type_name = type->get<std::string>();
    if (type_name == "string") {
        return value.is_string();
    }
    if (type_name == "integer") {
        return value.is_number_integer();
    }
    if (type_name == "number") {
        return value.is_number();
    }
    if (type_name == "boolean") {
        return value.is_boolean();
    }
    if (type_name == "object") {
        return value.is_object();
    }
    if (type_name == "array") {
        return value.is_array();
    }
    return true;  // an unknown schema type imposes no constraint
}

bool validate_arguments(const nlohmann::json& arguments, const nlohmann::json& schema) {
    if (!arguments.is_object()) {
        return false;
    }
    const auto required = schema.find("required");
    if (required != schema.end() && required->is_array()) {
        for (const auto& name : *required) {
            if (!name.is_string() || !arguments.contains(name.get<std::string>())) {
                return false;
            }
        }
    }
    const auto properties = schema.find("properties");
    if (properties == schema.end() || !properties->is_object()) {
        return true;  // no declared properties: nothing to type-check
    }
    for (auto it = arguments.begin(); it != arguments.end(); ++it) {
        const auto property = properties->find(it.key());
        if (property == properties->end()) {
            continue;  // unknown extra properties are ignored
        }
        if (!matches_schema_type(it.value(), *property)) {
            return false;
        }
    }
    return true;
}

}  // namespace

McpServer::McpServer(McpServerInfo info) : info_(std::move(info)) {}

void McpServer::register_tool(std::string name, std::string description,
                              nlohmann::json input_schema, McpToolHandler handler) {
    for (const ToolDescriptor& tool : tools_) {
        if (tool.name == name) {
            throw std::invalid_argument("McpServer::register_tool: duplicate tool name \"" +
                                        name + "\"");
        }
    }
    tools_.push_back(
        ToolDescriptor{name, std::move(description), std::move(input_schema)});
    handlers_.push_back(std::move(handler));
}

std::optional<std::string> McpServer::handle_line(std::string_view line) {
    // Guard clauses in strict JSON-RPC 2.0 §5.1 order. Every early exit carries the
    // pinned message text and a null id: before the guard chain completes, the
    // request's id cannot be trusted.
    if (line.empty()) {
        return error_line(kParseError, kParseErrorMessage, nullptr);
    }

    nlohmann::json request;
    try {
        request = nlohmann::json::parse(line.begin(), line.end());
    } catch (const nlohmann::json::parse_error&) {
        return error_line(kParseError, kParseErrorMessage, nullptr);
    }

    if (!request.is_object()) {
        return error_line(kInvalidRequest, kInvalidRequestMessage, nullptr);
    }
    const auto jsonrpc = request.find("jsonrpc");
    if (jsonrpc == request.end() || !jsonrpc->is_string() ||
        jsonrpc->get<std::string>() != "2.0") {
        return error_line(kInvalidRequest, kInvalidRequestMessage, nullptr);
    }
    const auto method = request.find("method");
    if (method == request.end() || !method->is_string()) {
        return error_line(kInvalidRequest, kInvalidRequestMessage, nullptr);
    }
    const auto id = request.find("id");
    if (id == request.end()) {
        return std::nullopt;  // notification: never respond, even for unknown methods
    }
    // JSON-RPC §5.1: an id, when present, MUST be a String, Number, or Null. A
    // non-conforming id (object/array/boolean) cannot be echoed: the request still
    // dispatches, but the response carries id null (the §5.1 fallback for an id
    // the server cannot reflect).
    nlohmann::json request_id = *id;
    if (!request_id.is_string() && !request_id.is_number() && !request_id.is_null()) {
        request_id = nullptr;
    }

    // Dispatch. The request is now trusted enough to echo its id in responses.
    const std::string method_name = method->get<std::string>();
    if (method_name == "initialize") {
        return handle_initialize(request, request_id);
    }
    if (method_name == "notifications/initialized") {
        // A notification method invoked as a request: unknown method.
        return error_line(kMethodNotFound, kMethodNotFoundMessage, request_id);
    }
    if (method_name == "ping") {
        return result_line(nlohmann::json::object(), request_id);
    }
    if (method_name == "tools/list") {
        return handle_tools_list(request_id);
    }
    if (method_name == "tools/call") {
        return handle_tools_call(request, request_id);
    }
    return error_line(kMethodNotFound, kMethodNotFoundMessage, request_id);
}

std::optional<std::string> McpServer::handle_initialize(const nlohmann::json& request,
                                                        const nlohmann::json& id) const {
    // Version negotiation per the MCP spec: the client requests a version; the
    // server responds with the version IT supports. A missing or non-string
    // protocolVersion is an invalid initialize request (-32602); any other
    // requested version is answered with the server's own supported version —
    // the client is expected to switch to it.
    const auto params = request.find("params");
    if (params == request.end() || !params->is_object()) {
        return error_line(kInvalidParams, kInvalidParamsMessage, id);
    }
    const auto requested = params->find("protocolVersion");
    if (requested == params->end() || !requested->is_string()) {
        return error_line(kInvalidParams, kInvalidParamsMessage, id);
    }
    return result_line(
        {{"protocolVersion", kSupportedProtocolVersion},
         {"capabilities", {{"tools", nlohmann::json::object()}}},
         {"serverInfo", {{"name", info_.name}, {"version", info_.version}}}},
        id);
}

std::optional<std::string> McpServer::handle_tools_list(const nlohmann::json& id) const {
    // Single page by design: the cursor (if any) is ignored and nextCursor is
    // intentionally omitted — the v0 tool surface is five tools (retrieve,
    // trigger_maintain, insert, build, stats).
    nlohmann::json tools = nlohmann::json::array();
    for (const ToolDescriptor& tool : tools_) {
        tools.push_back({{"name", tool.name},
                         {"description", tool.description},
                         {"inputSchema", tool.input_schema}});
    }
    return result_line({{"tools", std::move(tools)}}, id);
}

std::optional<std::string> McpServer::handle_tools_call(const nlohmann::json& request,
                                                        const nlohmann::json& id) const {
    // SINGLE-OWNER argument validation: the dispatch layer owns the shape/type
    // checks; the handler owns the semantic checks. Failures here are -32602.
    const auto params = request.find("params");
    if (params == request.end() || !params->is_object()) {
        return error_line(kInvalidParams, kInvalidParamsMessage, id);
    }
    const auto name = params->find("name");
    if (name == params->end() || !name->is_string()) {
        return error_line(kInvalidParams, kInvalidParamsMessage, id);
    }
    const std::optional<std::size_t> index = find_tool(name->get<std::string>());
    if (!index.has_value()) {
        return error_line(kMethodNotFound, kMethodNotFoundMessage, id);
    }

    // An absent `arguments` member means an empty object (a tool with no
    // arguments). Present-but-non-object is rejected by validate_arguments.
    const auto arguments = params->find("arguments");
    const nlohmann::json empty_arguments = nlohmann::json::object();
    const nlohmann::json& args =
        (arguments == params->end()) ? empty_arguments : *arguments;
    if (!validate_arguments(args, tools_[*index].input_schema)) {
        return error_line(kInvalidParams, kInvalidParamsMessage, id);
    }

    // Handler exceptions: the documented allowlist becomes an isError tool result;
    // anything else is a protocol-level internal error.
    try {
        return result_line(tool_result_payload(handlers_[*index](args)), id);
    } catch (const std::invalid_argument& ex) {
        return result_line(tool_result_payload(McpToolResult{ex.what(), true}), id);
    } catch (const std::runtime_error& ex) {
        return result_line(tool_result_payload(McpToolResult{ex.what(), true}), id);
    } catch (const std::logic_error& ex) {
        // Catch-by-type is the deliberate limit of distinguishability: it also
        // admits std::out_of_range/std::length_error to isError — narrower than
        // assemble_context's corrupt-cut intent, but types are all we can
        // distinguish.
        return result_line(tool_result_payload(McpToolResult{ex.what(), true}), id);
    } catch (const std::exception&) {
        return error_line(kInternalError, kInternalErrorMessage, id);
    }
}

std::optional<std::size_t> McpServer::find_tool(const std::string& name) const {
    for (std::size_t i = 0; i < tools_.size(); ++i) {
        if (tools_[i].name == name) {
            return i;
        }
    }
    return std::nullopt;
}

void serve_stdio(McpServer& server, std::istream& in, std::ostream& out) {
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();  // CRLF tolerance: strip the trailing '\r'
        }
        if (line.empty()) {
            continue;  // blank lines are transport noise; handle_line would -32700 them
        }
        const std::optional<std::string> response = server.handle_line(line);
        if (response.has_value()) {
            out << *response << '\n';
            out.flush();
        }
    }
}

}  // namespace tree_rag::mcp
