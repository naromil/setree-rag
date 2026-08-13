# setr_mcp — the protocol-pure MCP layer (slice B4): JSON-RPC 2.0 over stdio,
# newline-delimited messages. Depends on nlohmann-json ONLY — NOT core/maintain/store:
# the lib is protocol-only, and tool registration happens app-side (ADR-0007: apps are
# the only wiring points), so the v0 tool surface is injected as std::function handlers
# by the caller. This keeps the online invariant linker-enforced here too: a consumer
# of setr_mcp alone cannot accidentally pull in the LLM/HNSW/Leiden machinery.
find_package(PkgConfig REQUIRED)
pkg_check_modules(NLOHMANN_JSON REQUIRED IMPORTED_TARGET nlohmann_json)

add_library(setr_mcp STATIC
    src/mcp_server.cpp
)

target_include_directories(setr_mcp PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(setr_mcp PUBLIC
    PkgConfig::NLOHMANN_JSON
)

setr_configure_target(setr_mcp)
