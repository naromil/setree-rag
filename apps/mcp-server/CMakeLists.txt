# setr-mcp-server — the MCP wiring app (B4/B6 tool surface extended to five
# tools). Binds the concrete embedder, store, and optional LLM to the
# protocol-pure setr_mcp lib via register_default_tools (the one seam
# app-side, ADR-0007: apps are the only wiring points). Speaks JSON-RPC 2.0 over
# stdio; exposes the locked v0 tools retrieve, trigger_maintain, insert, build,
# stats. config.cpp is the startup config loader (slice B6, ADR-0007 Decision 6):
# strict JSON schema for the static calibration placeholders + the retrieve
# default budget, CLI > file > defaults precedence.
find_package(Threads REQUIRED)
add_executable(setr_mcp_server
    main.cpp
    mcp_server_tools.cpp
    config.cpp
    maintenance_worker.cpp
)

target_link_libraries(setr_mcp_server PRIVATE
    setr_mcp
    setr_core
    setr_embed
    setr_store
    setr_maintain
    Threads::Threads
)

# Hyphen in binary name, underscore in CMake target name (mirrors the playground).
set_target_properties(setr_mcp_server PROPERTIES OUTPUT_NAME "setr-mcp-server")

# The version announced in the initialize handshake's serverInfo.
target_compile_definitions(setr_mcp_server PRIVATE SETR_VERSION="${setr_VERSION}")

setr_configure_target(setr_mcp_server)
