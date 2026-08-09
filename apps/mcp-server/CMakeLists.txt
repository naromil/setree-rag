# tree-rag-mcp-server — the MCP wiring app (B4/B6 tool surface extended to five
# tools). Binds the concrete embedder, store, and optional LLM to the
# protocol-pure tree_rag_mcp lib via register_default_tools (the one seam
# app-side, ADR-0007: apps are the only wiring points). Speaks JSON-RPC 2.0 over
# stdio; exposes the locked v0 tools retrieve, trigger_maintain, insert, build,
# stats. config.cpp is the startup config loader (slice B6, ADR-0007 Decision 6):
# strict JSON schema for the static calibration placeholders + the retrieve
# default budget, CLI > file > defaults precedence.
add_executable(tree_rag_mcp_server
    main.cpp
    mcp_server_tools.cpp
    config.cpp
)

target_link_libraries(tree_rag_mcp_server PRIVATE
    tree_rag_mcp
    tree_rag_core
    tree_rag_embed
    tree_rag_store
    tree_rag_maintain
)

# Hyphen in binary name, underscore in CMake target name (mirrors the playground).
set_target_properties(tree_rag_mcp_server PROPERTIES OUTPUT_NAME "tree-rag-mcp-server")

# The version announced in the initialize handshake's serverInfo.
target_compile_definitions(tree_rag_mcp_server PRIVATE TREE_RAG_VERSION="${tree_rag_VERSION}")

tree_rag_configure_target(tree_rag_mcp_server)
