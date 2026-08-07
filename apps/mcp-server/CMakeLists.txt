# tree-rag-mcp-server — the MCP wiring app (slice B4). Binds the concrete embedder,
# store, and optional LLM to the protocol-pure tree_rag_mcp lib via
# register_default_tools (the one seam app-side, ADR-0007: apps are the only wiring
# points). Speaks JSON-RPC 2.0 over stdio; exposes the locked v0 tools retrieve +
# trigger_maintain.
add_executable(tree_rag_mcp_server
    main.cpp
    mcp_server_tools.cpp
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
