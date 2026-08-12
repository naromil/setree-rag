# Core unit/regression tests — a zero-dependency assert-based harness (Major #2).
# No third-party framework is vendored; each regression case is a real programmatic
# check via asserts inside `core/main.cpp`. Registered with ctest via `add_test`.
add_executable(tree_rag_core_test core/main.cpp)

target_link_libraries(tree_rag_core_test PRIVATE tree_rag_core)

# Hyphen in binary name, underscore in CMake target name (mirrors the playground).
set_target_properties(tree_rag_core_test PROPERTIES OUTPUT_NAME "tree-rag-core-test")

tree_rag_configure_target(tree_rag_core_test)

add_test(NAME tree_rag_core_test COMMAND tree_rag_core_test)

# Embed tests (slice 3): WordPiece tokenizer golden tests + gated OnnxEmbedder smoke.
add_subdirectory(embed)

# Store tests (slice 2): SQLite-backed SqliteTreeStore round-trips on a temp file.
add_subdirectory(store)

# Maintain tests (slice 4a): TargetLLM interface + OpenAI-compatible REST client
# against an in-process TCP mock server.
add_subdirectory(maintain)

# MCP tests (slice B4): JSON-RPC 2.0 protocol behavior (protocol_test.cpp) + the
# v0 tool-surface seam (tools_test.cpp, compiling the app's register_default_tools
# directly into the test — ADR-0007 keeps tool wiring app-side).
add_subdirectory(mcp)

# Inspect tests: the tree-dump seam (inspect.cpp) compiled directly into the test,
# mirroring the mcp tools/config seam pattern.
add_subdirectory(inspect)
