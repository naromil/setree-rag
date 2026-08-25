# MCP tests (slice B4, B6). Three suites, same zero-dependency CHECK harness as the
# other test dirs:
#
#  * setr_mcp_test (protocol_test.cpp) — the JSON-RPC 2.0 wire behavior, driven
#    by calling McpServer::handle_line directly with raw JSON strings (no subprocess,
#    no network). Covers the guard-clause order, built-ins (initialize negotiation,
#    ping, tools/list, tools/call), notification silence, the single-owner argument
#    validation split, the handler-exception allowlist, pinned error texts, and the
#    serve_stdio transport loop (CRLF tolerance, blank-line skipping, EOF).
#
#  * setr_mcp_tools_test (tools_test.cpp) — the v0 tool surface
#    (register_default_tools), driven through full JSON-RPC round-trips against fake
#    doubles (zero-vector embedder, scripted TargetLLM, temp-file SqliteTreeStore).
#    Deliberate deviation from the other test dirs: no existing test compiles a
#    ../apps source, but ADR-0007 consequence 3 keeps tool wiring app-side, so the
#    seam source is compiled DIRECTLY into this test rather than duplicated in-tree
#    (the seam is the one app code worth testing). No ONNX at build or use level (the
#    fake embedder); libcurl links transitively via setr_maintain PUBLIC.
add_executable(setr_mcp_test protocol_test.cpp)
target_link_libraries(setr_mcp_test PRIVATE setr_mcp)
set_target_properties(setr_mcp_test PROPERTIES OUTPUT_NAME "setr-mcp-test")
setr_configure_target(setr_mcp_test)
add_test(NAME setr_mcp_test COMMAND setr_mcp_test)

add_executable(setr_mcp_tools_test tools_test.cpp ../../apps/mcp-server/mcp_server_tools.cpp
               ../../apps/mcp-server/maintenance_worker.cpp)
target_include_directories(setr_mcp_tools_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../apps/mcp-server)
target_link_libraries(setr_mcp_tools_test PRIVATE
    setr_mcp setr_core setr_maintain setr_store)
set_target_properties(setr_mcp_tools_test PROPERTIES OUTPUT_NAME "setr-mcp-tools-test")
setr_configure_target(setr_mcp_tools_test)
add_test(NAME setr_mcp_tools_test COMMAND setr_mcp_tools_test)

#  * setr_mcp_maintenance_worker_test (maintenance_worker_test.cpp) — the in-process
#    async maintenance worker (host wiring, phase 4). Same documented deviation as
#    the tools test: the app seam source (maintenance_worker.cpp) is compiled
#    DIRECTLY into this test so the worker is exercised for real. The worker uses
#    std::thread (the stop-terminates-the-loop group) -> Threads. setr_maintain +
#    setr_store for the mutation/pass/persistence path.
find_package(Threads REQUIRED)
add_executable(setr_mcp_maintenance_worker_test maintenance_worker_test.cpp
               ../../apps/mcp-server/maintenance_worker.cpp)
target_include_directories(setr_mcp_maintenance_worker_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../apps/mcp-server)
target_link_libraries(setr_mcp_maintenance_worker_test PRIVATE
    setr_maintain setr_store Threads::Threads)
set_target_properties(setr_mcp_maintenance_worker_test PROPERTIES
    OUTPUT_NAME "setr-mcp-maintenance-worker-test")
setr_configure_target(setr_mcp_maintenance_worker_test)
add_test(NAME setr_mcp_maintenance_worker_test COMMAND setr_mcp_maintenance_worker_test)

#  * setr_mcp_config_test (config_test.cpp) — the startup config loader seam
#    (slice B6): load_config_file's fail-fast strict schema (unknown keys, wrong
#    types, non-finite floats, budget range) and the CLI > file > defaults merge
#    (apply_cli_overrides). Same documented deviation as the tools test: the app
#    seam source (config.cpp) is compiled DIRECTLY into this test rather than
#    duplicated in-tree. nlohmann-json comes in transitively via setr_mcp.
add_executable(setr_mcp_config_test config_test.cpp ../../apps/mcp-server/config.cpp)
target_include_directories(setr_mcp_config_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../apps/mcp-server)
target_link_libraries(setr_mcp_config_test PRIVATE setr_mcp setr_core)
set_target_properties(setr_mcp_config_test PROPERTIES OUTPUT_NAME "setr-mcp-config-test")
setr_configure_target(setr_mcp_config_test)
add_test(NAME setr_mcp_config_test COMMAND setr_mcp_config_test)
