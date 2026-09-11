# Engine tests. Four suites, same zero-dependency CHECK harness as the
# other test dirs — the C++ engine seams of apps/server/native compiled DIRECTLY
# into the tests (the same documented deviation as the old tests/mcp suites:
# the app seam code is the app code worth testing, ADR-0007 Consequence 3),
# except the C-ABI suite, which links the BUILT shared library so it drives the
# exact artifact bun:ffi dlopens:
#
#  * setr_engine_ops_test (tools_test.cpp) — the seven engine ops
#    (op_retrieve/op_trigger_maintain/op_insert/op_build/op_stats/op_reset/
#    op_setr_switch), driven DIRECTLY on the fixture members (no JSON-RPC
#    envelope — the protocol surface moved to the bun tests in apps/server).
#    Keeps every semantic assertion of the old tools_test.cpp byte-identical:
#    acks, isError texts, arena invariants, guard order, reset/switch
#    atomicity, stats/describe formats. Compiles engine_ops.cpp +
#    maintenance_worker.cpp + the test.
#
#  * setr_engine_worker_test (maintenance_worker_test.cpp) — the in-process
#    async maintenance worker, exercised for real. Compiles the worker seam
#    source directly; nlohmann-json comes transitively via setr_maintain.
#
#  * setr_engine_config_test (config_test.cpp) — the startup config loader
#    seam (load_config_file + apply_cli_overrides). config.cpp includes
#    nlohmann directly, so the lib is linked explicitly (setr_mcp — its former
#    transitive source — is gone).
#
#  * setr_engine_api_test (engine_api_test.cpp) — the extern-C boundary
#    (setr_engine_{create,call,destroy,free}) against the linked `setr_engine`
#    shared library, covering create/call error shapes, buffer ownership
#    (setr_engine_free), destroy idempotence and the asset-path resolution
#    precedence. Asset-gated: exits 77 (SKIP_RETURN_CODE) when model.onnx is
#    absent, after the asset-independent checks have run.
# Dependencies (nlohmann_json, Threads) come from the shared module — never
# re-declared here.
include(${CMAKE_SOURCE_DIR}/cmake/setr_deps.cmake)

add_executable(setr_engine_ops_test tools_test.cpp
               ../../apps/server/native/engine_ops.cpp
               ../../apps/server/native/maintenance_worker.cpp)
target_include_directories(setr_engine_ops_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../apps/server/native)
target_link_libraries(setr_engine_ops_test PRIVATE
    setr_core setr_maintain setr_store Threads::Threads PkgConfig::NLOHMANN_JSON)
set_target_properties(setr_engine_ops_test PROPERTIES OUTPUT_NAME "setr-engine-ops-test")
setr_configure_target(setr_engine_ops_test)
setr_add_test(setr_engine_ops_test)

# Threads::Threads is provided by cmake/setr_deps.cmake (included above).
add_executable(setr_engine_worker_test maintenance_worker_test.cpp
               ../../apps/server/native/maintenance_worker.cpp)
target_include_directories(setr_engine_worker_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../apps/server/native)
target_link_libraries(setr_engine_worker_test PRIVATE
    setr_maintain setr_store Threads::Threads)
set_target_properties(setr_engine_worker_test PROPERTIES
    OUTPUT_NAME "setr-engine-worker-test")
setr_configure_target(setr_engine_worker_test)
setr_add_test(setr_engine_worker_test)

add_executable(setr_engine_config_test config_test.cpp ../../apps/server/native/config.cpp)
target_include_directories(setr_engine_config_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../apps/server/native)
target_link_libraries(setr_engine_config_test PRIVATE
    setr_core PkgConfig::NLOHMANN_JSON)
set_target_properties(setr_engine_config_test PROPERTIES OUTPUT_NAME "setr-engine-config-test")
setr_configure_target(setr_engine_config_test)
setr_add_test(setr_engine_config_test)

# The C ABI: links the BUILT setr_engine shared library (the artifact bun loads)
# rather than recompiling the seam sources, so the test covers the exact symbols
# and ownership contract the FFI host sees. setr_embed supplies the asset-path
# resolvers the precedence checks assert on.
add_executable(setr_engine_api_test engine_api_test.cpp)
target_include_directories(setr_engine_api_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../apps/server/native)
target_link_libraries(setr_engine_api_test PRIVATE
    setr_engine setr_embed setr_store PkgConfig::NLOHMANN_JSON)
set_target_properties(setr_engine_api_test PROPERTIES OUTPUT_NAME "setr-engine-api-test")
setr_configure_target(setr_engine_api_test)
setr_add_test(setr_engine_api_test)
set_tests_properties(setr_engine_api_test PROPERTIES SKIP_RETURN_CODE 77)
