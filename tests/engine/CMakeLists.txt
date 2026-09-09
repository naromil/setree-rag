# Engine tests. Three suites, same zero-dependency CHECK harness as the
# other test dirs — the C++ engine seams of apps/server/native compiled DIRECTLY
# into the tests (the same documented deviation as the old tests/mcp suites:
# the app seam code is the app code worth testing, ADR-0007 Consequence 3):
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
find_package(PkgConfig REQUIRED)
pkg_check_modules(NLOHMANN_JSON REQUIRED IMPORTED_TARGET nlohmann_json)

add_executable(setr_engine_ops_test tools_test.cpp
               ../../apps/server/native/engine_ops.cpp
               ../../apps/server/native/maintenance_worker.cpp)
target_include_directories(setr_engine_ops_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../apps/server/native)
target_link_libraries(setr_engine_ops_test PRIVATE
    setr_core setr_maintain setr_store Threads::Threads PkgConfig::NLOHMANN_JSON)
set_target_properties(setr_engine_ops_test PROPERTIES OUTPUT_NAME "setr-engine-ops-test")
setr_configure_target(setr_engine_ops_test)
add_test(NAME setr_engine_ops_test COMMAND setr_engine_ops_test)

find_package(Threads REQUIRED)
add_executable(setr_engine_worker_test maintenance_worker_test.cpp
               ../../apps/server/native/maintenance_worker.cpp)
target_include_directories(setr_engine_worker_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../apps/server/native)
target_link_libraries(setr_engine_worker_test PRIVATE
    setr_maintain setr_store Threads::Threads)
set_target_properties(setr_engine_worker_test PROPERTIES
    OUTPUT_NAME "setr-engine-worker-test")
setr_configure_target(setr_engine_worker_test)
add_test(NAME setr_engine_worker_test COMMAND setr_engine_worker_test)

add_executable(setr_engine_config_test config_test.cpp ../../apps/server/native/config.cpp)
target_include_directories(setr_engine_config_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../apps/server/native)
target_link_libraries(setr_engine_config_test PRIVATE
    setr_core PkgConfig::NLOHMANN_JSON)
set_target_properties(setr_engine_config_test PROPERTIES OUTPUT_NAME "setr-engine-config-test")
setr_configure_target(setr_engine_config_test)
add_test(NAME setr_engine_config_test COMMAND setr_engine_config_test)
