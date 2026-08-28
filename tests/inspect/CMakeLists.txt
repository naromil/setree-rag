# Inspect tests: the tree-dump seam (inspect.cpp) compiled DIRECTLY into the test,
# same documented deviation as tests/mcp (the seam is the one app code worth
# testing). nlohmann-json comes in via PkgConfig, matching the app's own links.
# Note: sqlite_tree_store.hpp publicly includes maintain/hierarchy_state.hpp
# (fragile header coupling — HierarchyState ideally in core/detail, ADR-0023 debt — see tests/store/CMakeLists.txt). Inspect's store include is PRIVATE via setr_store, so it links maintain explicitly for HierarchyState headers.
find_package(PkgConfig REQUIRED)
pkg_check_modules(NLOHMANN_JSON REQUIRED IMPORTED_TARGET nlohmann_json)
add_executable(setr_inspect_test inspect_test.cpp ../../apps/inspect/inspect.cpp ../../apps/inspect/text_utils.cpp)
target_include_directories(setr_inspect_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../apps/inspect)
target_link_libraries(setr_inspect_test PRIVATE
    setr_core setr_store setr_maintain PkgConfig::NLOHMANN_JSON)
set_target_properties(setr_inspect_test PROPERTIES OUTPUT_NAME "setr-inspect-test")
setr_configure_target(setr_inspect_test)
add_test(NAME setr_inspect_test COMMAND setr_inspect_test)

# Host server tests (Phase 5): host.cpp + the inspect seam compiled directly
# into the test, the same documented deviation as setr_inspect_test above. The
# server runs std::threads -> Threads.
find_package(Threads REQUIRED)
add_executable(setr_host_test host_test.cpp
    ../../apps/inspect/inspect.cpp
    ../../apps/inspect/host.cpp
    ../../apps/inspect/text_utils.cpp)
target_include_directories(setr_host_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../apps/inspect)
target_link_libraries(setr_host_test PRIVATE
    setr_core setr_store setr_maintain PkgConfig::NLOHMANN_JSON Threads::Threads)
set_target_properties(setr_host_test PROPERTIES OUTPUT_NAME "setr-host-test")
setr_configure_target(setr_host_test)
add_test(NAME setr_host_test COMMAND setr_host_test)
