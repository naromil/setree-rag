# Inspect tests: the tree-dump seam (inspect.cpp) compiled DIRECTLY into the test,
# same documented deviation as tests/mcp (the seam is the one app code worth
# testing). nlohmann-json comes in via PkgConfig, matching the app's own links.
find_package(PkgConfig REQUIRED)
pkg_check_modules(NLOHMANN_JSON REQUIRED IMPORTED_TARGET nlohmann_json)
add_executable(setr_inspect_test inspect_test.cpp ../../apps/inspect/inspect.cpp)
target_include_directories(setr_inspect_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../apps/inspect)
target_link_libraries(setr_inspect_test PRIVATE
    setr_core setr_store PkgConfig::NLOHMANN_JSON)
set_target_properties(setr_inspect_test PROPERTIES OUTPUT_NAME "setr-inspect-test")
setr_configure_target(setr_inspect_test)
add_test(NAME setr_inspect_test COMMAND setr_inspect_test)
