cmake_minimum_required(VERSION 3.20)
project(tree_rag VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Use ccache if available for faster rebuilds
find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
    set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
endif()

# Project options
option(ENABLE_SANITIZERS "Enable address and undefined behavior sanitizers" ON)

# Shared warning flags applied to every target (libraries and executables).
set(TREE_RAG_WARNINGS -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion)

# Applies the shared warning flags plus per-config flags:
#   - Debug + ENABLE_SANITIZERS  -> address/undefined sanitizers
#   - Release                    -> -O3 -march=native
function(tree_rag_configure_target target)
    target_compile_options(${target} PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:${TREE_RAG_WARNINGS}>)
    target_compile_options(${target} PRIVATE
        $<$<AND:$<CONFIG:Debug>,$<BOOL:${ENABLE_SANITIZERS}>>:-fsanitize=address,undefined>)
    target_link_options(${target} PRIVATE
        $<$<AND:$<CONFIG:Debug>,$<BOOL:${ENABLE_SANITIZERS}>>:-fsanitize=address,undefined>)
    target_compile_options(${target} PRIVATE
        $<$<CONFIG:Release>:-O3 -march=native>)
endfunction()

# Test discovery (Major #2): makes the self-contained assert-based test executor
# reachable via `ctest` so it runs in CI. Must precede add_subdirectory(apps):
# the benchmark app registers its ctest smoke target from apps/benchmark, and
# add_test() calls before enable_testing() are silently dropped.
enable_testing()

# Libraries first, then apps (executables are the only wiring points),
# then tests (registered with ctest).
add_subdirectory(libs)
add_subdirectory(apps)
add_subdirectory(tests)
