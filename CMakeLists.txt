cmake_minimum_required(VERSION 3.20)
project(setr VERSION 0.1.0 LANGUAGES CXX)

# Single-config generators (Makefiles, Ninja) leave an unset CMAKE_BUILD_TYPE as
# an empty CONFIG, which silently disables BOTH the Debug sanitizers and the
# Release flags below — a bare `cmake -S . -B build` would build neither. Default
# to Debug so the sanitizer default is never inert; pass -DCMAKE_BUILD_TYPE
# explicitly for Release. Multi-config generators set CONFIG per configuration
# and are left alone.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Debug CACHE STRING "Build type" FORCE)
    message(STATUS "CMAKE_BUILD_TYPE not set — defaulting to Debug")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# The static libs link into the shared engine target (apps/server/native) and
# need position-independent objects.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Use ccache if available for faster rebuilds
find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
    set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
endif()

# Project options
option(ENABLE_SANITIZERS "Enable address and undefined behavior sanitizers" ON)
# -march=native lets the compiler use every ISA extension the BUILD host has.
# That is what benchmark timings are measured with, but the engine is a SHARED
# library (apps/server/native/libsetr-engine.so) loaded at runtime by the Bun
# app, so a host-tuned artifact copied to an older CPU raises SIGILL. Turn this
# OFF to emit a portable Release build.
option(SETR_NATIVE_ARCH "Compile Release for the build host's CPU (-march=native)" ON)

# Shared warning flags applied to every target (libraries and executables).
set(SETR_WARNINGS -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion)

# Applies the shared warning flags plus per-config flags:
#   - Debug + ENABLE_SANITIZERS  -> address/undefined sanitizers
#   - Release                    -> -O3, plus -march=native when SETR_NATIVE_ARCH
function(setr_configure_target target)
    target_compile_options(${target} PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:${SETR_WARNINGS}>)
    target_compile_options(${target} PRIVATE
        $<$<AND:$<CONFIG:Debug>,$<BOOL:${ENABLE_SANITIZERS}>>:-fsanitize=address,undefined>)
    target_link_options(${target} PRIVATE
        $<$<AND:$<CONFIG:Debug>,$<BOOL:${ENABLE_SANITIZERS}>>:-fsanitize=address,undefined>)
    target_compile_options(${target} PRIVATE
        $<$<CONFIG:Release>:-O3>)
    target_compile_options(${target} PRIVATE
        $<$<AND:$<CONFIG:Release>,$<BOOL:${SETR_NATIVE_ARCH}>>:-march=native>)
endfunction()

# The single ctest timeout for every registered target. Without one, a deadlock
# regression in a thread-carrying suite (the in-process TCP mock LLM server, the
# maintenance-worker drain loop) hangs `ctest` forever with no output at all.
# 300 s is deliberately generous — the Debug suites are ASan+UBSan instrumented
# and may run on a loaded machine — while still bounding a hang.
set(SETR_TEST_TIMEOUT 300)

# Registers a test target, giving it the shared timeout. Called from the
# directory that registered the target: `set_tests_properties` is
# directory-scoped, so a root-level sweep is impossible (it errors on unknown
# test names).
#
# STRICTLY one argument — there is deliberately NO command form. The only test
# whose command is not its own target name is the benchmark smoke, and passing
# its `bash -c "<script>"` through a function's ${ARGN} cannot work: ARGN is a
# LIST, so expanding it re-splits on `;` and the semicolon-separated script is
# torn into three argv entries — `bash -c` then receives only the first
# fragment and the test silently degrades to a no-op that "passes" in 0.00 s.
# That test registers its command directly (apps/benchmark/CMakeLists.txt) and
# takes only the TIMEOUT value from here.
function(setr_add_test name)
    add_test(NAME ${name} COMMAND ${name})
    set_tests_properties(${name} PROPERTIES TIMEOUT ${SETR_TEST_TIMEOUT})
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
