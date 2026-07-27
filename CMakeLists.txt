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

add_executable(tree_rag src/main.cpp)

# Use hyphen in binary name, underscore in CMake project name
set_target_properties(tree_rag PROPERTIES OUTPUT_NAME "tree-rag")

target_include_directories(tree_rag PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# Set compiler warnings
target_compile_options(tree_rag PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion>
)

# Debug configuration with sanitizers
target_compile_options(tree_rag PRIVATE
    $<$<AND:$<CONFIG:Debug>,$<BOOL:${ENABLE_SANITIZERS}>>:-fsanitize=address,undefined>
)
target_link_options(tree_rag PRIVATE
    $<$<AND:$<CONFIG:Debug>,$<BOOL:${ENABLE_SANITIZERS}>>:-fsanitize=address,undefined>
)

# Release optimization
target_compile_options(tree_rag PRIVATE
    $<$<CONFIG:Release>:-O3 -march=native>
)
