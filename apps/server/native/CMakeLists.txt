# setr-engine — the shared engine library embedded into the merged TS app
# (apps/server, setr-server) via bun:ffi. Exposes the C++ compute
# (embedding/retrieval/insert/build/maintenance) behind a narrow extern-C API
# (engine_api.{hpp,cpp}); no binary of its own. The engine ops are the former
# apps/mcp-server tool handlers refactored to free functions
# (engine_ops.{hpp,cpp}); the passive maintenance state (queue + oracle) lives in
# maintenance_state.hpp; config.cpp is the startup config loader seam.
# Dependencies (nlohmann_json for the config/result documents, Threads for the
# store/maintain thread pools) come from the shared module — never re-declared
# here.
include(${CMAKE_SOURCE_DIR}/cmake/setr_deps.cmake)

add_library(setr_engine SHARED
    config.cpp
    engine_api.cpp
    engine_ops.cpp
)

target_link_libraries(setr_engine PRIVATE
    setr_core
    setr_embed
    setr_store
    setr_maintain
    PkgConfig::NLOHMANN_JSON
    Threads::Threads
)

# Hyphen in library name, underscore in CMake target name (mirrors the apps).
set_target_properties(setr_engine PROPERTIES OUTPUT_NAME "setr-engine")

# The seam sources include each other and the app-side helpers from this dir.
target_include_directories(setr_engine PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

setr_configure_target(setr_engine)
