# setr_core — the ONLINE, dependency-free domain core (ADR-0007 §3).
# It links NOTHING (no ONNX, SQLite, etc.): these are future libraries.
add_library(setr_core STATIC
    src/embedding.cpp
    src/tree.cpp
    src/fidelity.cpp
    src/capability.cpp
    src/tree_cover.cpp
    src/tree_walk.cpp
    src/faithfulness.cpp
    src/context.cpp
    src/query.cpp
    src/tokens.cpp
)

target_include_directories(setr_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

setr_configure_target(setr_core)
