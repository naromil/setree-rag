# tree_rag_core — the ONLINE, dependency-free domain core (ADR-0007 §3).
# It links NOTHING (no ONNX, SQLite, etc.): these are future libraries.
add_library(tree_rag_core STATIC
    src/embedding.cpp
    src/tree.cpp
    src/fidelity.cpp
    src/capability.cpp
    src/tree_cut.cpp
    src/context.cpp
    src/query.cpp
    src/tokens.cpp
)

target_include_directories(tree_rag_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

tree_rag_configure_target(tree_rag_core)
