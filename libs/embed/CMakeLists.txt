# tree_rag_embed — concrete Embedder implementations (ADR-0007 §4).
# The first real Embedder backend: WordPiece tokenizer + ONNX Runtime (CPU EP)
# running the all-MiniLM-L6-v2 sentence embedding model. Links core (for the
# abstract Embedder interface) and onnxruntime.
find_package(onnxruntime REQUIRED)

# Build-dir path to the generated embed config header (asset directory baked in).
set(TREE_RAG_EMBED_CONFIG_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated/tree_rag/embed")
file(MAKE_DIRECTORY "${TREE_RAG_EMBED_CONFIG_DIR}")

# Absolute asset directory for all-MiniLM-L6-v2 (vocab.txt vendored here;
# model.onnx fetched to the same dir by scripts/fetch_all_minilm_l6_v2.sh).
set(TREE_RAG_ALL_MINILM_ASSET_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/all-minilm-l6-v2")

configure_file(
    cmake/embed_config.h.in
    "${TREE_RAG_EMBED_CONFIG_DIR}/embed_config.h"
    @ONLY
)

add_library(tree_rag_embed STATIC
    src/wordpiece_tokenizer.cpp
    src/onnx_embedder.cpp
)

target_include_directories(tree_rag_embed PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${TREE_RAG_EMBED_CONFIG_DIR}
)

target_link_libraries(tree_rag_embed PUBLIC tree_rag_core onnxruntime::onnxruntime)

tree_rag_configure_target(tree_rag_embed)

# Cache the generated config dir so tests/apps can reference it if needed.
set(TREE_RAG_EMBED_CONFIG_DIR "${TREE_RAG_EMBED_CONFIG_DIR}" CACHE INTERNAL "")
