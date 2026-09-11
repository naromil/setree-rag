# setr_embed — concrete Embedder implementations (ADR-0007 §4).
# The first real Embedder backend: WordPiece tokenizer + ONNX Runtime (CPU EP)
# running the all-MiniLM-L6-v2 sentence embedding model. Links core (for the
# abstract Embedder interface) and onnxruntime.
find_package(onnxruntime REQUIRED)

# Build-dir path to the generated embed config header (asset directory baked in).
set(SETR_EMBED_CONFIG_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated/setr/embed")
file(MAKE_DIRECTORY "${SETR_EMBED_CONFIG_DIR}")

# Absolute asset directory for all-MiniLM-L6-v2 (vocab.txt vendored here;
# model.onnx fetched to the same dir by scripts/fetch_all_minilm_l6_v2.sh).
# A CACHE variable so -DSETR_ALL_MINILM_ASSET_DIR=<dir> at configure time is
# honored instead of being overwritten (the runtime env var of the same name is
# the third resolution layer in src/onnx_embedder.cpp).
set(SETR_ALL_MINILM_ASSET_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/all-minilm-l6-v2"
    CACHE STRING "Directory holding the all-MiniLM-L6-v2 assets (vocab.txt + model.onnx)")

configure_file(
    cmake/embed_config.h.in
    "${SETR_EMBED_CONFIG_DIR}/embed_config.h"
    @ONLY
)

add_library(setr_embed STATIC
    src/wordpiece_tokenizer.cpp
    src/onnx_embedder.cpp
)

target_include_directories(setr_embed PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${SETR_EMBED_CONFIG_DIR}
)

target_link_libraries(setr_embed PUBLIC setr_core onnxruntime::onnxruntime)

setr_configure_target(setr_embed)

# Cache the generated config dir so tests/apps can reference it if needed.
set(SETR_EMBED_CONFIG_DIR "${SETR_EMBED_CONFIG_DIR}" CACHE INTERNAL "")
