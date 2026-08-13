# Playground app — a self-contained smoke test of the core slice. Moved from the
# retired src/main.cpp. Links the concrete embedder (libs/embed) so it can also
# demo the real all-MiniLM-L6-v2 model when present (gated gracefully at runtime).
add_executable(setr_playground main.cpp)

target_link_libraries(setr_playground PRIVATE setr_core setr_embed)

# Hyphen in binary name, underscore in CMake target name.
set_target_properties(setr_playground PROPERTIES OUTPUT_NAME "setr-playground")

setr_configure_target(setr_playground)
