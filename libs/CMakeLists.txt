# Library topology (ADR-0007 §4). Each library is a subdirectory with its own
# CMakeLists; apps (the only wiring points) live under apps/.
add_subdirectory(core)
add_subdirectory(embed)
add_subdirectory(store)
add_subdirectory(maintain)
add_subdirectory(mcp)
