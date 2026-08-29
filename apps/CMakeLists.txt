# Executables live under apps/ (ADR-0007 §4); apps are the only places allowed to
# wire concrete implementations together.
add_subdirectory(playground)
add_subdirectory(mcp-server)
add_subdirectory(benchmark)
add_subdirectory(inspect)
add_subdirectory(bench-insert)
