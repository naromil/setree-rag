# apps/server — the merged Bun app (setr-server) plus its embedded C++ engine.
# The TS app itself has no CMake target; the engine is a shared library built
# from native/ (libsetr-engine.so) and loaded at runtime via bun:ffi.
add_subdirectory(native)
