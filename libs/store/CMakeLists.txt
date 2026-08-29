# setr_store — SQLite-backed TreeStore (the OFFLINE / maintenance persistence side,
# ADR-0007 §4). Links core (for the abstract TreeStore interface + Tree/Node) and
# libsqlite3. The online/offline seam is preserved: core stays dependency-free and
# only this library binds to SQLite.
#
# SQLite integration: no CMake config module ships with Arch's `sqlite` package, so
# we use pkg-config's IMPORTED_TARGET (SQLITE3::SQLITE3), which resolves the header
# and library cleanly rather than hard-coding link flags.
find_package(PkgConfig REQUIRED)
pkg_check_modules(SQLITE3 REQUIRED IMPORTED_TARGET sqlite3)

add_library(setr_store STATIC
    src/sqlite_tree_store.cpp
)

target_include_directories(setr_store PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(setr_store PUBLIC setr_core PkgConfig::SQLITE3)

# HierarchyState now lives in setr_core (libs/core/include/setr/core/hierarchy_state.hpp).
# Store no longer needs the maintain include path; consumers get HierarchyState via core.

setr_configure_target(setr_store)
