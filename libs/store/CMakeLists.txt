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

# HierarchyState lives in libs/maintain (header-only today — ideally it would
# live in core or a shared detail, but moving it is larger churn). The
# store<->maintain boundary is intentionally one-way at the link level
# (maintain -> store, store -> core), so this include must be PUBLIC because
# sqlite_tree_store.hpp publicly includes maintain/hierarchy_state.hpp —
# downstream consumers (e.g., apps/inspect) need the path without linking
# maintain; maintain->store link remains one-way, store->core, so no circular
# target link. Only sqlite_tree_store.cpp needs the header at link time, but
# the public include propagates the include path to consumers.
# Keeping HierarchyState in maintain keeps core dependency-free per ADR-0007,
# but the header-only coupling is fragile and should be revisited if the
# hierarchy types stabilize (consider moving to core or a dedicated
# hierarchy_state library).
target_include_directories(setr_store PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/../maintain/include
)

setr_configure_target(setr_store)
