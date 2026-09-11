# Shared third-party dependency resolution (ADR-0007: apps are the wiring points,
# libs stay deep modules). The pkg-config imports and the Threads lookup were
# repeated verbatim in libs/maintain, apps/server/native and tests/engine; this
# module is their ONE definition — version constraints, target names and the
# REQUIRED-ness live here and nowhere else.
#
# Usage (from every directory whose targets need them):
#   include(${CMAKE_SOURCE_DIR}/cmake/setr_deps.cmake)
#   target_link_libraries(<target> PRIVATE PkgConfig::CURL PkgConfig::NLOHMANN_JSON)
#
# HARD CONSTRAINT: this module is NEVER included by libs/core. The online
# invariant — a query-only consumer links only setr_core — is a link-level
# guarantee, so nothing declared here may reach that target; only the
# offline/transport consumers (libs/maintain) and the app/test wiring include it.
#
# The imported targets are GLOBAL and each block is guarded on the target
# existing, so including the module from several directories (or twice in one)
# resolves each dependency exactly once.

find_package(PkgConfig REQUIRED)

# libcurl (>= 7.84) — the TargetLLM transport (libs/maintain).
if(NOT TARGET PkgConfig::CURL)
    pkg_check_modules(CURL GLOBAL REQUIRED IMPORTED_TARGET libcurl>=7.84)
endif()

# nlohmann_json — the LLM wire format, the engine's config document and its
# result documents.
if(NOT TARGET PkgConfig::NLOHMANN_JSON)
    pkg_check_modules(NLOHMANN_JSON GLOBAL REQUIRED IMPORTED_TARGET nlohmann_json)
endif()

# std::thread/std::mutex consumers: libs/maintain's ThreadPool, the engine's
# maintenance worker, and the tests that exercise them. Promoted to a GLOBAL
# imported target so an including directory's action makes it visible to sibling
# directories too (imported targets are directory-scoped by default, and
# tests/embed is a sibling of libs/maintain rather than a subdirectory).
if(NOT TARGET Threads::Threads)
    find_package(Threads REQUIRED)
    set_property(TARGET Threads::Threads PROPERTY IMPORTED_GLOBAL TRUE)
endif()
