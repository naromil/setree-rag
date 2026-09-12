This is the Selective Expansion Tree (SETree) — a C++20 CMake project.

## Communication with user

- Use clear and concise language; Focus on the facts and core logic.
- Use well-formatted markdown; Use headers, bullet points and charts where adequate; Avoid long paragraphs.
- Remind the user of the impact of their architectural decisions; Suggest better ideas and fixes where adequate.

### docs/REQUIREMENTS.md

- `REQUIREMENTS.md` is the original requirements and design drafts maintained by the user, never by AI agent (the agent can remind the user to complete or update). It is the ultimate direction that represents the user.
- Always check if the code behaves exactly as required by it. Remind the user when it is conflicting with the user's new instructions. Remind the user if there are logical gaps or internal conflicts in `REQUIREMENTS.md`.
- Some sections might not be present in it, but each present section should be complete. It records what the user currently actively knows and controls.

## Documentation literacy

- Before adding or designing anything that is not explicit in the instruction, search for and read the local `/docs` folders — especially the ADRs — plus CONTEXT.md and architecture.md. Base future decisions on the existing architecture and recorded decisions; do not contradict them without permission.
- If the docs seem stale or conflicting with the instruction, do not guess or think overly — actively ask the user for clarification before proceeding.
- Docs should be rewritten when the conflict or update is significant, and conflicting sections can be removed and then mentioned in name in the amendment.

## Maintainability

- Before writing code, the agent must output a 2-sentence summary proving it read the relevant existing code and/or documentation and explaining how the modification will be implemented so that long-term maintainability will not be harmed (e.g. how to stay loosely coupled and/or how to reuse existing infrastructure).
- Before writing docs or code comments, the agent must focus on language clarity and effectiveness. They should be focused on the whole subject, not just the new recent modification, and only include necessary info. They should only refer to other texts by their names and don't try to explain them again.

## Structure

- `libs/{core,embed,store,maintain}/` — deep modules, each with `include/setr/<lib>/*.hpp` public headers + `src/`. Tree data structure lives in libs/core (tree.hpp / tree_node.hpp / tree_cover.hpp).
- `apps/{playground,benchmark,bench-insert}/` — CMake binaries (bench-insert: bulk-load harness; the old mcp-server binary is gone — see ADR-0026). `apps/server/` — the merged Bun+TS app (package `setr-server`): role positionals `host` (loopback web UI + chat) and `inspect` (one-shot DB inspector), default = the stdio MCP server (`mcp` accepted as the explicit spelling); the C++ compute engine lives in `apps/server/native/` (CMake shared lib `setr_engine`, `OUTPUT_NAME setr-engine` → `libsetr-engine.so`, extern-C API `setr_engine_{create,call,destroy,free}`) and is embedded in-process via `bun:ffi`; the engine hosts no thread — `apps/server/src/engine/` owns the maintenance cadence (a Bun Worker issues the single `maintenance_run` op under the engine's writer-only mutex; ADR-0027). After every JS/TS update run `bun test`, `bun run check` (tsc), `bun run lint` (eslint), `bun run format:check` (prettier) from apps/server; configs: eslint.config.mjs, .prettierrc.json.
- `${CMAKE_CURRENT_BINARY_DIR}/generated/setr/embed` (`build/libs/embed/generated/setr/embed/`, `build-release/...`) is BUILD-TIME ONLY (embed_config.h configured via SETR_EMBED_CONFIG_DIR; libs/embed/CMakeLists.txt:8) — never create it in the source tree.
- Docs: CONTEXT.md (canonical glossary + code mapping), architecture.md (AT THE REPO ROOT, not docs/), docs/benchmarks.md, docs/future-work.md, docs/adr/0001–00xx (living docs — AI updates the relevant ADR when a decision changes).
- `corpus/` — benchmark corpora (data dirs untracked); `bench-out/` — benchmark outputs.

## Code Conventions

### Naming

- Slug `setr`: CMake project `setr` (v0.1.0), namespaces `setr::*`, targets `setr_*`, binaries `setr-{playground,benchmark,bench-insert}` (apps) + hyphenated test binaries — every one of the 18 test targets sets an `OUTPUT_NAME` (e.g. `setr-core-test`, tests/CMakeLists.txt:9) — plus the engine lib `setr_engine` under apps/server/native, env vars `SETR_*`, include path `libs/*/include/setr/`. apps/server runs via Bun (package `setr-server`).
- The repo directory keeps its historical name `tree-rag` on purpose (see CONTEXT.md "Code mapping" and ADR-0007).
- Identifier style (enforced by .clang-tidy, deliberate — do not "fix"): functions/variables `lower_case`, classes/structs `CamelCase`, namespace/class constants `k` + `CamelCase` (e.g. `kPadId`). Local and enum constants are `aNy_CasE`.

### Build & verify

CMake >= 3.20, C++20 (extensions OFF), ccache auto-detected. `setr_configure_target` applies `-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion` to every target, plus `-fsanitize=address,undefined` in Debug or `-O3` in Release. ENABLE_SANITIZERS defaults ON in Debug — never benchmark against a Debug build. Root CMakeLists defaults `CMAKE_BUILD_TYPE` to `Debug` when unset (single-config generators only), so a bare `cmake -S . -B build` still gets the sanitizers instead of a config-less build; `SETR_NATIVE_ARCH` (default ON) gates `-march=native` in Release — turn it OFF (`-DSETR_NATIVE_ARCH=OFF`) for a `libsetr-engine.so` that must run on an older CPU than the build host, at some cost to benchmark parity.

Third-party discovery lives in `cmake/setr_deps.cmake` (libcurl >= 7.84, nlohmann_json, Threads as guarded GLOBAL imported targets): add `include(${CMAKE_SOURCE_DIR}/cmake/setr_deps.cmake)` instead of repeating `pkg_check_modules`. It is included by libs/maintain, apps/server/native, tests/engine and tests/embed only — never by libs/core, which must stay dependency-free. `Threads::Threads` is promoted to an IMPORTED_GLOBAL target there, so a sibling directory inherits it rather than calling `find_package(Threads)` again.

```bash
./scripts/fetch_all_minilm_l6_v2.sh   # ~90MB embedding model, NOT committed; idempotent
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build
```

Benchmark flow (separate Release build tree):

```bash
./scripts/fetch_benchmark_corpus.sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release
./build-release/apps/benchmark/setr-benchmark
```

Formatting: .clang-format = LLVM base, ColumnLimit 100, IndentWidth 4. Run `clang-format -i` on touched files; verify idempotence:

```bash
clang-format --dry-run --Werror $(git ls-files '*.cpp' '*.hpp' '*.h')
```

JS/TS (apps/server): after every JS/TS update run all four from that dir — `bun test`, `bun run check` (tsc --noEmit), `bun run lint` (eslint `eslint.config.mjs`), `bun run format:check` (prettier `.prettierrc.json`; fix with `bun run format`). Prettier governs `src/` only; `public/` page assets keep their hand style but stay eslint-clean. bun runs use the Release-tree engine lib (Debug-tree libs are ASan-instrumented and unsupported under bun — see apps/server/README.md); set SETR_ENGINE_LIB to override the default build-tree search.

No CI, no pre-commit hooks, no Makefile, no task runner. The only gates: build, ctest, clang-format dry-run, plus the four apps/server JS/TS gates for JS/TS changes.

### Static analysis

- `run-clang-tidy -p build -header-filter='setr/|apps/|tests/' -quiet` (build must be configured with `-DCMAKE_EXPORT_COMPILE_COMMANDS=ON`).
- `cppcheck --enable=warning,performance,portability,style --std=c++20 --language=c++ --inline-suppr --suppress=missingIncludeSystem --suppress=unusedFunction --check-level=normal -I libs/core/include -I libs/embed/include -I libs/store/include -I libs/maintain/include $(git ls-files '*.cpp')`

Some findings are deliberate:

- ~159 clang-tidy: 146 readability-simplify-boolean-expr inside the CHECK macro (macro DeMorgan, kept on purpose), 13 irreducible readability-identifier-naming (clang-tidy limitation). cert-err33-c is deliberately DISABLED in .clang-tidy (~1141 lines of printf noise) — do not re-enable.
- ~103 cppcheck, all deferred style: useStlAlgorithm (79), variableScope (18), knownConditionTrueFalse (6, deliberate config-pinning asserts).
- clangd drops clang-analyzer-* checks (CLI-only) — see .clang-tidy header comment.

### Tests

19 ctest targets total: 18 registered in tests/ + setr_benchmark_smoke from apps/benchmark.

- Model-gated tests SKIP with exit 77 when the all-MiniLM asset is absent (`SKIP_RETURN_CODE 77`): the three ONNX-dependent targets `setr_embed_onnx_smoke`, `setr_embed_concurrency_test` and `setr_engine_api_test`, plus the benchmark smoke. Run `./scripts/fetch_all_minilm_l6_v2.sh` first. `model.onnx` is gitignored (never committed); `vocab.txt` IS committed.
- LLM tests need NO API key: the OpenAiCompatibleLlm test exercises the real libcurl+JSON wire path against an in-process TCP mock server (loopback only, no external network).
- `setr_engine_api_test` (tests/engine/engine_api_test.cpp) is the C-ABI suite: it drives `setr_engine_{create,call,destroy,free}` the way bun:ffi does (the one boundary `bun test` cannot reach — EngineClient never dlopens the lib). It pins the create/call error shapes, the empty-tree retrieve vs `budget 0` isError, the LLM-gate isError, and destroy idempotence. Only the checks that boot the engine run in every configuration (`run_asset_path_precedence` + `run_error_shapes_without_asset`); everything after the asset probe — the handle lifecycle, the embedder-materialized-at-create check AND the mojibake/UTF-8 round trip — needs `model.onnx` and skip-exits 77 without it. So in a model-less run the engine-side UTF-8 defence (`error_handler_t::replace`, the mojibake payload path) is **not exercised at all** — fetch the asset before trusting a green asset-less ctest run as coverage of it.
- Single test: `ctest --test-dir build -R <name>` (e.g. `-R setr_embed_onnx_smoke`).
- **Per-test timeout: every target has one, via `setr_add_test`** (root CMakeLists, beside `setr_configure_target`). The helper is STRICTLY one argument: `setr_add_test(<target>)` does `add_test(NAME <target> COMMAND <target>)` + `set_tests_properties(<target> PROPERTIES TIMEOUT ${SETR_TEST_TIMEOUT})`, with `SETR_TEST_TIMEOUT 300` — so all 19 ctest targets are bounded and a deadlocked suite (the in-process TCP mock LLM server) fails instead of hanging the run. It must be called from the registering directory: `set_tests_properties` is directory-scoped, so a root-level sweep is impossible (it errors on unknown test names). A target whose command is NOT its own name (today: only `setr_benchmark_smoke`, a `bash -c` script) registers its command DIRECTLY with `add_test` and takes only the TIMEOUT value from the root — never route such a command through a function argument, because CMake function `${ARGN}` is a LIST and re-splits the script on `;`, so `bash -c` receives only the first fragment and the test silently degrades to a 0.00 s no-op that "passes" (`apps/benchmark/CMakeLists.txt`). Targets needing extra properties add them alongside with an explicit `set_tests_properties` (the asset-gated ones set `SKIP_RETURN_CODE 77` that way).

### Env & config

- `SETR_CONFIG` — config file path; an EMPTY value counts as "not given"; `--config ""` is a usage error.
- `SETR_LLM_API_KEY` — env-first, `--llm-api-key` explicit override. Do not read it.
- `SETR_ALL_MINILM_MODEL_PATH` / `SETR_ALL_MINILM_VOCAB_PATH` / `SETR_ALL_MINILM_ASSET_DIR` — override the compiled-in asset dir; the fetch script also honors SETR_ALL_MINILM_ASSET_DIR.
- `SETR_SERVER_CONFIG` — chat config path for the merged app (empty value counts as "not given"; default `apps/server/chat.config.json` is gitignored and holds a possibly-secret chat key).
- `SETR_SERVER_LLM_API_KEY` — chat LLM key fallback (read only when the config file has no api_key). Do not read it.
- `SETR_ENGINE_LIB` — engine shared-library path override for apps/server's bun:ffi loader (default: `build-release/` then `build/` under apps/server/native; Debug-tree libs are unsupported under bun).

### Git hygiene

Never commit: build/, build-release/, .cache/, .vscode/, .idea/, .kilo/, .opencode/ (opencode tool caches incl. semantic index), .ruff_cache/, archive/, bench-out/, libs/embed/assets/all-minilm-l6-v2/model.onnx. `e2e/` is a manual end-to-end workflow driven through setr-server's AI chat simulated agent CLI against real LLMs — not part of ctest. Within `e2e/`, commit only the shared files (`README.md`, `prompts/`, `.omp/` — `e2e/.omp/` IS tracked, unlike the gitignored root `.omp/`) — never the user-specific data (`test_doc.txt`, `*.db`, `extracted-assertions.md`) and never `**/chat.config.json` (local secrets).
