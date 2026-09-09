This is the Selective Expansion Tree (SETree) — a C++20 CMake project.

## Communication with user

- Use clear and concise language; Focus on the facts and core logic.
- Use well-formatted markdown; Use headers, bullet points and charts where adequate; Avoid long paragraphs.
- Remind the user of the impact of their architectural decisions; Suggest better ideas and fixes where adequate.

### docs/algorithm.md

- `algorithm.md` is the original requirements and design drafts maintained by the user, never by AI agent (the agent can remind the user to complete or update). It is the ultimate direction that represents the user.
- Always check if the code behaves exactly as required by it. Remind the user when it is conflicting with the user's new instructions. Remind the user if there are logical gaps or internal conflicts in `algorithm.md`.
- Some sections might not be present in it, but each present section should be complete. It records what the user currently actively knows and controls.

## Documentation literacy

- Before adding or designing anything that is not explicit in the instruction, search for and read the local `/docs` folders — especially the ADRs — plus CONTEXT.md and architecture.md. Base future decisions on the existing architecture and recorded decisions; do not contradict them without permission.
- If the docs seem stale or conflicting with the instruction, do not guess or think overly — actively ask the user for clarification before proceeding.
- Docs should be rewritten when the conflict or update is significant, and conflicting sections can be removed and then mentioned in name in the amendment.

## Maintainability

- Before writing code, the agent must output a 2-sentence summary proving it read the relevant existing code and/or documentation and explaining how the modification will be implemented so that long-term maintainability will not be harmed (e.g. how to stay loosely coupled and/or how to reuse existing infrastructure).
- Before writing docs or code comments, the agent must focus on language clarity and effectiveness. They should be focused on the whole subject, not just the new recent modification, and only include necessary info. They should only refer to other texts by their names and don't try to explain them again.

## Structure

- `libs/{core,embed,store,maintain,mcp}/` — deep modules, each with `include/setr/<lib>/*.hpp` public headers + `src/`. Tree data structure lives in libs/core (tree.hpp / tree_node.hpp / tree_cover.hpp).
- `apps/{playground,benchmark,mcp-server,bench-insert}/` — CMake binaries; mcp-server talks to an OpenAI-compatible LLM endpoint. `apps/inspect/` — the setr-inspect diagnostics app in Bun+TypeScript: read-only inspector + loopback HTTP web UI (served from `public/`, no new dependencies); no CMake target, runs via Bun. After every JS/TS update run `bun test`, `bun run check` (tsc), `bun run lint` (eslint), `bun run format:check` (prettier) from that dir; configs: eslint.config.mjs, .prettierrc.json.
- `${CMAKE_CURRENT_BINARY_DIR}/generated/setr/embed` (`build/libs/embed/generated/setr/embed/`, `build-release/...`) is BUILD-TIME ONLY (embed_config.h configured via SETR_EMBED_CONFIG_DIR; libs/embed/CMakeLists.txt:8) — never create it in the source tree.
- Docs: CONTEXT.md (canonical glossary + code mapping), architecture.md (AT THE REPO ROOT, not docs/), docs/benchmarks.md, docs/future-work.md, docs/adr/0001–00xx (living docs — AI updates the relevant ADR when a decision changes).
- `corpus/` — benchmark corpora (data dirs untracked); `bench-out/` — benchmark outputs.

## Code Conventions

### Naming

- Slug `setr`: CMake project `setr` (v0.1.0), namespaces `setr::*`, targets `setr_*`, binaries `setr-{playground,benchmark,mcp-server}` (apps) + `setr-store-test` (tests/store) — see tests/store/CMakeLists.txt OUTPUT_NAME, env vars `SETR_*`, include path `libs/*/include/setr/`. apps/inspect has no CMake binary — it runs via Bun (package `setr-inspect`).
- The repo directory keeps its historical name `tree-rag` on purpose (see CONTEXT.md "Code mapping" and ADR-0007).
- Identifier style (enforced by .clang-tidy, deliberate — do not "fix"): functions/variables `lower_case`, classes/structs `CamelCase`, namespace/class constants `k` + `CamelCase` (e.g. `kPadId`). Local and enum constants are `aNy_CasE`.

### Build & verify

CMake >= 3.20, C++20 (extensions OFF), ccache auto-detected. `setr_configure_target` applies `-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion` to every target, plus `-fsanitize=address,undefined` in Debug or `-O3 -march=native` in Release. ENABLE_SANITIZERS defaults ON in Debug — never benchmark against a Debug build.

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

JS/TS (apps/inspect): after every JS/TS update run all four from that dir — `bun test`, `bun run check` (tsc --noEmit), `bun run lint` (eslint `eslint.config.mjs`), `bun run format:check` (prettier `.prettierrc.json`; fix with `bun run format`). Prettier governs `src/` only; `public/` page assets keep their hand style but stay eslint-clean.

No CI, no pre-commit hooks, no Makefile, no task runner. The only gates: build, ctest, clang-format dry-run, plus the four apps/inspect JS/TS gates for JS/TS changes.

### Static analysis

- `run-clang-tidy -p build -header-filter='setr/|apps/|tests/' -quiet` (build must be configured with `-DCMAKE_EXPORT_COMPILE_COMMANDS=ON`).
- `cppcheck --enable=warning,performance,portability,style --std=c++20 --language=c++ --inline-suppr --suppress=missingIncludeSystem --suppress=unusedFunction --check-level=normal -I libs/core/include -I libs/embed/include -I libs/store/include -I libs/maintain/include -I libs/mcp/include $(git ls-files '*.cpp')`

Some findings are deliberate:

- ~159 clang-tidy: 146 readability-simplify-boolean-expr inside the CHECK macro (macro DeMorgan, kept on purpose), 13 irreducible readability-identifier-naming (clang-tidy limitation). cert-err33-c is deliberately DISABLED in .clang-tidy (~1141 lines of printf noise) — do not re-enable.
- ~103 cppcheck, all deferred style: useStlAlgorithm (79), variableScope (18), knownConditionTrueFalse (6, deliberate config-pinning asserts).
- clangd drops clang-analyzer-* checks (CLI-only) — see .clang-tidy header comment.

### Tests

20 ctest targets total: 19 registered in tests/ + setr_benchmark_smoke from apps/benchmark.

- Model-gated tests SKIP with exit 77 when the all-MiniLM asset is absent (SKIP_RETURN_CODE 77): setr_embed_onnx_smoke and the benchmark smoke. Run `./scripts/fetch_all_minilm_l6_v2.sh` first. `model.onnx` is gitignored (never committed); `vocab.txt` IS committed.
- LLM tests need NO API key: the OpenAiCompatibleLlm test exercises the real libcurl+JSON wire path against an in-process TCP mock server (loopback only, no external network).
- Single test: `ctest --test-dir build -R <name>` (e.g. `-R setr_embed_onnx_smoke`).

### Env & config

- `SETR_CONFIG` — config file path; an EMPTY value counts as "not given"; `--config ""` is a usage error.
- `SETR_LLM_API_KEY` — env-first, `--llm-api-key` explicit override. Do not read it.
- `SETR_ALL_MINILM_MODEL_PATH` / `SETR_ALL_MINILM_VOCAB_PATH` / `SETR_ALL_MINILM_ASSET_DIR` — override the compiled-in asset dir; the fetch script also honors SETR_ALL_MINILM_ASSET_DIR.
- `SETR_INSPECT_CONFIG` — inspect chat config path (empty value counts as "not given"; default `apps/inspect/chat.config.json` is gitignored and holds a possibly-secret key).
- `SETR_INSPECT_LLM_API_KEY` — chat LLM key fallback (read only when the config file has no api_key). Do not read it.

### Git hygiene

Never commit: build/, build-release/, .cache/, .vscode/, .idea/, .kilo/, .opencode/ (opencode tool caches incl. semantic index), .ruff_cache/, archive/, bench-out/, libs/embed/assets/all-minilm-l6-v2/model.onnx. `e2e/` is a manual end-to-end workflow driven through setr-inspect's AI chat simulated agent CLI against real LLMs — not part of ctest. Within `e2e/`, commit only the shared files (`README.md`, `prompts/`, `.omp/` — `e2e/.omp/` IS tracked, unlike the gitignored root `.omp/`) — never the user-specific data (`test_doc.txt`, `*.db`, `extracted-assertions.md`) and never `**/chat.config.json` (local secrets).
