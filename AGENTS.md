This is the Selective Expansion Tree (SETree) — a C++20 CMake project. Everything in code uses the slug `setr`; the repo directory keeps its historical name `tree-rag` on purpose (see CONTEXT.md "Code mapping" and ADR-0007). Do NOT rename the folder, and never reintroduce the old slug `tree_rag` — it appears nowhere in tracked content and must stay that way.

## Naming

- Slug `setr` everywhere: CMake project `setr` (v0.1.0), namespaces `setr::*`, targets `setr_*`, binaries `setr-{playground,benchmark,mcp-server,inspect,store-test}`, env vars `SETR_*`, include path `libs/*/include/setr/`.
- Identifier style (enforced by .clang-tidy, deliberate — do not "fix"): functions/variables `lower_case`, classes/structs `CamelCase`, namespace/class constants `k` + `CamelCase` (e.g. `kPadId`). Local and enum constants are `aNy_CasE`.

## Build & verify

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

No CI, no pre-commit hooks, no Makefile, no task runner. The only gates: build, ctest, clang-format dry-run.

## Static analysis (known baseline — do not chase)

- `run-clang-tidy -p build -header-filter='setr/|apps/|tests/' -quiet` (build must be configured with `-DCMAKE_EXPORT_COMPILE_COMMANDS=ON`).
- `cppcheck --enable=warning,performance,portability,style --std=c++20 --language=c++ --inline-suppr --suppress=missingIncludeSystem --suppress=unusedFunction --check-level=normal -I libs/core/include -I libs/embed/include -I libs/store/include -I libs/maintain/include -I libs/mcp/include $(git ls-files '*.cpp')`

Remaining findings are deliberate — leave them alone:

- ~159 clang-tidy: 146 readability-simplify-boolean-expr inside the CHECK macro (macro DeMorgan, kept on purpose), 13 irreducible readability-identifier-naming (clang-tidy limitation). cert-err33-c is deliberately DISABLED in .clang-tidy (~1141 lines of printf noise) — do not re-enable.
- ~103 cppcheck, all deferred style: useStlAlgorithm (79), variableScope (18), knownConditionTrueFalse (6, deliberate config-pinning asserts).
- clangd drops clang-analyzer-* checks (CLI-only) — see .clang-tidy header comment.

## Tests

20 total: 19 registered in tests/ (core 1, embed 2, store 1, maintain 10, mcp 3, inspect 2) + setr_benchmark_smoke from apps/benchmark.

- Model-gated tests SKIP with exit 77 when the all-MiniLM asset is absent (SKIP_RETURN_CODE 77): setr_embed_onnx_smoke and the benchmark smoke. Run `./scripts/fetch_all_minilm_l6_v2.sh` first. `model.onnx` is gitignored (never committed); `vocab.txt` IS committed.
- LLM tests need NO API key: the OpenAiCompatibleLlm test exercises the real libcurl+JSON wire path against an in-process TCP mock server (loopback only, no external network).
- Single test: `ctest --test-dir build -R <name>` (e.g. `-R setr_embed_onnx_smoke`).

## Env & config

- `SETR_CONFIG` — config file path; an EMPTY value counts as "not given"; `--config ""` is a usage error.
- `SETR_LLM_API_KEY` — env-first, `--llm-api-key` explicit override.
- `SETR_ALL_MINILM_MODEL_PATH` / `SETR_ALL_MINILM_VOCAB_PATH` / `SETR_ALL_MINILM_ASSET_DIR` — override the compiled-in asset dir; the fetch script also honors SETR_ALL_MINILM_ASSET_DIR.

## Structure

- `libs/{core,embed,store,maintain,mcp}/` — deep modules, each with `include/setr/<lib>/*.hpp` public headers + `src/`. Tree data structure lives in libs/core (tree.hpp / tree_node.hpp / tree_cover.hpp).
- `apps/{playground,benchmark,mcp-server,inspect}/` — binaries; mcp-server talks to an OpenAI-compatible LLM endpoint; setr-inspect's `host` subcommand = loopback HTTP web UI (single embedded page in web_page.hpp, no new dependencies).
- `generated/setr/embed/` is BUILD-TIME ONLY (embed_config.h configured into the build tree via SETR_EMBED_CONFIG_DIR) — never create it in the source tree.
- Docs: CONTEXT.md (canonical glossary + code mapping), architecture.md (AT THE REPO ROOT, not docs/), docs/algorithm.md, docs/benchmarks.md, docs/future-work.md, docs/adr/0001–0016 (living docs — update the relevant ADR when a decision changes).
- `corpus/` — benchmark corpora (data dirs untracked); `bench-out/` — benchmark outputs.

## Documentation literacy

- Before designing or adding anything, search for and read the local `/docs` folders — especially the ADRs — plus CONTEXT.md and architecture.md. Base future decisions on the existing architecture and recorded decisions; do not reinvent or contradict them.
- If the docs seem stale or conflicting, do not guess — actively ask for clarification before proceeding.

## Code maintainability

- Before writing code, the coder subagent must output a 2-sentence summary proving it read the relevant documentation (what was read, and how the design follows it) and explaining how the design preserves code maintainability.

## Git hygiene

- Never commit: build/, build-release/, .cache/, .vscode/, .idea/, .kilo/, .opencode/ (opencode tool caches incl. semantic index), .ruff_cache/, archive/, bench-out/, libs/embed/assets/all-minilm-l6-v2/model.onnx. `e2e/` is a manual end-to-end workflow using an external opencode subagent + real LLM — not part of ctest. Within `e2e/`, commit only the shared files (`README.md`, `prompts/`) — never the user-specific data (`test_doc.txt`, `*.db`, `extracted-assertions.md`).
- Use conventional commit message headers (e.g. feat, fix, refactor, docs, perf, chore). Never use the scope modified as the headers such as core or maintain.
