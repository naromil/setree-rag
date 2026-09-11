# ADR-0008: v0 Embedder Stack — all-MiniLM-L6-v2, Hand-Rolled WordPiece, In-Process CPU ONNX Runtime

**Status:** Accepted
**Date:** 2026-08-06
**Source:** V0 implementation session (ses_05a7 continuation) — slice-grilling + implementation records
**Resolves:** ADR-0002 §4's open "E1" slot (which concrete frozen embedder ships in v0).

## Context

ADR-0002 §4 locked E1 as "a frozen off-the-shelf sentence embedding model, vendor-agnostic and swappable via interface" but did not name a concrete model. The query-time latency budget (ADR-0005 §5: P50 ≤ 100ms, P99 ≤ 1000ms, hard cap 1000ms) requires an in-process embedder: the prompt is embedded exactly once per retrieve, and the budget math assumed a 5–15ms embedding cost. During v0 implementation (slice 3) the concrete model, the tokenizer strategy, and the execution provider were locked.

## Decisions

### 1. Model — all-MiniLM-L6-v2 (d_emb = 384)

The sentence-transformers all-MiniLM-L6-v2 model (22M params) ships v0. Rationale: 384-dim embeddings halve every stored vector compared to 768-dim alternatives (fidelity vectors, own_embeddings, persisted blobs); its WordPiece vocabulary permits a small self-contained tokenizer (see §2); CPU inference is ~10ms per embed in Release, trivially inside the budget. Embedding = mean pooling over attended tokens followed by L2 normalization (matches the model card's pooling config). Alternatives rejected: bge / gte / e5 families (768-dim or larger; SentencePiece vocabularies in several cases; no v0 benefit), and any model needing 512-dim storage.

### 2. Tokenizer — hand-rolled minimal WordPiece

ONNX Runtime does not tokenize, so the tokenizer is the missing piece. v0 ships a hand-rolled minimal WordPiece tokenizer replicating the model's BertTokenizer-uncased configuration exactly: clean_text + handle_chinese_chars + lowercase + strip accents; BertPreTokenizer (split on whitespace and punctuation); WordPiece with `##` prefix and max_input_chars_per_word = 100; special ids [PAD]=0, [UNK]=100, [CLS]=101, [SEP]=102, [MASK]=103; max_seq_length 256 word pieces with the two special slots reserved (sentence-transformers default truncation). Alternatives rejected: (a) Hugging Face `tokenizers` C++ via FetchContent — drags a Rust toolchain requirement into every consumer build; (b) sentencepiece — not installed system-wide, and MiniLM is WordPiece-based, not SentencePiece-based; (c) linking a Python runtime's tokenizer — anti-pattern. The hand-rolled tokenizer is pure (vocab + text in, ids out), deterministic, and carries zero new build dependencies. Correctness is guarded by a cross-validation against the reference `tokenizers` library on 4,000 randomized strings (0 mismatches after stripping reference padding; the exercise surfaced and fixed a Greek uppercase Π→π case-folding bug).

### 3. Execution provider — in-process CPU EP

The embedder runs in-process on the CPU execution provider of the system ONNX Runtime (onnxruntime-cpu 1.27.1, linked via find_package(onnxruntime) / pkg-config libonnxruntime). ~10ms per embed in Release is well within the P50 ≤ 100ms query target. GPU/CUDA EP is rejected for v0: the installed ORT build ships no CUDA provider, switching would require an ORT reinstall plus cuDNN plus EP registration, and nothing in v0 needs it — revisit only if maintenance batch-embedding becomes a throughput bottleneck.

### 4. Asset management — vocab committed, model fetched

`vocab.txt` (30,522 entries, ~231KB) is committed to the repo under `libs/embed/assets/all-minilm-l6-v2/`. The model file (`model.onnx`, ~90MB unoptimized export) is NOT committed: it is fetched by `scripts/fetch_all_minilm_l6_v2.sh` (idempotent, curl with Python-urllib fallback, pinned to the sentence-transformers/all-MiniLM-L6-v2 repository) and excluded via .gitignore. Runtime resolution order, per asset: the explicit per-file env var (`SETR_ALL_MINILM_MODEL_PATH` / `SETR_ALL_MINILM_VOCAB_PATH` — a given path always wins) → `SETR_ALL_MINILM_ASSET_DIR` (the shared directory override, also honored by `scripts/fetch_all_minilm_l6_v2.sh`) → the compiled-in asset directory (embed_config.h, itself configurable at configure time via `-DSETR_ALL_MINILM_ASSET_DIR=...`); `libs/embed/src/onnx_embedder.cpp:57-72`. The constructor fails fast with std::runtime_error when the model is absent, so a setr consumer without the asset gets a clear error at startup, not a mystery at query time.

### 5. Embedding contract

`OnnxEmbedder` implements `setr::core::Embedder` (embed / dim / embed_normalized). dim() = 384. Every boundary that consumes an embedding or a stored fidelity vector validates the dimension against embedder.dim() and fails fast (std::logic_error) on mismatch.

## Consequences

1. d_emb = 384 everywhere in v0; the 768-dim figures used in earlier ADR examples were illustrative, not binding.
2. Swapping the embedder = new model + tokenizer + assets behind the unchanged `Embedder` interface; the two auto-computed calibration baselines (ADR-0006 §1–§2) are scale-adaptive, so the swap does not invalidate the gate design (only the empirical placeholders τ, β, α₁ may need re-tuning).
3. Tokenizer correctness is load-bearing; the 4,000-string cross-validation is the guard against silent drift.
4. v0 is English-centric: the lowercasing/accent-stripping Unicode subsets are non-exhaustive (documented in code); CJK and Greek are handled by the rules that matter (chinese-chars spacing, full case-folding), other scripts are best-effort.
