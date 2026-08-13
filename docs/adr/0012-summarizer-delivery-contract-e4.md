# ADR-0012: Offset-Aware Summarizer Delivery Contract — Bounded Size Enforcement (E4)

**Status:** Accepted
**Date:** 2026-08-06
**Source:** V0 implementation session (ses_05a7 continuation) — slice-grilling + implementation records
**Resolves:** ADR-0005 §3's open delivery question (how the parent summary is actually produced and how the Parent-Summary Size Constraint is enforced at runtime).

## Context

ADR-0005 §3 locked the (Fb″) offset-aware prompt template and ADR-0006 §2 its calibration. The Parent-Summary Size Constraint (`estimate_tokens(summary(P)) ≤ Σ estimate_tokens(child_i.text)`, CONTEXT.md) is the invariant that makes the hierarchy budget-monotone — the guarantee the query-time budget collapse relies on (ADR-0002 §2 note). The delivery contract — how the summarizer enforces that constraint at runtime — was locked in slice 4c.

## Decisions

### 1. Context = children summaries + ε-gated anchors only (C1)

The summarizer prompt contains the children's summary texts and, for children whose ‖fidelity‖ ≥ ε (ADR-0006 §2), the top-k anchor texts found by the (Fb″) walk. Leaves appear ONLY as anchor texts — full subtree dumps are never placed in the prompt. Rejected: dumping subtrees into the prompt (budget blowup, defeats the size constraint, and the anchors already carry the lost-information signal).

### 2. Size enforcement — soft budget, one corrective re-prompt, hard-truncate floor (E4)

The constraint is enforced in three steps, bounded at ≤ 2 LLM calls per summarize:
1. **Soft budget in the prompt**: `Budget: children total ≈ M tokens; your summary must be ≤ M tokens.` (M = sum of the children's estimate_tokens).
2. **One corrective re-prompt**: if the draft's estimate_tokens exceeds M, re-prompt ONCE with the concrete count (`Your previous response was X tokens; the limit is M. Rewrite the summary so it is at most M tokens, keeping the same coverage.`) and the same child content.
3. **Hard-truncate floor**: if the corrected draft is still over budget, truncate deterministically at the last whitespace / `.` / `!` / `?` boundary before the character limit 4m+3 (the exact bound that guarantees `estimate_tokens ≤ m` under `size()/4`), raw-cut fallback, trailing whitespace trimmed, NO ellipsis.

The summarizer NEVER returns an over-budget summary. Rejected: unbounded re-prompt loops (cost/latency), accepting over-budget output (breaks the budget-monotone collapse guarantee), truncation as the only mechanism (loses the LLM's chance to fix).

### 3. Determinism

temperature 0.0; the transport `max_tokens` is set to `2M + 64` on the first call — a wire bound only, NOT a size guarantee: on reasoning models (deepseek-v4-flash, qwen3) the thinking tokens in `reasoning_content` count against `max_tokens`, so a model that saturates it returns `content: ""` (finish_reason "length"). `content` is the ONLY summary source — the client captures `reasoning_content` (ADR-0011 amendment) for wire fidelity and diagnostics only, and it is NEVER used as summary text (thinking is not a draft, and harvesting it commits degenerate reasoning artifacts). When the first response's content is blank, the transport bound is raised ONCE to `4M + 256` — room for the model to finish thinking AND emit real content — and the call is retried with the same original user content (never more than 2 calls total). The real ≤ M bound is enforced in-process (E4); a residual empty draft after both calls is committed without throwing (explicit no-fail-loud override for this residual case).

### 4. Mutation discipline — no partial mutation (S3)

The draft is embedded BEFORE any tree mutation (dimension validated); only on success are P.text and P.own_embedding replaced, followed by the whole-tree DP (ADR-0009). Any throw leaves the tree untouched. Rejected: mutate-then-repair.

### 5. Result contract

`SummarizeResult{truncated}` — the flag feeds the RC4 RC2 diagnostics: a truncated draft counts as a failed re-summarization attempt. The summarizer performs NO persistence; the maintenance pass owns saving (one save per pass, not per node).

### 6. Shared token measure

`estimate_tokens(text) = text.size()/4, min 1` lives in core (`tokens.hpp/cpp`) — a single measure shared by the tree-cut budget (query path) and the summarizer (maintenance path), so the collapse guarantee and the size constraint are consistent by construction.

## Consequences

1. The Parent-Summary Size Constraint is mechanically enforced: no code path can produce an over-budget parent summary, so ascending to an ancestor never increases context cost.
2. Maintenance cost is bounded at 2 LLM calls per summarize; the hard-truncate floor guarantees the invariant even against a non-compliant model.
3. Deterministic drafts (temperature 0 + deterministic truncation) make tests reproducible and diffs meaningful.
4. The truncated flag gives the RC4 machine a real signal for escalating to re-clustering.

## Amendment (C1-cap): soft output budget — bounded-output variant of §2

Date: 2026-08-10

`SummarizeOptions` gained a soft OUTPUT budget knob, `summary_token_cap` (ship default `kDefaultSummaryTokenCap` = 100). It implements a bounded-output variant of §2's soft budget without changing the E4 contract: the summarizer is ASKED to produce a shorter summary when the children's raw total is large, while the delivery mechanics stay byte-identical when the cap is off or non-binding. No earlier decision text is rewritten.

1. **Engagement rule — output_budget = min(M, cap).** When `summary_token_cap > 0` and smaller than the children's raw total M = Σ estimate_tokens(child_i.text), the cap replaces M as the output budget; with cap = 0 or cap ≥ M the output budget IS M — byte-identical to the pre-cap behavior.
2. **Four keyed sites.** The output budget drives (i) system rule 5's length limit, (ii) the E4 draft-vs-budget comparison and its correction line, (iii) the hard-truncate floor (character limit 4·cap + 3), and (iv) the transport `max_tokens = 2·cap + 64` on the first call; the one blank-content retry (Decision 3: content-only, no reasoning harvesting) raises it to `4·cap + 256` — still ≤ 2 calls total.
3. **Inputs are never touched.** Children's texts are always sent FULL — the cap is an output ASK, not an input truncation — and the `Budget: children total ≈ M tokens` line keeps the raw M per Decision 2 item 1 (§2.1). The soft-budget prompt of §2, the one corrective re-prompt, the hard-truncate floor, and the ≤ 2 LLM-call bound are unchanged; only the number the model is asked to hit changes.
