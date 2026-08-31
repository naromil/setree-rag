# ADR-0012: Offset-Aware Summarizer Delivery Contract — Bounded Size Enforcement (E4)

**Status:** Accepted
**Date:** 2026-08-06
**Source:** V0 implementation session (ses_05a7 continuation) — slice-grilling + implementation records
**Resolves:** ADR-0005 §3's open delivery question (how the parent summary is actually produced and how the Parent-Summary Size Constraint is enforced at runtime).
**Amended by:** ADR-0011 (no wire `max_tokens`; transport timeout is a wall-clock bound); ADR-0017 §8 (summarizer input truncation — M becomes M_sent); plus the C1-cap / effective-budget / E4-threshold / re-prompt amendments folded into the body below.

## Context

ADR-0005 §3 locked the (Fb″) offset-aware prompt template and ADR-0006 §2 its calibration. The Parent-Summary Size Constraint (`estimate_tokens(summary(P)) ≤ Σ estimate_tokens(child_i.text)`, CONTEXT.md) is the invariant that makes the hierarchy budget-monotone — the guarantee the query-time budget collapse relies on (ADR-0002 §2 note). The delivery contract — how the summarizer enforces that constraint at runtime — was locked in slice 4c. This body states the current contract; the layered amendment history (C1-cap 2026-08-10, no-wire-cap 2026-08-14, effective-budget-line 2026-08-14, E4-threshold=M 2026-08-14, transport-timeout pointer 2026-08-14, E4 re-prompt 2026-08-24) is folded in.

## Decisions

### 1. Context = children summaries + ε-gated anchors only (C1)

The summarizer prompt contains the children's summary texts and, for children whose ‖fidelity‖ ≥ ε (ADR-0006 §2), the top-k anchor texts found by the (Fb″) walk. Leaves appear ONLY as anchor texts — full subtree dumps are never placed in the prompt. Rejected: dumping subtrees into the prompt (budget blowup, defeats the size constraint, and the anchors already carry the lost-information signal). Children's texts are sent FULL unless their total tokens exceed the target LLM's context window, in which case the inputs are hard-truncated to fit and M becomes the truncated total M_sent at every site that keys to M (ADR-0017 §8).

### 1a. Message layout — five system rules and Child/Anchors blocks

The system message carries five rules: (1) cover every child — nothing any child states may be omitted; (2) for any child with anchors, account for the anchored content (the soft bias-counter, T2 — ADR-0005 §3); (3) representative rewrite, not verbatim restatement; (4) invent no facts; (5) length ≤ B tokens (B = output_budget, Decision 7 — the same figure the budget line's requirement clause states, Decision 2). The user message carries `Child <n>: <text>` lines and `Anchors for child <n>: t1; t2; t3` blocks, followed by the budget line.

### 2. Size enforcement — soft budget, one corrective re-prompt, hard-truncate floor (E4)

The constraint is enforced in three steps, bounded at ≤ 2 LLM calls per summarize:
1. **Soft budget in the prompt**: `Budget: children total ≈ M tokens; your summary must be ≤ B tokens.` — the context clause describes the SOURCE size (M = Σ estimate_tokens of the children actually sent, i.e. M_sent under truncation); the requirement clause states the EFFECTIVE budget B = output_budget = min(M, cap) (see Decision 7), the same figure system rule 5 asks for, so the prompt is self-consistent (byte-identical to the pre-cap wording when the cap is off or non-binding: B = M).
2. **One corrective re-prompt**: if the draft's estimate_tokens exceeds M, re-prompt ONCE with the concrete count (`Your previous summary was X tokens; the limit is M. Rewrite it to be at most M tokens, keeping the same coverage.`) and the same child content. The re-prompt is prompt-cache friendly: it appends the first draft as an ASSISTANT message and the correction line as a NEW USER message — call2 = `[system, user, assistant(first_draft), user(reminder)]` — so the `[system, user]` prefix is byte-identical to call1 and the endpoint can serve call2 from cache (the user message is never mutated).
3. **Hard-truncate floor**: if the corrected draft is still over budget, truncate deterministically at the last whitespace / `.` / `!` / `?` boundary before the character limit 4m+3 (the exact bound that guarantees `estimate_tokens ≤ m` under `size()/4`), raw-cut fallback, trailing whitespace trimmed, NO ellipsis.

The summarizer NEVER returns an over-budget summary. Rejected: unbounded re-prompt loops (cost/latency), accepting over-budget output (breaks the budget-monotone collapse guarantee), truncation as the only mechanism (loses the LLM's chance to fix).

The E4 draft-vs-budget comparison (`estimate_tokens(draft) > M`), the correction line, and the hard-truncate floor (character limit 4·M + 3) all key to the raw children total M = Σ estimate_tokens(child_i.text) — never min(M, cap). The cap is soft-only: it never triggers a re-prompt, never appears in the correction line, and never lowers the truncation floor. This keeps the Parent-Summary Size Constraint (summary ≤ M) mechanically guaranteed: the 4·M + 3 floor bounds every committed draft at ≤ M, so the hierarchy stays budget-monotone.

### 3. Determinism and the wire contract

temperature 0.0. The client NEVER sends `max_tokens` on the wire (ADR-0011 amendment): the request body is `{model, messages, temperature}`, so thinking (`reasoning_content`) is unbounded and never counted — "thinking does not count towards the budget" holds by construction. `content` is the ONLY summary source — the client captures `reasoning_content` (ADR-0011 amendment) for wire fidelity and diagnostics only, and it is NEVER used as summary text (thinking is not a draft, and harvesting it commits degenerate reasoning artifacts). When the first response's content is blank (a model stall — the wire cannot truncate), the draft phase retries ONCE with a byte-identical request: same messages, same temperature, no bound to raise. A retried text still over budget goes straight to deterministic hard truncation (no third call, no E4 re-prompt); a still-blank text commits as-is without throwing (explicit no-fail-loud override for this residual case). Still ≤ 2 LLM calls total.

The client's whole-request transport timeout (`--llm-timeout`, default 600s, `CURLOPT_TIMEOUT_MS` — ADR-0011 amendment) is a wall-clock TIME bound on a single request, entirely outside E4: it bounds how long the endpoint may take, never what it may emit, and it never changes the size chain — soft ask → one corrective re-prompt → hard-truncate floor at 4·M + 3, all keyed to M. The algorithm (E4 at M) remains the sole size truncator; the timeout only decides when a too-slow response is retried (transient) and, after retry exhaustion, throws.

### 4. Mutation discipline — no partial mutation (S3)

The draft is embedded BEFORE any tree mutation (dimension validated); only on success are P.text and P.own_embedding replaced, followed by the whole-tree DP (ADR-0009). Any throw leaves the tree untouched. Rejected: mutate-then-repair.

### 5. Result contract

`SummarizeResult{truncated}` — the flag feeds the RC4 RC2 diagnostics: a truncated draft counts as a failed re-summarization attempt. The summarizer performs NO persistence; the maintenance pass owns saving (one save per pass, not per node).

### 6. Shared token measure

`estimate_tokens(text) = text.size()/4, min 1` lives in core (`tokens.hpp/cpp`) — a single measure shared by the tree-cut budget (query path) and the summarizer (maintenance path), so the collapse guarantee and the size constraint are consistent by construction.

### 7. Soft output cap (C1-cap) — an ASK only, never an enforcement key

`SummarizeOptions` carries a soft OUTPUT budget knob, `summary_token_cap` (ship default `kDefaultSummaryTokenCap` = 100). It implements a bounded-output variant of §2's soft budget without changing the E4 contract: the summarizer is ASKED to produce a shorter summary when the children's raw total is large, while the delivery mechanics stay byte-identical when the cap is off or non-binding.

- **Engagement rule — output_budget = min(M, cap).** When `summary_token_cap > 0` and smaller than the children's raw total M, the cap replaces M as the output budget; with cap = 0 or cap ≥ M the output budget IS M — byte-identical to the pre-cap behavior.
- **Keyed sites.** The output budget drives (i) system rule 5's length limit and (ii) the budget line's requirement clause (B = min(M, cap)). It NEVER keys the E4 draft-vs-budget comparison, the correction line, or the hard-truncate floor — those key to M alone (see §2).
- **Inputs are never touched by the cap.** The cap is an output ASK, not an input truncation; the budget line's context clause keeps M (M_sent under truncation).

## Consequences

1. The Parent-Summary Size Constraint is mechanically enforced: no code path can produce an over-budget parent summary, so ascending to an ancestor never increases context cost.
2. Maintenance cost is bounded at 2 LLM calls per summarize; the hard-truncate floor guarantees the invariant even against a non-compliant model.
3. Deterministic drafts (temperature 0 + deterministic truncation) make tests reproducible and diffs meaningful.
4. The truncated flag gives the RC4 machine a real signal for escalating to re-clustering.
5. The soft output cap shapes the ask (system rule 5 and the budget line's requirement clause) without ever weakening the E4 enforcement keyed to M.
