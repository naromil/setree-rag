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
2. **One corrective re-prompt**: if the draft's estimate_tokens exceeds M, re-prompt ONCE with the concrete count (`Your previous summary was X tokens; the limit is M. Rewrite it to be at most M tokens, keeping the same coverage.`) and the same child content. The re-prompt is prompt-cache friendly: it appends the first draft as an ASSISTANT message and the correction line as a NEW USER message — call2 = `[system, user, assistant(first_draft), user(reminder)]` — so the `[system, user]` prefix is byte-identical to call1 and the endpoint can serve call2 from cache (the user message is never mutated).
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

## Amendment (no wire cap): identical-request blank retry — replaces Decision 3's raised-bound contract

Date: 2026-08-14

The client no longer sends `max_tokens` on the wire at all (ADR-0011 amendment): the request body is `{model, messages, temperature}`, the summarizer sets no first-call transport bound `2M + 64`, and the blank-content retry no longer raises a bound to `4M + 256`. Length is enforced exactly as Decision 2's E4 chain describes — soft ask in the prompt → ONE corrective re-prompt → hard-truncate floor — plus the identical-request blank retry below; the wire never truncates. Thinking (`reasoning_content`) is unbounded and never counted, so "thinking does not count towards the budget" holds by construction. Decision 3's raised-bound text above is superseded by this amendment; no earlier decision text is rewritten.

1. **Blank content → ONE byte-identical-request retry.** When the first response's content is blank (a model stall — the wire cannot truncate), the draft phase retries ONCE with a byte-identical request: same messages, same temperature, no bound to raise. A retried text still over budget goes straight to deterministic hard truncation (no third call, no E4 re-prompt); a still-blank text commits as-is without throwing (Decision 3's no-fail-loud override, unchanged). Still ≤ 2 LLM calls total.
2. **C1-cap keyed sites, revised.** The earlier amendment's item 2(iv) — transport `max_tokens = 2·cap + 64` on the first call raised to `4·cap + 256` on the blank retry — is replaced by nothing: with no wire cap, the output budget keys only (i) system rule 5's length limit, (ii) the E4 draft-vs-budget comparison and its correction line, and (iii) the hard-truncate floor (character limit 4·cap + 3). The engagement rule (output_budget = min(M, cap)) and the byte-identical-uncapped behavior when the cap is off or non-binding are unchanged.

## Amendment (effective budget line): the user budget line states min(M, cap)

Date: 2026-08-14

The C1-cap amendment's item 3 said the `Budget: children total ≈ M tokens` line keeps the raw M "per Decision 2 item 1 (§2.1)". That wording was the bug: when the cap engages (upper tree levels, M ≈ 150-325, cap 100), the user line demanded "≤ M tokens" while system rule 5 and the (E4) machinery keyed to the cap — the model targets M, overproduces, the E4 re-prompt fails, and the hard-truncate floor cuts mid-sentence (observed in rebuild #6: root and both depth-1 nodes truncated at the 4·100+3 char limit). The soft ask must match what E4 enforces.

1. **The requirement clause states the EFFECTIVE budget.** The budget line reads `Budget: children total ≈ M tokens; your summary must be ≤ B tokens.` where B = output_budget = min(M, cap) — the SAME figure system rule 5, the E4 draft-vs-budget comparison, the correction line, and the hard-truncate floor key to. System rule 5 is unchanged.
2. **The context clause keeps the raw M.** "children total ≈ M tokens" still describes the SOURCE size (M = Σ estimate_tokens of the children, computed by the guard pass); the cap never rewrites it and never truncates inputs — children are still always sent full.
3. **Uncapped behavior unchanged.** When the cap is off (cap = 0) or non-binding (cap ≥ M), output_budget == M and the line reads byte-identically to the pre-cap wording ("your summary must be ≤ M tokens"). The C1-cap amendment's item 3 is superseded only where it said the requirement clause keeps the raw M; its engagement rule and byte-identical-uncapped claim are unchanged.

## Amendment (E4 threshold = M): enforcement keys to the raw children total, never the cap

Date: 2026-08-14

The C1-cap amendment's item 2 keyed the E4 machinery to the output budget min(M, cap). That coupling was the bug: with the cap engaged, a draft that still FIT the raw children total M — and therefore satisfied the Parent-Summary Size Constraint — was compared against the cap, re-prompted with a correction line naming the cap, and finally truncated at the 4·cap + 3 floor. The enforcement threshold is now the raw children total M, exactly the figure the Parent-Summary Size Constraint is stated against. No earlier decision text is rewritten.

1. **Enforcement keys to M alone.** The E4 draft-vs-budget comparison (`estimate_tokens(draft) > M`), the correction line, and the hard-truncate floor (character limit 4·M + 3) all key to the raw children total M = Σ estimate_tokens(child_i.text) — never min(M, cap). The C1-cap amendment's item 2 keyed-sites list — and the effective-budget amendment's item 1 clause restating the same keyed sites — is superseded for the comparison, correction-line, and floor sites.
2. **The cap is soft-only.** `summary_token_cap` remains the optimistic ask in system rule 5 and the budget line's requirement clause (the effective-budget amendment's requirement-clause wording is unchanged), but it never triggers a re-prompt, never appears in the correction line, and never lowers the truncation floor.
3. **Invariants preserved.** The Parent-Summary Size Constraint (summary ≤ M) remains mechanically guaranteed: the 4·M + 3 hard-truncate floor still bounds every committed draft at ≤ M, so the hierarchy stays budget-monotone. The ≤ 2 LLM-call bound, the identical-request blank retry, and the no-fail-loud residual-blank commit are unchanged.
4. **The no-wire-cap amendment (2026-08-14) is unaffected.** With no `max_tokens` on the wire, M is the single in-process enforcement threshold; the soft cap only shapes the ask.

## Amendment (transport timeout is not size machinery): pointer only

Date: 2026-08-14

The client's whole-request transport timeout (`--llm-timeout`, default 600s, `CURLOPT_TIMEOUT_MS` — ADR-0011 amendment) is a wall-clock TIME bound on a single request, entirely outside E4: it bounds how long the endpoint may take, never what it may emit, and it never changes the size chain — soft ask → one corrective re-prompt → hard-truncate floor at 4·M + 3, all keyed to M. The no-wire-cap contract and the identical-request blank retry are unchanged. The algorithm (E4 at M) remains the sole size truncator; the timeout only decides when a too-slow response is retried (transient) and, after retry exhaustion, throws.

## Amendment (E4 re-prompt as assistant + user reminder): prompt-cache friendly

Date: 2026-08-24

The one corrective re-prompt (Decision 2 item 2) no longer mutates the user message. It now appends the first draft as an ASSISTANT message and the correction line as a NEW USER message — call2 = `[system, user, assistant(first_draft), user(reminder)]` — so the `[system, user]` prefix is byte-identical to call1 and the endpoint can serve call2 from cache. The correction line is simplified (the draft is now visible in context): `Your previous summary was X tokens; the limit is M. Rewrite it to be at most M tokens, keeping the same coverage.` The ≤ 2 LLM-call bound, the no-wire-cap contract (ADR-0011), the identical-request blank retry (unchanged — it still sends the SAME messages, distinct from this E4 re-prompt), and both no-fail-loud fallbacks are preserved. The wire client is unchanged: `target_llm.hpp` already documents the system/user/assistant tri-state and `openai_compatible_llm.cpp` serializes roles generically.
