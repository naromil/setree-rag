// Context-window fitting for the chat transcript: the leading system run is
// always kept whole, non-system messages are dropped oldest-first, and a
// message that cannot fit is hard-truncated at a word boundary.
// Ports libs/core/src/tokens.cpp (estimate_tokens) and
// libs/maintain/src/summarize_draft.cpp (hard_truncate).

// Owned here (not in agent.ts) so this module stays import-free; agent.ts
// re-exports the type.
export interface ChatMessage {
    role: "system" | "user" | "assistant";
    content: string;
}

// ~4 characters per token, floored at 1 — every message costs at least one
// token of context (same rule as the C++ estimator).
export function estimateTokens(text: string): number {
    return Math.max(1, Math.floor(text.length / 4));
}

// Tokens reserved for the assembled answer + framing; history never gets them.
export const kContextFramingOverheadTokens = 256;

// Port of summarize_draft.cpp hard_truncate: cut at the byte cap 4*budget+3,
// back up to the last whitespace/sentence boundary inside the cut, then trim
// trailing whitespace. Deliberately suffix-free — callers add their own marker.
export function hardTruncate(text: string, budgetTokens: number): string {
    const hardLimit = Math.min(4 * budgetTokens + 3, text.length);
    let cut = hardLimit; // fallback: raw cut at the limit (mid-word)
    for (let i = 0; i < hardLimit; ++i) {
        if (/\s|[.!?]/u.test(text[i])) cut = i + 1;
    }
    // Trimming never increases the token estimate.
    return text.slice(0, cut).replace(/\s+$/u, "");
}

export function fitHistoryToWindow(messages: ChatMessage[], contextWindow: number): ChatMessage[] {
    if (messages.length === 0) return [];
    let firstNonSystem = 0;
    let systemTokens = 0;
    while (firstNonSystem < messages.length && messages[firstNonSystem].role === "system") {
        systemTokens += estimateTokens(messages[firstNonSystem].content);
        ++firstNonSystem;
    }
    const system = messages.slice(0, firstNonSystem);
    const rest = messages.slice(firstNonSystem);
    if (rest.length === 0) return system;

    let budget = contextWindow - systemTokens - kContextFramingOverheadTokens;
    if (budget < 0) budget = 0;

    // Newest-first walk: keep a whole message while the running total fits.
    let total = 0;
    let keepFrom = rest.length;
    for (let i = rest.length - 1; i >= 0; --i) {
        total += estimateTokens(rest[i].content);
        if (total > budget) break;
        keepFrom = i;
    }
    if (keepFrom === rest.length) {
        // Even the newest message alone exceeds the budget: keep exactly it,
        // truncated to the byte cap (3 chars when the budget is 0).
        const last = rest[rest.length - 1];
        return [
            ...system,
            {
                role: last.role,
                content: hardTruncate(last.content, budget) + "\n[...truncated]",
            },
        ];
    }
    return [...system, ...rest.slice(keepFrom)];
}
