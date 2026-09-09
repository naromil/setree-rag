// guardrails tests: token estimate, hard truncation boundary rule, and
// history fitting (oldest dropped first, system kept, budget-0 truncation).

import { describe, expect, test } from "bun:test";

import {
    estimateTokens,
    fitHistoryToWindow,
    hardTruncate,
    kContextFramingOverheadTokens,
    type ChatMessage,
} from "../../src/chat/guardrails.ts";

describe("estimateTokens", () => {
    test("empty string floors at 1", () => {
        expect(estimateTokens("")).toBe(1);
    });

    test("short strings floor at 1", () => {
        // 5/4 floors to 1: the estimator is floor(len/4) with a floor of 1.
        expect(estimateTokens("abcd")).toBe(1);
        expect(estimateTokens("abcde")).toBe(1);
        expect(estimateTokens("abcde" + "x")).toBe(1);
        expect(estimateTokens("abcdefgh")).toBe(2);
    });

    test("long strings floor-divide by 4", () => {
        expect(estimateTokens("x".repeat(1000))).toBe(250);
        expect(estimateTokens("x".repeat(1003))).toBe(250);
    });
});

describe("hardTruncate", () => {
    test("cuts at word boundary inside the cap", () => {
        // Cap = 4*3+3 = 15: last whitespace before 15 is at index 11.
        expect(hardTruncate("hello world rest of it", 3)).toBe("hello world");
    });

    test("sentence punctuation is a boundary", () => {
        // Cap = 15: last boundary before 15 is the space at index 9.
        expect(hardTruncate("One. Two. Three. Four!", 3)).toBe("One. Two.");
    });

    test("raw cut mid-word when no boundary exists", () => {
        expect(hardTruncate("abcdefghij", 1)).toBe("abcdefg");
    });

    test("short text returned whole", () => {
        expect(hardTruncate("tiny", 100)).toBe("tiny");
    });

    test("budget 0 cuts to 3 chars", () => {
        expect(hardTruncate("abcdef", 0)).toBe("abc");
    });

    test("trailing whitespace at the boundary is trimmed", () => {
        expect(hardTruncate("keep this  and more text after the cap", 2)).toBe("keep this");
    });
});

describe("fitHistoryToWindow", () => {
    const kBig = "x".repeat(400); // 100 tokens

    test("empty history returns empty array", () => {
        expect(fitHistoryToWindow([], 1000)).toEqual([]);
    });

    test("short history returned as a NEW equal array", () => {
        const history: ChatMessage[] = [
            { role: "system", content: "sys" },
            { role: "user", content: "hi" },
        ];
        const fitted = fitHistoryToWindow(history, 1000);
        expect(fitted).toEqual(history);
        expect(fitted).not.toBe(history);
    });

    test("oldest non-system dropped first, system kept", () => {
        const history: ChatMessage[] = [
            { role: "system", content: "s" }, // 1 token
            { role: "user", content: "u1" + kBig }, // 101
            { role: "assistant", content: "a1" + kBig }, // 101
            { role: "user", content: "u2" }, // 1
        ];
        // Budget = 1024 - 1 - 256 = 767: both big messages fit.
        expect(fitHistoryToWindow(history, 1024).length).toBe(4);
        // Budget = 256 - 1 - 256 = -1 -> 0: only the truncated last message.
        const tiny = fitHistoryToWindow(history, 256);
        expect(tiny.length).toBe(2);
        expect(tiny[0]?.content).toBe("s");
        expect((tiny[1]?.content ?? "").endsWith("[...truncated]")).toBe(true);
    });

    test("original array never mutated", () => {
        const history: ChatMessage[] = [
            { role: "user", content: kBig },
            { role: "user", content: "tiny" },
        ];
        const snapshot = JSON.parse(JSON.stringify(history)) as ChatMessage[];
        fitHistoryToWindow(history, 10);
        expect(history).toEqual(snapshot);
    });

    test("drops oldest while budget shrinks", () => {
        const history: ChatMessage[] = [
            { role: "user", content: "u" + kBig }, // 101
            { role: "assistant", content: "a" + kBig }, // 101
            { role: "user", content: "latest question" }, // 4
        ];
        // Budget = 400 - 256 = 144: newest + one 101-token message fit.
        const fitted = fitHistoryToWindow(history, 400);
        expect(fitted.map((m) => m.content)).toEqual(["a" + kBig, "latest question"]);
    });

    test("single huge message truncated with suffix at a boundary", () => {
        const words = Array.from({ length: 100 }, (_, i) => `word${i}`).join(" ");
        const history: ChatMessage[] = [{ role: "user", content: words }];
        const fitted = fitHistoryToWindow(history, kContextFramingOverheadTokens);
        expect(fitted.length).toBe(1);
        expect(fitted[0]?.content.endsWith("[...truncated]")).toBe(true);
        const body = fitted[0]?.content.slice(0, -"\n[...truncated]".length) ?? "";
        expect(estimateTokens(body)).toBeLessThanOrEqual(kContextFramingOverheadTokens);
        // The cut lands after a word boundary, not mid-word.
        expect(body.endsWith("word")).toBe(false);
        expect(words.startsWith(body)).toBe(true);
    });

    test("system-only history returns just the system messages", () => {
        const history: ChatMessage[] = [
            { role: "system", content: "s1" },
            { role: "system", content: "s2" },
        ];
        expect(fitHistoryToWindow(history, 1)).toEqual(history);
    });

    test("tiny window (smaller than system+overhead) keeps truncated last", () => {
        const history: ChatMessage[] = [
            { role: "system", content: "sys prompt text here" },
            { role: "user", content: "hello world this is long enough" },
            { role: "user", content: "final" },
        ];
        const fitted = fitHistoryToWindow(history, 10);
        expect(fitted.length).toBe(2);
        expect(fitted[0]?.role).toBe("system");
        expect(fitted[1]?.content).toBe("fin\n[...truncated]");
    });
});
