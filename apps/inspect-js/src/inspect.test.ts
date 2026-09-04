// Parity tests for the pure inspection helpers (src/inspect.ts).
// Float expectations are pinned against the C++ behavior: fmtFloat against
// printf("%.6g") over the float32-widened double (inspect.cpp fmt_float),
// computeFaithfulness against libs/core/src/faithfulness.cpp, sanitizeUtf8 /
// truncateText against apps/inspect/text_utils.cpp, topIndices against the
// inspect.cpp top_indices comparator (loss/fidelity highest-first, NaN-safe
// via only-> comparisons; faithfulness lowest-first, unknown last).

import { describe, expect, test } from "bun:test";

import {
    computeFaithfulness,
    fmtFloat,
    sanitizeUtf8,
    topIndices,
    truncateText,
    type Inspection,
    type NodeInfo,
} from "./inspect.ts";

const fffd = "�";

describe("sanitizeUtf8", () => {
    const clean = (bytes: number[]): string => sanitizeUtf8(Buffer.from(bytes)).toString("utf8");

    test("ascii and valid multibyte sequences pass through", () => {
        expect(clean([0x68, 0x69])).toBe("hi");
        expect(clean([0xc3, 0xa9])).toBe("é");
        expect(clean([0xe2, 0x82, 0xac])).toBe("€");
        expect(clean([0xf0, 0x9d, 0x84, 0x9e])).toBe("𝄞");
        expect(clean([])).toBe("");
    });

    test("lone continuation bytes become one U+FFFD each", () => {
        expect(clean([0x80])).toBe(fffd);
        expect(clean([0x41, 0x80])).toBe(`A${fffd}`);
    });

    test("overlong encodings are invalid", () => {
        expect(clean([0xc0, 0xaf])).toBe(fffd + fffd);
        expect(clean([0xc1, 0xbf])).toBe(fffd + fffd);
        expect(clean([0xe0, 0x80, 0x80])).toBe(fffd + fffd + fffd);
    });

    test("surrogates are invalid", () => {
        expect(clean([0xed, 0xa0, 0x80])).toBe(fffd + fffd + fffd);
    });

    test("codepoints above U+10FFFF are invalid", () => {
        expect(clean([0xf4, 0x90, 0x80, 0x80])).toBe(fffd + fffd + fffd + fffd);
        expect(clean([0xf5, 0x80, 0x80, 0x80])).toBe(fffd + fffd + fffd + fffd);
    });

    test("truncated tail sequence becomes U+FFFD", () => {
        expect(clean([0x41, 0xc3])).toBe(`A${fffd}`);
        // Each failed byte emits one U+FFFD and advances a single byte.
        expect(clean([0xe2, 0x82])).toBe(fffd + fffd);
    });
});

describe("truncateText", () => {
    test("n == 0 disables truncation", () => {
        expect(truncateText("hello world", 0)).toBe("hello world");
    });

    test("short text is unchanged", () => {
        expect(truncateText("hi", 60)).toBe("hi");
    });

    test("long text is cut with an ellipsis", () => {
        expect(truncateText("hello world", 5)).toBe("hello...");
    });

    test("cut backs off over continuation bytes", () => {
        // "héllo" is 6 bytes (h c3 a9 l l o); n=2 lands inside é.
        expect(truncateText("héllo", 2)).toBe("h...");
        expect(truncateText("héllo", 3)).toBe("hé...");
    });

    test("input is sanitized before measuring", () => {
        expect(truncateText("A�", 60)).toBe("A�");
    });
});

describe("fmtFloat", () => {
    // C++ ground truth: snprintf("%.6g", (double)(float)v).
    test.each([
        [0, "0"],
        [1 / 3, "0.333333"],
        [1000000, "1e+06"],
        [1234567, "1.23457e+06"],
        [0.0001, "0.0001"],
        [0.00001, "1e-05"],
        [1e20, "1e+20"],
        [1e21, "1e+21"],
        [123.456, "123.456"],
        [999999, "999999"],
        [123456, "123456"],
        [0.5, "0.5"],
        [-2.5, "-2.5"],
    ])("fmtFloat(f32(%p))", (value: number, expected: string) => {
        expect(fmtFloat(Math.fround(value))).toBe(expected);
    });

    test("non-finite and signed zero", () => {
        expect(fmtFloat(NaN)).toBe("nan");
        expect(fmtFloat(Infinity)).toBe("inf");
        expect(fmtFloat(-Infinity)).toBe("-inf");
        expect(fmtFloat(0)).toBe("0");
        expect(fmtFloat(-0)).toBe("-0");
    });

    test("exact .5 boundary rounds half-up, unlike printf round-half-even", () => {
        // printf("%.6g", 100000.5) prints "100000"; toPrecision(6) rounds the
        // kept digit half-up to "100001". Documented divergence at exact
        // halfway boundaries only; all vectors above agree with the C++ side.
        expect(fmtFloat(Math.fround(100000.5))).toBe("100001");
    });
});

describe("computeFaithfulness", () => {
    test("leaf (empty fidelity) is 100", () => {
        expect(computeFaithfulness([1, 0], [])).toBe(100);
    });

    test("zero-norm fidelity is 100", () => {
        expect(computeFaithfulness([1, 2], [0, 0])).toBe(100);
    });

    test("aligned centroid is 100, orthogonal 0, opposite -100", () => {
        expect(computeFaithfulness([1, 0], [1, 0])).toBe(100);
        expect(computeFaithfulness([1, 0], [-1, 1])).toBe(0);
        expect(computeFaithfulness([1, 0], [-2, 0])).toBe(-100);
    });

    test("60 degrees is 50, 45 degrees is 71", () => {
        expect(computeFaithfulness([1, 0], [-0.5, Math.sqrt(3) / 2])).toBe(50);
        expect(computeFaithfulness([1, 0], [0, 1])).toBe(71);
    });

    test("degenerate norms are unknown (null)", () => {
        // Zero-norm own embedding has no direction.
        expect(computeFaithfulness([0, 0], [1, 0])).toBeNull();
        // Cancelled centroid has no direction.
        expect(computeFaithfulness([1, 0], [-1, 0])).toBeNull();
    });

    test("empty embedding throws like the C++ fail-fast", () => {
        expect(() => computeFaithfulness([], [1])).toThrow(
            "compute_faithfulness: empty own_embedding (use unknown tag)",
        );
    });

    test("dimension mismatch throws", () => {
        expect(() => computeFaithfulness([1, 0], [1])).toThrow(
            "compute_faithfulness: fidelity dimension 1 != embedding dimension 2",
        );
    });
});

function mkNode(id: number, partial: Partial<NodeInfo> = {}): NodeInfo {
    return {
        id,
        text: `node ${id}`,
        isLeaf: true,
        loss: 0,
        fidelityNorm: 0,
        faithfulness: 100,
        subtreeDepth: 0,
        arity: 0,
        depth: 0,
        parent: null,
        childIds: [],
        fidelity: [],
        embeddingDim: 0,
        embedding: [],
        embeddingHead: [],
        ...partial,
    };
}

function mkInspection(nodes: NodeInfo[]): Inspection {
    return {
        nodes,
        rootId: 0,
        nodeCount: nodes.length,
        leafCount: nodes.length,
        internalCount: 0,
        maxDepth: 0,
        maxArity: 0,
        warnings: [],
    };
}

describe("topIndices", () => {
    test("loss ranks highest-first with ascending-id tiebreak", () => {
        const ins = mkInspection([
            mkNode(0, { loss: 1 }),
            mkNode(1, { loss: 3 }),
            mkNode(2, { loss: 3 }),
            mkNode(3, { loss: 2 }),
        ]);
        expect(topIndices(ins, "loss", 3)).toEqual([1, 2, 3]);
    });

    test("fidelity ranks by fidelityNorm highest-first", () => {
        const ins = mkInspection([
            mkNode(0, { fidelityNorm: 0.5 }),
            mkNode(1, { fidelityNorm: 1.5 }),
        ]);
        expect(topIndices(ins, "fidelity", 1)).toEqual([1]);
    });

    test("NaN scores fall through to the id tiebreak", () => {
        const ins = mkInspection([mkNode(0, { loss: NaN }), mkNode(1, { loss: 1 })]);
        expect(topIndices(ins, "loss", 2)).toEqual([0, 1]);
    });

    test("faithfulness ranks lowest-first, unknown last", () => {
        const ins = mkInspection([
            mkNode(0, { faithfulness: 50 }),
            mkNode(1, { faithfulness: null }),
            mkNode(2, { faithfulness: 10 }),
            mkNode(3, { faithfulness: null }),
        ]);
        expect(topIndices(ins, "faithfulness", 4)).toEqual([2, 0, 1, 3]);
        expect(topIndices(ins, "faithfulness", 2)).toEqual([2, 0]);
    });

    test("n larger than the node count returns everything", () => {
        const ins = mkInspection([mkNode(0, { loss: 1 })]);
        expect(topIndices(ins, "loss", 10)).toEqual([0]);
    });
});
