// Parity tests for the pure inspection helpers (src/inspect.ts).
// Float expectations pin the documented C++-parity behavior: fmtFloat against
// printf("%.6g") over the float32-widened double, computeFaithfulness against
// libs/core/src/faithfulness.cpp, and the strict UTF-8/truncation rules for
// sanitizeUtf8/truncateText. topIndices pins the comparator semantics:
// loss/fidelity highest-first, NaN-safe via only-> comparisons; faithfulness
// lowest-first, unknown last.

import { describe, expect, test } from "bun:test";

import {
    computeFaithfulness,
    fmtFloat,
    formatJson,
    loadInspection,
    nodeToJson,
    sanitizeUtf8,
    topIndices,
    truncateText,
    type Inspection,
    type NodeInfo,
} from "../src/inspect.ts";
import type { LoadedNode, LoadedTree } from "../src/store.ts";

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

// ---------------------------------------------------------------------------
// loadInspection: the pre-order walk, its warnings, and the --node lookup.
// ---------------------------------------------------------------------------
function mkLoadedNode(id: number, partial: Partial<LoadedNode> = {}): LoadedNode {
    return {
        id,
        text: `node ${id}`,
        isLeaf: true,
        fidelity: [],
        loss: 0,
        subtreeDepth: 0,
        embedding: [],
        childIds: [],
        ...partial,
    };
}

function mkTree(nodes: LoadedNode[], root = 0): LoadedTree {
    return { nodes, root };
}

describe("loadInspection walk", () => {
    test("counts, depths, parents and arity follow the pre-order walk", () => {
        const tree = mkTree([
            mkLoadedNode(0, { isLeaf: false, childIds: [1, 2], subtreeDepth: 1 }),
            mkLoadedNode(1, { childIds: [] }),
            mkLoadedNode(2, { isLeaf: false, childIds: [3], subtreeDepth: 1 }),
            mkLoadedNode(3, {}),
        ]);
        const ins = loadInspection(tree, undefined, true);
        expect(ins.nodes.map((info) => info.id)).toEqual([0, 1, 2, 3]);
        expect(ins.nodes.map((info) => info.depth)).toEqual([0, 1, 1, 2]);
        expect(ins.nodes.map((info) => info.parent)).toEqual([null, 0, 0, 2]);
        expect(ins.nodeCount).toBe(4);
        expect(ins.leafCount).toBe(2);
        expect(ins.internalCount).toBe(2);
        expect(ins.maxDepth).toBe(2);
        expect(ins.maxArity).toBe(2);
        expect(ins.warnings).toEqual([]);
    });

    test("a node reachable twice is reported once and warns about a cycle", () => {
        // 2 is a child of both 0 and 1: the walk revisits it.
        const tree = mkTree([
            mkLoadedNode(0, { isLeaf: false, childIds: [1, 2] }),
            mkLoadedNode(1, { isLeaf: false, childIds: [2] }),
            mkLoadedNode(2, {}),
        ]);
        const ins = loadInspection(tree, undefined, true);
        expect(ins.nodes.map((info) => info.id)).toEqual([0, 1, 2]);
        expect(ins.nodeCount).toBe(3);
        expect(ins.warnings).toEqual(["[cycle] node 2 revisited"]);
        // The push-time parent overwrite: the last edge pushed wins.
        expect(ins.nodes[2]!.parent).toBe(1);
    });

    test("a missing root row warns and walks from node 0", () => {
        const ins = loadInspection(mkTree([mkLoadedNode(0)]), undefined, false);
        expect(ins.warnings).toEqual(["no root row; walking from node 0"]);
        expect(ins.nodeCount).toBe(1);
    });

    test("a node outside the root subtree is only reported when requested", () => {
        const tree = mkTree([
            mkLoadedNode(0, { isLeaf: false, childIds: [1] }),
            mkLoadedNode(1, {}),
            mkLoadedNode(2, { text: "orphan" }),
        ]);
        const walked = loadInspection(tree, undefined, true);
        expect(walked.nodes.map((info) => info.id)).toEqual([0, 1]);
        expect(walked.nodeCount).toBe(2);

        const wanted = loadInspection(tree, 2, true);
        expect(wanted.nodes.map((info) => info.id)).toEqual([0, 1, 2]);
        expect(wanted.nodes[2]!.text).toBe("orphan");
        expect(wanted.nodes[2]!.parent).toBeNull();
    });

    test("an unknown --node id throws instead of dumping a partial tree", () => {
        expect(() => loadInspection(mkTree([mkLoadedNode(0)]), 5, true)).toThrow(
            "unknown node id 5",
        );
    });

    test("low faithfulness and dimension mismatches warn per node", () => {
        const tree = mkTree([
            mkLoadedNode(0, { isLeaf: false, childIds: [1, 2] }),
            // emb (-1, 0), centroid (0,0)? no: fidelity (-1,0) makes cos -1.
            mkLoadedNode(1, { embedding: [1, 0], fidelity: [-2, 0] }),
            mkLoadedNode(2, { embedding: [1, 0], fidelity: [1] }),
        ]);
        const ins = loadInspection(tree, undefined, true);
        expect(ins.warnings).toEqual([
            "node 1 low faithfulness -100%",
            "node 2 faithfulness unknown (embedding/fidelity dim mismatch)",
        ]);
    });

    test("an empty node list yields an empty inspection", () => {
        const ins = loadInspection({ nodes: [], root: 0 }, undefined, true);
        expect(ins.nodeCount).toBe(0);
        expect(ins.nodes).toEqual([]);
        expect(ins.warnings).toEqual([]);
    });
});

// ---------------------------------------------------------------------------
// formatJson / nodeToJson: the two JSON shapes share one field projection, and
// the host route's bytes are the CLI's minus the ".0" float rendering.
// ---------------------------------------------------------------------------
describe("formatJson and nodeToJson node shapes", () => {
    const ins = mkInspection([
        mkNode(0, { fidelityNorm: 0.5, parent: null, depth: 0 }),
        mkNode(1, {
            isLeaf: false,
            loss: 2,
            depth: 1,
            parent: 0,
            childIds: [0],
            fidelity: [0.25, 0],
            embedding: [1, 0, 0],
            embeddingHead: [1, 0, 0],
            embeddingDim: 3,
            faithfulness: null,
        }),
    ]);

    test("the CLI node shape keeps nlohmann float rendering and sorted keys", () => {
        const text = formatJson(ins, false, 1);
        expect(text.endsWith("\n")).toBe(true);
        // Whole numbers carry ".0"; keys are sorted at every level.
        expect(text).toContain('"loss": 2.0');
        expect(text).toContain('"fidelity": [\n      0.25,\n      0.0\n    ]');
        expect(text).toContain('"faithfulness": null');
        const parsed: Record<string, unknown> = JSON.parse(text);
        expect(Object.keys(parsed)).toEqual(["meta", "node"]);
        const node = parsed["node"] as Record<string, unknown>;
        expect(Object.keys(node)).toEqual([
            "arity",
            "child_ids",
            "depth",
            "embedding_dim",
            "embedding_head",
            "faithfulness",
            "fidelity",
            "fidelity_norm",
            "id",
            "loss",
            "parent",
            "subtree_depth",
            "text",
            "type",
        ]);
        expect(node["child_ids"]).toEqual([0]);
        expect(node["embedding_head"]).toEqual([1, 0, 0]);
        expect(node["own_embedding"]).toBeUndefined();
    });

    test("--json --node --full-vectors adds own_embedding only", () => {
        const node = (JSON.parse(formatJson(ins, true, 1)) as Record<string, unknown>)[
            "node"
        ] as Record<string, unknown>;
        expect(node["own_embedding"]).toEqual([1, 0, 0]);
        expect(Object.keys(node)).toContain("own_embedding");
    });

    test("the list dump omits the per-node detail fields unless full vectors are on", () => {
        const plain = JSON.parse(formatJson(ins, false, undefined)) as {
            nodes: Array<Record<string, unknown>>;
        };
        expect(plain.nodes.map((node) => "child_ids" in node)).toEqual([false, false]);
        expect(plain.nodes.map((node) => "own_embedding" in node)).toEqual([false, false]);
        const full = JSON.parse(formatJson(ins, true, undefined)) as {
            nodes: Array<Record<string, unknown>>;
        };
        expect(full.nodes.map((node) => "own_embedding" in node)).toEqual([true, true]);
        expect(full.nodes[1]!["fidelity"]).toEqual([0.25, 0]);
    });

    test("an unknown --node id throws rather than emitting an empty node", () => {
        expect(() => formatJson(ins, false, 42)).toThrow("unknown node id 42");
    });

    test("nodeToJson mirrors the CLI field set with JSON.stringify floats", () => {
        const node = nodeToJson(ins.nodes[1]!, true);
        expect(Object.keys(node)).toEqual([
            "arity",
            "child_ids",
            "depth",
            "embedding_dim",
            "embedding_head",
            "faithfulness",
            "fidelity",
            "fidelity_norm",
            "id",
            "loss",
            "own_embedding",
            "parent",
            "subtree_depth",
            "text",
            "type",
        ]);
        // Whole numbers stay bare on the host routes (documented divergence).
        expect(node["loss"]).toBe(2);
        expect(JSON.stringify({ loss: node["loss"] })).toBe('{"loss":2}');
        expect(node["own_embedding"]).toEqual([1, 0, 0]);
    });
});
