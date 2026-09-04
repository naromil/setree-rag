import type { LoadedTree } from "./store.ts";
import { formatJsonFloat } from "./json_float.ts";
export interface NodeInfo {
    id: number;
    text: string;
    isLeaf: boolean;
    loss: number;
    fidelityNorm: number;
    faithfulness: number | null;
    subtreeDepth: number;
    arity: number;
    depth: number;
    parent: number | null;
    childIds: number[];
    fidelity: number[];
    embeddingDim: number;
    embedding: number[];
    embeddingHead: number[];
}

export interface Inspection {
    nodes: NodeInfo[];
    rootId: number;
    nodeCount: number;
    leafCount: number;
    internalCount: number;
    maxDepth: number;
    maxArity: number;
    warnings: string[];
}

export type TopBy = "loss" | "fidelity" | "faithfulness";

const kFaithfulnessEpsilon = 1e-6;

// Strict UTF-8 validation mirroring text_utils.cpp: every invalid sequence
// becomes one U+FFFD; overlongs, surrogates and >U+10FFFF are invalid.
export function sanitizeUtf8(bytes: Buffer): Buffer {
    const out: number[] = [];
    const fffd = [0xef, 0xbf, 0xbd];
    const cont = (b: number): boolean => b >= 0x80 && b <= 0xbf;
    let i = 0;
    while (i < bytes.length) {
        const c = bytes[i]!;
        if (c <= 0x7f) {
            out.push(c);
            i++;
            continue;
        }
        let valid = false;
        let size = 0;
        if (c >= 0xc2 && c <= 0xdf) {
            size = 2;
            valid = i + 1 < bytes.length && cont(bytes[i + 1]!);
        } else if (c === 0xe0) {
            size = 3;
            valid =
                i + 2 < bytes.length &&
                bytes[i + 1]! >= 0xa0 &&
                bytes[i + 1]! <= 0xbf &&
                cont(bytes[i + 2]!);
        } else if (c >= 0xe1 && c <= 0xec) {
            size = 3;
            valid = i + 2 < bytes.length && cont(bytes[i + 1]!) && cont(bytes[i + 2]!);
        } else if (c === 0xed) {
            size = 3;
            valid =
                i + 2 < bytes.length &&
                bytes[i + 1]! >= 0x80 &&
                bytes[i + 1]! <= 0x9f &&
                cont(bytes[i + 2]!);
        } else if (c >= 0xee && c <= 0xef) {
            size = 3;
            valid = i + 2 < bytes.length && cont(bytes[i + 1]!) && cont(bytes[i + 2]!);
        } else if (c === 0xf0) {
            size = 4;
            valid =
                i + 3 < bytes.length &&
                bytes[i + 1]! >= 0x90 &&
                bytes[i + 1]! <= 0xbf &&
                cont(bytes[i + 2]!) &&
                cont(bytes[i + 3]!);
        } else if (c >= 0xf1 && c <= 0xf3) {
            size = 4;
            valid =
                i + 3 < bytes.length &&
                cont(bytes[i + 1]!) &&
                cont(bytes[i + 2]!) &&
                cont(bytes[i + 3]!);
        } else if (c === 0xf4) {
            size = 4;
            valid =
                i + 3 < bytes.length &&
                bytes[i + 1]! >= 0x80 &&
                bytes[i + 1]! <= 0x8f &&
                cont(bytes[i + 2]!) &&
                cont(bytes[i + 3]!);
        }
        if (valid) {
            for (let k = 0; k < size; k++) {
                out.push(bytes[i + k]!);
            }
            i += size;
        } else {
            out.push(...fffd);
            i++;
        }
    }
    return Buffer.from(out);
}

// Truncates to n bytes (n==0 disables) with trailing "...", never splitting
// a codepoint: backs off over continuation bytes like truncate_text.
export function truncateText(text: string, n: number): string {
    const clean = sanitizeUtf8(Buffer.from(text, "utf8"));
    if (n === 0 || clean.length <= n) {
        return clean.toString("utf8");
    }
    let cut = n;
    while (cut > 0 && cut < clean.length && (clean[cut]! & 0xc0) === 0x80) {
        cut--;
    }
    return clean.subarray(0, cut).toString("utf8") + "...";
}

// C printf %.6g for a float32-widened double: 6 significant digits, %e style
// when the rounded exponent is < -4 or >= 6, stripped trailing zeros, exponent
// with at least two digits; NaN/Inf render as nan/inf/-inf.
export function fmtFloat(v: number): string {
    if (Number.isNaN(v)) {
        return "nan";
    }
    if (v === Infinity) {
        return "inf";
    }
    if (v === -Infinity) {
        return "-inf";
    }
    if (v === 0) {
        return Object.is(v, -0) ? "-0" : "0";
    }
    const sign = v < 0 ? "-" : "";
    const rounded = Number(Math.abs(v).toPrecision(6));
    if (rounded === 0) {
        return "0";
    }
    const exp = Math.floor(Math.log10(rounded));
    if (exp < -4 || exp >= 6) {
        const sci = rounded.toExponential(5);
        const ePos = sci.indexOf("e");
        let mant = sci.slice(0, ePos);
        let expText = sci.slice(ePos + 1);
        mant = mant.includes(".") ? mant.replace(/0+$/, "").replace(/\.$/, "") : mant;
        const expSign = expText.startsWith("-") ? "-" : "+";
        expText = expText.replace(/^[+-]/, "");
        while (expText.length < 2) {
            expText = "0" + expText;
        }
        return `${sign}${mant}e${expSign}${expText}`;
    }
    const fixed = rounded.toPrecision(6);
    if (fixed.includes("e")) {
        return sign + fixed;
    }
    return sign + (fixed.includes(".") ? fixed.replace(/0+$/, "").replace(/\.$/, "") : fixed);
}

// Pure cosine faithfulness: round(100*cos(emb, emb+fid)); null when a norm is
// below epsilon; 100 for leaves (empty fidelity). Throws on dimension
// mismatch like compute_faithfulness (the caller maps it to unknown).
export function computeFaithfulness(emb: number[], fidelity: number[]): number | null {
    if (emb.length === 0) {
        throw new Error("compute_faithfulness: empty own_embedding (use unknown tag)");
    }
    if (fidelity.length === 0) {
        return 100;
    }
    if (fidelity.length !== emb.length) {
        throw new Error(
            `compute_faithfulness: fidelity dimension ${fidelity.length} != embedding dimension ${emb.length}`,
        );
    }
    let fidNormSq = 0;
    for (const x of fidelity) {
        fidNormSq += x * x;
    }
    if (Math.sqrt(fidNormSq) < kFaithfulnessEpsilon) {
        return 100;
    }
    let embNormSq = 0;
    for (const x of emb) {
        embNormSq += x * x;
    }
    const embNorm = Math.sqrt(embNormSq);
    if (embNorm < kFaithfulnessEpsilon) {
        return null;
    }
    let rSq = 0;
    let dot = 0;
    for (let i = 0; i < emb.length; i++) {
        const centroid = emb[i]! + fidelity[i]!;
        rSq += centroid * centroid;
        dot += emb[i]! * centroid;
    }
    const r = Math.sqrt(rSq);
    if (r < kFaithfulnessEpsilon) {
        return null;
    }
    const cos = Math.min(1, Math.max(-1, dot / (embNorm * r)));
    return Math.min(100, Math.max(-100, Math.round(100 * cos)));
}

function makeNodeInfo(
    node: LoadedTree["nodes"][number],
    depth: number,
    parent: number | null,
): NodeInfo {
    let fidelityNorm = 0;
    for (const x of node.fidelity) {
        fidelityNorm += x * x;
    }
    fidelityNorm = Math.fround(Math.sqrt(fidelityNorm));
    let faithfulness: number | null = null;
    if (node.embedding.length > 0) {
        try {
            faithfulness = computeFaithfulness(node.embedding, node.fidelity);
        } catch {
            faithfulness = null;
        }
    }
    const headSize = Math.min(8, node.embedding.length);
    return {
        id: node.id,
        text: node.text,
        isLeaf: node.isLeaf,
        loss: node.loss,
        fidelityNorm,
        faithfulness,
        subtreeDepth: node.subtreeDepth,
        arity: node.childIds.length,
        depth,
        parent,
        childIds: [...node.childIds],
        fidelity: [...node.fidelity],
        embeddingDim: node.embedding.length,
        embedding: [...node.embedding],
        embeddingHead: node.embedding.slice(0, headSize),
    };
}

// Iterative pre-order walk from the root (explicit stack, children pushed in
// reverse so child_ids[0] pops first), mirroring walk_preorder including the
// push-time parent overwrite and pop-time cycle diagnostics.
export function loadInspection(
    tree: LoadedTree,
    wanted: number | undefined,
    rootRowPresent: boolean,
): Inspection {
    const inspection: Inspection = {
        nodes: [],
        rootId: tree.root,
        nodeCount: 0,
        leafCount: 0,
        internalCount: 0,
        maxDepth: 0,
        maxArity: 0,
        warnings: [],
    };
    if (tree.nodes.length === 0) {
        return inspection;
    }
    if (!rootRowPresent) {
        inspection.warnings.push("no root row; walking from node 0");
    }

    const byId = new Map<number, (typeof tree.nodes)[number]>();
    for (const node of tree.nodes) {
        byId.set(node.id, node);
    }
    const visited = new Set<number>();
    const parentOf = new Map<number, number>();
    const walkedIndex = new Map<number, number>();
    const at = (id: number): (typeof tree.nodes)[number] => {
        const node = byId.get(id);
        if (node === undefined) {
            throw new RangeError(`Tree::node: id ${id} out of range`);
        }
        return node;
    };

    const stack: { nodeId: number; depth: number }[] = [{ nodeId: tree.root, depth: 0 }];
    while (stack.length > 0) {
        const frame = stack.pop()!;
        if (visited.has(frame.nodeId)) {
            inspection.warnings.push(`[cycle] node ${frame.nodeId} revisited`);
            continue;
        }
        visited.add(frame.nodeId);
        const node = at(frame.nodeId);
        const index = inspection.nodes.length;
        const parent = parentOf.get(frame.nodeId);
        inspection.nodes.push(
            makeNodeInfo(node, frame.depth, parent === undefined ? null : parent),
        );
        walkedIndex.set(frame.nodeId, index);

        inspection.nodeCount++;
        if (node.isLeaf) {
            inspection.leafCount++;
        } else {
            inspection.internalCount++;
        }
        inspection.maxDepth = Math.max(inspection.maxDepth, frame.depth);
        inspection.maxArity = Math.max(inspection.maxArity, node.childIds.length);

        for (let c = node.childIds.length - 1; c >= 0; c--) {
            parentOf.set(node.childIds[c]!, frame.nodeId);
            stack.push({ nodeId: node.childIds[c]!, depth: frame.depth + 1 });
        }
    }

    // Per-node health warnings in node id order (walked nodes only).
    for (const nodeId of [...walkedIndex.keys()].sort((a, b) => a - b)) {
        const info = inspection.nodes[walkedIndex.get(nodeId)!]!;
        const orig = at(nodeId);
        const dimMismatch =
            orig.embedding.length > 0 &&
            orig.fidelity.length > 0 &&
            orig.fidelity.length !== orig.embedding.length;
        if (dimMismatch) {
            inspection.warnings.push(
                `node ${nodeId} faithfulness unknown (embedding/fidelity dim mismatch)`,
            );
        } else if (info.faithfulness !== null && info.faithfulness < 50) {
            inspection.warnings.push(`node ${nodeId} low faithfulness ${info.faithfulness}%`);
        }
    }

    if (wanted !== undefined) {
        const node = byId.get(wanted);
        if (node === undefined) {
            throw new Error(`unknown node id ${wanted}`);
        }
        if (!visited.has(wanted)) {
            inspection.nodes.push(makeNodeInfo(node, 0, null));
        }
    }
    return inspection;
}

function formatRow(info: NodeInfo, truncate: number): string {
    let row = `[${info.id}] ${info.isLeaf ? "LEAF" : "INTERNAL"}`;
    row += ` loss=${fmtFloat(info.loss)}`;
    row += ` fid=${fmtFloat(info.fidelityNorm)}`;
    row += info.faithfulness !== null ? ` faith=${info.faithfulness}%` : " faith=unknown";
    row += ` depth=${info.depth}`;
    row += ` arity=${info.arity}`;
    row += ` "${truncateText(info.text, truncate)}"\n`;
    return row;
}

export function formatDump(ins: Inspection, truncate: number): string {
    let out =
        `tree root=${ins.rootId} nodes=${ins.nodeCount} leaves=${ins.leafCount} ` +
        `internal=${ins.internalCount} max_depth=${ins.maxDepth} max_arity=${ins.maxArity}\n`;
    for (const info of ins.nodes) {
        out += " ".repeat(info.depth * 2) + formatRow(info, truncate);
    }
    return out;
}

export function formatNodeText(ins: Inspection, id: number): string {
    for (const info of ins.nodes) {
        if (info.id === id) {
            const lines = [
                `[node ${id}]`,
                `type: ${info.isLeaf ? "LEAF" : "INTERNAL"}`,
                `depth: ${info.depth}`,
                `parent: ${info.parent !== null ? String(info.parent) : "none"}`,
                `loss: ${fmtFloat(info.loss)}`,
                `fidelity: ${fmtFloat(info.fidelityNorm)}`,
                info.faithfulness !== null
                    ? `faithfulness: ${info.faithfulness}%`
                    : "faithfulness: unknown",
                `subtree_depth: ${info.subtreeDepth}`,
                `arity: ${info.arity}`,
                `child_ids: ${info.childIds.length > 0 ? info.childIds.join(" ") : "none"}`,
                `fidelity_vector: ${info.fidelity.length > 0 ? info.fidelity.map(fmtFloat).join(" ") : "none"}`,
                `embedding_dim: ${info.embeddingDim}`,
                `embedding_head: ${info.embeddingHead.length > 0 ? info.embeddingHead.map(fmtFloat).join(" ") : "none"}`,
                `text: ${info.text}`,
            ];
            return lines.join("\n") + "\n";
        }
    }
    return `unknown node id ${id}\n`;
}

export function formatFlat(ins: Inspection, truncate: number): string {
    let out = "";
    for (const info of ins.nodes) {
        out += formatRow(info, truncate);
    }
    return out;
}

// Loss/fidelity rank highest-first with ascending-id tiebreak (NaN-safe: only
// > comparisons, like the C++ comparator). Faithfulness ranks lowest-first,
// unknown last, id tiebreak.
export function topIndices(ins: Inspection, by: TopBy, n: number): number[] {
    const order = ins.nodes.map((_, i) => i);
    if (by === "faithfulness") {
        order.sort((a, b) => {
            const fa = ins.nodes[a]!.faithfulness;
            const fb = ins.nodes[b]!.faithfulness;
            const aKnown = fa !== null;
            const bKnown = fb !== null;
            if (aKnown !== bKnown) {
                return aKnown ? -1 : 1;
            }
            if (fa === null || fb === null) {
                return ins.nodes[a]!.id - ins.nodes[b]!.id;
            }
            if (fa !== fb) {
                return fa - fb;
            }
            return ins.nodes[a]!.id - ins.nodes[b]!.id;
        });
    } else {
        order.sort((a, b) => {
            const sa = by === "loss" ? ins.nodes[a]!.loss : ins.nodes[a]!.fidelityNorm;
            const sb = by === "loss" ? ins.nodes[b]!.loss : ins.nodes[b]!.fidelityNorm;
            if (sa > sb) {
                return -1;
            }
            if (sb > sa) {
                return 1;
            }
            return ins.nodes[a]!.id - ins.nodes[b]!.id;
        });
    }
    return order.slice(0, n);
}

export function formatTop(ins: Inspection, by: TopBy, n: number, truncate: number): string {
    let out = `top ${n} by ${by}:\n`;
    for (const index of topIndices(ins, by, n)) {
        out += formatRow(ins.nodes[index]!, truncate);
    }
    return out;
}

export function formatWarnings(ins: Inspection): string {
    if (ins.warnings.length === 0) {
        return "";
    }
    return "warnings:\n" + ins.warnings.map((w) => `  ${w}\n`).join("");
}

// Minimal JSON model where floats are boxed so the writer can render them
// with nlohmann number_float rules (shortest round-trip, ".0" appended to
// whole-number doubles, non-finite as null) while ints stay bare.
export type JsonValue =
    null | string | number | { float: number } | JsonValue[] | { [key: string]: JsonValue };

export const flt = (v: number): JsonValue => ({ float: v });

function jsonFloat(v: number): string {
    if (!Number.isFinite(v)) {
        return "null";
    }
    return formatJsonFloat(v);
}

function isFloatBox(value: { float: number } | { [key: string]: JsonValue }): value is {
    float: number;
} {
    return (
        Object.keys(value).length === 1 &&
        Object.keys(value)[0] === "float" &&
        typeof value.float === "number"
    );
}

function writeJsonValue(value: JsonValue, level: number): string {
    if (value === null) {
        return "null";
    }
    if (typeof value === "string") {
        return JSON.stringify(value);
    }
    if (typeof value === "number") {
        return String(value);
    }
    if (Array.isArray(value)) {
        if (value.length === 0) {
            return "[]";
        }
        const inner = "  ".repeat(level + 1);
        const outer = "  ".repeat(level);
        return (
            "[\n" +
            value.map((item) => inner + writeJsonValue(item, level + 1)).join(",\n") +
            "\n" +
            outer +
            "]"
        );
    }
    if (isFloatBox(value)) {
        return jsonFloat(value.float);
    }
    const keys = Object.keys(value).sort();
    if (keys.length === 0) {
        return "{}";
    }
    const inner = "  ".repeat(level + 1);
    const outer = "  ".repeat(level);
    return (
        "{\n" +
        keys
            .map(
                (key) =>
                    `${inner}${JSON.stringify(key)}: ${writeJsonValue(value[key]!, level + 1)}`,
            )
            .join(",\n") +
        "\n" +
        outer +
        "}"
    );
}

function nodeJsonBase(info: NodeInfo): { [key: string]: JsonValue } {
    return {
        id: info.id,
        parent: info.parent,
        depth: info.depth,
        type: info.isLeaf ? "leaf" : "internal",
        loss: flt(info.loss),
        fidelity_norm: flt(info.fidelityNorm),
        faithfulness: info.faithfulness,
        subtree_depth: info.subtreeDepth,
        arity: info.arity,
        text: sanitizeUtf8(Buffer.from(info.text, "utf8")).toString("utf8"),
        embedding_dim: info.embeddingDim,
    };
}
// Direct node object for the host routes: the same fields formatJson's node
// branch renders (the same core seam the CLI prints), built straight from
// NodeInfo instead of a format-then-parse round-trip. Floats here are already
// shortest-round-trip doubles, so parsing the rendered text could never
// change a value. Keys are sorted because writeJsonValue sorts object keys;
// that keeps the re-serialized route bytes identical.
export function nodeToJson(info: NodeInfo, fullVectors: boolean): Record<string, unknown> {
    const node: Record<string, unknown> = {
        id: info.id,
        parent: info.parent,
        depth: info.depth,
        type: info.isLeaf ? "leaf" : "internal",
        loss: info.loss,
        fidelity_norm: info.fidelityNorm,
        faithfulness: info.faithfulness,
        subtree_depth: info.subtreeDepth,
        arity: info.arity,
        text: sanitizeUtf8(Buffer.from(info.text, "utf8")).toString("utf8"),
        embedding_dim: info.embeddingDim,
        child_ids: [...info.childIds],
        fidelity: [...info.fidelity],
        embedding_head: [...info.embeddingHead],
    };
    if (fullVectors) {
        node["own_embedding"] = [...info.embedding];
    }
    const sorted: Record<string, unknown> = {};
    for (const key of Object.keys(node).sort()) {
        sorted[key] = node[key];
    }
    return sorted;
}

export function formatJson(
    ins: Inspection,
    fullVectors: boolean,
    nodeOnly: number | undefined,
): string {
    const meta: { [key: string]: JsonValue } = {
        node_count: ins.nodeCount,
        leaf_count: ins.leafCount,
        internal_count: ins.internalCount,
        max_depth: ins.maxDepth,
        max_arity: ins.maxArity,
        root_id: ins.rootId,
        warnings: [...ins.warnings],
    };
    let output: { [key: string]: JsonValue };
    if (nodeOnly !== undefined) {
        const found = ins.nodes.find((info) => info.id === nodeOnly);
        if (found === undefined) {
            throw new Error(`unknown node id ${nodeOnly}`);
        }
        const node = nodeJsonBase(found);
        node["child_ids"] = found.childIds;
        node["fidelity"] = found.fidelity.map(flt);
        node["embedding_head"] = found.embeddingHead.map(flt);
        if (fullVectors) {
            node["own_embedding"] = found.embedding.map(flt);
        }
        output = { meta, node };
    } else {
        output = {
            meta,
            nodes: ins.nodes.map((info) => {
                const node = nodeJsonBase(info);
                if (fullVectors) {
                    node["fidelity"] = info.fidelity.map(flt);
                    node["own_embedding"] = info.embedding.map(flt);
                }
                return node;
            }),
        };
    }
    return writeJsonValue(output, 0) + "\n";
}
