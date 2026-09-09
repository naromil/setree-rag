// Registry parity pins for the v0 MCP tool surface — the bun replacement of
// the C++ tools-list surface tests (ADR-0026). Pins the exactly-seven tools,
// the locked registration order, and the byte-for-byte literals: every
// inputSchema golden below is the nlohmann dump of a C++ k*InputSchema
// constant (deleted in the merge; keys sorted lexicographically — the wire
// bytes protocol.ts dump() must reproduce), and every description is the
// C++ tool-description string verbatim.

import { describe, expect, test } from "bun:test";

import { dump } from "../../src/mcp/protocol.ts";
import { findTool, kTools } from "../../src/mcp/registry.ts";

const kGoldenRetrieveInputSchema =
    '{"additionalProperties":false,"properties":{"budget":{"description":"Context Budget in tokens — the maximum context to return. The most relevant nodes are selected within this budget; each node is roughly 100 tokens, so budget/100 approximates the number of nodes returned. Smaller budgets retrieve more selectively. Default: the server default (--default-budget, built-in 4096).","minimum":1,"type":"integer"},"prompt":{"description":"The user query to retrieve context for.","type":"string"}},"required":["prompt"],"type":"object"}';
const kGoldenTriggerMaintainInputSchema =
    '{"additionalProperties":false,"properties":{},"type":"object"}';
const kGoldenInsertInputSchema =
    '{"additionalProperties":false,"properties":{"assertion":{"description":"The atomic assertion to insert as a new leaf.","type":"string"}},"required":["assertion"],"type":"object"}';
const kGoldenBuildInputSchema =
    '{"additionalProperties":false,"properties":{"assertions":{"description":"The atomic assertions to build the tree from.","items":{"type":"string"},"minItems":1,"type":"array"}},"required":["assertions"],"type":"object"}';
const kGoldenStatsInputSchema = '{"additionalProperties":false,"properties":{},"type":"object"}';
const kGoldenResetInputSchema =
    '{"additionalProperties":false,"properties":{"archive_path":{"type":"string"}},"type":"object"}';
const kGoldenSwitchInputSchema =
    '{"additionalProperties":false,"properties":{"archive_path":{"type":"string"},"source_path":{"type":"string"}},"required":["source_path"],"type":"object"}';

describe("kTools — the v0 MCP tool surface", () => {
    test("exactly seven tools in the locked registration order", () => {
        expect(kTools.map((tool) => tool.name)).toEqual([
            "retrieve",
            "trigger_maintain",
            "insert",
            "build",
            "stats",
            "reset",
            "setr_switch",
        ]);
    });

    test("descriptions are the C++ register_*_tools strings verbatim", () => {
        const descriptions = new Map(kTools.map((tool) => [tool.name, tool.description]));
        expect(descriptions.get("retrieve")).toBe(
            "Retrieves context for a prompt from the knowledge tree. The `budget` (in tokens) " +
                "bounds how much context is returned: the most relevant nodes are selected " +
                "within the budget, so a smaller budget yields a more selective (smaller) context.",
        );
        expect(descriptions.get("trigger_maintain")).toBe(
            "Runs one maintenance pass over the knowledge tree.",
        );
        expect(descriptions.get("insert")).toBe(
            "Inserts a single atomic assertion into the knowledge tree as a new leaf.",
        );
        expect(descriptions.get("build")).toBe(
            "Builds a fresh knowledge tree from atomic assertions (only into an empty store).",
        );
        expect(descriptions.get("stats")).toBe(
            "Reports structural statistics for the knowledge tree.",
        );
        expect(descriptions.get("reset")).toBe(
            "Resets the knowledge tree: optionally archives the db, then deletes it and starts " +
                "a fresh empty store.",
        );
        expect(descriptions.get("setr_switch")).toBe(
            "Hot-switches the tracked database: copies another setr db file's state into the " +
                "file this server tracks (existing tracked data is lost; the server keeps " +
                "tracking the same file path).",
        );
    });

    test("inputSchemas dump byte-identical to the C++ k*InputSchema constants", () => {
        const byName = new Map(kTools.map((tool) => [tool.name, tool.inputSchema]));
        const expected: Array<{ name: string; golden: string }> = [
            { name: "retrieve", golden: kGoldenRetrieveInputSchema },
            { name: "trigger_maintain", golden: kGoldenTriggerMaintainInputSchema },
            { name: "insert", golden: kGoldenInsertInputSchema },
            { name: "build", golden: kGoldenBuildInputSchema },
            { name: "stats", golden: kGoldenStatsInputSchema },
            { name: "reset", golden: kGoldenResetInputSchema },
            { name: "setr_switch", golden: kGoldenSwitchInputSchema },
        ];
        for (const { name, golden } of expected) {
            expect(dump(byName.get(name))).toBe(golden);
        }
    });

    test("schema surface pins (run_tools_list_surface parity)", () => {
        const schema = (name: string) => {
            const tool = findTool(name);
            if (tool === undefined) throw new Error(`tool ${name} not found`);
            return tool.inputSchema as Record<string, unknown>;
        };
        const insertSchema = schema("insert");
        expect(insertSchema.type).toBe("object");
        expect((insertSchema.properties as Record<string, unknown>).assertion).toMatchObject({
            type: "string",
        });
        expect(insertSchema.required).toEqual(["assertion"]);
        const buildSchema = schema("build");
        const buildAssertions = (buildSchema.properties as Record<string, unknown>)
            .assertions as Record<string, unknown>;
        expect(buildSchema.type).toBe("object");
        expect(buildAssertions.type).toBe("array");
        expect(buildAssertions.minItems).toBe(1);
        expect(buildSchema.required).toEqual(["assertions"]);
        const statsSchema = schema("stats");
        expect(statsSchema.type).toBe("object");
        expect(statsSchema.properties).toEqual({});
        expect(statsSchema).not.toHaveProperty("required");
        const resetSchema = schema("reset");
        expect(resetSchema.type).toBe("object");
        expect((resetSchema.properties as Record<string, unknown>).archive_path).toMatchObject({
            type: "string",
        });
        expect(resetSchema).not.toHaveProperty("required");
        expect(resetSchema.additionalProperties).toBe(false);
        const switchSchema = schema("setr_switch");
        expect(switchSchema.type).toBe("object");
        expect(switchSchema.properties).toMatchObject({
            source_path: { type: "string" },
            archive_path: { type: "string" },
        });
        expect(switchSchema.required).toEqual(["source_path"]);
        expect(switchSchema.additionalProperties).toBe(false);
    });

    test("findTool finds registered tools and misses unknown ones", () => {
        expect(findTool("stats")?.name).toBe("stats");
        expect(findTool("setr_switch")?.name).toBe("setr_switch");
        expect(findTool("nope")).toBeUndefined();
    });
});
