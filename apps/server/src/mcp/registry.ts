// The v0 MCP tool registry for the merged setr-server app — exactly the seven
// tools the C++ server registered, in the locked registration order. The
// literals (names, descriptions, schema content) were copied byte-for-byte
// from the C++ k*InputSchema/description constants, deleted in the merge
// (ADR-0026); the VALUES are the contract, pinned byte-for-byte by
// tests/mcp/registry.test.ts. Wire serialization is nlohmann-ordered
// (protocol.ts dump()), so object-literal key order here is cosmetic.
//
// There is deliberately no dynamic registration: kTools is a static array and
// every tool below has exactly one engine op behind it.

export interface McpTool {
    name: string;
    description: string;
    inputSchema: unknown;
}

// The retrieve tool's input schema — PINNED for v0 (the tools/list contract).
// `budget` carries `minimum: 1` but the dispatch layer never enforces ranges
// (minimum is advisory): the handler owns the boundary reject.
const kRetrieveInputSchema = {
    type: "object",
    properties: {
        prompt: {
            type: "string",
            description: "The user query to retrieve context for.",
        },
        budget: {
            type: "integer",
            minimum: 1,
            description:
                "Context Budget in tokens — the maximum context to return. The most relevant " +
                "nodes are selected within this budget; each node is roughly 100 tokens, so " +
                "budget/100 approximates the number of nodes returned. Smaller budgets retrieve " +
                "more selectively. Default: the server default (--default-budget, built-in 4096).",
        },
    },
    required: ["prompt"],
    additionalProperties: false,
};

// The trigger_maintain tool's input schema — no parameters.
const kTriggerMaintainInputSchema = {
    type: "object",
    properties: {},
    additionalProperties: false,
};

// The insert tool's input schema — a single required atomic assertion.
const kInsertInputSchema = {
    type: "object",
    properties: {
        assertion: {
            type: "string",
            description: "The atomic assertion to insert as a new leaf.",
        },
    },
    required: ["assertion"],
    additionalProperties: false,
};

// The build tool's input schema. `assertions` carries `minItems: 1` but the
// dispatch layer never enforces array-length bounds (minimum is advisory): the
// handler owns the boundary reject.
const kBuildInputSchema = {
    type: "object",
    properties: {
        assertions: {
            type: "array",
            items: { type: "string" },
            minItems: 1,
            description: "The atomic assertions to build the tree from.",
        },
    },
    required: ["assertions"],
    additionalProperties: false,
};

// The stats tool's input schema — no parameters.
const kStatsInputSchema = {
    type: "object",
    properties: {},
    additionalProperties: false,
};

// The reset tool's input schema — `archive_path` is optional; a blank value is
// rejected by the handler (usage error, mirroring the `--config ""` strictness).
const kResetInputSchema = {
    type: "object",
    properties: { archive_path: { type: "string" } },
    additionalProperties: false,
};

// The setr_switch tool's input schema — `source_path` is required; `archive_path`
// is optional (a blank value is rejected by the handler, mirroring the `--config ""`
// strictness).
const kSwitchInputSchema = {
    type: "object",
    properties: {
        source_path: { type: "string" },
        archive_path: { type: "string" },
    },
    required: ["source_path"],
    additionalProperties: false,
};

export const kTools: McpTool[] = [
    {
        name: "retrieve",
        description:
            "Retrieves context for a prompt from the knowledge tree. The `budget` (in tokens) " +
            "bounds how much context is returned: the most relevant nodes are selected within " +
            "the budget, so a smaller budget yields a more selective (smaller) context.",
        inputSchema: kRetrieveInputSchema,
    },
    {
        name: "trigger_maintain",
        description: "Runs one maintenance pass over the knowledge tree.",
        inputSchema: kTriggerMaintainInputSchema,
    },
    {
        name: "insert",
        description: "Inserts a single atomic assertion into the knowledge tree as a new leaf.",
        inputSchema: kInsertInputSchema,
    },
    {
        name: "build",
        description:
            "Builds a fresh knowledge tree from atomic assertions (only into an empty store).",
        inputSchema: kBuildInputSchema,
    },
    {
        name: "stats",
        description: "Reports structural statistics for the knowledge tree.",
        inputSchema: kStatsInputSchema,
    },
    {
        name: "reset",
        description:
            "Resets the knowledge tree: optionally archives the db, then deletes it and starts a " +
            "fresh empty store.",
        inputSchema: kResetInputSchema,
    },
    {
        name: "setr_switch",
        description:
            "Hot-switches the tracked database: copies another setr db file's state into the " +
            "file this server tracks (existing tracked data is lost; the server keeps tracking " +
            "the same file path).",
        inputSchema: kSwitchInputSchema,
    },
];

export function findTool(name: string): McpTool | undefined {
    return kTools.find((tool) => tool.name === name);
}
