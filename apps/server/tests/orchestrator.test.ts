// The end-to-end orchestration proof (plan Step 4): the real Release-tree
// engine lib, a real Bun Worker, an in-process OpenAI-compatible mock, and a
// temp db. It pins REQUIREMENTS.md's smoothness clause — a queued mutation is
// applied by a TS-driven drain whose pass runs off the interaction thread, and
// the interaction calls never wait for it.
//
// Skipped when the Release lib or the MiniLM asset is absent, so a plain
// `bun test` does not depend on either being built.

import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { suffix } from "bun:ffi";
import { existsSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { EngineClient } from "../src/engine/client.ts";
import { kQuiescenceWindowMs } from "../src/engine/drain.ts";

const kRepoRoot = join(import.meta.dir, "..", "..", "..");
const kReleaseLib = join(
    kRepoRoot,
    "build-release",
    "apps",
    "server",
    "native",
    `libsetr-engine.${suffix}`,
);
const kModelPath = join(kRepoRoot, "libs", "embed", "assets", "all-minilm-l6-v2", "model.onnx");
const kAvailable = existsSync(kReleaseLib) && existsSync(kModelPath);
const kTimeoutMs = 60_000;

interface Hold {
    /** Resolves once the mock's handler is waiting inside the hold. */
    reached: Promise<void>;
    release: () => void;
}

// The in-process OpenAI-compatible maintenance LLM: answers
// {"choices":[{"message":{"content":"mock summary #n"}}]} after a delay and
// counts requests. holdNextRequest() takes the delay out of the equation — the
// test holds a reply open and proves the interaction path settles anyway.
class MockLlmServer {
    requests = 0;
    readonly url: string;
    private readonly server: Bun.Server<unknown>;
    private armed: { reached: () => void; opened: Promise<void> } | null = null;

    constructor() {
        this.server = Bun.serve({
            hostname: "127.0.0.1",
            port: 0,
            fetch: () => this.handle(),
        });
        this.url = `http://127.0.0.1:${this.server.port}/v1`;
    }

    holdNextRequest(): Hold {
        let reached!: () => void;
        const seen = new Promise<void>((resolve) => {
            reached = resolve;
        });
        let release!: () => void;
        const opened = new Promise<void>((resolve) => {
            release = resolve;
        });
        this.armed = { reached, opened };
        return { reached: seen, release };
    }

    stop(): void {
        this.server.stop(true);
    }

    private async handle(): Promise<Response> {
        this.requests += 1;
        const summary = `mock summary #${this.requests}`;
        const armed = this.armed;
        if (armed !== null) {
            this.armed = null;
            armed.reached();
            await armed.opened;
        }
        // The pass models a slow LLM: a genuine delay is the point here, and the
        // hold above — not a timeout — is what the assertions wait on.
        await Bun.sleep(300);
        return Response.json({ choices: [{ message: { content: summary } }] });
    }
}

interface Stats {
    nodes: number;
    leaves: number;
    internal: number;
    rootText: string;
}

// `stats: nodes=4 leaves=3 internal=1 root=0 depth=1 root_text=… max_arity=3`;
// null covers the pre-drain "empty tree: 0 nodes". root_text may contain
// spaces, so it is captured as the tail between the numeric fields.
function parseStats(text: string): Stats | null {
    const match =
        /^stats: nodes=(\d+) leaves=(\d+) internal=(\d+) root=(\d+) depth=(\d+) root_text=(.*) max_arity=(\d+)$/.exec(
            text.trim(),
        );
    if (match === null) return null;
    return {
        nodes: Number(match[1]),
        leaves: Number(match[2]),
        internal: Number(match[3]),
        rootText: match[6],
    };
}

// The drain is fire-and-forget on the worker thread — it has no completion
// signal on this side — so the tests poll the observable state (stats text and
// the mock's request count) with a deadline. Polling an observable condition is
// the deterministic wait; the deadline is the only clock involved.
async function waitFor<T>(
    what: string,
    poll: () => Promise<T | null>,
    timeoutMs = 30_000,
): Promise<T> {
    const deadline = Date.now() + timeoutMs;
    for (;;) {
        const value = await poll();
        if (value !== null) return value;
        if (Date.now() > deadline) throw new Error(`timed out waiting for ${what}`);
        await Bun.sleep(50);
    }
}

describe.skipIf(!kAvailable)("engine orchestration: real lib, real worker, mock LLM", () => {
    const savedEngineLib = process.env["SETR_ENGINE_LIB"];
    let dir = "";
    let mock: MockLlmServer;
    let client: EngineClient;
    const stderrLines: string[] = [];

    beforeAll(async () => {
        dir = mkdtempSync(join(tmpdir(), "setr-orchestrator-"));
        mock = new MockLlmServer();
        process.env["SETR_ENGINE_LIB"] = kReleaseLib;
        client = new EngineClient(
            {
                dbPath: join(dir, "tree.db"),
                llmBaseUrl: mock.url,
                llmModel: "mock-model",
                llmTimeoutS: 30,
            },
            { warn: (line: string) => stderrLines.push(line) },
        );
        await client.start();
        await client.create();
    });

    afterAll(async () => {
        await client.close();
        mock.stop();
        if (savedEngineLib === undefined) delete process.env["SETR_ENGINE_LIB"];
        else process.env["SETR_ENGINE_LIB"] = savedEngineLib;
        rmSync(dir, { recursive: true, force: true });
    });

    async function stats(): Promise<Stats | null> {
        const result = await client.callTool("stats", {});
        expect(result.isError).toBe(false);
        return parseStats(result.content);
    }

    test(
        "queued inserts ack immediately and the TS cadence applies them",
        async () => {
            for (const assertion of [
                "the tower is in paris",
                "the bridge is in london",
                "the museum is in rome",
            ]) {
                const started = performance.now();
                const ack = await client.callTool("insert", { assertion });
                // The ack is an enqueue: it never waits for the 500 ms debounce
                // or the pass behind it.
                expect(ack).toEqual({ content: "insert queued", isError: false });
                expect(performance.now() - started).toBeLessThan(kQuiescenceWindowMs);
            }
            const drained = await waitFor("the queued inserts to be applied", async () => {
                const current = await stats();
                return current !== null && current.leaves === 3 ? current : null;
            });
            expect(drained.nodes).toBeGreaterThanOrEqual(4);
            expect(drained.internal).toBeGreaterThanOrEqual(1);
            // The applied-mutation line is PROGRESS, printed without the
            // `warning:` prefix: a successful insert must not read as an error.
            // Polled, not read once: the engine publishes its snapshot INSIDE the
            // run (before the worker replies), so `stats` above can observe the
            // apply while the main thread's drain continuation has yet to render
            // the run's lines into the sink. The anchored `^setr-server: ` pattern
            // IS the severity guard — a `warning:`-prefixed regression never
            // matches, so this times out.
            await waitFor("the applied-insert progress line on stderr", async () => {
                const line = stderrLines.find((candidate) =>
                    /^setr-server: inserted: id=\d+ affected_path=\[\d+\]$/.test(candidate),
                );
                return line ?? null;
            });
        },
        kTimeoutMs,
    );

    test(
        "trigger_maintain runs a pass whose summary lands in the tree",
        async () => {
            const before = mock.requests;
            const ack = await client.callTool("trigger_maintain", {});
            expect(ack).toEqual({ content: "maintenance requested", isError: false });

            // The root must carry a summary produced AFTER the trigger, so this
            // proves the maintain-requested pass (not an earlier one) wrote it.
            const drained = await waitFor("the maintain pass to publish its summary", async () => {
                if (mock.requests <= before) return null;
                const current = await stats();
                if (current === null) return null;
                for (let n = before + 1; n <= mock.requests; n++) {
                    if (current.rootText.includes(`mock summary #${n}`)) return current;
                }
                return null;
            });
            expect(drained.rootText.trim()).not.toBe("");
            expect(mock.requests).toBeGreaterThan(before);
        },
        kTimeoutMs,
    );

    test(
        "the interaction path settles while a pass is held open, and setr_switch refuses instead of blocking",
        async () => {
            const source = join(dir, "source.db");
            writeFileSync(source, "not a setr db");

            const hold = mock.holdNextRequest();
            const ack = await client.callTool("trigger_maintain", {});
            expect(ack.content).toBe("maintenance requested");
            await hold.reached; // the pass is now inside the LLM call

            // The worker's synchronous bun:ffi call must not stall THIS thread's
            // event loop. The pass is held open by construction, so a real timer
            // is the only observable that can prove it — this is the plan's
            // two-thread mechanism probe.
            const tickStarted = Date.now();
            await Bun.sleep(50);
            expect(Date.now() - tickStarted).toBeLessThan(1000);

            const started = performance.now();
            const retrieved = await client.callTool("retrieve", { prompt: "tower" });
            const inserted = await client.callTool("insert", {
                assertion: "the interaction path stays live",
            });
            const elapsed = performance.now() - started;
            expect(retrieved.isError).toBe(false);
            expect(inserted).toEqual({ content: "insert queued", isError: false });
            // Both settled while the pass was still blocked in the LLM call —
            // REQUIREMENTS.md's 1000 ms read bound holds mid-pass.
            expect(elapsed).toBeLessThan(1000);

            // The switch takes the writer-only lock with try_lock: mid-pass it
            // refuses with the pinned text instead of waiting for the pass.
            const switched = await client.callTool("setr_switch", { source_path: source });
            expect(switched).toEqual({
                content: "setr_switch: worker busy, retry later",
                isError: true,
            });

            hold.release();
            // The pass completes, and the insert noted while it ran is drained
            // by the immediate re-run.
            await waitFor("the held pass and its re-run to land the mutation", async () => {
                const current = await stats();
                return current !== null && current.leaves === 4 ? current : null;
            });
        },
        kTimeoutMs,
    );

    test(
        "a mutation that fails at apply time warns on the failure channel and leaves the tree intact",
        async () => {
            const before = await stats();
            expect(before).not.toBeNull();
            const base = stderrLines.length;

            // The reset's enqueue-time guards are filesystem-safe only (blank,
            // self/sidecar, no-clobber), so a destination under a missing
            // directory passes them and the copy fails at apply time, inside the
            // run — the engine's `failures` channel.
            const ack = await client.callTool("reset", {
                archive_path: join(dir, "missing-dir", "archive.db"),
            });
            expect(ack).toEqual({ content: "reset queued", isError: false });

            const failure = await waitFor("the failed reset to be reported", async () => {
                const line = stderrLines
                    .slice(base)
                    .find((candidate) => candidate.startsWith("setr-server: warning: "));
                return line ?? null;
            });
            expect(failure).toContain("maintenance: reset failed: reset: archive copy failed");
            // Failure atomicity: the run aborted the reset before any destructive
            // step, so the tree is still served unchanged.
            expect(await stats()).toEqual(before);
        },
        kTimeoutMs,
    );
});
