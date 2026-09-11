// Backpressure contract for the chunked stdout writer (src/stdout.ts).
//
// The behaviour under test is the one FIX-5 added: a sink whose `write` reports
// a full buffer must receive nothing more until it emits `drain`, and the
// writer must not resolve in the meantime. That is not observable through the
// real entry (roles.test.ts drains `proc.stdout` to completion, so `write` never
// returns false), hence the injectable sink: a fake drives the backpressure
// deterministically, with no child process, no real pipe and no timing.
//
// The failure mode this defends against is a dropped `await`: without it the
// writer queues the whole dump in memory behind a slow consumer, which is the
// regression the chunking exists to prevent (and which no RSS measurement
// should be pinned in a unit test).

import { EventEmitter } from "node:events";

import { describe, expect, test } from "bun:test";

import { kWriteBufferChars, writeJsonChunks, type WritableLike } from "../src/stdout.ts";

// A sink that can refuse a write (full buffer) and then emit `drain` on demand.
// A real EventEmitter, because the writer goes through Node's `once()` helper —
// the emitter's own `once`, `emit` and (crucially) `error` semantics are part
// of what is under test.
class FakeSink extends EventEmitter implements WritableLike {
    /** Every piece handed to `write`, in call order. */
    readonly written: string[] = [];
    /** How many writes refuse before the sink starts accepting again. */
    blocksRemaining: number;

    constructor(blocksRemaining = 0) {
        super();
        this.blocksRemaining = blocksRemaining;
    }

    write(text: string): boolean {
        this.written.push(text);
        if (this.blocksRemaining > 0) {
            this.blocksRemaining -= 1;
            return false;
        }
        return true;
    }

    /** Emits `drain` to everyone currently waiting. */
    emitDrain(): void {
        this.emit("drain");
    }

    get drainWaiters(): number {
        return this.listenerCount("drain");
    }
}

// `count` chunks of `size` characters, each distinguishable so ordering is
// checkable (chunk i is filled with the character for i mod 26).
function mkChunks(count: number, size: number): string[] {
    return Array.from({ length: count }, (_, i) => String.fromCharCode(97 + (i % 26)).repeat(size));
}

// Drains the microtask queue, so "the writer has not resolved yet" cannot be a
// tick-ordering artifact. Deliberately NOT a timer: `writeJsonChunks`' only
// await that can pend is the drain subscription in stdout.ts, so no amount of
// real time — and no macrotask — can resolve it. Only `emitDrain()` can, which
// is what makes these assertions deterministic rather than a race.
async function flushMicrotasks(): Promise<void> {
    for (let i = 0; i < 8; i++) {
        await Promise.resolve();
    }
}

describe("writeJsonChunks backpressure", () => {
    test("a full buffer stops the writer until drain, and the writer has not resolved", async () => {
        const sink = new FakeSink(1); // exactly the first write is refused
        const chunks = mkChunks(40, 4096); // > 2 * kWriteBufferChars, so several flushes
        let settled = false;

        const run = writeJsonChunks(chunks, sink).then(() => {
            settled = true;
        });

        await flushMicrotasks();
        // The contract: ONE write reached the sink, the next chunk was withheld,
        // and the writer is parked on the pending drain.
        expect(sink.written.length).toBe(1);
        expect(sink.drainWaiters).toBe(1);
        expect(settled).toBe(false);

        sink.emitDrain();
        await run;
        expect(settled).toBe(true);
        // The withheld chunks all arrived once drain fired, in order, unmixed.
        expect(sink.written.join("")).toBe(chunks.join(""));
    });

    test("drain is awaited per refused write, not once for the whole dump", async () => {
        const sink = new FakeSink(2); // the first two writes are refused
        const chunks = mkChunks(48, 4096); // forces three flushes
        let settled = false;

        const run = writeJsonChunks(chunks, sink).then(() => {
            settled = true;
        });

        await flushMicrotasks();
        expect(sink.written.length).toBe(1);
        expect(settled).toBe(false);

        sink.emitDrain();
        await flushMicrotasks();
        // Second flush attempted (and refused) only after the first drain.
        expect(sink.written.length).toBe(2);
        expect(sink.drainWaiters).toBe(1);
        expect(settled).toBe(false);

        sink.emitDrain();
        await run;
        expect(settled).toBe(true);
        expect(sink.written.join("")).toBe(chunks.join(""));
    });

    test("a sink that never reports backpressure receives every chunk, in order", async () => {
        const sink = new FakeSink();
        const chunks = mkChunks(40, 4096); // 2 full flushes + a tail
        await writeJsonChunks(chunks, sink);

        expect(sink.written.length).toBe(3);
        expect(sink.written.join("")).toBe(chunks.join(""));
        // The flush rule is unchanged: full flushes are exactly kWriteBufferChars.
        expect(sink.written[0]!.length).toBe(kWriteBufferChars);
        expect(sink.written[1]!.length).toBe(kWriteBufferChars);
        // ...and the tail (the remainder) is flushed too.
        const tail = 40 * 4096 - 2 * kWriteBufferChars;
        expect(tail).toBeGreaterThan(0);
        expect(sink.written[2]!.length).toBe(tail);
    });

    test("an exact multiple of the flush size leaves no empty tail write", async () => {
        const sink = new FakeSink();
        const perFlush = 16; // 16 * 4096 == kWriteBufferChars
        expect(perFlush * 4096).toBe(kWriteBufferChars);
        await writeJsonChunks(mkChunks(perFlush, 4096), sink);

        expect(sink.written.length).toBe(1);
        expect(sink.written[0]!.length).toBe(kWriteBufferChars);
    });

    test("a sink error rejects the write instead of hanging or escaping", async () => {
        // The CLI's error path (`setr-server: fatal: <message>`) depends on this:
        // a closed stdout emits `error` while the writer waits for `drain`, and
        // that must surface as a rejection of writeJsonChunks — not an unhandled
        // `error` event (which escapes as a raw stack dump) and not a hang.
        const sink = new FakeSink(1);
        const run = writeJsonChunks(mkChunks(40, 4096), sink);
        await flushMicrotasks();
        expect(sink.drainWaiters).toBe(1);

        const boom = new Error("EPIPE: broken pipe, write");
        sink.emit("error", boom);
        await expect(run).rejects.toThrow("EPIPE: broken pipe, write");
        // Nothing further was written after the failure.
        expect(sink.written.length).toBe(1);
    });

    test("an empty chunk list writes nothing", async () => {
        const sink = new FakeSink();
        await writeJsonChunks([], sink);
        expect(sink.written).toEqual([]);
    });

    test("an empty generator writes nothing (the real path for a 0-byte dump)", async () => {
        const sink = new FakeSink();
        function* noChunks(): Generator<string> {
            // Deliberately yields nothing: the writer must not emit an empty tail.
        }
        await writeJsonChunks(noChunks(), sink);
        expect(sink.written).toEqual([]);
    });
});
