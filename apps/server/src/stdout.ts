// Streaming writer for the CLI's large stdout payloads: bounded chunks, with
// backpressure honoured.
//
// The sink is a parameter (defaulting to `process.stdout`) so the contract —
// after a `write` that reports a full buffer, nothing more is written until
// `drain` — is testable without a real, stalled pipe. `process.stdout` is a
// Node Writable, which IS a `WritableLike`.

import { EventEmitter, once } from "node:events";

/**
 * The sink: a Node-style writable stream's observable contract and nothing
 * else. Extends `EventEmitter` because the drain wait goes through Node's
 * `once()` helper, which also subscribes to `error` — so a stream error (a
 * closed stdout: EPIPE) REJECTS the wait instead of becoming an unhandled
 * `error` event that escapes the CLI's error handling as a raw stack dump.
 */
export interface WritableLike extends EventEmitter {
    /** False when the sink's buffer is full and the caller must wait for `drain`. */
    write(text: string): boolean;
}

/** The flush rule: chunk text is flushed once the buffer reaches this many characters. */
export const kWriteBufferChars = 1 << 16;

// Writes one piece, waiting for `drain` first if the sink says its buffer is
// full. Awaiting (rather than ignoring the return) is what keeps the writer's
// memory bounded on a slow consumer — `| less`, a pipe read in bursts, a slow
// mount — instead of queueing the rest of the dump behind the buffer, which is
// what made the chunking pointless. Measured on bench-out/tree_2000.db
// (51,622,195-byte dump) with a reader that opens the pipe and then stalls:
// peak RSS 459-460 MB without this await vs 361-362 MB with it (the snapshot
// itself accounts for ~365 MB of that, so the delta is the buffered dump).
// Correctness is unchanged either way — the bytes are identical; only the
// writer's memory and its pace (`drain` makes it wait for the consumer) differ.
async function writeChunk(sink: WritableLike, text: string): Promise<void> {
    if (sink.write(text)) {
        return;
    }
    await once(sink, "drain");
}

// Streams a JSON dump in bounded chunks: the full-vector dump of a large store
// is tens of megabytes as a single string, and the CLI only needs to forward
// it to stdout.
export async function writeJsonChunks(
    chunks: Iterable<string>,
    sink: WritableLike = process.stdout,
): Promise<void> {
    let buffer = "";
    for (const chunk of chunks) {
        buffer += chunk;
        if (buffer.length >= kWriteBufferChars) {
            await writeChunk(sink, buffer);
            buffer = "";
        }
    }
    if (buffer !== "") {
        await writeChunk(sink, buffer);
    }
}
