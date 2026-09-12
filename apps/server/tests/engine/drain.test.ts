// The maintenance cadence (MaintenanceDriver): coalescing at the 500 ms
// absolute deadline, the mid-pass re-arm, the failure policy, the warning text
// mapping, and stop(). The pass and the clock/timers are injected, so these
// tests never sleep.

import { describe, expect, test } from "bun:test";

import { kQuiescenceWindowMs, MaintenanceDriver, type PassReport } from "../../src/engine/drain.ts";

interface Harness {
    driver: MaintenanceDriver;
    stderr: string[];
    readonly runs: number;
    readonly schedules: number;
    readonly cancels: number;
    readonly pendingMs: number | undefined;
    fireTimer(): void;
    advanceClock(ms: number): void;
    settle(report?: PassReport): Promise<void>;
    fail(error: Error): Promise<void>;
}

// The harness is promise-only (the pass and the timers are injected), so
// draining the microtask queue is a complete, timer-free wait for the driver's
// continuation to run.
async function flush(): Promise<void> {
    for (let i = 0; i < 16; i++) {
        await Promise.resolve();
    }
}

function makeHarness(): Harness {
    let clock = 0;
    let timer: { fn: () => void; ms: number } | null = null;
    let resolvePass: ((report: PassReport) => void) | null = null;
    let rejectPass: ((error: Error) => void) | null = null;
    let runs = 0;
    let schedules = 0;
    let cancels = 0;
    const stderr: string[] = [];
    const driver = new MaintenanceDriver({
        runPass: () => {
            runs += 1;
            return new Promise<PassReport>((resolve, reject) => {
                resolvePass = resolve;
                rejectPass = reject;
            });
        },
        warn: (line: string) => stderr.push(line),
        now: () => clock,
        schedule: (fn: () => void, ms: number) => {
            schedules += 1;
            const handle = { fn, ms };
            timer = handle;
            return handle;
        },
        cancel: (handle: unknown) => {
            cancels += 1;
            if (timer === handle) timer = null;
        },
    });
    return {
        driver,
        stderr,
        get runs(): number {
            return runs;
        },
        get schedules(): number {
            return schedules;
        },
        get cancels(): number {
            return cancels;
        },
        get pendingMs(): number | undefined {
            return timer?.ms;
        },
        fireTimer(): void {
            const handle = timer;
            timer = null;
            handle?.fn();
        },
        advanceClock(ms: number): void {
            clock += ms;
        },
        async settle(
            report: PassReport = { messages: [], failures: [], mutated: false },
        ): Promise<void> {
            const resolve = resolvePass;
            resolvePass = null;
            resolve?.(report);
            await flush();
        },
        async fail(error: Error): Promise<void> {
            const reject = rejectPass;
            rejectPass = null;
            reject?.(error);
            await flush();
        },
    };
}

describe("MaintenanceDriver", () => {
    test("one pass per burst, armed once at the 500 ms absolute deadline", async () => {
        const harness = makeHarness();
        harness.driver.noteMutation();
        expect(harness.schedules).toBe(1);
        expect(harness.pendingMs).toBe(kQuiescenceWindowMs);

        // Later mutations inside the window neither extend nor re-arm it.
        harness.advanceClock(400);
        harness.driver.noteMutation();
        harness.advanceClock(50);
        harness.driver.noteMutation();
        expect(harness.schedules).toBe(1);
        expect(harness.pendingMs).toBe(kQuiescenceWindowMs);

        harness.fireTimer();
        await harness.settle();
        expect(harness.runs).toBe(1);
        expect(harness.stderr).toEqual([]);
    });

    test("a deadline already past fires on the next mutation instead of waiting", async () => {
        // A blocked event loop can hold the timer callback back past its
        // deadline; the window stays absolute, so the drain fires at once.
        const harness = makeHarness();
        harness.driver.noteMutation();
        harness.advanceClock(kQuiescenceWindowMs + 100);
        harness.driver.noteMutation();
        expect(harness.cancels).toBe(1);
        expect(harness.pendingMs).toBeUndefined();
        await harness.settle();
        expect(harness.runs).toBe(1);
    });

    test("a mutation during a pass re-runs as soon as it settles, without a new timer", async () => {
        const harness = makeHarness();
        harness.driver.noteMutation();
        harness.fireTimer();
        expect(harness.runs).toBe(1);

        harness.driver.noteMutation(); // in flight: remembered, not timed
        expect(harness.schedules).toBe(1);
        await harness.settle();
        expect(harness.runs).toBe(2);
        expect(harness.schedules).toBe(1);

        harness.driver.noteMutation(); // again, during the re-run
        await harness.settle();
        expect(harness.runs).toBe(3);
        expect(harness.schedules).toBe(1);
    });

    test("a failed pass warns, re-arms for the mutation noted during it, then stops", async () => {
        const harness = makeHarness();
        harness.driver.noteMutation();
        harness.fireTimer();
        harness.driver.noteMutation(); // noted during the pass: still in the engine's queue
        await harness.fail(new Error("boom"));
        expect(harness.stderr).toEqual(["maintenance: drain failed: boom"]);
        // No hot retry, but no strand either: the queue is non-empty, so the
        // drain is re-armed behind a fresh quiescence window.
        expect(harness.runs).toBe(1);
        expect(harness.pendingMs).toBe(kQuiescenceWindowMs);

        harness.fireTimer();
        await harness.fail(new Error("boom"));
        expect(harness.runs).toBe(2);
        // Nothing was noted during the second pass: the cadence stops again.
        expect(harness.pendingMs).toBeUndefined();
        expect(harness.schedules).toBe(2);

        harness.driver.noteMutation();
        expect(harness.schedules).toBe(3);
        harness.fireTimer();
        await harness.settle();
        expect(harness.runs).toBe(3);
    });

    test("progress prints as setr-server: <line>; failures as setr-server: warning: <line>", async () => {
        const harness = makeHarness();
        harness.driver.noteMutation();
        harness.fireTimer();
        await harness.settle({
            messages: ["inserted: id=1 affected_path=[0]", "build complete: nodes=2"],
            failures: ["maintenance: insert failed: blank assertion"],
            mutated: true,
        });
        // The applied-mutation lines are progress, not diagnostics: HEAD's worker
        // dropped them entirely, so warning-prefixing them would invent a
        // severity for a mutation that succeeded.
        expect(harness.stderr).toEqual([
            "setr-server: inserted: id=1 affected_path=[0]",
            "setr-server: build complete: nodes=2",
            "setr-server: warning: maintenance: insert failed: blank assertion",
        ]);
    });

    test("stop cancels a pending timer and never awaits an in-flight pass", async () => {
        const harness = makeHarness();
        harness.driver.noteMutation();
        harness.driver.stop();
        expect(harness.cancels).toBe(1);
        expect(harness.pendingMs).toBeUndefined();

        harness.driver.noteMutation();
        harness.fireTimer();
        expect(harness.runs).toBe(1);
        harness.driver.noteMutation(); // in flight when stop() lands
        harness.driver.stop(); // returns while the pass is still in flight
        await harness.settle();
        expect(harness.runs).toBe(1);
        // stop() cleared the note with the flags: no re-arm after the settle.
        expect(harness.schedules).toBe(2);
        expect(harness.stderr).toEqual([]);
    });
});
