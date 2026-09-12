// The maintenance cadence, pure over injected IO. One coalesced pass per
// mutation burst: the first mutation of a burst arms a timer at
// kQuiescenceWindowMs and later mutations never extend it (an absolute
// deadline), a mutation that arrives while a pass is in flight sets
// pendingAgain and re-runs the pass as soon as it settles, and a failed pass
// stops the loop (no hot retry) — a mutation noted during it is re-armed
// behind a fresh window, never dropped, because it is already in the engine's
// queue. This is the TS replacement for the deleted C++ worker's run loop
// (ADR-0021, ADR-0027): the engine still runs one atomic maintenance_run per
// drain.
//
// Severity: the run's two channels are rendered differently — an applied
// mutation ("inserted: id=…", "build complete: …") is progress, printed as
// `setr-server: <line>`, while a per-mutation/pass failure is warned as
// `setr-server: warning: <line>`. The deleted worker discarded its success
// lines entirely and printed only the four failure lines, so labelling a
// successful apply a warning would be a regression in fidelity.

export const kQuiescenceWindowMs = 500; // parity with the deleted kQuiescenceWindow

export interface PassReport {
    // The engine's PROGRESS/SUCCESS channel (applied-mutation lines: "inserted:
    // …", "build complete: …", "reset complete: …"). Printed as-is — calling a
    // successful apply a warning reads as a failure.
    messages: string[];
    // The engine's DIAGNOSTIC channel (the catch-path lines "maintenance: insert
    // failed: …", "… pass failed: …"), warned with the `setr-server: warning:`
    // prefix. Empty when the run failed nothing.
    failures: string[];
    mutated: boolean;
}

export interface DrainDeps {
    runPass: () => Promise<PassReport>; // one maintenance_run on the worker thread
    warn: (line: string) => void; // stderr writer
    now?: () => number; // injectable clock
    schedule?: (fn: () => void, ms: number) => unknown; // injectable timer
    cancel?: (t: unknown) => void;
}

export class MaintenanceDriver {
    private readonly runPass: () => Promise<PassReport>;
    private readonly warn: (line: string) => void;
    private readonly now: () => number;
    private readonly schedule: (fn: () => void, ms: number) => unknown;
    private readonly cancel: (t: unknown) => void;
    private timer: unknown = null;
    private armedAt = 0;
    private inFlight = false;
    private pendingAgain = false;

    constructor(deps: DrainDeps) {
        this.runPass = deps.runPass;
        this.warn = deps.warn;
        this.now = deps.now ?? (() => Date.now());
        this.schedule = deps.schedule ?? ((fn, ms) => setTimeout(fn, ms));
        // The injected timer handle is opaque; the default pair is the real
        // setTimeout/clearTimeout, whose handle is Bun's global `Timer`.
        this.cancel = deps.cancel ?? ((t) => clearTimeout(t as Timer));
    }

    /** A mutating tool call succeeded: schedule a coalesced drain. */
    noteMutation(): void {
        if (this.inFlight) {
            // The pass popped the queue before this mutation was enqueued;
            // remember it so the pass re-runs as soon as it settles.
            this.pendingAgain = true;
            return;
        }
        if (this.timer !== null) {
            // Absolute deadline: a mutation inside the window never extends
            // the timer. A deadline already past (a blocked event loop held the
            // timer back) fires now instead of waiting for a late callback.
            if (this.now() - this.armedAt >= kQuiescenceWindowMs) {
                this.clearTimer();
                this.fire();
            }
            return;
        }
        this.arm();
    }

    /** Cancels a pending debounce; never waits for an in-flight pass. */
    stop(): void {
        this.clearTimer();
        this.pendingAgain = false;
    }

    private arm(): void {
        this.armedAt = this.now();
        this.timer = this.schedule(() => this.fire(), kQuiescenceWindowMs);
    }

    private clearTimer(): void {
        if (this.timer !== null) {
            this.cancel(this.timer);
            this.timer = null;
        }
    }

    private fire(): void {
        this.timer = null;
        this.inFlight = true;
        // Cleared BEFORE runPass starts, so mutations noted during the pass
        // are the ones pendingAgain reports.
        this.pendingAgain = false;
        void this.drain();
    }

    private async drain(): Promise<void> {
        let failed = false;
        try {
            const report = await this.runPass();
            // The engine splits the two channels, so this renders progress then
            // diagnostics; the order within each channel is the engine's.
            for (const line of report.messages) {
                this.warn(`setr-server: ${line}`);
            }
            for (const line of report.failures) {
                this.warn(`setr-server: warning: ${line}`);
            }
        } catch (err) {
            failed = true;
            this.warn(
                `maintenance: drain failed: ${err instanceof Error ? err.message : String(err)}`,
            );
        }
        this.inFlight = false;
        // A pass that succeeded re-runs immediately when mutations arrived
        // while it was in flight: they were enqueued after the run popped its
        // queue and would otherwise wait for the next interaction. A FAILED
        // pass does not drop them either — that mutation is already accepted
        // and sits in the engine's queue, so the loop is re-armed behind a
        // fresh quiescence window instead (no hot retry). The deleted run loop
        // re-drained whenever its queue was non-empty, regardless of the
        // previous drain's outcome; without this re-arm an accepted mutation
        // would never be applied unless a later mutation happened to arrive.
        const again = this.pendingAgain;
        this.pendingAgain = false;
        if (again) {
            if (failed) this.arm();
            else this.fire();
        }
    }
}
