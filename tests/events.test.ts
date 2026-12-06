import { afterEach, describe, expect, it, vi } from "vitest";

import { createBatcher, parseFrame, parseStatusSnapshot, startStatusWatcher } from "../lib/events.js";
import { createInstance, mockFetch } from "./mocks.js";

const encoder = new TextEncoder();

/** A modelStatus frame: llama-swap double-encodes the payload as a string. */
const modelStatusFrame = (payload: unknown): string => {
	const envelope = JSON.stringify({ type: "modelStatus", data: JSON.stringify(payload) });
	return `event:message\ndata:${envelope}\n\n`;
};

/** A stream that enqueues the given chunks and then stays open. */
const openStream = (chunks: string[]): ReadableStream<Uint8Array> =>
	new ReadableStream<Uint8Array>({
		start(controller) {
			for (const chunk of chunks) {
				controller.enqueue(encoder.encode(chunk));
			}
		},
	});

/** A stream that stays open and reports frames pushed by the test. */
function pushStream(): { response: () => Response; push: (frame: string) => void } {
	let enqueue: (frame: string) => void = () => {};
	const response = () =>
		new Response(
			new ReadableStream<Uint8Array>({
				start(controller) {
					enqueue = (frame: string) => controller.enqueue(encoder.encode(frame));
				},
			}),
			{ status: 200 },
		);
	return {
		response,
		push: (frame: string) => {
			// The watcher fetches synchronously, so `enqueue` is bound by now.
			enqueue(frame);
		},
	};
}

const flush = () => new Promise((resolve) => setTimeout(resolve, 500));

afterEach(() => {
	vi.unstubAllGlobals();
	vi.useRealTimers();
});

describe("parseFrame", () => {
	it("parses a modelStatus frame", () => {
		const parsed = parseFrame(modelStatusFrame([{ id: "m1", state: "ready" }]));
		expect(parsed?.type).toBe("modelStatus");
		expect(parsed?.payload).toEqual([{ id: "m1", state: "ready" }]);
	});

	it("skips frames without a data field", () => {
		expect(parseFrame("event:ping\n")).toBeUndefined();
	});

	it("skips frames with a malformed envelope", () => {
		expect(parseFrame("data:not-json\n")).toBeUndefined();
		expect(parseFrame('data:{"type":"modelStatus"}\n')).toBeUndefined();
	});
});

describe("parseStatusSnapshot", () => {
	it("keeps only entries with a string id and state", () => {
		expect(
			parseStatusSnapshot([
				{ id: "m1", state: "ready" },
				{ id: "m2", state: "" },
				{ id: 42, state: "ready" },
				{ name: "m3", state: "ready" },
				"not-an-object",
			]),
		).toEqual([{ id: "m1", state: "ready" }]);
	});

	it("returns an empty list for non-array payloads", () => {
		expect(parseStatusSnapshot("nope")).toEqual([]);
		expect(parseStatusSnapshot(undefined)).toEqual([]);
	});
});

describe("createBatcher", () => {
	it("runs once per window, folds later calls in, and stops on cancel", async () => {
		const runs: number[] = [];
		const batcher = createBatcher(20, () => runs.push(1));

		batcher.schedule();
		batcher.schedule();
		await vi.waitFor(() => expect(runs).toEqual([1]));

		// A later window opens, and cancel drops it before it fires.
		batcher.schedule();
		batcher.cancel();
		await flush();
		expect(runs).toEqual([1]);
	});
});

describe("startStatusWatcher with realistic wire format", () => {
	it("parses a realistic stream: keepalive, wrong type, partial frame, partial end", async () => {
		// A realistic modelStatus frame: llama-swap double-encodes the payload.
		const payload = [
			{
				id: "llama-3-8b",
				name: "llama-3-8b",
				state: "starting",
				capabilities: ["text", "image"],
				context_length: 32768,
			},
		];
		const real = `event:message\ndata:${JSON.stringify({ type: "modelStatus", data: JSON.stringify(payload) })}\n\n`;
		const chunks = [
			": keepalive\n\n", // comment frame — must be ignored
			'event:message\ndata:{"type":"inflight","data":"{"operation":"snapshot","requests":[]}"}\n\n', // wrong type
			real.slice(0, 60), // partial frame split across chunks
			real.slice(60),
		];
		mockFetch(
			() =>
				new Response(
					new ReadableStream<Uint8Array>({
						start(controller) {
							for (const chunk of chunks) controller.enqueue(encoder.encode(chunk));
						},
					}),
					{ status: 200 },
				),
		);
		const changes: string[][] = [];
		const controller = new AbortController();

		startStatusWatcher(createInstance(), {
			signal: controller.signal,
			onModelStateChanged: (entries) => changes.push(entries.map((e) => `${e.id}:${e.state}`)),
		});

		await flush();
		controller.abort();

		expect(changes).toEqual([["llama-3-8b:starting"]]);
	});
});

describe("startStatusWatcher authentication", () => {
	it("sends the instance API key as a Bearer token", async () => {
		const spy = mockFetch(
			() => new Response(openStream([modelStatusFrame([{ id: "m1", state: "ready" }])]), { status: 200 }),
		);
		const controller = new AbortController();

		startStatusWatcher(createInstance({ apiKey: "sk-test-key" }), {
			signal: controller.signal,
			onModelStateChanged: () => {},
		});

		await vi.waitFor(() => expect(spy).toHaveBeenCalled());
		const headers = spy.mock.calls[0][1]?.headers as Record<string, string>;
		expect(headers.Authorization).toBe("Bearer sk-test-key");
		controller.abort();
	});

	it("omits the Authorization header when the instance has no key", async () => {
		const spy = mockFetch(
			() => new Response(openStream([modelStatusFrame([{ id: "m1", state: "ready" }])]), { status: 200 }),
		);
		const controller = new AbortController();

		startStatusWatcher(createInstance({ apiKey: undefined }), {
			signal: controller.signal,
			onModelStateChanged: () => {},
		});

		await vi.waitFor(() => expect(spy).toHaveBeenCalled());
		const headers = spy.mock.calls[0][1]?.headers as Record<string, string> | undefined;
		expect(headers?.Authorization).toBeUndefined();
		controller.abort();
	});
});

describe("startStatusWatcher", () => {
	it("reconciles once on connect, then fires on change", async () => {
		mockFetch(
			() =>
				new Response(
					openStream([
						modelStatusFrame([{ id: "m1", state: "ready" }]),
						modelStatusFrame([{ id: "m1", state: "starting" }]),
					]),
					{ status: 200 },
				),
		);
		const changes: Array<{ ids: string[]; full: boolean }> = [];
		const controller = new AbortController();

		startStatusWatcher(createInstance(), {
			signal: controller.signal,
			onModelStateChanged: (entries, full) =>
				changes.push({ ids: entries.map((e) => `${e.id}:${e.state}`), full }),
		});

		await flush();
		controller.abort();

		// The burst collapses into one debounced reconciliation of the final state.
		expect(changes).toEqual([{ ids: ["m1:starting"], full: true }]);
	});

	it("reports only the models whose state changed after the first snapshot", async () => {
		const stream = pushStream();
		mockFetch(() => stream.response());
		const changes: Array<{ ids: string[]; full: boolean }> = [];
		const controller = new AbortController();

		startStatusWatcher(createInstance(), {
			signal: controller.signal,
			onModelStateChanged: (entries, full) =>
				changes.push({ ids: entries.map((e) => `${e.id}:${e.state}`), full }),
		});

		stream.push(modelStatusFrame([{ id: "m1", state: "ready" }]));
		await vi.waitFor(() => expect(changes.length).toBe(1));

		// llama-swap sends the whole snapshot; only m2 is passed on as a diff.
		stream.push(
			modelStatusFrame([
				{ id: "m1", state: "ready" },
				{ id: "m2", state: "starting" },
			]),
		);
		await vi.waitFor(() => expect(changes.length).toBe(2));
		controller.abort();

		expect(changes[0]).toEqual({ ids: ["m1:ready"], full: true });
		expect(changes[1]).toEqual({ ids: ["m2:starting"], full: false });
	});

	it("reports a full snapshot when a model leaves it, so a removal cannot be filtered away", async () => {
		const stream = pushStream();
		mockFetch(() => stream.response());
		const changes: Array<{ ids: string[]; full: boolean }> = [];
		const controller = new AbortController();

		startStatusWatcher(createInstance(), {
			signal: controller.signal,
			onModelStateChanged: (entries, full) =>
				changes.push({ ids: entries.map((e) => `${e.id}:${e.state}`), full }),
		});

		stream.push(
			modelStatusFrame([
				{ id: "m1", state: "ready" },
				{ id: "m2", state: "ready" },
			]),
		);
		await vi.waitFor(() => expect(changes.length).toBe(1));

		// m2 is gone and no surviving entry changed. A caller that filtered the
		// report by its own model ids would miss the removal, so the flag marks
		// this one as the whole snapshot.
		stream.push(modelStatusFrame([{ id: "m1", state: "ready" }]));
		await vi.waitFor(() => expect(changes.length).toBe(2));
		controller.abort();

		expect(changes[1]).toEqual({ ids: ["m1:ready"], full: true });
	});

	it("keeps one fixed report window while frames arrive and opens the next after it fires", async () => {
		vi.useFakeTimers();
		const stream = pushStream();
		mockFetch(() => stream.response());
		const reports: Array<{ at: number; state: string; full: boolean }> = [];
		const controller = new AbortController();
		const startedAt = Date.now();
		startStatusWatcher(createInstance(), {
			signal: controller.signal,
			onModelStateChanged: (entries, full) => reports.push({ at: Date.now(), state: entries[0].state, full }),
		});

		// Frame 1 opens the 300 ms window.
		stream.push(modelStatusFrame([{ id: "m1", state: "state-1" }]));
		await vi.advanceTimersByTimeAsync(0);
		expect(reports).toEqual([]);

		// A later frame inside the window must not restart it.
		await vi.advanceTimersByTimeAsync(200);
		stream.push(modelStatusFrame([{ id: "m1", state: "state-2" }]));
		await vi.advanceTimersByTimeAsync(90);
		expect(reports).toEqual([]);
		// It fires on the original deadline, with the newest snapshot.
		await vi.advanceTimersByTimeAsync(20);
		expect(reports).toEqual([{ at: startedAt + 300, state: "state-2", full: true }]);
		// A frame after the report opens a fresh window.
		stream.push(modelStatusFrame([{ id: "m1", state: "state-3" }]));
		await vi.advanceTimersByTimeAsync(290);
		expect(reports.length).toBe(1);
		await vi.advanceTimersByTimeAsync(20);
		expect(reports.length).toBe(2);
		expect(reports[1]).toMatchObject({ state: "state-3", full: false });
		controller.abort();
	});

	it("does not fire again when the state does not change", async () => {
		mockFetch(
			() =>
				new Response(
					openStream([
						modelStatusFrame([{ id: "m1", state: "ready" }]),
						modelStatusFrame([{ id: "m1", state: "ready" }]),
						modelStatusFrame([{ id: "m1", state: "ready" }]),
					]),
					{ status: 200 },
				),
		);
		const changes: string[][] = [];
		const controller = new AbortController();

		startStatusWatcher(createInstance(), {
			signal: controller.signal,
			onModelStateChanged: (entries) => changes.push(entries.map((e) => e.state)),
		});

		await flush();
		controller.abort();

		// The first snapshot fires one reconciliation; the repeats add nothing.
		expect(changes).toEqual([["ready"]]);
	});

	it("stops reporting after cleanup, with no caller signal", async () => {
		const stream = pushStream();
		mockFetch(() => stream.response());
		const changes: string[][] = [];

		const cleanup = startStatusWatcher(createInstance(), {
			onModelStateChanged: (entries) => changes.push(entries.map((e) => `${e.id}:${e.state}`)),
		});

		stream.push(modelStatusFrame([{ id: "m1", state: "ready" }]));
		await vi.waitFor(() => expect(changes).toEqual([["m1:ready"]]));

		cleanup();
		stream.push(modelStatusFrame([{ id: "m1", state: "starting" }]));
		await flush();

		// Cleanup alone ends the stream: no callback, no scheduled one.
		expect(changes).toEqual([["m1:ready"]]);
	});

	it("aborts the in-flight request on cleanup", async () => {
		const spy = mockFetch(
			() => new Response(openStream([modelStatusFrame([{ id: "m1", state: "ready" }])]), { status: 200 }),
		);

		const cleanup = startStatusWatcher(createInstance(), {
			onModelStateChanged: () => {},
		});

		await vi.waitFor(() => expect(spy).toHaveBeenCalled());
		const init = spy.mock.calls[0][1] as RequestInit;
		expect(init.signal?.aborted).toBe(false);

		cleanup();
		expect(init.signal?.aborted).toBe(true);
		// Idempotent: a second cleanup must not throw.
		cleanup();
	});

	it("ignores a caller signal that is already aborted", async () => {
		const spy = mockFetch(() => new Response(openStream([]), { status: 200 }));

		const cleanup = startStatusWatcher(createInstance(), {
			signal: AbortSignal.abort(),
			onModelStateChanged: () => {},
		});

		await flush();
		cleanup();
		expect(spy).not.toHaveBeenCalled();
	});

	it("gives up after one failed connect attempt and reports unavailable", async () => {
		vi.useFakeTimers();
		const spy = mockFetch(() => {
			throw new Error("connection refused");
		});
		const logs: string[] = [];
		const unavailable: string[] = [];

		startStatusWatcher(createInstance(), {
			logger: (message) => logs.push(message),
			onUnavailable: (reason) => unavailable.push(reason),
			onModelStateChanged: () => {},
		});

		await vi.advanceTimersByTimeAsync(0);
		expect(spy).toHaveBeenCalledTimes(1);
		// One attempt, one report: the watcher stops instead of retrying, and
		// the retrying log line never fires for a stream that never opened.
		expect(unavailable).toEqual(["connection refused"]);
		expect(logs).toEqual([]);

		// Well past the retry window: no second attempt, no second report.
		await vi.advanceTimersByTimeAsync(120_000);
		expect(spy).toHaveBeenCalledTimes(1);
		expect(unavailable).toHaveLength(1);
	});

	it("backs off retries after a stream that connected and dropped", async () => {
		vi.useFakeTimers();
		let connects = 0;
		const spy = mockFetch(() => {
			connects += 1;
			if (connects === 1) {
				// A stream that opens, sends nothing, and ends cleanly: a drop.
				return new Response(
					new ReadableStream<Uint8Array>({
						start(controller) {
							controller.close();
						},
					}),
					{ status: 200 },
				);
			}
			throw new Error("connection refused");
		});
		const logs: string[] = [];

		const cleanup = startStatusWatcher(createInstance(), {
			logger: (message) => logs.push(message),
			onModelStateChanged: () => {},
		});

		await vi.advanceTimersByTimeAsync(0);
		expect(spy).toHaveBeenCalledTimes(1);

		// The drop retries after 2 s ± 25%: nothing before 1.5 s, one by 2.6 s.
		await vi.advanceTimersByTimeAsync(1_400);
		expect(spy).toHaveBeenCalledTimes(1);
		await vi.advanceTimersByTimeAsync(1_200);
		expect(spy).toHaveBeenCalledTimes(2);
		// The retry could not connect, but the stream had opened before: the
		// watcher keeps backing off instead of giving up, and says so.
		expect(logs).toHaveLength(1);
		expect(logs[0]).toContain("status stream disconnected");

		// The next retry doubles: by 5 s past the failure it cannot have fired
		// before 3 s, and must have fired after 5 s.
		await vi.advanceTimersByTimeAsync(5_000);
		expect(spy).toHaveBeenCalledTimes(3);

		cleanup();
		await vi.advanceTimersByTimeAsync(120_000);
		expect(spy).toHaveBeenCalledTimes(3);
	});

	it("reports the first snapshot after a reconnect in full, even when nothing changed", async () => {
		// The same snapshot on both connections: nothing changed, yet pi must be
		// re-reconciled against what the new connection says.
		const payload = [
			{ id: "m1", state: "ready" },
			{ id: "m2", state: "ready" },
		];
		mockFetch(() => {
			const stream = new ReadableStream<Uint8Array>({
				start(controller) {
					controller.enqueue(encoder.encode(modelStatusFrame(payload)));
					controller.close();
				},
			});
			return new Response(stream, { status: 200 });
		});
		const changes: Array<{ ids: string[]; full: boolean }> = [];
		const controller = new AbortController();

		startStatusWatcher(createInstance(), {
			signal: controller.signal,
			onModelStateChanged: (entries, full) =>
				changes.push({ ids: entries.map((e) => `${e.id}:${e.state}`), full }),
		});

		await vi.waitFor(() => expect(changes.length).toBeGreaterThanOrEqual(2), { timeout: 10_000 });
		controller.abort();

		expect(changes[0]).toEqual({ ids: ["m1:ready", "m2:ready"], full: true });
		expect(changes[1]).toEqual({ ids: ["m1:ready", "m2:ready"], full: true });
	});

	it("reports a full snapshot when the model that vanished after a reconnect is gone", async () => {
		let calls = 0;
		mockFetch(() => {
			calls++;
			const payload =
				calls === 1
					? [
							{ id: "m1", state: "ready" },
							{ id: "m2", state: "ready" },
						]
					: [{ id: "m1", state: "ready" }];
			const stream = new ReadableStream<Uint8Array>({
				start(controller) {
					controller.enqueue(encoder.encode(modelStatusFrame(payload)));
					controller.close();
				},
			});
			return new Response(stream, { status: 200 });
		});
		const changes: Array<{ ids: string[]; full: boolean }> = [];
		const controller = new AbortController();

		startStatusWatcher(createInstance(), {
			signal: controller.signal,
			onModelStateChanged: (entries, full) =>
				changes.push({ ids: entries.map((e) => `${e.id}:${e.state}`), full }),
		});

		await vi.waitFor(() => expect(changes.length).toBeGreaterThanOrEqual(2), { timeout: 10_000 });
		controller.abort();

		// The reconnect snapshot omits m2. The diff would be empty, so the full
		// flag is what tells the caller a model left the list.
		expect(changes[1]).toEqual({ ids: ["m1:ready"], full: true });
	});

	it("reconnects after a clean end of stream", async () => {
		let calls = 0;
		mockFetch(() => {
			calls++;
			const chunks =
				calls === 1
					? [modelStatusFrame([{ id: "m1", state: "ready" }])]
					: [
							modelStatusFrame([{ id: "m1", state: "ready" }]),
							modelStatusFrame([{ id: "m1", state: "stopping" }]),
						];
			const stream = new ReadableStream<Uint8Array>({
				start(controller) {
					for (const chunk of chunks) controller.enqueue(encoder.encode(chunk));
					controller.close();
				},
			});
			return new Response(stream, { status: 200 });
		});
		const changes: string[][] = [];
		const controller = new AbortController();

		startStatusWatcher(createInstance(), {
			signal: controller.signal,
			onModelStateChanged: (entries) => changes.push(entries.map((e) => e.state)),
		});

		await vi.waitFor(() => expect(changes.length).toBeGreaterThanOrEqual(2), { timeout: 10_000 });
		controller.abort();

		// First connection reconciles ready; the reconnect burst collapses to stopping.
		expect(changes).toEqual([["ready"], ["stopping"]]);
	});
});
