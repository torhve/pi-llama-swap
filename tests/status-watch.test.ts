import { describe, expect, it, vi } from "vitest";

const { publishedModelIdsMock } = vi.hoisted(() => ({
	publishedModelIdsMock: vi.fn(() => new Set<string>()),
}));

vi.mock("../lib/provider.js", () => ({
	publishedModelIds: publishedModelIdsMock,
}));

import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";

import { type ModelEventEntry, type StatusWatcherOptions, startStatusWatcher } from "../lib/events.js";
import { createStatusWatchManager, type StatusWatchManagerOptions } from "../lib/status-watch.js";
import type { LlamaSwapConfig, LlamaSwapInstance } from "../lib/types.js";
import { createInstance } from "./mocks.js";

/** A stream the manager started, kept so a test can inspect its end. */
interface FakeWatcher {
	instanceId: string;
	signal: AbortSignal;
	onStateChanged: (entries: ModelEventEntry[], fullSnapshot: boolean) => void;
	streamLogger: (message: string) => void;
	/** Fires the watcher's one-shot report that the stream never opened. */
	reportUnavailable: (reason: string) => void;
	cleanup: ReturnType<typeof vi.fn>;
}

/** Two instances, so a test can name an idle one. */
const CONFIG: LlamaSwapConfig = {
	instances: [createInstance({ id: "swap-a" }), createInstance({ id: "swap-b", port: 8081 })],
};

/**
 * Builds a manager over a fake stream and an in-memory config.
 * @param loadConfig - Override the config loader (failure or slow paths).
 * @param starter - Override the stream starter, e.g. with the real `lib/events.ts` client.
 */
function createHarness(
	loadConfig?: StatusWatchManagerOptions["loadConfig"],
	starter?: StatusWatchManagerOptions["startStatusWatcher"],
) {
	const watchers: FakeWatcher[] = [];
	const startStatusWatcher = vi.fn((instance: LlamaSwapInstance, options: StatusWatcherOptions) => {
		const cleanup = vi.fn();
		watchers.push({
			instanceId: instance.id,
			signal: options.signal as AbortSignal,
			onStateChanged: options.onModelStateChanged,
			streamLogger: options.logger ?? (() => {}),
			reportUnavailable: options.onUnavailable ?? (() => {}),
			cleanup,
		});
		return cleanup;
	});
	const logger = vi.fn();
	const onTrigger = vi.fn();
	const onCancel = vi.fn();
	const onUnavailable = vi.fn();
	const loader = loadConfig ?? (async () => CONFIG);
	const manager = createStatusWatchManager({
		loadConfig: loader,
		startStatusWatcher: starter ?? startStatusWatcher,
		logger,
		onTrigger,
		onCancel,
		onUnavailable,
	});
	return { manager, watchers, startStatusWatcher, logger, onTrigger, onCancel, onUnavailable, loader };
}

/** Lets a start path that awaits the loader run to completion. */
const flush = async () => {
	for (let i = 0; i < 5; i += 1) {
		await Promise.resolve();
	}
};

/** Streams whose stream was never stopped. */
const liveWatchers = (watchers: FakeWatcher[]) => watchers.filter((w) => !w.signal.aborted);

describe("status watch manager", () => {
	it("does nothing when sync(null) arrives with no watcher running", async () => {
		const { manager, watchers, startStatusWatcher, onCancel } = createHarness();

		manager.sync(null);
		manager.sync(null);
		await flush();

		expect(watchers).toEqual([]);
		expect(startStatusWatcher).not.toHaveBeenCalled();
		expect(onCancel).not.toHaveBeenCalled();
	});

	it("starts one watcher for the requested instance and re-asking is a no-op", async () => {
		const { manager, watchers, startStatusWatcher } = createHarness();

		manager.sync("swap-a");
		await flush();
		manager.sync("swap-a");
		await flush();

		expect(startStatusWatcher).toHaveBeenCalledTimes(1);
		expect(watchers).toHaveLength(1);
		expect(watchers[0].instanceId).toBe("swap-a");
		expect(watchers[0].cleanup).not.toHaveBeenCalled();
	});

	it("stops the old stream and watches the new instance on a switch", async () => {
		const { manager, watchers, onCancel } = createHarness();
		manager.sync("swap-a");
		await flush();
		// Count only the switch: the first request also clears the idle state.
		onCancel.mockClear();
		manager.sync("swap-b");
		await flush();

		expect(watchers.map((w) => w.instanceId)).toEqual(["swap-a", "swap-b"]);
		expect(watchers[0].cleanup).toHaveBeenCalledTimes(1);
		expect(watchers[0].signal.aborted).toBe(true);
		expect(onCancel).toHaveBeenCalledTimes(1);
		expect(liveWatchers(watchers).map((w) => w.instanceId)).toEqual(["swap-b"]);
	});

	it("stops watching when the caller asks for no instance", async () => {
		const { manager, watchers } = createHarness();
		manager.sync("swap-a");
		await flush();

		manager.sync(null);
		await flush();

		expect(watchers[0].cleanup).toHaveBeenCalledTimes(1);
		expect(liveWatchers(watchers)).toEqual([]);
	});

	it("treats an id absent from the config as no instance and logs it", async () => {
		const { manager, watchers, logger, onCancel } = createHarness();

		manager.sync("swap-c");
		await flush();

		expect(watchers).toEqual([]);
		expect(logger).toHaveBeenCalledWith(expect.stringContaining("swap-c"));
		// Back to the idle state: further null requests change nothing.
		onCancel.mockClear();
		manager.sync(null);
		await flush();
		expect(onCancel).not.toHaveBeenCalled();
	});

	it("ends with exactly one watcher for the last instance asked for", async () => {
		const { manager, watchers } = createHarness();

		// A real switch each time: the previous stream is stopped before the next.
		manager.sync("swap-a");
		await flush();
		manager.sync("swap-b");
		await flush();
		manager.sync("swap-a");
		await flush();

		expect(watchers.map((w) => w.instanceId)).toEqual(["swap-a", "swap-b", "swap-a"]);
		expect(watchers[1].cleanup).toHaveBeenCalledTimes(1);
		expect(liveWatchers(watchers).map((w) => w.instanceId)).toEqual(["swap-a"]);
	});

	it("never starts a superseded start when no switch waits for the loader", async () => {
		const { manager, watchers } = createHarness();

		// Three requests in one turn: only the last one may connect.
		manager.sync("swap-a");
		manager.sync("swap-b");
		manager.sync("swap-a");
		await flush();

		expect(watchers.map((w) => w.instanceId)).toEqual(["swap-a"]);
	});

	it("does not start a watcher whose config lookup finished after stop()", async () => {
		let release: (config: LlamaSwapConfig) => void = () => {};
		const loadConfig = vi
			.fn()
			.mockImplementationOnce(
				() =>
					new Promise<LlamaSwapConfig>((resolve) => {
						release = resolve;
					}),
			)
			.mockResolvedValueOnce(CONFIG);
		const { manager, watchers, startStatusWatcher } = createHarness(loadConfig);

		manager.sync("swap-a");
		await flush();
		manager.stop();
		release(CONFIG);
		await flush();

		expect(startStatusWatcher).not.toHaveBeenCalled();
		expect(watchers).toEqual([]);

		// A request that arrives after the stop connects normally.
		manager.sync("swap-b");
		await flush();
		expect(watchers.map((w) => w.instanceId)).toEqual(["swap-b"]);
	});

	it("does not start a second stream for an instance whose start is still running", async () => {
		let release: (config: LlamaSwapConfig) => void = () => {};
		const slowLoad = () =>
			new Promise<LlamaSwapConfig>((resolve) => {
				release = resolve;
			});
		const { manager, watchers, startStatusWatcher } = createHarness(slowLoad);

		manager.sync("swap-a");
		await flush();
		manager.sync("swap-a");
		release(CONFIG);
		await flush();

		expect(startStatusWatcher).toHaveBeenCalledTimes(1);
		expect(watchers.map((w) => w.instanceId)).toEqual(["swap-a"]);
	});

	it("keeps a late failing config lookup from touching the newest watcher", async () => {
		let fail: (err: Error) => void = () => {};
		const firstLoad = new Promise<LlamaSwapConfig>((_resolve, reject) => {
			fail = reject;
		});
		const loadConfig = vi.fn().mockReturnValueOnce(firstLoad).mockResolvedValueOnce(CONFIG);
		const { manager, watchers, logger, startStatusWatcher } = createHarness(loadConfig);

		manager.sync("swap-a");
		await flush();
		manager.sync("swap-b");
		await flush();
		expect(watchers.map((w) => w.instanceId)).toEqual(["swap-b"]);

		fail(new Error("too late"));
		await flush();

		// That failure belongs to a superseded start: nothing logged, nothing started.
		expect(logger).not.toHaveBeenCalled();
		expect(startStatusWatcher).toHaveBeenCalledTimes(1);
		expect(liveWatchers(watchers).map((w) => w.instanceId)).toEqual(["swap-b"]);
	});

	it("watches an id again once the config lists it", async () => {
		const loadConfig = vi
			.fn()
			.mockResolvedValueOnce({ instances: [createInstance({ id: "other", port: 8090 })] })
			.mockResolvedValueOnce(CONFIG);
		const { manager, watchers, logger } = createHarness(loadConfig);

		manager.sync("swap-a");
		await flush();

		expect(watchers).toEqual([]);
		expect(logger).toHaveBeenCalledWith(expect.stringContaining("not a configured instance"));

		// The failed lookup left nothing pending, so the same request now connects.
		manager.sync("swap-a");
		await flush();
		expect(watchers.map((w) => w.instanceId)).toEqual(["swap-a"]);
	});

	it("a starter that throws leaves nothing pending, so the next request retries", async () => {
		const starter = vi
			.fn()
			.mockImplementationOnce(() => {
				throw new Error("bad instance url");
			})
			.mockImplementationOnce(() => vi.fn());
		const { manager, watchers, logger } = createHarness(undefined, starter);

		manager.sync("swap-a");
		await flush();

		expect(watchers).toEqual([]);
		expect(logger).toHaveBeenCalledWith(expect.stringContaining("bad instance url"));
		expect(starter).toHaveBeenCalledTimes(1);

		// Nothing holds the pending slot, so the same request tries again.
		manager.sync("swap-a");
		await flush();
		expect(starter).toHaveBeenCalledTimes(2);
		expect(starter.mock.calls[1]?.[0]).toMatchObject({ id: "swap-a" });
	});

	it("logs a rejected config load, starts nothing, and retries on the next request", async () => {
		const failing = vi.fn().mockRejectedValue(new Error("unreadable"));
		const { manager, watchers, logger } = createHarness(failing);

		manager.sync("swap-a");
		await flush();

		expect(watchers).toEqual([]);
		expect(logger).toHaveBeenCalledWith(expect.stringContaining("could not be loaded"));
		expect(logger).toHaveBeenCalledWith(expect.stringContaining("unreadable"));
		expect(() => manager.stop()).not.toThrow();

		// The failure left nothing running, so the same request tries again.
		failing.mockResolvedValue(CONFIG);
		manager.sync("swap-a");
		await flush();

		expect(watchers.map((w) => w.instanceId)).toEqual(["swap-a"]);
	});

	it("logs an unloadable config file and retries once it loads again", async () => {
		const loadConfig = vi.fn().mockResolvedValueOnce(undefined).mockResolvedValueOnce(CONFIG);
		const { manager, watchers, logger } = createHarness(loadConfig);

		manager.sync("swap-a");
		await flush();

		expect(watchers).toEqual([]);
		expect(logger).toHaveBeenCalledWith(expect.stringContaining("could not be loaded"));

		manager.sync("swap-a");
		await flush();

		expect(watchers.map((w) => w.instanceId)).toEqual(["swap-a"]);
	});

	it("stop() is idempotent and clears a pending trigger", async () => {
		const { manager, watchers, onCancel } = createHarness();
		manager.sync("swap-a");
		await flush();

		// Count only the stops: the first request also cleared the idle state.
		onCancel.mockClear();
		manager.stop();
		manager.stop();
		await flush();

		expect(watchers[0].cleanup).toHaveBeenCalledTimes(1);
		expect(liveWatchers(watchers)).toEqual([]);
		expect(onCancel).toHaveBeenCalledTimes(2);
	});

	it("re-asking after stop() starts a fresh stream", async () => {
		const { manager, watchers } = createHarness();
		manager.sync("swap-a");
		await flush();
		manager.stop();

		manager.sync("swap-a");
		await flush();

		expect(watchers).toHaveLength(2);
		expect(liveWatchers(watchers).map((w) => w.instanceId)).toEqual(["swap-a"]);
	});
});

describe("status watch change filter", () => {
	/** Starts one watcher and returns its stream. */
	async function watching(published: string[]) {
		publishedModelIdsMock.mockReturnValue(new Set(published));
		const harness = createHarness();
		harness.manager.sync("swap-a");
		await flush();
		return harness;
	}

	it("ignores a diff that names no model this instance published", async () => {
		const { watchers, onTrigger } = await watching(["model-1"]);

		watchers[0].onStateChanged([{ id: "someone-else", state: "ready" }], false);

		expect(onTrigger).not.toHaveBeenCalled();
	});

	it("triggers on a diff that names a published model", async () => {
		const { watchers, onTrigger } = await watching(["model-1"]);

		watchers[0].onStateChanged([{ id: "model-1", state: "starting" }], false);

		expect(onTrigger).toHaveBeenCalledTimes(1);
	});

	it("names the instance that owns the stream in the trigger", async () => {
		const { watchers, onTrigger } = await watching(["model-1"]);

		watchers[0].onStateChanged([{ id: "model-1", state: "starting" }], false);

		// The caller scopes its refresh to the instance this stream belongs to.
		expect(onTrigger).toHaveBeenCalledWith("swap-a");
	});

	it("triggers on a full snapshot even when it names no published model", async () => {
		const { watchers, onTrigger } = await watching(["model-1"]);

		// A removal carries no id of the model that vanished.
		watchers[0].onStateChanged([{ id: "someone-else", state: "ready" }], true);

		expect(onTrigger).toHaveBeenCalledTimes(1);
	});

	it("passes any diff while the instance has published nothing", async () => {
		const { watchers, onTrigger } = await watching([]);

		watchers[0].onStateChanged([{ id: "someone-else", state: "ready" }], false);

		expect(onTrigger).toHaveBeenCalledTimes(1);
	});

	it("names the instance in stream log lines", async () => {
		const { watchers, logger } = await watching(["model-1"]);

		watchers[0].streamLogger("status stream disconnected (boom); retrying");

		expect(logger).toHaveBeenCalledWith("swap-a status stream: status stream disconnected (boom); retrying");
	});
	it("reports unavailable to the caller once and leaves the instance alone", async () => {
		const { manager, watchers, startStatusWatcher, logger, onUnavailable } = createHarness();

		manager.sync("swap-a");
		await flush();
		watchers[0].reportUnavailable("GET /api/events failed: HTTP 403");

		// One warning, naming the instance, the reason, and the harmless fallback.
		expect(logger).toHaveBeenCalledTimes(1);
		expect(logger).toHaveBeenCalledWith(
			"swap-a: status stream unavailable (GET /api/events failed: HTTP 403); the watcher does not retry this session. Catalog probes still update the model tags — this is harmless",
		);
		expect(onUnavailable).toHaveBeenCalledTimes(1);
		expect(onUnavailable).toHaveBeenCalledWith("swap-a", "GET /api/events failed: HTTP 403");

		// Re-selecting the instance starts nothing and reports nothing again.
		manager.sync("swap-a");
		await flush();
		expect(startStatusWatcher).toHaveBeenCalledTimes(1);
		expect(logger).toHaveBeenCalledTimes(1);
		expect(onUnavailable).toHaveBeenCalledTimes(1);

		// Switching away and back also stays quiet: the instance is left alone.
		manager.sync("swap-b");
		await flush();
		manager.sync("swap-a");
		await flush();
		expect(startStatusWatcher).toHaveBeenCalledTimes(2);
		expect(logger).toHaveBeenCalledTimes(1);
		expect(onUnavailable).toHaveBeenCalledTimes(1);
	});

	it("stop() gives every instance a fresh attempt", async () => {
		const { manager, watchers, startStatusWatcher, logger } = createHarness();

		manager.sync("swap-a");
		await flush();
		watchers[0].reportUnavailable("connection refused");
		expect(logger).toHaveBeenCalledTimes(1);

		manager.stop();
		manager.sync("swap-a");
		await flush();
		expect(startStatusWatcher).toHaveBeenCalledTimes(2);
		expect(logger).toHaveBeenCalledTimes(1);

		// The fresh watcher warns again if its stream also fails.
		watchers[1].reportUnavailable("connection refused");
		expect(logger).toHaveBeenCalledTimes(2);
	});
});

describe("status watch against the real stream client", () => {
	it("runs one stream, moves it on a switch, and closes it on stop", async () => {
		let connections = 0;
		let closes = 0;
		const server: Server = createServer((req, res) => {
			if (req.url?.endsWith("/api/events")) {
				connections += 1;
				res.writeHead(200, { "Content-Type": "text/event-stream" });
				res.write(
					'event:message\ndata:{"type":"modelStatus","data":"[{\\"id\\":\\"model-1\\",\\"state\\":\\"ready\\"}]"}\n\n',
				);
				req.on("close", () => {
					closes += 1;
				});
				return;
			}
			res.writeHead(404, { "Content-Type": "application/json" });
			res.end("{}");
		});
		await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
		const port = (server.address() as AddressInfo).port;
		const config: LlamaSwapConfig = {
			instances: [createInstance({ id: "swap-a", port }), createInstance({ id: "swap-b", port })],
		};

		try {
			// The real lib/events.ts client, so the SSE contract is exercised too.
			const { manager, onTrigger } = createHarness(async () => config, startStatusWatcher);
			expect(connections).toBe(0);

			manager.sync("swap-a");
			await vi.waitFor(() => expect(connections).toBe(1), { timeout: 5000 });
			// One connection while a second instance sits in the config.
			manager.sync("swap-a");
			expect(connections).toBe(1);

			// The snapshot the stream sent counts as a reconciliation.
			await vi.waitFor(() => expect(onTrigger).toHaveBeenCalledTimes(1), { timeout: 5000 });

			manager.sync("swap-b");
			await vi.waitFor(() => expect(connections).toBe(2), { timeout: 5000 });
			await vi.waitFor(() => expect(closes).toBe(1), { timeout: 5000 });

			manager.stop();
			await vi.waitFor(() => expect(closes).toBe(2), { timeout: 5000 });
		} finally {
			server.closeAllConnections();
			await new Promise<void>((resolve) => server.close(() => resolve()));
		}
	});
});
