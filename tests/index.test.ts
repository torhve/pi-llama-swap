import { afterEach, describe, expect, it, vi } from "vitest";

const { loadConfigMock, saveContextOverrideMock, configPathMock } = vi.hoisted(() => ({
	loadConfigMock: vi.fn(),
	saveContextOverrideMock: vi.fn().mockResolvedValue(undefined),
	configPathMock: vi.fn(() => "/fake/home/.pi/agent/pi-llama-swap.json"),
}));

const { refreshProviderMock, publishedModelIdsMock } = vi.hoisted(() => ({
	refreshProviderMock: vi.fn(),
	publishedModelIdsMock: vi.fn(() => new Set<string>()),
}));

vi.mock("../lib/config.js", () => ({
	loadConfig: loadConfigMock,
	saveContextOverride: saveContextOverrideMock,
	configPath: configPathMock,
}));

vi.mock("../lib/provider.js", () => ({
	refreshProvider: refreshProviderMock,
	publishedModelIds: publishedModelIdsMock,
}));

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import llamaSwapExtension from "../index.js";
import { createInstance, createMockCtx, createMockPi, createMockUi, emit, invokeCommand } from "./mocks.js";

const OK_REFRESH = { baseUrl: "http://127.0.0.1:8080/v1", modelCount: 1 };

/** Boots the extension against the mocks; returns the mock pi. */
async function boot() {
	loadConfigMock.mockResolvedValue({ instances: [createInstance()] });
	refreshProviderMock.mockResolvedValue(OK_REFRESH);
	const pi = createMockPi();
	await llamaSwapExtension(pi as unknown as ExtensionAPI);
	return pi;
}

afterEach(() => {
	vi.clearAllMocks();
});

describe("extension factory", () => {
	it("runs the initial refresh with isInitial and registers both handlers and commands", async () => {
		const pi = await boot();

		expect(refreshProviderMock).toHaveBeenCalledWith(pi, expect.anything(), { isInitial: true });
		expect(pi.handlers.has("after_provider_response")).toBe(true);
		expect(pi.handlers.has("model_select")).toBe(true);
		expect(pi.commands.has("llama-swap-refresh")).toBe(true);
		expect(pi.commands.has("llama-swap-set-context-length")).toBe(true);
	});
});

describe("after_provider_response", () => {
	it("does nothing when there is no model", async () => {
		const pi = await boot();
		const base = refreshProviderMock.mock.calls.length;
		await emit(pi, "after_provider_response", { type: "after_provider_response" }, createMockCtx());
		expect(refreshProviderMock.mock.calls.length).toBe(base);
	});

	it("does nothing when the model's provider has no matching instance", async () => {
		const pi = await boot();
		const base = refreshProviderMock.mock.calls.length;
		const ctx = createMockCtx(undefined, { provider: "other-provider", id: "model-1" });
		await emit(pi, "after_provider_response", { type: "after_provider_response" }, ctx);
		expect(refreshProviderMock.mock.calls.length).toBe(base);
	});

	it("settles after a refresh that does not observe a transient state", async () => {
		const pi = await boot();
		const base = refreshProviderMock.mock.calls.length;
		const ctx = createMockCtx(undefined, { provider: "llama-swap", id: "model-1" });

		await emit(pi, "after_provider_response", { type: "after_provider_response" }, ctx);
		expect(refreshProviderMock.mock.calls.length).toBe(base + 1);

		// Settled (no transient state observed) → deduplicated, no new refresh.
		await emit(pi, "after_provider_response", { type: "after_provider_response" }, ctx);
		expect(refreshProviderMock.mock.calls.length).toBe(base + 1);
	});

	it("re-refreshes while the model is still starting, settling once it is ready", async () => {
		const pi = await boot();
		refreshProviderMock
			.mockResolvedValueOnce({ ...OK_REFRESH, runningStates: { "llama-swap:model-1": "starting" } })
			.mockResolvedValueOnce({ ...OK_REFRESH, runningStates: { "llama-swap:model-1": "ready" } });
		const base = refreshProviderMock.mock.calls.length;
		const ctx = createMockCtx(undefined, { provider: "llama-swap", id: "model-1" });

		// First response: upstream still starting → not settled.
		await emit(pi, "after_provider_response", { type: "after_provider_response" }, ctx);
		expect(refreshProviderMock.mock.calls.length).toBe(base + 1);

		// Next response re-checks; upstream now ready → settled.
		await emit(pi, "after_provider_response", { type: "after_provider_response" }, ctx);
		expect(refreshProviderMock.mock.calls.length).toBe(base + 2);

		await emit(pi, "after_provider_response", { type: "after_provider_response" }, ctx);
		expect(refreshProviderMock.mock.calls.length).toBe(base + 2);
	});

	it("re-refreshes on the next response while the model is stopping", async () => {
		const pi = await boot();
		refreshProviderMock.mockResolvedValueOnce({
			...OK_REFRESH,
			runningStates: { "llama-swap:model-1": "stopping" },
		});
		const base = refreshProviderMock.mock.calls.length;
		const ctx = createMockCtx(undefined, { provider: "llama-swap", id: "model-1" });

		await emit(pi, "after_provider_response", { type: "after_provider_response" }, ctx);
		await emit(pi, "after_provider_response", { type: "after_provider_response" }, ctx);
		expect(refreshProviderMock.mock.calls.length).toBe(base + 2);
	});

	it("retries on the next response when the refresh reports an error", async () => {
		loadConfigMock.mockResolvedValue({ instances: [createInstance()] });
		refreshProviderMock.mockResolvedValue({
			...OK_REFRESH,
			error: "http://127.0.0.1:8080/v1: boom",
			errorsByInstance: { "llama-swap": "boom" },
		});
		const pi = createMockPi();
		await llamaSwapExtension(pi as unknown as ExtensionAPI);
		const base = refreshProviderMock.mock.calls.length;
		const ctx = createMockCtx(undefined, { provider: "llama-swap", id: "model-1" });

		// Failed refresh is not recorded, so the next response refreshes again.
		await emit(pi, "after_provider_response", { type: "after_provider_response" }, ctx);
		expect(refreshProviderMock.mock.calls.length).toBe(base + 1);
		await emit(pi, "after_provider_response", { type: "after_provider_response" }, ctx);
		expect(refreshProviderMock.mock.calls.length).toBe(base + 2);
	});

	it("settles when own instance is healthy even if a sibling instance errored", async () => {
		loadConfigMock.mockResolvedValue({
			instances: [
				createInstance({ id: "llama-swap", port: 8080 }),
				createInstance({ id: "llama-swap-2", port: 9000 }),
			],
		});
		refreshProviderMock.mockResolvedValue({
			...OK_REFRESH,
			error: "http://127.0.0.1:9000/v1: sibling down",
			errorsByInstance: { "llama-swap-2": "sibling down" },
		});
		const pi = createMockPi();
		await llamaSwapExtension(pi as unknown as ExtensionAPI);
		const base = refreshProviderMock.mock.calls.length;
		const ctx = createMockCtx(undefined, { provider: "llama-swap", id: "model-1" });

		await emit(pi, "after_provider_response", { type: "after_provider_response" }, ctx);
		expect(refreshProviderMock.mock.calls.length).toBe(base + 1);

		// Settled by own-instance health → no re-probe on the next response.
		await emit(pi, "after_provider_response", { type: "after_provider_response" }, ctx);
		expect(refreshProviderMock.mock.calls.length).toBe(base + 1);
	});

	it("keeps re-probing on every response while own instance is down", async () => {
		loadConfigMock.mockResolvedValue({ instances: [createInstance()] });
		refreshProviderMock.mockResolvedValue({
			...OK_REFRESH,
			error: "http://127.0.0.1:8080/v1: boom",
			errorsByInstance: { "llama-swap": "boom" },
		});
		const pi = createMockPi();
		await llamaSwapExtension(pi as unknown as ExtensionAPI);
		const base = refreshProviderMock.mock.calls.length;
		const ctx = createMockCtx(undefined, { provider: "llama-swap", id: "model-1" });

		await emit(pi, "after_provider_response", { type: "after_provider_response" }, ctx);
		await emit(pi, "after_provider_response", { type: "after_provider_response" }, ctx);
		expect(refreshProviderMock.mock.calls.length).toBe(base + 2);
	});

	it("warns once on a new failure, repeats stay silent, recovery sends an info notice", async () => {
		const pi = await boot();
		const ui = createMockUi();
		const ctx = createMockCtx(ui, { provider: "llama-swap", id: "model-1" });

		refreshProviderMock.mockResolvedValue({ ...OK_REFRESH, errorsByInstance: { "llama-swap": "boom" } });
		await emit(pi, "after_provider_response", { type: "after_provider_response" }, ctx);
		expect(ui.notify).toHaveBeenCalledTimes(1);
		expect(ui.notify).toHaveBeenCalledWith("[llama-swap] llama-swap down: boom", "warning");

		// Same error again → silent.
		await emit(pi, "after_provider_response", { type: "after_provider_response" }, ctx);
		expect(ui.notify).toHaveBeenCalledTimes(1);

		// Changed error → warns again.
		refreshProviderMock.mockResolvedValue({
			...OK_REFRESH,
			errorsByInstance: { "llama-swap": "different failure" },
		});
		await emit(pi, "after_provider_response", { type: "after_provider_response" }, ctx);
		expect(ui.notify).toHaveBeenCalledTimes(2);
		expect(ui.notify).toHaveBeenCalledWith("[llama-swap] llama-swap down: different failure", "warning");

		// Recovery → single info notice.
		refreshProviderMock.mockResolvedValue(OK_REFRESH);
		await emit(pi, "after_provider_response", { type: "after_provider_response" }, ctx);
		expect(ui.notify).toHaveBeenCalledTimes(3);
		expect(ui.notify).toHaveBeenCalledWith("[llama-swap] llama-swap is back up", "info");
	});

	it("does not warn for a failure already present at boot", async () => {
		loadConfigMock.mockResolvedValue({ instances: [createInstance()] });
		refreshProviderMock.mockResolvedValue({
			...OK_REFRESH,
			error: "http://127.0.0.1:8080/v1: boom",
			errorsByInstance: { "llama-swap": "boom" },
		});
		const pi = createMockPi();
		const ui = createMockUi();
		const ctx = createMockCtx(ui, { provider: "llama-swap", id: "model-1" });
		await llamaSwapExtension(pi as unknown as ExtensionAPI);

		await emit(pi, "after_provider_response", { type: "after_provider_response" }, ctx);
		expect(ui.notify).not.toHaveBeenCalled();
		// The instance is still down → not settled; but still no duplicate warning.
		await emit(pi, "after_provider_response", { type: "after_provider_response" }, ctx);
		expect(ui.notify).not.toHaveBeenCalled();
	});
});

describe("model_select", () => {
	it("pre-warms on a provider switch (fire-and-forget)", async () => {
		const pi = await boot();
		const base = refreshProviderMock.mock.calls.length;
		const event = {
			type: "model_select",
			model: { provider: "llama-swap", id: "m1" },
			previousModel: { provider: "some-other" },
		};
		emit(pi, "model_select", event, createMockCtx());
		await vi.waitFor(() => expect(refreshProviderMock.mock.calls.length).toBe(base + 1));
	});

	it("does nothing for a same-provider switch", async () => {
		const pi = await boot();
		const base = refreshProviderMock.mock.calls.length;
		const event = {
			type: "model_select",
			model: { provider: "llama-swap", id: "m1" },
			previousModel: { provider: "llama-swap" },
		};
		emit(pi, "model_select", event, createMockCtx());
		await new Promise((r) => setTimeout(r, 20));
		expect(refreshProviderMock.mock.calls.length).toBe(base);
	});

	it("ignores a second switch within the pre-warm cooldown", async () => {
		const pi = await boot();
		const base = refreshProviderMock.mock.calls.length;
		const ctx = createMockCtx();

		emit(
			pi,
			"model_select",
			{ type: "model_select", model: { provider: "llama-swap", id: "m1" }, previousModel: { provider: "a" } },
			ctx,
		);
		await vi.waitFor(() => expect(refreshProviderMock.mock.calls.length).toBe(base + 1));

		// Second switch to a different provider, well inside the 30s cooldown.
		emit(
			pi,
			"model_select",
			{ type: "model_select", model: { provider: "b", id: "m2" }, previousModel: { provider: "llama-swap" } },
			ctx,
		);
		await new Promise((r) => setTimeout(r, 20));
		expect(refreshProviderMock.mock.calls.length).toBe(base + 1);
	});
});

describe("/llama-swap-refresh", () => {
	it("notifies info on success", async () => {
		const pi = await boot();
		refreshProviderMock.mockResolvedValue({ baseUrl: "x", modelCount: 3 });
		const ui = createMockUi();
		await invokeCommand(pi, "llama-swap-refresh", "", createMockCtx(ui));
		expect(ui.notify).toHaveBeenCalledWith("[llama-swap] refreshed 3 models", "info");
	});

	it("notifies warning when the refresh reports an error", async () => {
		const pi = await boot();
		refreshProviderMock.mockResolvedValue({ baseUrl: "x", modelCount: 0, error: "boom" });
		const ui = createMockUi();
		await invokeCommand(pi, "llama-swap-refresh", "", createMockCtx(ui));
		expect(ui.notify).toHaveBeenCalledWith("[llama-swap] refresh finished with errors: boom", "warning");
	});

	it("notifies error when the refresh throws", async () => {
		const pi = await boot();
		refreshProviderMock.mockRejectedValue(new Error("exploded"));
		const ui = createMockUi();
		await invokeCommand(pi, "llama-swap-refresh", "", createMockCtx(ui));
		expect(ui.notify).toHaveBeenCalledWith("[llama-swap] refresh failed: exploded", "error");
	});
});

describe("/llama-swap-set-context-length", () => {
	it("warns when no model is selected", async () => {
		const pi = await boot();
		const ui = createMockUi();
		await invokeCommand(pi, "llama-swap-set-context-length", "4096", createMockCtx(ui));
		expect(ui.notify).toHaveBeenCalledWith("No model selected. Use /model first.", "warning");
	});

	it("warns when the selected model is not a llama-swap instance", async () => {
		const pi = await boot();
		const ui = createMockUi();
		const ctx = createMockCtx(ui, { provider: "other-provider", id: "model-1" });
		await invokeCommand(pi, "llama-swap-set-context-length", "4096", ctx);
		expect(ui.notify).toHaveBeenCalledWith("No llama-swap model selected. Use /model first.", "warning");
	});

	it("clears the override on 'auto' after confirmation", async () => {
		const pi = await boot();
		const ui = createMockUi(); // confirm resolves true by default
		const ctx = createMockCtx(ui, { provider: "llama-swap", id: "model-1" });
		await invokeCommand(pi, "llama-swap-set-context-length", "auto", ctx);

		expect(saveContextOverrideMock).toHaveBeenCalledWith("llama-swap", "model-1", undefined);
		expect(ui.notify).toHaveBeenCalledWith("Context override removed for model-1. Now auto-detected.");
	});

	it("does not save when the 'auto' confirmation is declined", async () => {
		const pi = await boot();
		const ui = createMockUi();
		ui.confirm.mockResolvedValue(false);
		const ctx = createMockCtx(ui, { provider: "llama-swap", id: "model-1" });
		await invokeCommand(pi, "llama-swap-set-context-length", "auto", ctx);
		expect(saveContextOverrideMock).not.toHaveBeenCalled();
	});

	it("errors on an invalid context size", async () => {
		const pi = await boot();
		const ui = createMockUi();
		const ctx = createMockCtx(ui, { provider: "llama-swap", id: "model-1" });
		await invokeCommand(pi, "llama-swap-set-context-length", "not-a-number", ctx);
		expect(ui.notify).toHaveBeenCalledWith(
			'Invalid context size. Use a positive integer or "auto".\nExample: /llama-swap-set-context-length 32768',
			"error",
		);
		expect(saveContextOverrideMock).not.toHaveBeenCalled();
	});

	it("saves a positive integer override after confirmation", async () => {
		const pi = await boot();
		const ui = createMockUi(); // confirm resolves true by default
		const ctx = createMockCtx(ui, { provider: "llama-swap", id: "model-1" });
		await invokeCommand(pi, "llama-swap-set-context-length", " 32768 ", ctx);

		expect(saveContextOverrideMock).toHaveBeenCalledWith("llama-swap", "model-1", 32768);
		expect(ui.notify).toHaveBeenCalledWith("Context window for model-1 set to 32768.");
	});

	it("does not save when the set confirmation is declined", async () => {
		const pi = await boot();
		const ui = createMockUi();
		ui.confirm.mockResolvedValue(false);
		const ctx = createMockCtx(ui, { provider: "llama-swap", id: "model-1" });
		await invokeCommand(pi, "llama-swap-set-context-length", "32768", ctx);
		expect(saveContextOverrideMock).not.toHaveBeenCalled();
	});
});

const { startStatusWatcherMock } = vi.hoisted(() => ({ startStatusWatcherMock: vi.fn() }));

vi.mock("../lib/events.js", async (importOriginal) => {
	// Only the stream client is stubbed: createBatcher stays real, so these
	// tests prove the extension coalesces reports rather than the batcher.
	const original = await importOriginal<typeof import("../lib/events.js")>();
	return { ...original, startStatusWatcher: startStatusWatcherMock };
});

interface WatcherStub {
	instanceId: string;
	onStateChanged: (entries: { id: string; state: string }[], full: boolean) => void;
	signal: AbortSignal;
	cleanup: ReturnType<typeof vi.fn>;
}

/**
 * Boots the extension with two instances and a stubbed status stream.
 * @param published - Model ids the instance is treated as having published.
 */
async function bootWatchers(published: string[] = ["model-1"]) {
	loadConfigMock.mockResolvedValue({
		instances: [createInstance({ id: "swap-a" }), createInstance({ id: "swap-b", port: 8081 })],
	});
	refreshProviderMock.mockResolvedValue(OK_REFRESH);
	publishedModelIdsMock.mockReturnValue(new Set(published));
	const watchers: WatcherStub[] = [];
	startStatusWatcherMock.mockImplementation((instance: { id: string }, options: any) => {
		const cleanup = vi.fn();
		watchers.push({
			instanceId: instance.id,
			onStateChanged: options.onModelStateChanged,
			signal: options.signal,
			cleanup,
		});
		return cleanup;
	});
	const pi = createMockPi();
	await llamaSwapExtension(pi as unknown as ExtensionAPI);
	return { pi, watchers };
}

const tuiCtx = () => ({ ...createMockCtx(), mode: "tui" });
const printCtx = () => ({ ...createMockCtx(), mode: "print" });

/** Lets a pending status refresh window elapse. */
const settle = () => new Promise((resolve) => setTimeout(resolve, 400));

describe("status stream wiring", () => {
	it("watches every instance in the interactive session only", async () => {
		const { pi, watchers } = await bootWatchers();
		expect(watchers).toEqual([]);

		await emit(pi, "session_start", { reason: "startup" }, printCtx());
		expect(startStatusWatcherMock).not.toHaveBeenCalled();

		await emit(pi, "session_start", { reason: "new" }, tuiCtx());
		expect(watchers.map((w) => w.instanceId)).toEqual(["swap-a", "swap-b"]);
	});

	it("replaces the watchers of a previous start with live ones", async () => {
		const { pi, watchers } = await bootWatchers();
		await emit(pi, "session_start", { reason: "new" }, tuiCtx());
		const firstRound = watchers.map((w) => w.cleanup);
		expect(firstRound[0].mock.calls.length).toBe(0);

		// A second session_start must clean up the old stream and get a signal
		// that is not already aborted, or the new watcher never connects.
		await emit(pi, "session_start", { reason: "resume" }, tuiCtx());
		expect(firstRound[0]).toHaveBeenCalledTimes(1);
		// The replaced round is the aborted one; reusing it would kill the new stream.
		expect(watchers.slice(0, 2).every((w) => w.signal.aborted)).toBe(true);
		expect(watchers.length).toBe(4);
		const lastRound = watchers.slice(2);
		expect(lastRound.map((w) => w.instanceId)).toEqual(["swap-a", "swap-b"]);
		expect(lastRound.every((w) => !w.signal.aborted)).toBe(true);
	});

	it("coalesces a burst from every instance into one refresh", async () => {
		const { pi, watchers } = await bootWatchers();
		await emit(pi, "session_start", { reason: "new" }, tuiCtx());
		const base = refreshProviderMock.mock.calls.length;

		// Both instances report the same beat: one pass, not two.
		watchers[0].onStateChanged([{ id: "model-1", state: "starting" }], false);
		watchers[1].onStateChanged([{ id: "model-1", state: "starting" }], false);
		await settle();

		expect(refreshProviderMock.mock.calls.length).toBe(base + 1);
	});

	it("ignores a diff of models this instance never published", async () => {
		const { pi, watchers } = await bootWatchers(["model-1"]);
		await emit(pi, "session_start", { reason: "new" }, tuiCtx());
		const base = refreshProviderMock.mock.calls.length;

		// A peer or an unlisted upstream changing state is none of our business.
		watchers[0].onStateChanged([{ id: "someone-else", state: "ready" }], false);
		await settle();

		expect(refreshProviderMock.mock.calls.length).toBe(base);
	});

	it("refreshes on a full snapshot even when it names no published model", async () => {
		const { pi, watchers } = await bootWatchers(["model-1"]);
		await emit(pi, "session_start", { reason: "new" }, tuiCtx());
		const base = refreshProviderMock.mock.calls.length;

		// A removal carries no id of the model that vanished, so the watcher
		// marks the snapshot full and it must not be filtered away.
		watchers[0].onStateChanged([{ id: "someone-else", state: "ready" }], true);
		await settle();

		expect(refreshProviderMock.mock.calls.length).toBe(base + 1);
	});

	it("cancels a pending refresh and closes the streams on shutdown", async () => {
		const { pi, watchers } = await bootWatchers();
		await emit(pi, "session_start", { reason: "new" }, tuiCtx());
		const base = refreshProviderMock.mock.calls.length;

		watchers[0].onStateChanged([{ id: "model-1", state: "starting" }], false);
		await emit(pi, "session_shutdown", { reason: "quit" }, createMockCtx());
		await settle();

		expect(refreshProviderMock.mock.calls.length).toBe(base);
		expect(watchers.every((w) => w.cleanup.mock.calls.length === 1)).toBe(true);
	});
});
