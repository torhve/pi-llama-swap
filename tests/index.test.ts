import { afterEach, describe, expect, it, vi } from "vitest";

const { loadConfigMock, saveContextOverrideMock, configPathMock } = vi.hoisted(() => ({
	loadConfigMock: vi.fn(),
	saveContextOverrideMock: vi.fn().mockResolvedValue(undefined),
	configPathMock: vi.fn(() => "/fake/home/.pi/agent/pi-llama-swap.json"),
}));

const { refreshProviderMock, publishedModelIdsMock, isLlamaSwapProviderIdMock } = vi.hoisted(() => {
	// Instance ids this process registered as llama-swap providers. The extension
	// classifies a selected model through the provider module, not the config.
	const llamaSwapIds = new Set(["llama-swap", "swap-a", "swap-b"]);
	return {
		refreshProviderMock: vi.fn(),
		publishedModelIdsMock: vi.fn(() => new Set<string>()),
		isLlamaSwapProviderIdMock: vi.fn((id: string) => llamaSwapIds.has(id)),
	};
});

vi.mock("../lib/config.js", () => ({
	loadConfig: loadConfigMock,
	saveContextOverride: saveContextOverrideMock,
	configPath: configPathMock,
}));

vi.mock("../lib/provider.js", () => ({
	refreshProvider: refreshProviderMock,
	publishedModelIds: publishedModelIdsMock,
	isLlamaSwapProviderId: isLlamaSwapProviderIdMock,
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

	it("keeps a sibling's down record through a pass that never probed it", async () => {
		loadConfigMock.mockResolvedValue({
			instances: [createInstance({ id: "swap-a" }), createInstance({ id: "swap-b", port: 8081 })],
		});
		// Boot finds swap-b down. There is no UI yet, so the record forms silently.
		refreshProviderMock.mockResolvedValue({
			...OK_REFRESH,
			error: "swap-b: boom",
			errorsByInstance: { "swap-b": "boom" },
		});
		const pi = createMockPi();
		await llamaSwapExtension(pi as unknown as ExtensionAPI);

		// A settle pass for swap-a reports no failure at all. It never reached
		// swap-b, so it says nothing about whether swap-b recovered.
		refreshProviderMock.mockResolvedValue(OK_REFRESH);
		const ui = createMockUi();
		await emit(
			pi,
			"after_provider_response",
			{ type: "after_provider_response" },
			createMockCtx(ui, { provider: "swap-a", id: "model-1" }),
		);
		expect(refreshProviderMock).toHaveBeenLastCalledWith(pi, expect.anything(), { onlyInstanceId: "swap-a" });

		// A later full pass finds swap-b down exactly as before. One outage must
		// stay one warning: forgetting the record would repeat the warning per pass.
		refreshProviderMock.mockResolvedValue({
			...OK_REFRESH,
			error: "swap-b: boom",
			errorsByInstance: { "swap-b": "boom" },
		});
		const base = refreshProviderMock.mock.calls.length;
		emit(
			pi,
			"model_select",
			{ type: "model_select", model: { provider: "swap-a", id: "m2" }, previousModel: { provider: "other" } },
			createMockCtx(ui),
		);
		await vi.waitFor(() => expect(refreshProviderMock.mock.calls.length).toBe(base + 1));

		expect(ui.notify).not.toHaveBeenCalled();
	});
	it("announces a recovery for the probed instance only in a scoped pass", async () => {
		loadConfigMock.mockResolvedValue({
			instances: [createInstance({ id: "swap-a" }), createInstance({ id: "swap-b", port: 8081 })],
		});
		// Boot finds both instances down; the records form silently, no UI yet.
		refreshProviderMock.mockResolvedValue({
			...OK_REFRESH,
			error: "swap-a: boom, swap-b: bang",
			errorsByInstance: { "swap-a": "boom", "swap-b": "bang" },
		});
		const pi = createMockPi();
		await llamaSwapExtension(pi as unknown as ExtensionAPI);

		// A scoped pass for swap-a finds swap-a healthy. It never probed swap-b,
		// so only swap-a may announce a recovery; swap-b keeps its record.
		refreshProviderMock.mockResolvedValue(OK_REFRESH);
		const ui = createMockUi();
		await emit(
			pi,
			"after_provider_response",
			{ type: "after_provider_response" },
			createMockCtx(ui, { provider: "swap-a", id: "model-1" }),
		);

		expect(refreshProviderMock).toHaveBeenLastCalledWith(pi, expect.anything(), { onlyInstanceId: "swap-a" });
		expect(ui.notify).toHaveBeenCalledTimes(1);
		expect(ui.notify).toHaveBeenCalledWith("[llama-swap] swap-a is back up", "info");

		// A later full pass finds swap-b healthy: now it announces too.
		refreshProviderMock.mockResolvedValue(OK_REFRESH);
		const base = refreshProviderMock.mock.calls.length;
		emit(
			pi,
			"model_select",
			{ type: "model_select", model: { provider: "swap-a", id: "m2" }, previousModel: { provider: "other" } },
			createMockCtx(ui),
		);
		await vi.waitFor(() => expect(refreshProviderMock.mock.calls.length).toBe(base + 1));

		expect(ui.notify).toHaveBeenCalledTimes(2);
		expect(ui.notify).toHaveBeenCalledWith("[llama-swap] swap-b is back up", "info");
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
 * Boots the extension with two instances and a stubbed status stream. A stream
 * only appears for the instance a TUI session selects.
 */
async function bootWatchers() {
	loadConfigMock.mockResolvedValue({
		instances: [createInstance({ id: "swap-a" }), createInstance({ id: "swap-b", port: 8081 })],
	});
	refreshProviderMock.mockResolvedValue(OK_REFRESH);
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

const tuiCtx = (provider?: string) => ({
	...createMockCtx(undefined, provider ? { provider, id: "model-1" } : undefined),
	mode: "tui",
});
const printCtx = (provider?: string) => ({
	...createMockCtx(undefined, provider ? { provider, id: "model-1" } : undefined),
	mode: "print",
});

/** Lets a pending status refresh window elapse. */
const settle = () => new Promise((resolve) => setTimeout(resolve, 400));

/** Instance ids of the streams still running. */
const liveIds = (list: WatcherStub[]) => list.filter((w) => !w.signal.aborted).map((w) => w.instanceId);

const selectModel = (provider: string, previousProvider: string) => ({
	type: "model_select",
	model: { provider, id: "m1" },
	previousModel: { provider: previousProvider },
});

describe("status stream wiring", () => {
	it("watches the selected instance in the interactive session only", async () => {
		const { pi, watchers } = await bootWatchers();
		expect(watchers).toEqual([]);

		await emit(pi, "session_start", { reason: "startup" }, printCtx("swap-a"));
		expect(startStatusWatcherMock).not.toHaveBeenCalled();

		await emit(pi, "session_start", { reason: "new" }, tuiCtx("swap-a"));
		await vi.waitFor(() => expect(liveIds(watchers)).toEqual(["swap-a"]));
	});

	it("never watches an instance the session does not select", async () => {
		const { pi, watchers } = await bootWatchers();

		await emit(pi, "session_start", { reason: "new" }, tuiCtx("swap-a"));
		// Past the refresh window: a second stream for swap-b would be recorded.
		await settle();

		expect(watchers.map((w) => w.instanceId)).toEqual(["swap-a"]);
	});

	it("starts no watcher for another provider or with no model selected", async () => {
		const { pi, watchers } = await bootWatchers();

		await emit(pi, "session_start", { reason: "new" }, tuiCtx("anthropic"));
		await emit(pi, "session_start", { reason: "resume" }, tuiCtx());
		await settle();

		expect(startStatusWatcherMock).not.toHaveBeenCalled();
		expect(watchers).toEqual([]);
	});

	it("starts no watcher on a model_select outside the TUI, but still pre-warms", async () => {
		const { pi, watchers } = await bootWatchers();
		const base = refreshProviderMock.mock.calls.length;

		emit(pi, "model_select", selectModel("swap-a", "anthropic"), printCtx("swap-a"));
		await vi.waitFor(() => expect(refreshProviderMock.mock.calls.length).toBe(base + 1));
		await settle();

		expect(startStatusWatcherMock).not.toHaveBeenCalled();
		expect(watchers).toEqual([]);
	});

	it("keeps the stream alive when a new session selects the same instance", async () => {
		const { pi, watchers } = await bootWatchers();
		await emit(pi, "session_start", { reason: "new" }, tuiCtx("swap-a"));
		await vi.waitFor(() => expect(watchers).toHaveLength(1));

		// pi shuts the previous extension instance down before it starts the
		// next one, so a second session_start is not a reason to reconnect.
		await emit(pi, "session_start", { reason: "resume" }, tuiCtx("swap-a"));
		await settle();

		expect(watchers).toHaveLength(1);
		expect(watchers[0].cleanup).not.toHaveBeenCalled();
		expect(liveIds(watchers)).toEqual(["swap-a"]);
	});

	it("stops the stream when a new session selects no llama-swap model", async () => {
		const { pi, watchers } = await bootWatchers();
		await emit(pi, "session_start", { reason: "new" }, tuiCtx("swap-a"));
		await vi.waitFor(() => expect(watchers).toHaveLength(1));

		await emit(pi, "session_start", { reason: "resume" }, tuiCtx("anthropic"));
		await settle();

		expect(watchers[0].cleanup).toHaveBeenCalledTimes(1);
		expect(liveIds(watchers)).toEqual([]);
	});

	it("moves the stream to the instance of a switched model", async () => {
		const { pi, watchers } = await bootWatchers();
		await emit(pi, "session_start", { reason: "new" }, tuiCtx("swap-a"));
		await vi.waitFor(() => expect(watchers).toHaveLength(1));

		emit(pi, "model_select", selectModel("swap-b", "swap-a"), tuiCtx("swap-b"));
		await vi.waitFor(() => expect(liveIds(watchers)).toEqual(["swap-b"]));

		expect(watchers.map((w) => w.instanceId)).toEqual(["swap-a", "swap-b"]);
		expect(watchers[0].cleanup).toHaveBeenCalledTimes(1);
	});

	it("stops the stream when the session switches to another provider", async () => {
		const { pi, watchers } = await bootWatchers();
		await emit(pi, "session_start", { reason: "new" }, tuiCtx("swap-a"));
		await vi.waitFor(() => expect(watchers).toHaveLength(1));

		emit(pi, "model_select", selectModel("anthropic", "swap-a"), tuiCtx("anthropic"));
		await vi.waitFor(() => expect(liveIds(watchers)).toEqual([]));

		expect(watchers[0].cleanup).toHaveBeenCalledTimes(1);
		expect(startStatusWatcherMock).toHaveBeenCalledTimes(1);
	});

	it("changes nothing on a same-provider switch", async () => {
		const { pi, watchers } = await bootWatchers();
		await emit(pi, "session_start", { reason: "new" }, tuiCtx("swap-a"));
		await vi.waitFor(() => expect(watchers).toHaveLength(1));

		emit(pi, "model_select", selectModel("swap-a", "swap-a"), tuiCtx("swap-a"));
		await settle();

		expect(watchers).toHaveLength(1);
		expect(watchers[0].cleanup).not.toHaveBeenCalled();
	});

	it("moves the stream even while the pre-warm cooldown blocks the refresh", async () => {
		const { pi, watchers } = await bootWatchers();
		emit(pi, "model_select", selectModel("swap-a", "anthropic"), tuiCtx("swap-a"));
		await vi.waitFor(() => expect(liveIds(watchers)).toEqual(["swap-a"]));
		const base = refreshProviderMock.mock.calls.length;

		emit(pi, "model_select", selectModel("swap-b", "swap-a"), tuiCtx("swap-b"));
		await vi.waitFor(() => expect(liveIds(watchers)).toEqual(["swap-b"]));

		// The cooldown gated the pre-warm probe, not the watcher.
		expect(refreshProviderMock.mock.calls.length).toBe(base);
	});

	it("coalesces a burst of reports into one refresh", async () => {
		const { pi, watchers } = await bootWatchers();
		await emit(pi, "session_start", { reason: "new" }, tuiCtx("swap-a"));
		await vi.waitFor(() => expect(watchers).toHaveLength(1));
		const base = refreshProviderMock.mock.calls.length;

		// The same beat reported twice inside the window: one pass, not two.
		watchers[0].onStateChanged([{ id: "model-1", state: "starting" }], false);
		watchers[0].onStateChanged([{ id: "model-1", state: "starting" }], false);
		await settle();

		expect(refreshProviderMock.mock.calls.length).toBe(base + 1);
	});

	it("cancels a pending refresh and closes the stream on shutdown", async () => {
		const { pi, watchers } = await bootWatchers();
		await emit(pi, "session_start", { reason: "new" }, tuiCtx("swap-a"));
		await vi.waitFor(() => expect(watchers).toHaveLength(1));
		const base = refreshProviderMock.mock.calls.length;

		watchers[0].onStateChanged([{ id: "model-1", state: "starting" }], false);
		await emit(pi, "session_shutdown", { reason: "quit" }, createMockCtx());
		await settle();

		expect(refreshProviderMock.mock.calls.length).toBe(base);
		expect(watchers.every((w) => w.cleanup.mock.calls.length === 1)).toBe(true);
	});

	it("probes only the watched instance when the stream wakes the picker", async () => {
		const { pi, watchers } = await bootWatchers();
		await emit(pi, "session_start", { reason: "new" }, tuiCtx("swap-a"));
		await vi.waitFor(() => expect(watchers).toHaveLength(1));
		const base = refreshProviderMock.mock.calls.length;

		watchers[0].onStateChanged([{ id: "model-1", state: "starting" }], false);
		await settle();

		expect(refreshProviderMock.mock.calls.length).toBe(base + 1);
		expect(refreshProviderMock).toHaveBeenLastCalledWith(pi, expect.anything(), { onlyInstanceId: "swap-a" });
	});

	it("drops a pending refresh when the stream moves to another instance", async () => {
		const { pi, watchers } = await bootWatchers();
		await emit(pi, "session_start", { reason: "new" }, tuiCtx("swap-a"));
		await vi.waitFor(() => expect(liveIds(watchers)).toEqual(["swap-a"]));
		const base = refreshProviderMock.mock.calls.length;

		// A report on swap-a opens the window. Switching the model before it closes
		// must drop that refresh: the pending instance id belongs to a stream that
		// is gone, so letting the window fire would probe an instance we stopped
		// watching while the one we now watch stays stale.
		watchers[0].onStateChanged([{ id: "model-1", state: "starting" }], false);
		emit(pi, "model_select", selectModel("swap-b", "swap-a"), tuiCtx("swap-b"));
		await vi.waitFor(() => expect(liveIds(watchers)).toEqual(["swap-b"]));
		await settle();

		// Only the pre-warm pass ran, and nothing carried the swap-a scope.
		expect(refreshProviderMock.mock.calls.length).toBe(base + 1);
		const scopedToSwapA = refreshProviderMock.mock.calls.filter(
			(call) => (call[2] as { onlyInstanceId?: string } | undefined)?.onlyInstanceId === "swap-a",
		);
		expect(scopedToSwapA).toEqual([]);

		// The stream now live is the one a report refreshes.
		watchers[1].onStateChanged([{ id: "model-1", state: "ready" }], false);
		await settle();

		expect(refreshProviderMock.mock.calls.length).toBe(base + 2);
		expect(refreshProviderMock).toHaveBeenLastCalledWith(pi, expect.anything(), { onlyInstanceId: "swap-b" });
	});

	it("scopes the settle refresh to the provider behind the response", async () => {
		const { pi } = await bootWatchers();

		await emit(pi, "after_provider_response", { type: "after_provider_response" }, tuiCtx("swap-b"));

		expect(refreshProviderMock).toHaveBeenLastCalledWith(pi, expect.anything(), { onlyInstanceId: "swap-b" });
	});
});
