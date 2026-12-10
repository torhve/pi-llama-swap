import { afterEach, describe, expect, it, vi } from "vitest";

// Mock the external boundaries of provider.ts:
//  - client.fetchModels  (we drive the model list per test)
//  - config.saveModelCapabilities (we assert it persists detected caps)
// Everything else (context.buildModelLimits, url.buildBaseUrl) stays real;
// buildModelLimits' /running probe goes through the stubbed global fetch.
vi.mock("../lib/client.js", async (importOriginal) => {
	const original = await importOriginal<typeof import("../lib/client.js")>();
	return { ...original, fetchModels: vi.fn() };
});

vi.mock("../lib/config.js", async (importOriginal) => {
	const original = await importOriginal<typeof import("../lib/config.js")>();
	return { ...original, saveModelCapabilities: vi.fn() };
});

import type { ExtensionAPI, ProviderModelConfig } from "@earendil-works/pi-coding-agent";
import {
	buildThinkingLevelMap,
	mapOpenAIModelsToPi,
	NO_AUTH_API_KEY_PLACEHOLDER,
	PROVIDER_ID,
	type RefreshModelsContext,
	registerLlamaSwapProvider,
} from "../lib/provider.js";
import type { LlamaSwapInstance, OpenAIModelEntry } from "../lib/types.js";
import { createEntry, createInstance, createMockPi, jsonResponse, type MockPi, mockFetch } from "./mocks.js";

afterEach(() => {
	vi.unstubAllGlobals();
	vi.resetModules();
});

/**
 * Re-imports provider/client/config after a module reset.
 * Imports are sequential so provider.js fully evaluates (pulling in its
 * client.js/config.js dependencies) before we grab those modules — a parallel
 * Promise.all race can bind provider to a different client.js instance than we
 * return here. client.js/config.js are not re-evaluated by resetModules, so we
 * reset their mock state explicitly to avoid calls accumulating across tests.
 * The mocked fetchModels/saveModelCapabilities are re-typed so their mock
 * helpers type-check (TS otherwise sees the real module signatures).
 */
async function loadFresh() {
	const provider = await import("../lib/provider.js");
	const client = (await import("../lib/client.js")) as unknown as { fetchModels: ReturnType<typeof vi.fn> };
	const config = (await import("../lib/config.js")) as unknown as { saveModelCapabilities: ReturnType<typeof vi.fn> };
	client.fetchModels.mockReset();
	config.saveModelCapabilities.mockReset();
	return { provider, client, config };
}

/**
 * Reads the chatTemplateKwargs out of a mapped model. `compat` is a union of
 * provider compat shapes; only the OpenAI chat-completions one exposes
 * chatTemplateKwargs, so the access goes through a cast.
 */
const chatTemplateKwargsOf = (m: ProviderModelConfig): Record<string, unknown> | undefined =>
	(m.compat as { chatTemplateKwargs?: Record<string, unknown> } | undefined)?.chatTemplateKwargs;

/** Stubs global fetch so buildModelLimits sees an empty /running. */
function stubEmptyRunning() {
	return mockFetch((url) => {
		if (String(url).endsWith("/running")) return jsonResponse({ running: [] });
		return jsonResponse({});
	});
}

const oneModel = (): ProviderModelConfig[] => [
	{
		id: "m1",
		name: "m1",
		reasoning: false,
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 4096,
		maxTokens: 2048,
	},
];

describe("PROVIDER_ID / NO_AUTH_API_KEY_PLACEHOLDER", () => {
	it("exposes the default provider id and the no-auth placeholder", () => {
		expect(PROVIDER_ID).toBe("llama-swap");
		expect(NO_AUTH_API_KEY_PLACEHOLDER).toBe("local-no-auth");
	});
});

describe("buildThinkingLevelMap", () => {
	it("uses the default vocabulary when no template named one", () => {
		expect(buildThinkingLevelMap(undefined)).toEqual({
			minimal: "low",
			low: "low",
			medium: "medium",
			high: "xhigh",
		});
	});

	it("treats an empty vocabulary as no vocabulary", () => {
		expect(buildThinkingLevelMap([])).toEqual({
			minimal: "low",
			low: "low",
			medium: "medium",
			high: "xhigh",
		});
	});

	it("collapses every level onto a single-tier vocabulary", () => {
		expect(buildThinkingLevelMap(["low"])).toEqual({
			minimal: "low",
			low: "low",
			medium: "low",
			high: "low",
		});
	});

	it("maps medium onto the tier below the top when the template has no medium", () => {
		expect(buildThinkingLevelMap(["low", "high", "xhigh"])).toEqual({
			minimal: "low",
			low: "low",
			medium: "high",
			high: "xhigh",
		});
	});

	it("keeps medium when the vocabulary lists it", () => {
		expect(buildThinkingLevelMap(["low", "medium", "high"])).toEqual({
			minimal: "low",
			low: "low",
			medium: "medium",
			high: "high",
		});
	});
});
describe("mapOpenAIModelsToPi", () => {
	const emptyMaps = () => ({
		ctx: new Map<string, number>(),
		max: new Map<string, number>(),
		img: new Map<string, boolean>(),
		reason: new Map<string, boolean>(),
	});

	// `samplingParams` reaches pi's model config from pi 1.x. The pinned type
	// package predates it, so the field is read through a cast here.
	const samplingParamsOf = (m: ProviderModelConfig): Record<string, unknown> | undefined =>
		(m as { samplingParams?: Record<string, unknown> }).samplingParams;

	it("maps id and name, falling back to id when name is missing or empty", () => {
		const { ctx, max, img, reason } = emptyMaps();
		const [withName, missing, empty] = mapOpenAIModelsToPi(
			[{ id: "m1", name: "My Model" }, { id: "m2" }, { id: "m3", name: "" }],
			ctx,
			max,
			img,
			reason,
		);
		expect(withName.name).toBe("My Model");
		expect(missing.name).toBe("m2");
		expect(empty.name).toBe("m3");
	});

	it("sets all cost fields to zero", () => {
		const { ctx, max, img, reason } = emptyMaps();
		const [m] = mapOpenAIModelsToPi([{ id: "m1" }], ctx, max, img, reason);
		expect(m.cost).toEqual({ input: 0, output: 0, cacheRead: 0, cacheWrite: 0 });
	});

	it("reads contextWindow from the map, defaulting to 256K when absent", () => {
		const { max, img, reason } = emptyMaps();
		const ctx = new Map([["m1", 4096]]);
		const [mapped, missing] = mapOpenAIModelsToPi([{ id: "m1" }, { id: "m2" }], ctx, max, img, reason);
		expect(mapped.contextWindow).toBe(4096);
		expect(missing.contextWindow).toBe(262_144);
	});

	it("reads maxTokens from the map, else floor(contextWindow/2)", () => {
		const { img, reason } = emptyMaps();
		const ctx = new Map([["m1", 4096]]);
		const max = new Map([["m1", 1024]]);
		const [mapped, missing] = mapOpenAIModelsToPi([{ id: "m1" }, { id: "m2" }], ctx, max, img, reason);
		expect(mapped.maxTokens).toBe(1024);
		// m2 has no maxTokens and no contextWindow → default 262144 → half.
		expect(missing.maxTokens).toBe(131_072);
	});

	it("marks image input when the model is in imageInputByModel", () => {
		const { ctx, max, reason } = emptyMaps();
		const img = new Map([["m1", true]]);
		const [mapped, missing] = mapOpenAIModelsToPi([{ id: "m1" }, { id: "m2" }], ctx, max, img, reason);
		expect(mapped.input).toEqual(["text", "image"]);
		expect(missing.input).toEqual(["text"]);
	});

	it("adds reasoning, thinkingLevelMap, and the compat block only when reasoning is supported", () => {
		const { ctx, max, img } = emptyMaps();
		const reason = new Map([["m1", true]]);
		const [mapped, missing] = mapOpenAIModelsToPi([{ id: "m1" }, { id: "m2" }], ctx, max, img, reason);

		expect(mapped.reasoning).toBe(true);
		expect(mapped.thinkingLevelMap).toEqual({ minimal: "low", low: "low", medium: "medium", high: "xhigh" });
		expect(mapped.compat).toEqual({
			thinkingFormat: "chat-template",
			chatTemplateKwargs: {
				enable_thinking: { $var: "thinking.enabled" },
				reasoning_effort: { $var: "thinking.effort" },
			},
		});

		expect(missing.reasoning).toBe(false);
		expect(missing.thinkingLevelMap).toBeUndefined();
		expect(missing.compat).toBeUndefined();
	});

	it("maps thinking levels onto the effort vocabulary the template lists", () => {
		const { ctx, max, img } = emptyMaps();
		const reason = new Map([["m1", true]]);
		const efforts = new Map([["m1", ["low", "high", "xhigh"]]]);

		const [mapped] = mapOpenAIModelsToPi([{ id: "m1" }], ctx, max, img, reason, undefined, undefined, efforts);

		expect(mapped.thinkingLevelMap).toEqual({ minimal: "low", low: "low", medium: "high", high: "xhigh" });
	});
	it("maps the legacy three-tier vocabulary through mapOpenAIModelsToPi unchanged", () => {
		const { ctx, max, img } = emptyMaps();
		const reason = new Map([["m1", true]]);
		const efforts = new Map([["m1", ["low", "medium", "high"]]]);

		const [mapped] = mapOpenAIModelsToPi([{ id: "m1" }], ctx, max, img, reason, undefined, undefined, efforts);

		expect(mapped.thinkingLevelMap).toEqual({ minimal: "low", low: "low", medium: "medium", high: "high" });
	});

	it("leaves the compat block byte-identical when preserveThinking is true", () => {
		const { ctx, max, img } = emptyMaps();
		const reason = new Map([["m1", true]]);
		const preserve = new Map([["m1", true]]);
		const [mapped] = mapOpenAIModelsToPi([{ id: "m1" }], ctx, max, img, reason, undefined, preserve);

		expect(mapped.compat).toEqual({
			thinkingFormat: "chat-template",
			chatTemplateKwargs: {
				enable_thinking: { $var: "thinking.enabled" },
				reasoning_effort: { $var: "thinking.effort" },
			},
		});
	});

	it("serializes byte-identically for absent and true, and changes only the two keys for false", () => {
		const { ctx, max, img } = emptyMaps();
		const reason = new Map([["m1", true]]);
		const [absent] = mapOpenAIModelsToPi([{ id: "m1" }], ctx, max, img, reason);
		const [withTrue] = mapOpenAIModelsToPi(
			[{ id: "m1" }],
			ctx,
			max,
			img,
			reason,
			undefined,
			new Map([["m1", true]]),
		);
		const [withFalse] = mapOpenAIModelsToPi(
			[{ id: "m1" }],
			ctx,
			max,
			img,
			reason,
			undefined,
			new Map([["m1", false]]),
		);

		// Absent and true produce the exact same serialized model.
		expect(JSON.stringify(withTrue)).toBe(JSON.stringify(absent));
		// False changes exactly the two keys and nothing else.
		expect(withFalse).toEqual({
			...absent,
			compat: {
				thinkingFormat: "chat-template",
				chatTemplateKwargs: {
					enable_thinking: { $var: "thinking.enabled" },
					reasoning_effort: { $var: "thinking.effort" },
					preserve_thinking: false,
					preserve_reasoning: false,
				},
			},
		});
		for (const key of [
			"id",
			"name",
			"reasoning",
			"input",
			"cost",
			"contextWindow",
			"maxTokens",
			"thinkingLevelMap",
		] as const) {
			expect(withFalse[key]).toEqual(absent[key]);
		}
	});

	it("adds the preserve_* keys only when the resolved value is false", () => {
		const { ctx, max, img } = emptyMaps();
		const reason = new Map([["m1", true]]);
		const preserve = new Map([["m1", false]]);
		const [mapped] = mapOpenAIModelsToPi([{ id: "m1" }], ctx, max, img, reason, undefined, preserve);

		expect(mapped.compat).toEqual({
			thinkingFormat: "chat-template",
			chatTemplateKwargs: {
				enable_thinking: { $var: "thinking.enabled" },
				reasoning_effort: { $var: "thinking.effort" },
				preserve_thinking: false,
				preserve_reasoning: false,
			},
		});
	});

	it("strips only the models whose resolved value is false", () => {
		const { ctx, max, img } = emptyMaps();
		const reason = new Map([
			["m1", true],
			["m2", true],
		]);
		const preserve = new Map([["m1", false]]);
		const [m1, m2] = mapOpenAIModelsToPi([{ id: "m1" }, { id: "m2" }], ctx, max, img, reason, undefined, preserve);

		expect(chatTemplateKwargsOf(m1)).toHaveProperty("preserve_thinking", false);
		expect(chatTemplateKwargsOf(m1)).toHaveProperty("preserve_reasoning", false);
		expect(chatTemplateKwargsOf(m2)).not.toHaveProperty("preserve_thinking");
		expect(chatTemplateKwargsOf(m2)).not.toHaveProperty("preserve_reasoning");
	});

	it("registers no compat block for a non-reasoning model, switch set either way", () => {
		const { ctx, max, img } = emptyMaps();
		const reason = new Map<string, boolean>();
		const preserve = new Map([
			["m1", false],
			["m2", true],
		]);
		const [m1, m2] = mapOpenAIModelsToPi([{ id: "m1" }, { id: "m2" }], ctx, max, img, reason, undefined, preserve);

		expect(m1.reasoning).toBe(false);
		expect(m1.compat).toBeUndefined();
		expect(m2.reasoning).toBe(false);
		expect(m2.compat).toBeUndefined();
	});

	it("never adds a reasoning budget to a mapped model", () => {
		const { ctx, max, img } = emptyMaps();
		const reason = new Map([["m1", true]]);
		const mapped = mapOpenAIModelsToPi([{ id: "m1" }, { id: "m2" }], ctx, max, img, reason);

		for (const model of mapped) {
			expect(samplingParamsOf(model)).toBeUndefined();
		}
	});

	it("tags the model name with the running state", () => {
		const { ctx, max, img, reason } = emptyMaps();
		const states = new Map([
			["ready", "ready"],
			["running", "running"],
			["starting", "starting"],
			["stopping", "stopping"],
			["weird", "weird"],
		]);
		const entries = [...states.keys()].map((id) => ({ id, name: "My Model" }));
		const mapped = mapOpenAIModelsToPi(entries, ctx, max, img, reason, states);
		const byId = Object.fromEntries(mapped.map((m) => [m.id, m.name]));
		expect(byId.ready).toBe("My Model [🟢 running]");
		expect(byId.running).toBe("My Model [🟢 running]");
		expect(byId.starting).toBe("My Model [🟡 starting]");
		expect(byId.stopping).toBe("My Model [🟠 stopping]");
		expect(byId.weird).toBe("My Model [⚪ weird]");
	});

	it("leaves the name plain when there is no running state", () => {
		const { ctx, max, img, reason } = emptyMaps();
		const [m] = mapOpenAIModelsToPi([{ id: "m1", name: "My Model" }], ctx, max, img, reason);
		expect(m.name).toBe("My Model");
	});
});

describe("registerLlamaSwapProvider", () => {
	it("sets apiKey and authHeader when the instance has an apiKey", () => {
		const pi = createMockPi();
		registerLlamaSwapProvider(pi as unknown as ExtensionAPI, createInstance({ apiKey: "secret" }), oneModel());
		const config = pi.providers.get("llama-swap") as Record<string, unknown>;
		expect(config.apiKey).toBe("secret");
		expect(config.authHeader).toBe(true);
	});

	it("uses the no-auth placeholder when there is no key and models are present", () => {
		const pi = createMockPi();
		registerLlamaSwapProvider(pi as unknown as ExtensionAPI, createInstance(), oneModel());
		const config = pi.providers.get("llama-swap") as Record<string, unknown>;
		expect(config.apiKey).toBe("local-no-auth");
		expect(config.authHeader).toBeUndefined();
	});

	it("omits apiKey entirely when there is no key and no models", () => {
		const pi = createMockPi();
		registerLlamaSwapProvider(pi as unknown as ExtensionAPI, createInstance(), []);
		const config = pi.providers.get("llama-swap") as Record<string, unknown>;
		expect(config).not.toHaveProperty("apiKey");
		expect(config).not.toHaveProperty("authHeader");
	});

	it("registers under the instance id with name, baseUrl, api, and models", () => {
		const pi = createMockPi();
		const models = oneModel();
		registerLlamaSwapProvider(pi as unknown as ExtensionAPI, createInstance(), models);

		expect(pi.registerProvider).toHaveBeenCalledWith(
			"llama-swap",
			expect.objectContaining({
				name: "Llama Swap",
				baseUrl: "http://127.0.0.1:8080/v1",
				api: "openai-completions",
				models,
			}),
		);
	});
});

describe("refreshProvider", () => {
	it("registers the provider with mapped models and persists detected caps", async () => {
		const { provider, client, config } = await loadFresh();
		client.fetchModels.mockResolvedValue([createEntry({ id: "model-1", context_length: 4096 })]);
		stubEmptyRunning();
		const pi = createMockPi();

		const result = await provider.refreshProvider(pi as unknown as ExtensionAPI, { instances: [createInstance()] });

		expect(result.baseUrl).toBe("http://127.0.0.1:8080/v1");
		expect(result.modelCount).toBe(1);
		expect(result.error).toBeUndefined();
		expect(pi.registerProvider).toHaveBeenCalledWith(
			"llama-swap",
			expect.objectContaining({
				models: expect.arrayContaining([expect.objectContaining({ id: "model-1", contextWindow: 4096 })]),
			}),
		);
		expect(config.saveModelCapabilities).toHaveBeenCalledWith("llama-swap", {
			"model-1": { contextWindow: 4096 },
		});
	});

	it("registers an unloaded vision model with image input and caches the flag", async () => {
		const { provider, client, config } = await loadFresh();
		client.fetchModels.mockResolvedValue([
			createEntry({
				id: "gemma4-26b-vision",
				context_length: 131072,
				capabilities: { function_calling: true, vision: true },
				architecture: { input_modalities: ["text", "image"] },
			}),
		]);
		stubEmptyRunning();
		const pi = createMockPi();

		await provider.refreshProvider(pi as unknown as ExtensionAPI, { instances: [createInstance()] });

		// The model is not loaded, so /props was never consulted: the /v1/models
		// flags alone must give pi input [text, image], otherwise pi-ai strips
		// every image from the request.
		expect(pi.registerProvider).toHaveBeenCalledWith(
			"llama-swap",
			expect.objectContaining({
				models: [expect.objectContaining({ id: "gemma4-26b-vision", input: ["text", "image"] })],
			}),
		);
		expect(config.saveModelCapabilities).toHaveBeenCalledWith("llama-swap", {
			"gemma4-26b-vision": { contextWindow: 131072, imageInput: true },
		});
	});

	it("keeps a text-only model text-only", async () => {
		const { provider, client } = await loadFresh();
		client.fetchModels.mockResolvedValue([
			createEntry({ id: "qwen35-9b-summar", architecture: { input_modalities: ["text"] } }),
		]);
		stubEmptyRunning();
		const pi = createMockPi();

		await provider.refreshProvider(pi as unknown as ExtensionAPI, { instances: [createInstance()] });

		expect(pi.registerProvider).toHaveBeenCalledWith(
			"llama-swap",
			expect.objectContaining({
				models: [expect.objectContaining({ id: "qwen35-9b-summar", input: ["text"] })],
			}),
		);
	});

	it("registers an empty provider and reports the error on an initial failure", async () => {
		const { provider, client } = await loadFresh();
		client.fetchModels.mockRejectedValue(new Error("boom"));
		stubEmptyRunning();
		const pi = createMockPi();

		const result = await provider.refreshProvider(
			pi as unknown as ExtensionAPI,
			{ instances: [createInstance()] },
			{ isInitial: true },
		);

		expect(result.modelCount).toBe(0);
		expect(result.error).toBe("http://127.0.0.1:8080/v1: boom");
		expect(pi.registerProvider).toHaveBeenCalledWith("llama-swap", expect.objectContaining({ models: [] }));
	});

	it("does not register the provider on a non-initial failure", async () => {
		const { provider, client } = await loadFresh();
		client.fetchModels.mockRejectedValue(new Error("boom"));
		stubEmptyRunning();
		const pi = createMockPi();

		const result = await provider.refreshProvider(pi as unknown as ExtensionAPI, { instances: [createInstance()] });

		expect(result.modelCount).toBe(0);
		expect(result.error).toBe("http://127.0.0.1:8080/v1: boom");
		expect(pi.registerProvider).not.toHaveBeenCalled();
	});

	it("aggregates per-instance results across multiple instances", async () => {
		const { provider, client } = await loadFresh();
		client.fetchModels.mockImplementation((baseUrl: string) => {
			if (baseUrl.includes(":8080")) {
				return Promise.resolve([createEntry({ id: "model-1", context_length: 4096 })]);
			}
			return Promise.reject(new Error("second instance down"));
		});
		stubEmptyRunning();
		const pi = createMockPi();
		const config: { instances: LlamaSwapInstance[] } = {
			instances: [
				createInstance({ id: "llama-swap", port: 8080 }),
				createInstance({ id: "llama-swap-2", port: 9000 }),
			],
		};

		const result = await provider.refreshProvider(pi as unknown as ExtensionAPI, config);

		expect(result.modelCount).toBe(1);
		expect(result.baseUrl).toBe("http://127.0.0.1:8080/v1, http://127.0.0.1:9000/v1");
		expect(result.error).toBe("http://127.0.0.1:9000/v1: second instance down");
		expect(result.errorsByInstance).toEqual({ "llama-swap-2": "second instance down" });
		expect(result).not.toHaveProperty("instanceId");
	});

	it("reports errorsByInstance keyed by the failing instance, and none on success", async () => {
		const { provider, client } = await loadFresh();
		client.fetchModels.mockRejectedValue(new Error("boom"));
		stubEmptyRunning();
		const pi = createMockPi();
		const config = { instances: [createInstance()] };

		const failed = await provider.refreshProvider(pi as unknown as ExtensionAPI, config);
		expect(failed.errorsByInstance).toEqual({ "llama-swap": "boom" });

		client.fetchModels.mockResolvedValue([createEntry({ id: "model-1" })]);
		const ok = await provider.refreshProvider(pi as unknown as ExtensionAPI, config);
		expect(ok.errorsByInstance).toBeUndefined();
	});

	it("re-registers the last known models tagged [⛔ down] when a later refresh fails", async () => {
		const { provider, client } = await loadFresh();
		client.fetchModels.mockResolvedValue([createEntry({ id: "model-1" })]);
		mockFetch((url) => {
			if (String(url).endsWith("/running")) {
				return jsonResponse({ running: [{ model: "model-1", state: "ready" }] });
			}
			return jsonResponse({});
		});
		const pi = createMockPi();
		const config = { instances: [createInstance()] };

		await provider.refreshProvider(pi as unknown as ExtensionAPI, config);

		client.fetchModels.mockRejectedValue(new Error("boom"));
		const failed = await provider.refreshProvider(pi as unknown as ExtensionAPI, config);

		expect(failed.modelCount).toBe(1);
		expect(pi.registerProvider).toHaveBeenLastCalledWith(
			"llama-swap",
			expect.objectContaining({
				models: [expect.objectContaining({ id: "model-1", name: "model-1 [⛔ down]" })],
			}),
		);

		// Repeated failure with the same down list: no re-registration churn.
		const registrations = () => pi.registerProvider.mock.calls.filter((c) => c[0] === "llama-swap").length;
		const before = registrations();
		await provider.refreshProvider(pi as unknown as ExtensionAPI, config);
		expect(registrations()).toBe(before);

		// Next success re-registers the fresh list; the down tag drops.
		client.fetchModels.mockResolvedValue([createEntry({ id: "model-1" })]);
		await provider.refreshProvider(pi as unknown as ExtensionAPI, config);
		expect(pi.registerProvider).toHaveBeenLastCalledWith(
			"llama-swap",
			expect.objectContaining({
				models: [expect.objectContaining({ id: "model-1", name: "model-1 [🟢 running]" })],
			}),
		);
	});

	it("reports observed running states keyed by instance id", async () => {
		const { provider, client } = await loadFresh();
		client.fetchModels.mockResolvedValue([createEntry({ id: "model-1" })]);
		mockFetch((url) => {
			if (String(url).endsWith("/running")) {
				return jsonResponse({ running: [{ model: "model-1", state: "starting" }] });
			}
			return jsonResponse({});
		});
		const pi = createMockPi();

		const result = await provider.refreshProvider(pi as unknown as ExtensionAPI, { instances: [createInstance()] });

		expect(result.runningStates).toEqual({ "llama-swap:model-1": "starting" });
	});

	it("aggregates running states across instances with prefixed keys", async () => {
		const { provider, client } = await loadFresh();
		client.fetchModels.mockImplementation(() => {
			return Promise.resolve([createEntry({ id: "model-1" })]);
		});
		mockFetch((url) => {
			const target = String(url);
			if (target.endsWith("/running")) {
				const state = target.includes(":8080") ? "ready" : "starting";
				return jsonResponse({ running: [{ model: "model-1", state }] });
			}
			return jsonResponse({});
		});
		const pi = createMockPi();
		const config: { instances: LlamaSwapInstance[] } = {
			instances: [
				createInstance({ id: "llama-swap", port: 8080 }),
				createInstance({ id: "llama-swap-2", port: 9000 }),
			],
		};

		const result = await provider.refreshProvider(pi as unknown as ExtensionAPI, config);

		expect(result.runningStates).toEqual({
			"llama-swap:model-1": "ready",
			"llama-swap-2:model-1": "starting",
		});
	});

	it("shares a single in-flight refresh across concurrent calls", async () => {
		const { provider, client } = await loadFresh();
		let resolveFetch: (v: unknown) => void = () => {};
		client.fetchModels.mockImplementation(() => new Promise((res) => (resolveFetch = res)));
		stubEmptyRunning();
		const pi = createMockPi();
		const config = { instances: [createInstance()] };

		const p1 = provider.refreshProvider(pi as unknown as ExtensionAPI, config);
		const p2 = provider.refreshProvider(pi as unknown as ExtensionAPI, config);
		await new Promise((r) => setTimeout(r, 0));

		// Both callers share one refresh: fetchModels ran once per instance.
		expect(client.fetchModels).toHaveBeenCalledTimes(1);
		resolveFetch([createEntry({ id: "model-1" })]);
		const [r1, r2] = await Promise.all([p1, p2]);
		expect(r1).toBe(r2);
	});

	it("unregisters before re-registering on a refresh after the first has settled", async () => {
		const { provider, client } = await loadFresh();
		client.fetchModels.mockResolvedValue([createEntry({ id: "model-1" })]);
		stubEmptyRunning();
		const pi = createMockPi();
		const config = { instances: [createInstance()] };

		await provider.refreshProvider(pi as unknown as ExtensionAPI, config);
		await provider.refreshProvider(pi as unknown as ExtensionAPI, config);

		expect(pi.registerProvider).toHaveBeenCalledTimes(2);
		expect(pi.unregisterProvider).toHaveBeenCalledTimes(1);
		expect(pi.unregisterProvider).toHaveBeenCalledWith("llama-swap");
		// The unregister must occur after the first register and before the second.
		const firstRegister = pi.registerProvider.mock.invocationCallOrder[0];
		const secondRegister = pi.registerProvider.mock.invocationCallOrder[1];
		const unregister = pi.unregisterProvider.mock.invocationCallOrder[0];
		expect(unregister).toBeGreaterThan(firstRegister);
		expect(unregister).toBeLessThan(secondRegister);
	});
});

// --- pi catalog refresh hook (ProviderConfig.refreshModels) -----------------

/**
 * Reads the `refreshModels` hook pi calls when it refreshes catalogs (opening
 * the `/model` picker, startup, `/models`, `pi update --models`).
 */
function refreshHook(pi: MockPi, id = "llama-swap") {
	const config = pi.providers.get(id) as {
		refreshModels?: (context: RefreshModelsContext) => Promise<ProviderModelConfig[]>;
	};
	const hook = config?.refreshModels;
	if (!hook) {
		throw new Error(`provider ${id} registered without refreshModels`);
	}
	return hook;
}

/** Builds pi's refresh context; pi passes `force` when a recent probe must not be reused. */
const refreshContext = (overrides: Partial<RefreshModelsContext> = {}): RefreshModelsContext => ({
	signal: new AbortController().signal,
	publish: async () => true,
	allowNetwork: true,
	...overrides,
});

describe("fetchInstanceModels", () => {
	it("maps the live list and running states without touching registration", async () => {
		const { provider, client } = await loadFresh();
		client.fetchModels.mockResolvedValue([createEntry({ id: "model-1", context_length: 4096 })]);
		mockFetch((url) =>
			String(url).endsWith("/running")
				? jsonResponse({ running: [{ model: "model-1", state: "ready" }] })
				: jsonResponse({}),
		);
		const pi = createMockPi();

		const result = await provider.fetchInstanceModels(createInstance());

		expect(result.models).toEqual([
			expect.objectContaining({ id: "model-1", contextWindow: 4096, name: "model-1 [🟢 running]" }),
		]);
		expect(result.runningStateByModel.get("model-1")).toBe("ready");
		// pi publishes the returned list itself, so this pass must not register.
		expect(pi.registerProvider).not.toHaveBeenCalled();
		expect(pi.unregisterProvider).not.toHaveBeenCalled();
	});
	it("warns when the /running read fails and still maps the model list", async () => {
		const { provider, client } = await loadFresh();
		client.fetchModels.mockResolvedValue([createEntry({ id: "model-1", context_length: 4096 })]);
		mockFetch((url) =>
			String(url).endsWith("/running") ? jsonResponse({ error: "boom" }, 500) : jsonResponse({}),
		);
		const warn = vi.spyOn(console, "warn").mockImplementation(() => {});

		const result = await provider.fetchInstanceModels(createInstance());

		expect(result.runningError).toContain("500");
		expect(result.models).toHaveLength(1);
		// No running state was observed, so the name carries no tag.
		expect(result.models[0].name).toBe("model-1");
		expect(warn).toHaveBeenCalledWith(expect.stringContaining("failed to read /running"));
		warn.mockRestore();
	});

	it("warns once per failure episode and re-arms after a successful read", async () => {
		const { provider, client } = await loadFresh();
		client.fetchModels.mockResolvedValue([createEntry({ id: "model-1" })]);
		const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
		const failRunning = (url: string | URL | Request): Response =>
			String(url).endsWith("/running") ? jsonResponse({ error: "boom" }, 500) : jsonResponse({});
		const okRunning = (url: string | URL | Request): Response =>
			String(url).endsWith("/running") ? jsonResponse({ running: [] }) : jsonResponse({});

		// Two failures in a row warn once.
		mockFetch(failRunning);
		await provider.fetchInstanceModels(createInstance());
		await provider.fetchInstanceModels(createInstance());
		expect(warn).toHaveBeenCalledTimes(1);

		// A successful read re-arms the warning.
		mockFetch(okRunning);
		await provider.fetchInstanceModels(createInstance());
		expect(warn).toHaveBeenCalledTimes(1);

		// The next failure warns again.
		mockFetch(failRunning);
		await provider.fetchInstanceModels(createInstance());
		expect(warn).toHaveBeenCalledTimes(2);
		warn.mockRestore();
	});

	it("emits the preserve_* keys for a reasoning model with preserveThinking false", async () => {
		const { provider, client } = await loadFresh();
		client.fetchModels.mockResolvedValue([createEntry({ id: "model-1" })]);
		stubEmptyRunning();
		const instance = createInstance({
			preserveThinking: false,
			modelCapabilities: { "model-1": { reasoning: true } },
		});

		const result = await provider.fetchInstanceModels(instance);

		expect(result.models[0].compat).toEqual({
			thinkingFormat: "chat-template",
			chatTemplateKwargs: {
				enable_thinking: { $var: "thinking.enabled" },
				reasoning_effort: { $var: "thinking.effort" },
				preserve_thinking: false,
				preserve_reasoning: false,
			},
		});
	});

	it("honors a per-model override over the instance-level setting", async () => {
		const { provider, client } = await loadFresh();
		client.fetchModels.mockResolvedValue([createEntry({ id: "model-1" }), createEntry({ id: "model-2" })]);
		stubEmptyRunning();
		const instance = createInstance({
			preserveThinking: false,
			modelCapabilities: {
				"model-1": { reasoning: true },
				"model-2": { reasoning: true },
			},
			preserveThinkingOverrides: { "model-1": true },
		});

		const result = await provider.fetchInstanceModels(instance);

		const byId = Object.fromEntries(result.models.map((m) => [m.id, m]));
		expect(chatTemplateKwargsOf(byId["model-1"])).not.toHaveProperty("preserve_thinking");
		expect(chatTemplateKwargsOf(byId["model-1"])).not.toHaveProperty("preserve_reasoning");
		expect(chatTemplateKwargsOf(byId["model-2"])).toEqual({
			enable_thinking: { $var: "thinking.enabled" },
			reasoning_effort: { $var: "thinking.effort" },
			preserve_thinking: false,
			preserve_reasoning: false,
		});
	});

	it("throws when the model probe fails, leaving the fallback to the caller", async () => {
		const { provider, client } = await loadFresh();
		client.fetchModels.mockRejectedValue(new Error("boom"));
		stubEmptyRunning();

		await expect(provider.fetchInstanceModels(createInstance())).rejects.toThrow("boom");
	});
});

describe("refreshModels hook", () => {
	it("is part of the registered provider config", () => {
		const pi = createMockPi();
		registerLlamaSwapProvider(pi as unknown as ExtensionAPI, createInstance(), oneModel());

		expect(refreshHook(pi)).toBeTypeOf("function");
	});

	it("reuses a probe that just ran instead of round-tripping again", async () => {
		const { provider, client } = await loadFresh();
		client.fetchModels.mockResolvedValue([createEntry({ id: "model-1" })]);
		stubEmptyRunning();
		const pi = createMockPi();
		await provider.refreshProvider(pi as unknown as ExtensionAPI, { instances: [createInstance()] });

		// pi refreshes catalogs right after startup and twice per picker open.
		const models = await refreshHook(pi)(refreshContext());

		expect(models.map((m) => m.id)).toEqual(["model-1"]);
		expect(client.fetchModels).toHaveBeenCalledTimes(1);
	});

	it("refetches when pi forces the refresh", async () => {
		const { provider, client } = await loadFresh();
		client.fetchModels.mockResolvedValue([createEntry({ id: "model-1" })]);
		stubEmptyRunning();
		const pi = createMockPi();
		await provider.refreshProvider(pi as unknown as ExtensionAPI, { instances: [createInstance()] });

		client.fetchModels.mockResolvedValue([createEntry({ id: "model-2" })]);
		const models = await refreshHook(pi)(refreshContext({ force: true }));

		expect(models.map((m) => m.id)).toEqual(["model-2"]);
		expect(client.fetchModels).toHaveBeenCalledTimes(2);
	});

	it("returns the freshly fetched list without re-registering the provider", async () => {
		const { provider, client } = await loadFresh();
		client.fetchModels.mockResolvedValue([createEntry({ id: "model-1" })]);
		stubEmptyRunning();
		const pi = createMockPi();
		await provider.refreshProvider(pi as unknown as ExtensionAPI, { instances: [createInstance()] });

		// A model appeared on llama-swap after boot: the picker refresh must see it.
		client.fetchModels.mockResolvedValue([createEntry({ id: "model-1" }), createEntry({ id: "model-2" })]);
		const models = await refreshHook(pi)(refreshContext({ force: true }));

		expect(models.map((m) => m.id)).toEqual(["model-1", "model-2"]);
		expect(pi.registerProvider).toHaveBeenCalledTimes(1);
		expect(pi.unregisterProvider).not.toHaveBeenCalled();
	});

	it("returns the last known list tagged down when the probe fails", async () => {
		const { provider, client } = await loadFresh();
		client.fetchModels.mockResolvedValue([createEntry({ id: "model-1" })]);
		stubEmptyRunning();
		const pi = createMockPi();
		await provider.refreshProvider(pi as unknown as ExtensionAPI, { instances: [createInstance()] });

		client.fetchModels.mockRejectedValue(new Error("boom"));
		const models = await refreshHook(pi)(refreshContext({ force: true }));

		expect(models).toEqual([expect.objectContaining({ id: "model-1", name: "model-1 [⛔ down]" })]);
		expect(pi.registerProvider).toHaveBeenCalledTimes(1);
	});

	it("throws when no probe ever succeeded, so pi reports the failure", async () => {
		const { client } = await loadFresh();
		client.fetchModels.mockRejectedValue(new Error("boom"));
		stubEmptyRunning();
		const pi = createMockPi();
		registerLlamaSwapProvider(pi as unknown as ExtensionAPI, createInstance(), []);

		await expect(refreshHook(pi)(refreshContext({ force: true }))).rejects.toThrow("boom");
	});

	it("keeps a known-empty catalog empty instead of reporting an outage", async () => {
		const { provider, client } = await loadFresh();
		// llama-swap answers with no models: that is a valid empty catalog.
		client.fetchModels.mockResolvedValue([]);
		stubEmptyRunning();
		const pi = createMockPi();
		await provider.refreshProvider(pi as unknown as ExtensionAPI, { instances: [createInstance()] });

		client.fetchModels.mockRejectedValue(new Error("boom"));
		await expect(refreshHook(pi)(refreshContext({ force: true }))).resolves.toEqual([]);
	});

	it("serves the last published list without probing when pi is offline", async () => {
		const { provider, client } = await loadFresh();
		client.fetchModels.mockResolvedValue([createEntry({ id: "model-1" })]);
		stubEmptyRunning();
		const pi = createMockPi();
		await provider.refreshProvider(pi as unknown as ExtensionAPI, { instances: [createInstance()] });

		// pi refreshes offline (cache-only restore): no probe, no down-tag.
		client.fetchModels.mockResolvedValue([createEntry({ id: "model-2" })]);
		const models = await refreshHook(pi)(refreshContext({ allowNetwork: false, force: true }));

		expect(models.map((m) => m.id)).toEqual(["model-1"]);
		expect(models.map((m) => m.name)).toEqual(["model-1"]);
		expect(client.fetchModels).toHaveBeenCalledTimes(1);
	});

	it("keeps a legitimately empty catalog empty when pi is offline", async () => {
		const { provider, client } = await loadFresh();
		client.fetchModels.mockResolvedValue([]);
		stubEmptyRunning();
		const pi = createMockPi();
		await provider.refreshProvider(pi as unknown as ExtensionAPI, { instances: [createInstance()] });

		const models = await refreshHook(pi)(refreshContext({ allowNetwork: false, force: true }));

		expect(models).toEqual([]);
		expect(client.fetchModels).toHaveBeenCalledTimes(1);
	});

	it("keeps the current registration when pi is offline and nothing is known", async () => {
		const { client } = await loadFresh();
		client.fetchModels.mockRejectedValue(new Error("boom"));
		stubEmptyRunning();
		const pi = createMockPi();
		registerLlamaSwapProvider(pi as unknown as ExtensionAPI, createInstance(), []);

		// Nothing was ever known about the instance: the hook must not probe or
		// replace the registration, so the network phase of a later refresh can run.
		await expect(refreshHook(pi)(refreshContext({ allowNetwork: false, force: true }))).resolves.toEqual([]);
		expect(client.fetchModels).not.toHaveBeenCalled();
	});

	it("persists a tag-free snapshot after a successful refresh", async () => {
		const { provider, client } = await loadFresh();
		client.fetchModels.mockResolvedValue([createEntry({ id: "model-1" })]);
		mockFetch((url) =>
			String(url).endsWith("/running")
				? jsonResponse({ running: [{ model: "model-1", state: "ready" }] })
				: jsonResponse({}),
		);
		const pi = createMockPi();
		await provider.refreshProvider(pi as unknown as ExtensionAPI, { instances: [createInstance()] });

		let persisted: any;
		const models = await refreshHook(pi)(
			refreshContext({
				force: true,
				publish: async (publication) => {
					persisted = publication.persist;
					return true;
				},
			}),
		);

		// The live list keeps the running tag; the persisted snapshot drops it.
		expect(models.map((m) => m.name)).toEqual(["model-1 [🟢 running]"]);
		expect(persisted?.models?.map((m: any) => m.name)).toEqual(["model-1"]);
		expect(persisted?.checkedAt).toBeGreaterThan(0);
		expect(persisted?.models?.[0]).toEqual(
			expect.objectContaining({
				id: "model-1",
				provider: "llama-swap",
				api: "openai-completions",
			}),
		);
	});

	it("warns but keeps the live refresh when the persist step fails", async () => {
		const { provider, client } = await loadFresh();
		client.fetchModels.mockResolvedValue([createEntry({ id: "model-1" })]);
		stubEmptyRunning();
		const pi = createMockPi();
		await provider.refreshProvider(pi as unknown as ExtensionAPI, { instances: [createInstance()] });
		const warn = vi.spyOn(console, "warn").mockImplementation(() => {});

		const models = await refreshHook(pi)(
			refreshContext({
				force: true,
				publish: async () => {
					throw new Error("store boom");
				},
			}),
		);

		expect(models.map((m) => m.id)).toEqual(["model-1"]);
		expect(warn).toHaveBeenCalledTimes(1);
		warn.mockRestore();
	});

	it("stays silent when the publish abort is a routine refresh cancellation", async () => {
		const { provider, client } = await loadFresh();
		client.fetchModels.mockResolvedValue([createEntry({ id: "model-1" })]);
		stubEmptyRunning();
		const pi = createMockPi();
		await provider.refreshProvider(pi as unknown as ExtensionAPI, { instances: [createInstance()] });
		const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
		// pi rejects the publish with an AbortError when the refresh signal
		// aborts mid-write, such as when the picker closes.
		const controller = new AbortController();
		controller.abort();

		const models = await refreshHook(pi)(
			refreshContext({
				signal: controller.signal,
				force: true,
				publish: async () => {
					throw new Error("The operation was aborted");
				},
			}),
		);

		expect(models.map((m) => m.id)).toEqual(["model-1"]);
		expect(warn).not.toHaveBeenCalled();
		warn.mockRestore();
	});
	it("applies the current maxTokensOverrides to a stale stored catalog offline", async () => {
		const { provider, client } = await loadFresh();
		client.fetchModels.mockResolvedValue([createEntry({ id: "model-1" })]);
		stubEmptyRunning();
		const pi = createMockPi();
		const instance = createInstance({
			maxTokensOverrides: { "model-1": 8192 },
		});
		await provider.refreshProvider(pi as unknown as ExtensionAPI, { instances: [instance] });

		client.fetchModels.mockClear();
		const stored = {
			models: [
				{
					id: "model-1",
					name: "model-1",
					provider: "llama-swap",
					api: "openai-completions",
					baseUrl: "http://127.0.0.1:8080/v1",
					reasoning: false,
					input: ["text"],
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
					contextWindow: 4096,
					maxTokens: 512,
				},
			],
			checkedAt: Date.now(),
		};
		const models = await refreshHook(pi)(
			refreshContext({ allowNetwork: false, force: true, stored: stored as never }),
		);

		// The stored snapshot carries 512, but the current config wins at restore.
		expect(models[0].maxTokens).toBe(8192);
		expect(client.fetchModels).not.toHaveBeenCalled();
	});

	it("offline refresh restores the persisted catalog without probing", async () => {
		const { provider, client } = await loadFresh();
		client.fetchModels.mockResolvedValue([createEntry({ id: "model-1" })]);
		stubEmptyRunning();
		const pi = createMockPi();
		await provider.refreshProvider(pi as unknown as ExtensionAPI, { instances: [createInstance()] });

		client.fetchModels.mockClear();
		const stored = {
			models: [
				{
					id: "model-9",
					name: "model-9",
					provider: "llama-swap",
					api: "openai-completions",
					baseUrl: "http://127.0.0.1:8080/v1",
					reasoning: false,
					input: ["text"],
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
					contextWindow: 4096,
					maxTokens: 1024,
				},
			],
			checkedAt: Date.now(),
		};
		const models = await refreshHook(pi)(
			refreshContext({ allowNetwork: false, force: true, stored: stored as never }),
		);

		expect(models.map((m) => m.id)).toEqual(["model-9"]);
		expect(client.fetchModels).not.toHaveBeenCalled();
	});

	it("prefers a newer in-memory probe over an older stored snapshot offline", async () => {
		const { provider, client } = await loadFresh();
		client.fetchModels.mockResolvedValue([createEntry({ id: "model-1" })]);
		mockFetch((url) =>
			String(url).endsWith("/running")
				? jsonResponse({ running: [{ model: "model-1", state: "ready" }] })
				: jsonResponse({}),
		);
		const pi = createMockPi();
		await provider.refreshProvider(pi as unknown as ExtensionAPI, { instances: [createInstance()] });

		client.fetchModels.mockClear();
		const stored = {
			models: [
				{
					id: "model-9",
					name: "model-9",
					provider: "llama-swap",
					api: "openai-completions",
					baseUrl: "http://127.0.0.1:8080/v1",
					reasoning: false,
					input: ["text"],
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
					contextWindow: 4096,
					maxTokens: 1024,
				},
			],
			// A snapshot from an earlier session: the probe above just ran.
			checkedAt: Date.now() - 60_000,
		};
		const models = await refreshHook(pi)(
			refreshContext({ allowNetwork: false, force: true, stored: stored as never }),
		);

		// The fresher list wins, live running tags included, without a new probe.
		expect(models.map((m) => m.name)).toEqual(["model-1 [🟢 running]"]);
		expect(client.fetchModels).not.toHaveBeenCalled();
	});

	it("drops a stored model that belongs to another provider", async () => {
		const { provider } = await loadFresh();
		stubEmptyRunning();
		const pi = createMockPi();
		// Nothing probed in memory, so the stored snapshot is the only source.
		provider.registerLlamaSwapProvider(pi as unknown as ExtensionAPI, createInstance(), []);
		const stored = {
			models: [
				{
					id: "foreign",
					name: "foreign",
					provider: "other-instance",
					api: "openai-completions",
					baseUrl: "http://127.0.0.1:8081/v1",
					reasoning: false,
					input: ["text"],
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
					contextWindow: 4096,
					maxTokens: 1024,
				},
				{
					id: "provider-less",
					name: "provider-less",
					api: "openai-completions",
					baseUrl: "http://127.0.0.1:8080/v1",
					reasoning: false,
					input: ["text"],
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
					contextWindow: 4096,
					maxTokens: 1024,
				},
				{
					id: "model-1",
					name: "model-1",
					provider: "llama-swap",
					api: "openai-completions",
					baseUrl: "http://127.0.0.1:8080/v1",
					reasoning: false,
					input: ["text"],
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
					contextWindow: 4096,
					maxTokens: 1024,
				},
			],
			checkedAt: Date.now(),
		};

		const models = await refreshHook(pi)(
			refreshContext({ allowNetwork: false, force: true, stored: stored as never }),
		);

		// Nothing is known in memory, so the stored list is the source. The other
		// instance's model must not land in this catalog; an entry that names no
		// provider is kept, because pi keys the store per provider.
		expect(models.map((m) => m.id)).toEqual(["provider-less", "model-1"]);
	});

	it("warns when pi refuses to store the catalog", async () => {
		const { provider, client } = await loadFresh();
		client.fetchModels.mockResolvedValue([createEntry({ id: "model-1" })]);
		stubEmptyRunning();
		const pi = createMockPi();
		await provider.refreshProvider(pi as unknown as ExtensionAPI, { instances: [createInstance()] });
		const warn = vi.spyOn(console, "warn").mockImplementation(() => {});

		const models = await refreshHook(pi)(refreshContext({ force: true, publish: async () => false }));

		expect(models.map((m) => m.id)).toEqual(["model-1"]);
		expect(warn).toHaveBeenCalledTimes(1);
		expect(String(warn.mock.calls[0][0])).toContain("did not store");
		warn.mockRestore();
	});

	it("names the persisted copy by model id when the listing carries display names", async () => {
		const { provider, client } = await loadFresh();
		client.fetchModels.mockResolvedValue([
			createEntry({ id: "model-b", name: "Second model" }),
			createEntry({ id: "model-a", name: "First model" }),
		]);
		mockFetch((url) =>
			String(url).endsWith("/running")
				? jsonResponse({
						running: [
							{ model: "model-a", state: "ready" },
							{ model: "model-b", state: "starting" },
						],
					})
				: jsonResponse({}),
		);

		const result = await provider.fetchInstanceModels(createInstance());

		// Tagged names are for the picker only; the persistable copy keeps the
		// engine's own name for each id, in listing order.
		expect(result.models.map((m) => m.name)).toEqual(["Second model [🟡 starting]", "First model [🟢 running]"]);
		expect(result.cleanModels.map((m) => [m.id, m.name])).toEqual([
			["model-b", "Second model"],
			["model-a", "First model"],
		]);
	});

	it("passes the caller's cancellation to the model fetch", async () => {
		const { provider, client } = await loadFresh();
		client.fetchModels.mockResolvedValue([createEntry({ id: "model-1" })]);
		stubEmptyRunning();
		const pi = createMockPi();
		await provider.refreshProvider(pi as unknown as ExtensionAPI, { instances: [createInstance()] });

		let seenSignal: AbortSignal | undefined;
		client.fetchModels.mockImplementation((_baseUrl: string, _apiKey?: string, signal?: AbortSignal) => {
			seenSignal = signal;
			return new Promise<never>((_resolve, reject) => {
				signal?.addEventListener("abort", () => reject(new Error("aborted")), { once: true });
			});
		});

		const controller = new AbortController();
		const pending = refreshHook(pi)(refreshContext({ signal: controller.signal, force: true }));
		await new Promise((r) => setTimeout(r, 0));
		expect(seenSignal?.aborted).toBe(false);

		// Closing the picker aborts the refresh: the cancellation propagates.
		controller.abort();
		expect(seenSignal?.aborted).toBe(true);
		await expect(pending).rejects.toThrow("aborted");

		// A cancellation is not an outage: the next refresh must not report
		// [⛔ down], whether it reuses the earlier healthy probe or fetches again.
		client.fetchModels.mockResolvedValue([createEntry({ id: "model-1" })]);
		const models = await refreshHook(pi)(refreshContext({ force: true }));
		expect(models.map((m) => m.name)).toEqual(["model-1"]);
	});
});

describe("publishedModelIds", () => {
	it("reports the ids the last successful probe published", async () => {
		const { provider, client } = await loadFresh();
		client.fetchModels.mockResolvedValue([createEntry({ id: "model-1" }), createEntry({ id: "model-2" })]);
		stubEmptyRunning();

		await provider.fetchInstanceModels(createInstance({ id: "instance-a" }));

		expect([...provider.publishedModelIds("instance-a")]).toEqual(["model-1", "model-2"]);
		expect([...provider.publishedModelIds("never-probed")]).toEqual([]);
	});
});

describe("refreshProvider scoped to one instance", () => {
	/** Two instances that differ by port, so a probed URL names the instance. */
	const twoInstances = () => ({
		instances: [createInstance({ id: "swap-a", port: 8080 }), createInstance({ id: "swap-b", port: 9000 })],
	});

	/** Port per fetchModels call, in call order: one port per probed instance. */
	const probedPorts = (calls: unknown[][]) =>
		calls.map((call) => String(call[0]).match(/:(\d+)\//)?.[1] ?? String(call[0]));

	it("probes only the named instance", async () => {
		const { provider, client } = await loadFresh();
		client.fetchModels.mockResolvedValue([createEntry({ id: "model-1" })]);
		stubEmptyRunning();
		const pi = createMockPi();

		const result = await provider.refreshProvider(pi as unknown as ExtensionAPI, twoInstances(), {
			onlyInstanceId: "swap-a",
		});

		expect(probedPorts(client.fetchModels.mock.calls)).toEqual(["8080"]);
		expect(result.modelCount).toBe(1);
		// The other provider keeps the registration it already has untouched.
		expect(pi.registerProvider.mock.calls.map((call) => call[0])).toEqual(["swap-a"]);
		expect(pi.unregisterProvider.mock.calls.map((call) => call[0])).toEqual([]);
	});

	it("reports only the probed instance, so a sibling failure stays out of the result", async () => {
		const { provider, client } = await loadFresh();
		client.fetchModels.mockImplementation(async (baseUrl: string) => {
			if (String(baseUrl).includes(":9000")) {
				throw new Error("sibling is down");
			}
			return [createEntry({ id: "model-1" })];
		});
		stubEmptyRunning();
		const pi = createMockPi();

		const result = await provider.refreshProvider(pi as unknown as ExtensionAPI, twoInstances(), {
			onlyInstanceId: "swap-a",
		});

		expect(result.error).toBeUndefined();
		expect(result.errorsByInstance).toBeUndefined();
		expect(result.runningStates).toEqual({});
	});

	it("probes nothing and reports an error for an id the config does not name", async () => {
		const { provider, client } = await loadFresh();
		client.fetchModels.mockResolvedValue([createEntry({ id: "model-1" })]);
		stubEmptyRunning();
		const pi = createMockPi();

		const result = await provider.refreshProvider(pi as unknown as ExtensionAPI, twoInstances(), {
			onlyInstanceId: "swap-c",
		});

		expect(client.fetchModels).not.toHaveBeenCalled();
		expect(pi.registerProvider).not.toHaveBeenCalled();
		expect(result.modelCount).toBe(0);
		expect(result.error).toMatch(/swap-c: not a configured instance/);
	});

	it("a scoped call joins a full pass already running", async () => {
		const { provider, client } = await loadFresh();
		let release: (entries: OpenAIModelEntry[]) => void = () => {};
		const gate = new Promise<OpenAIModelEntry[]>((res) => (release = res));
		client.fetchModels.mockImplementation(() => gate);
		stubEmptyRunning();
		const pi = createMockPi();
		const config = twoInstances();

		const full = provider.refreshProvider(pi as unknown as ExtensionAPI, config);
		const scoped = provider.refreshProvider(pi as unknown as ExtensionAPI, config, {
			onlyInstanceId: "swap-a",
		});
		await new Promise((resolve) => setTimeout(resolve, 0));

		// The full pass already probes swap-a, so the scoped call waits on it
		// instead of starting a second unregister/register pass.
		expect(client.fetchModels).toHaveBeenCalledTimes(2);
		release([createEntry({ id: "model-1" })]);

		const [fullResult, scopedResult] = await Promise.all([full, scoped]);
		expect(scopedResult).toBe(fullResult);
	});

	it("a full call does not take an in-flight pass limited to another instance", async () => {
		const { provider, client } = await loadFresh();
		let release: (entries: OpenAIModelEntry[]) => void = () => {};
		const gate = new Promise<OpenAIModelEntry[]>((res) => (release = res));
		client.fetchModels.mockImplementation(() => gate);
		stubEmptyRunning();
		const pi = createMockPi();
		const config = twoInstances();

		const scoped = provider.refreshProvider(pi as unknown as ExtensionAPI, config, {
			onlyInstanceId: "swap-a",
		});
		const full = provider.refreshProvider(pi as unknown as ExtensionAPI, config);
		await new Promise((resolve) => setTimeout(resolve, 0));

		// A pass over swap-a cannot answer a request for both providers.
		expect(probedPorts(client.fetchModels.mock.calls)).toEqual(["8080"]);
		release([createEntry({ id: "model-1" })]);
		await Promise.all([scoped, full]);

		// The full pass ran after it, over both instances.
		expect(probedPorts(client.fetchModels.mock.calls)).toEqual(["8080", "8080", "9000"]);
	});

	it("two calls for the same instance share one pass", async () => {
		const { provider, client } = await loadFresh();
		let release: (entries: OpenAIModelEntry[]) => void = () => {};
		const gate = new Promise<OpenAIModelEntry[]>((res) => (release = res));
		client.fetchModels.mockImplementation(() => gate);
		stubEmptyRunning();
		const pi = createMockPi();
		const config = twoInstances();
		const options = { onlyInstanceId: "swap-a" };

		const first = provider.refreshProvider(pi as unknown as ExtensionAPI, config, options);
		const second = provider.refreshProvider(pi as unknown as ExtensionAPI, config, options);
		await new Promise((resolve) => setTimeout(resolve, 0));
		release([createEntry({ id: "model-1" })]);
		const [a, b] = await Promise.all([first, second]);

		expect(probedPorts(client.fetchModels.mock.calls)).toEqual(["8080"]);
		expect(a).toBe(b);
	});
});
