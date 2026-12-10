/**
 * Pi provider registration and model list refresh for llama-swap.
 * Supports one or more llama-swap instances, each registered as its own
 * pi provider id.
 */

import type { ExtensionAPI, ProviderConfig, ProviderModelConfig } from "@earendil-works/pi-coding-agent";
import { withAbortTimeout } from "./abort.js";
import { fetchModels, LlamaSwapClientError } from "./client.js";
import { DEFAULT_INSTANCE_ID, resolvePreserveThinking, saveModelCapabilities } from "./config.js";
import { buildModelLimits, resolveContextWindow, resolveMaxTokens, resolvePrefixOverride } from "./context.js";
import type { LlamaSwapConfig, LlamaSwapInstance, OpenAIModelEntry, RefreshResult } from "./types.js";
import { buildBaseUrl } from "./url.js";

/**
 * pi's refresh context, derived from the registration contract so the package
 * needs no direct dependency on pi-ai.
 */
export type RefreshModelsContext = Parameters<NonNullable<ProviderConfig["refreshModels"]>>[0];

/** /v1/models fetch cap; pi's model picker allows 15s for a whole refresh. */
const MODELS_FETCH_TIMEOUT_MS = 3_000;

/** Provider id of the first (default) instance. */
export const PROVIDER_ID = DEFAULT_INSTANCE_ID;

/**
 * Placeholder apiKey so pi lists models when llama-swap has no apiKeys.
 * OpenAI client may send `Authorization: Bearer <this>`; most open local proxies ignore it.
 */
export const NO_AUTH_API_KEY_PLACEHOLDER = "local-no-auth";

/** Provider ids successfully registered this session. */
const registeredIds = new Set<string>();

/**
 * Last successfully-registered models per instance id. On a later refresh
 * failure these are re-registered with a ` [⛔ down]` tag so the picker
 * keeps showing the instance's models instead of losing them.
 */
const lastKnownModelsByInstance = new Map<string, ProviderModelConfig[]>();

/**
 * Model ids the last successful probe published for an instance. Empty for an
 * instance never probed successfully, which tells callers they cannot judge
 * whether a change concerns this instance.
 * @param instanceId - Instance id as registered with pi.
 * @returns Read-only set of model ids.
 */
export function publishedModelIds(instanceId: string): ReadonlySet<string> {
	return new Set((lastKnownModelsByInstance.get(instanceId) ?? []).map((m) => m.id));
}

/**
 * True when this process registered `providerId` as a llama-swap instance, so
 * a caller can judge a pi provider id without reading the config file. An
 * instance later dropped from the config stays listed until the process exits:
 * a user of this predicate must still check the id against the loaded config.
 * @param providerId - Provider id a pi model names.
 * @returns Whether this extension owns that provider.
 */
export function isLlamaSwapProviderId(providerId: string): boolean {
	return registeredIds.has(providerId);
}

/**
 * Instance ids currently registered with a ` [⛔ down]` tag. While down,
 * repeated failed refreshes skip re-registering the (stable) tagged list to
 * avoid unregister/register churn on every re-probe.
 */
const downTaggedIds = new Set<string>();

/**
 * Instance ids already warned about for a /running failure this session. A
 * persistently failing /running warns once instead of on every refresh; a
 * successful read clears the id, so a later failure warns again.
 */
const runningWarnedIds = new Set<string>();

/**
 * Outcome of the last probe per instance, reused by a catalog refresh that
 * follows closely: pi refreshes catalogs right after startup and twice per
 * picker open, and re-probing then would cost a second full round trip (or a
 * second 3s timeout when the instance is down).
 */
const lastProbeByInstance = new Map<string, { at: number; models: ProviderModelConfig[] }>();

/** Window in which a catalog refresh reuses the last probe. `force` bypasses it. */
const REFRESH_REUSE_WINDOW_MS = 1_000;

/** The pi thinking levels this extension maps, "off" excluded (it omits the kwarg). */
const MAPPED_THINKING_LEVELS = ["minimal", "low", "medium", "high"] as const;

/**
 * Builds the pi thinking level → `reasoning_effort` map for one model.
 * With no effort vocabulary from the template, the default vocabulary is the
 * one this extension shipped before it read the template: `low`, `medium`,
 * `xhigh`. A vocabulary that lists the level sends it. A vocabulary that
 * omits it maps the level onto a tier it does list: `high` takes the top
 * tier, `medium` the tier below the top, `low` and `minimal` the lowest
 * tier, so pi's `medium` never sends a value a Qwen4 template does not list.
 * @param efforts - The `reasoning_effort` values the model's template lists.
 * @returns Map from pi thinking level to the effort value to send.
 */
export function buildThinkingLevelMap(efforts: string[] | undefined): Record<string, string> {
	// The default reproduces the mapping this extension shipped before it read
	// the template: low, medium, and the top tier the template calls xhigh.
	const vocabulary = efforts && efforts.length > 0 ? efforts : ["low", "medium", "xhigh"];
	const out: Record<string, string> = {};
	for (const level of MAPPED_THINKING_LEVELS) {
		let value: string | undefined;
		if (level === "high") {
			// pi's high is the template's top tier, whatever the template calls it.
			value = vocabulary.at(-1);
		} else if (level === "medium") {
			value = vocabulary.includes("medium") ? "medium" : (vocabulary.at(-2) ?? vocabulary[0]);
		} else {
			value = vocabulary.includes("low") ? "low" : vocabulary[0];
		}
		if (value !== undefined) {
			out[level] = value;
		}
	}
	return out;
}

/**
 * Maps OpenAI model entries to pi provider model definitions.
 * @param entries - Models from GET /v1/models.
 * @param contextByModel - Resolved context window per model id.
 * @param maxTokensByModel - Resolved max output tokens per model id.
 * @param imageInputByModel - Image input per model id (GET /v1/models entry flags,
 *   live GET /props of a running model, or the capabilities cache).
 * @param reasoningByModel - Models whose engine signals thinking support: the
 *   /props capability flag, a chat template that renders a think block, or a
 *   /v1/models card that declares `capabilities.reasoning` true.
 * @param runningStateByModel - llama-swap process state per model id (GET /running).
 * @param preserveThinkingByModel - Resolved preserve-thinking setting per model id
 *   (`false` = stop replaying past thinking; absent or true = today's behaviour).
 * @param reasoningEffortsByModel - The `reasoning_effort` levels each model accepts, from
 *   its chat template or its engine's model card; absent leaves the default low/medium/xhigh mapping.
 * @returns Pi-compatible model configs.
 */
export function mapOpenAIModelsToPi(
	entries: OpenAIModelEntry[],
	contextByModel: Map<string, number>,
	maxTokensByModel: Map<string, number>,
	imageInputByModel: Map<string, boolean>,
	reasoningByModel: Map<string, boolean>,
	runningStateByModel?: Map<string, string>,
	preserveThinkingByModel?: Map<string, boolean>,
	reasoningEffortsByModel?: Map<string, string[]>,
): ProviderModelConfig[] {
	return entries.map((model) => {
		const contextWindow = resolveContextWindow(model.id, contextByModel);
		const maxTokens = resolveMaxTokens(model.id, maxTokensByModel, contextWindow);
		const baseName = typeof model.name === "string" && model.name.length > 0 ? model.name : model.id;
		const runState = runningStateByModel?.get(model.id);
		// pi renders the model name in the /model picker footer and search text;
		// tagging running models so their upstream state is visible there.
		const name = runState !== undefined ? `${baseName} [${runStateTag(runState)}]` : baseName;
		const supportsReasoning = reasoningByModel.has(model.id);

		return {
			id: model.id,
			name,
			reasoning: supportsReasoning,
			input: (imageInputByModel.has(model.id) ? ["text", "image"] : ["text"]) as ("text" | "image")[],
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
			contextWindow,
			maxTokens,
			...(supportsReasoning
				? {
						// Map pi thinking levels to the chat template's reasoning_effort
						// vocabulary. llama-server renders these into the template, which
						// picks the effort tier. "off" is omitted (see thinking.enabled).
						// The vocabulary comes from the model's chat template when /props
						// named one: Qwen4 templates list low/high/xhigh and no medium,
						// so their pi levels collapse onto the tiers the template knows.
						thinkingLevelMap: buildThinkingLevelMap(reasoningEffortsByModel?.get(model.id)),
						compat: {
							thinkingFormat: "chat-template" as const,
							chatTemplateKwargs: {
								// Toggle the template's enable_thinking (defaults true, so
								// "off" must explicitly send false to stop thinking).
								enable_thinking: { $var: "thinking.enabled" as const },
								// Effort tier; resolved through thinkingLevelMap, omitted at off.
								reasoning_effort: { $var: "thinking.effort" as const },
								// Chat-template kwargs, not samplingParams: this stays inside the
								// no-sampling-overrides rule in AGENTS.md. llama.cpp Qwen templates
								// read preserve_thinking. The basalt/strata serve wrappers
								// whitelist-forward preserve_reasoning and drop the other name.
								// Engines that know neither ignore both. Gate on nothing else:
								// chat_template_caps.supports_preserve_reasoning reports true on
								// engines (inkling) whose templates read neither key.
								// Only an explicit false changes the request. Absent and true both
								// leave the template's own default, which is to replay thinking.
								...(preserveThinkingByModel?.get(model.id) === false
									? { preserve_thinking: false, preserve_reasoning: false }
									: {}),
							},
						},
					}
				: {}),
		};
	});
}

/**
 * Returns the bracketed status tag (icon + text) for a llama-swap process state
 * shown in model names.
 * @param state - Process state from GET /running ("ready", "starting", ...).
 * @returns Tag content, e.g. "🟢 running".
 */
function runStateTag(state: string): string {
	switch (state) {
		case "ready":
		case "running":
			return "🟢 running";
		case "starting":
			return "🟡 starting";
		case "stopping":
			return "🟠 stopping";
		default:
			return `⚪ ${state}`;
	}
}

/**
 * Returns copies of cached model configs with any existing trailing bracket
 * tag (e.g. ` [🟢 running]`) replaced by the down tag.
 * @param models - Last successfully-registered models for a downed instance.
 * @returns Models with names ending in ` [⛔ down]`.
 */
function downTaggedModels(models: ProviderModelConfig[]): ProviderModelConfig[] {
	return models.map((m) => ({
		...m,
		name: `${m.name.replace(/\s*\[[^\]]*\]$/, "")} [⛔ down]`,
	}));
}

/**
 * Models from pi's stored catalog that belong to this instance. A persisted
 * entry names its provider; an entry that names none is kept, because pi keys
 * the store per provider and a snapshot written by an older version may omit
 * the field.
 * @param stored - The stored snapshot pi hands to the refresh hook.
 * @param instanceId - Provider id of this instance.
 * @returns This instance's models from the snapshot.
 */
function storedModelsFor(stored: RefreshModelsContext["stored"], instanceId: string): ProviderModelConfig[] {
	const models = (stored?.models ?? []) as (ProviderModelConfig & { provider?: string })[];
	return models.filter((m) => !m.provider || m.provider === instanceId);
}

/**
 * Registers one llama-swap provider with the given models, plus a
 * `refreshModels` hook pi calls when it refreshes catalogs.
 * @param pi - Pi extension API.
 * @param instance - Connection settings for this instance.
 * @param models - Model list (may be empty).
 */
export function registerLlamaSwapProvider(
	pi: ExtensionAPI,
	instance: LlamaSwapInstance,
	models: ProviderModelConfig[],
): void {
	const baseUrl = buildBaseUrl(instance);
	const hasKey = Boolean(instance.apiKey?.trim());

	const providerConfig = {
		name: instance.name,
		baseUrl,
		api: "openai-completions" as const,
		models,
		// pi calls this when it refreshes catalogs: opening the /model picker,
		// startup, `/models`, and `pi update --models`. pi publishes whatever we
		// return, so this only fetches — registering here would rebuild providers
		// mid-refresh. A failed probe returns the last known list tagged down, so
		// the picker keeps showing this instance's models instead of losing them.
		// context.allowNetwork is honoured: pi passes allowNetwork:false for the
		// offline restore phase of a refresh, before any network phase. pi's own
		// llama.cpp extension follows the same rule. Offline this hook neither
		// probes nor registers: it serves the newest catalog this process knows,
		// so the network phase of the same refresh still runs.
		refreshModels: async (context: RefreshModelsContext): Promise<ProviderModelConfig[]> => {
			// pi refreshes catalogs at startup and every time the picker opens, so
			// reuse a probe that just ran rather than round-tripping again.
			const recent = lastProbeByInstance.get(instance.id);
			if (!context.force && recent && Date.now() - recent.at < REFRESH_REUSE_WINDOW_MS) {
				return recent.models;
			}
			if (!context.allowNetwork) {
				// Offline: do not touch the service. Serve the newest list this
				// process knows: a probe newer than pi's stored snapshot wins,
				// otherwise the stored snapshot, which carries no running tags.
				// Current max-token overrides always win, even over a snapshot
				// persisted before the config was edited.
				const stored = context.stored;
				const storedModels = storedModelsFor(stored, instance.id);
				const newest =
					recent && (!stored?.checkedAt || recent.at > stored.checkedAt)
						? recent.models
						: storedModels.length > 0
							? storedModels
							: lastKnownModelsByInstance.get(instance.id);
				return (newest ?? []).map((m) => {
					const override = resolvePrefixOverride(instance.maxTokensOverrides, m.id);
					return override !== undefined && override !== m.maxTokens ? { ...m, maxTokens: override } : m;
				});
			}
			try {
				const { models: refreshed, cleanModels } = await fetchInstanceModels(instance, {
					signal: context.signal,
				});
				downTaggedIds.delete(instance.id);
				// Persist a tag-free snapshot so a fresh or later offline session
				// keeps showing this catalog, without stale running tags.
				try {
					const published = await context.publish({
						persist: {
							models: cleanModels.map((m) => ({
								...m,
								provider: instance.id,
								baseUrl,
								api: m.api ?? ("openai-completions" as const),
							})),
							checkedAt: Date.now(),
						},
					});
					// pi answers false when a newer refresh superseded this one or the
					// call was aborted. An abort is routine (closing the picker); a
					// superseded publish leaves the store holding the older catalog.
					if (!published && !context.signal.aborted) {
						console.warn(`[llama-swap] pi did not store the model catalog for ${instance.id}`);
					}
				} catch (err) {
					// pi rejects the publish with an AbortError when the refresh signal
					// aborts mid-write (closing the picker, or a newer refresh
					// superseding this one). That is routine, not a persistence failure.
					if (!context.signal.aborted) {
						const message = err instanceof Error ? err.message : String(err);
						console.warn(`[llama-swap] failed to persist the model catalog: ${message}`);
					}
				}
				return refreshed;
			} catch (err) {
				// Closing the picker aborts the refresh. That is not evidence the
				// instance is down, so report the cancellation unchanged and cache
				// nothing: a later refresh must not inherit stale [⛔ down] tags.
				if (context.signal.aborted) {
					throw err;
				}
				const lastKnown = lastKnownModelsByInstance.get(instance.id);
				if (!lastKnown) {
					// Nothing cached to fall back on: let pi report the failure.
					throw err;
				}
				const tagged = downTaggedModels(lastKnown);
				lastProbeByInstance.set(instance.id, { at: Date.now(), models: tagged });
				return tagged;
			}
		},
		...(hasKey
			? { apiKey: instance.apiKey, authHeader: true }
			: models.length > 0
				? { apiKey: NO_AUTH_API_KEY_PLACEHOLDER }
				: {}),
	};

	pi.registerProvider(instance.id, providerConfig);
	registeredIds.add(instance.id);
}

/** Live model list of one instance, with the process states observed for it. */
export interface InstanceModelFetch {
	/** Pi-compatible model configs, status tags included. */
	models: ProviderModelConfig[];
	/** Same list with status tags stripped — the shape persisted to pi's models store. */
	cleanModels: ProviderModelConfig[];
	/** llama-swap process state per model id (from GET /running). */
	runningStateByModel: Map<string, string>;
	/** Error message when the /running read failed this pass; absent when it answered. */
	runningError?: string;
}

/**
 * Fetches and maps one instance's live model list without touching pi's
 * provider registration. Used by `refreshInstance`, which registers the
 * result, and by `ProviderConfig.refreshModels`, where pi publishes the
 * returned list itself — registering from there would rebuild providers in
 * the middle of a refresh. Caches the list as this instance's last known one
 * and persists newly discovered capabilities.
 * @param instance - Instance connection settings.
 * @param options - `signal`: caller cancellation (pi aborts a picker refresh).
 * @returns Model configs, the observed per-model process states, and any /running read failure.
 * @throws When the `/v1/models` probe fails.
 */
export async function fetchInstanceModels(
	instance: LlamaSwapInstance,
	options?: { signal?: AbortSignal },
): Promise<InstanceModelFetch> {
	const baseUrl = buildBaseUrl(instance);
	const { signal: fetchSignal, cleanup } = withAbortTimeout(options?.signal, MODELS_FETCH_TIMEOUT_MS);
	let entries: OpenAIModelEntry[];
	try {
		entries = await fetchModels(baseUrl, instance.apiKey, fetchSignal);
	} finally {
		cleanup();
	}

	// Vision comes from the /v1/models entry flags, so an unloaded vision model
	// is already image-capable here; /running + /props only add live context,
	// reasoning support, and process state for models llama-swap has loaded.
	const {
		contextByModel,
		maxTokensByModel,
		imageInputByModel,
		reasoningByModel,
		reasoningEffortsByModel,
		detectedByModel,
		runningStateByModel,
		runningError,
	} = await buildModelLimits(
		entries,
		instance,
		instance.contextOverrides,
		options?.signal,
		instance.maxTokensOverrides,
	);
	if (runningError) {
		if (!runningWarnedIds.has(instance.id)) {
			runningWarnedIds.add(instance.id);
			console.warn(
				`[llama-swap] ${instance.id}: failed to read /running: ${runningError}. Running state is unavailable until a read succeeds.`,
			);
		}
	} else if (!options?.signal?.aborted) {
		// /running answered: re-arm the warning so a later failure warns again.
		runningWarnedIds.delete(instance.id);
	}
	// Resolve the preserve-thinking setting once per instance, before mapping.
	const preserveThinkingByModel = new Map<string, boolean>();
	for (const entry of entries) {
		const resolved = resolvePreserveThinking(instance, entry.id);
		if (resolved !== undefined) {
			preserveThinkingByModel.set(entry.id, resolved);
		}
	}
	const models = mapOpenAIModelsToPi(
		entries,
		contextByModel,
		maxTokensByModel,
		imageInputByModel,
		reasoningByModel,
		runningStateByModel,
		preserveThinkingByModel,
		reasoningEffortsByModel,
	);
	// The persistable copy: the same models with the display name taken from the
	// source entry (never re-parsed from a tagged display string).
	// The persistable copy: display names taken from the /v1/models entries,
	// never re-parsed from a tagged display string. Keyed by model id, so a
	// differently ordered or extended listing cannot misname a model.
	const baseNameById = new Map<string, string>();
	for (const entry of entries) {
		if (!baseNameById.has(entry.id)) {
			const baseName = typeof entry.name === "string" && entry.name.length > 0 ? entry.name : entry.id;
			baseNameById.set(entry.id, baseName);
		}
	}
	const cleanModels = models.map((m) => ({ ...m, name: baseNameById.get(m.id) ?? m.name }));
	lastKnownModelsByInstance.set(instance.id, models);
	lastProbeByInstance.set(instance.id, { at: Date.now(), models });

	// ponyail: persist discovered capabilities so non-running models keep
	// them on the next run (e.g. thinking support before the first request).
	if (detectedByModel.size > 0) {
		try {
			await saveModelCapabilities(instance.id, Object.fromEntries(detectedByModel));
		} catch (err) {
			const message = err instanceof Error ? err.message : String(err);
			console.warn(`[llama-swap] failed to cache model capabilities: ${message}`);
		}
	}

	return { models, cleanModels, runningStateByModel, runningError };
}

/**
 * Refreshes a single llama-swap instance's provider registration.
 * @param pi - Pi extension API.
 * @param instance - Instance connection settings.
 * @param options - `isInitial`: first load; may register empty provider on failure.
 * @returns Refresh outcome for this instance.
 */
async function refreshInstance(
	pi: ExtensionAPI,
	instance: LlamaSwapInstance,
	options?: { isInitial?: boolean },
): Promise<RefreshResult> {
	const baseUrl = buildBaseUrl(instance);

	try {
		const { models, runningStateByModel } = await fetchInstanceModels(instance);

		if (registeredIds.has(instance.id)) {
			pi.unregisterProvider(instance.id);
		}
		registerLlamaSwapProvider(pi, instance, models);
		downTaggedIds.delete(instance.id);

		const runningStates: Record<string, string> = {};
		for (const [modelId, state] of runningStateByModel) {
			runningStates[`${instance.id}:${modelId}`] = state;
		}
		return { baseUrl, modelCount: models.length, instanceId: instance.id, runningStates };
	} catch (err) {
		const message =
			err instanceof LlamaSwapClientError ? err.message : err instanceof Error ? err.message : String(err);
		const lastKnown = lastKnownModelsByInstance.get(instance.id);

		if (lastKnown) {
			// Instance is down: keep its last good model list visible, tagged.
			// The tagged list is stable, so re-register only on the healthy→down
			// transition; repeated failures skip the unregister/register churn.
			const tagged = downTaggedModels(lastKnown);
			lastProbeByInstance.set(instance.id, { at: Date.now(), models: tagged });
			if (!downTaggedIds.has(instance.id)) {
				if (registeredIds.has(instance.id)) {
					pi.unregisterProvider(instance.id);
				}
				registerLlamaSwapProvider(pi, instance, tagged);
				downTaggedIds.add(instance.id);
			}
			return { baseUrl, modelCount: lastKnown.length, instanceId: instance.id, error: message };
		}

		// Nothing was ever discovered: record the empty outcome so pi's catalog
		// refresh right after a failed startup reuses it instead of paying for a
		// second fetch timeout on a dead instance.
		lastProbeByInstance.set(instance.id, { at: Date.now(), models: [] });

		if (options?.isInitial) {
			registerLlamaSwapProvider(pi, instance, []);
			return { baseUrl, modelCount: 0, instanceId: instance.id, error: message };
		}

		return { baseUrl, modelCount: 0, instanceId: instance.id, error: message };
	}
}

/** In-flight refresh so concurrent callers share one unregister/register pass. */
let inflightRefresh: Promise<RefreshResult> | undefined;
/** Instance id the in-flight pass is limited to; undefined means it probes every configured instance. */
let inflightScope: string | undefined;

/**
 * True when the running pass already probes everything this call asks for, so
 * the call can take that pass's result instead of starting one of its own.
 * @param running - Instance id the running pass is limited to, undefined for all.
 * @param wanted - Instance id this call is limited to, undefined for all.
 * @returns Whether this call may join the running pass.
 */
function isInflightCovering(running: string | undefined, wanted: string | undefined): boolean {
	if (running === undefined) {
		return true;
	}
	return wanted !== undefined && running === wanted;
}

/**
 * Refreshes llama-swap providers.
 * Probes every configured instance, or one of them when `onlyInstanceId` names it.
 * On failure of one instance, others still refresh; the returned result
 * reports per-instance errors and the total model count.
 * Concurrent calls share a single in-flight refresh so interleaved
 * unregister/register sequences cannot race. A call joins the pass already
 * running only when that pass probes everything the call asks for. A pass
 * limited to another instance is too narrow to answer it, so the call waits for
 * that pass to settle and then runs its own.
 * @param pi - Pi extension API.
 * @param config - Effective connection settings (one or more instances).
 * @param options - `isInitial`: first load; may register empty providers on failure.
 *   `onlyInstanceId`: probe this instance id only.
 * @returns Aggregate refresh outcome.
 */
export function refreshProvider(
	pi: ExtensionAPI,
	config: LlamaSwapConfig,
	options?: { isInitial?: boolean; onlyInstanceId?: string },
): Promise<RefreshResult> {
	const wanted = options?.onlyInstanceId;
	if (!inflightRefresh) {
		inflightScope = wanted;
		inflightRefresh = doRefreshProvider(pi, config, options).finally(() => {
			inflightRefresh = undefined;
			inflightScope = undefined;
		});
		return inflightRefresh;
	}
	if (isInflightCovering(inflightScope, wanted)) {
		return inflightRefresh;
	}
	// The running pass owns the register path and probes too little for this
	// call. Let it finish, then start this one: its `.finally` has already
	// cleared the in-flight slot by the time this continuation runs.
	return inflightRefresh.catch(() => undefined).then(() => refreshProvider(pi, config, options));
}

/**
 * Runs one refresh pass over the instances this call covers.
 * @param pi - Pi extension API.
 * @param config - Effective connection settings.
 * @param options - Same options the caller passed to `refreshProvider`.
 * @returns Aggregate refresh outcome for the covered instances.
 */
async function doRefreshProvider(
	pi: ExtensionAPI,
	config: LlamaSwapConfig,
	options?: { isInitial?: boolean; onlyInstanceId?: string },
): Promise<RefreshResult> {
	const wanted = options?.onlyInstanceId;
	const instances =
		wanted === undefined ? config.instances : config.instances.filter((instance) => instance.id === wanted);
	if (wanted !== undefined && instances.length === 0) {
		return { baseUrl: "", modelCount: 0, error: `${wanted}: not a configured instance` };
	}
	const results = await Promise.all(instances.map((instance) => refreshInstance(pi, instance, options)));

	const runningStates: Record<string, string> = {};
	const errorsByInstance: Record<string, string> = {};
	for (const r of results) {
		if (r.error) {
			errorsByInstance[r.instanceId ?? ""] = r.error;
		}
		Object.assign(runningStates, r.runningStates);
	}
	const error =
		Object.keys(errorsByInstance).length > 0
			? results
					.filter((r) => r.error)
					.map((r) => `${r.baseUrl}: ${r.error}`)
					.join("; ")
			: undefined;

	return {
		baseUrl: results.map((r) => r.baseUrl).join(", "),
		modelCount: results.reduce((sum, r) => sum + r.modelCount, 0),
		error,
		...(error ? { errorsByInstance } : {}),
		runningStates,
	};
}
