/**
 * Pi extension entry: llama-swap providers with dynamic model discovery.
 * Supports one or more llama-swap instances (see config.ts).
 *
 * Usage: pi -e /path/to/pi-llama-swap
 *
 * Config (optional): <agent-dir>/pi-llama-swap.json overrides defaults.
 */

import type { ExtensionAPI, ExtensionContext, ExtensionUIContext } from "@earendil-works/pi-coding-agent";

import { configPath, loadConfig, saveContextOverride } from "./lib/config.js";
import { createBatcher, startStatusWatcher } from "./lib/events.js";
import { isLlamaSwapProviderId, refreshProvider } from "./lib/provider.js";
import { createStatusWatchManager } from "./lib/status-watch.js";
import type { LlamaSwapConfig, RefreshResult } from "./lib/types.js";

/** Warns about an unloadable config file at most once per session. */
let configWarned = false;

/**
 * Loads config, reporting failures to the user (once) instead of rejecting.
 * @param ui - Optional UI context for a user-visible warning.
 * @returns Effective config, or undefined when the config file cannot be loaded.
 */
async function loadConfigSafe(
	ui: Pick<ExtensionUIContext, "notify"> | undefined,
): Promise<LlamaSwapConfig | undefined> {
	try {
		return await loadConfig();
	} catch (err) {
		const message = err instanceof Error ? err.message : String(err);
		console.warn(`[llama-swap] failed to load config: ${message}`);
		if (!configWarned) {
			configWarned = true;
			ui?.notify(`[llama-swap] config at ${configPath()} could not be loaded: ${message}`, "warning");
		}
		return undefined;
	}
}

/**
 * Resolves a pi provider id to the llama-swap instance id it names: pi's
 * provider id is the instance id, so this needs no config read.
 * @param provider - Provider id of the selected model, if one is selected.
 * @returns The instance id, or null when the model is not ours to watch.
 */
function instanceIdOfProvider(provider: string | undefined): string | null {
	return provider && isLlamaSwapProviderId(provider) ? provider : null;
}

/**
 * Compares per-instance errors against the last observed set and dedupes user
 * notifications: a new/changed error warns once, repeated identical errors stay
 * silent, and an instance that recovered gets one info notice.
 * A refresh limited to one instance says nothing about the others, so
 * `probedIds` decides which records this pass may clear. An instance it did not
 * probe keeps its recorded error: a later pass that still finds it down then
 * stays silent instead of warning about the same outage a second time.
 * @param ui - UI context to notify, or undefined to only update state.
 * @param refresh - Aggregate refresh result (errorsByInstance).
 * @param probedIds - Instance ids this pass actually probed.
 * @param knownIds - Instance ids still in the config; an id outside it is forgotten.
 * @param last - Last observed per-instance errors (replaced in place).
 */
function applyRefreshErrors(
	ui: Pick<ExtensionUIContext, "notify"> | undefined,
	refresh: RefreshResult,
	probedIds: Set<string>,
	knownIds: Set<string>,
	last: Map<string, string>,
): void {
	const errors = refresh.errorsByInstance ?? {};
	for (const [id, err] of Object.entries(errors)) {
		if (last.get(id) !== err) {
			ui?.notify(`[llama-swap] ${id} down: ${err}`, "warning");
			last.set(id, err);
		}
	}
	for (const id of [...last.keys()]) {
		if (errors[id] !== undefined || !probedIds.has(id)) {
			// Still down, or a provider this pass left alone: keep the record.
			continue;
		}
		last.delete(id);
		if (knownIds.has(id)) {
			ui?.notify(`[llama-swap] ${id} is back up`, "info");
		}
	}
}

/**
 * Pi extension factory (async for model discovery before startup).
 * @param pi - Extension API instance.
 */
export default async function llamaSwapExtension(pi: ExtensionAPI): Promise<void> {
	const initialConfig = await loadConfig();
	const result = await refreshProvider(pi, initialConfig, { isInitial: true });
	/** Provider id → model id whose status tag has settled on a stable state. */
	const settledModelByProvider = new Map<string, string>();
	/** Last per-instance refresh errors; seeded so a boot failure only shows via the [down] tag. */
	const lastErrorByInstance = new Map<string, string>(Object.entries(result.errorsByInstance ?? {}));

	if (result.error) {
		console.warn(`[llama-swap] ${result.error}`);
	}

	// Model status tags driven by llama-swap's /api/events stream: a state
	// change re-registers the providers, so the picker tags an upstream as
	// starting/ready without waiting for the next response. One watcher runs,
	// for the instance that owns the selected model: a multi-instance config
	// pays one SSE connection, and an idle instance — live or dead — stays
	// quiet. One shared debounce turns a burst of reports into a single
	// refresh, and a change to a model this instance never published does not
	// trigger one at all.
	const STATUS_DEBOUNCE_MS = 300;

	/** Instance the pending status refresh belongs to; the stream that scheduled it sets this. */
	let pendingStatusInstanceId: string | undefined;

	/**
	 * Re-probes one instance after that instance's status stream reported a change.
	 * Scoped to the reporting instance: a provider this session does not use keeps
	 * the tags from its last catalog probe — opening the picker, a provider switch,
	 * or `/llama-swap-refresh`.
	 * @param instanceId - Instance whose stream reported the change.
	 */
	const runStatusRefresh = (instanceId: string) => {
		void (async () => {
			const refreshConfig = await loadConfigSafe(undefined);
			if (!refreshConfig) return;
			const refresh = await refreshProvider(pi, refreshConfig, { onlyInstanceId: instanceId });
			// Only the probed instance counts as a recovery candidate in this pass. An
			// instance it skipped keeps its recorded error, so a later pass that still
			// finds that one down does not warn about the same outage twice.
			applyRefreshErrors(
				undefined,
				refresh,
				new Set([instanceId]),
				new Set(refreshConfig.instances.map((i) => i.id)),
				lastErrorByInstance,
			);
		})().catch((err) => {
			console.warn(
				`[llama-swap] status-triggered refresh failed: ${err instanceof Error ? err.message : String(err)}`,
			);
		});
	};

	// One refresh per burst: a stream that reports twice inside the window refreshes once.
	// Only one watcher runs at a time, so the pending id cannot mix two instances, and a
	// stream switch or stop cancels the pending window along with that id.
	const statusRefreshes = createBatcher(STATUS_DEBOUNCE_MS, () => {
		if (pendingStatusInstanceId !== undefined) {
			runStatusRefresh(pendingStatusInstanceId);
		}
	});

	// The status-stream watcher may report unavailable long after this extension
	// loaded. It needs a live session context to toast through; capture it from
	// the first event that runs, and let the capture go stale on shutdown.
	let liveCtx: ExtensionContext | undefined;

	// One status stream, pointed at the instance that owns the selected model.
	// The manager stops the previous watcher before it looks the next instance
	// up, so a quick model switch cannot leave two streams running.
	const statusWatch = createStatusWatchManager({
		loadConfig: () => loadConfigSafe(undefined),
		startStatusWatcher,
		logger: (message) => console.warn(`[llama-swap] ${message}`),
		onTrigger: (instanceId) => {
			pendingStatusInstanceId = instanceId;
			statusRefreshes.schedule();
		},
		onCancel: () => {
			pendingStatusInstanceId = undefined;
			statusRefreshes.cancel();
		},
		onUnavailable: (instanceId, reason) => {
			// The manager already logged the line to stderr. Also toast it, so a
			// TUI user who never reads stderr sees it once. A captured ctx becomes
			// a throwing object once pi replaces or closes the session: never let
			// the toast crash a session.
			try {
				if (liveCtx?.hasUI) {
					liveCtx.ui.notify(
						`[llama-swap] ${instanceId}: status stream unavailable (${reason}); live model tags are off this session, catalog probes still update the tags — this is harmless`,
						"warning",
					);
				}
			} catch {
				/* ctx is stale; the stderr line is the record */
			}
		},
	});

	// Watching is interactive-only: in print/json/list-models modes the process
	// must not hold an SSE connection, and the picker does not exist to tag.
	pi.on("session_start", (_event, ctx) => {
		liveCtx = ctx;
		if (ctx.mode !== "tui") return;
		// No model selected, or a model of another provider: watch nothing.
		statusWatch.sync(instanceIdOfProvider(ctx.model?.provider));
	});

	pi.on("session_shutdown", () => {
		statusWatch.stop();
		liveCtx = undefined;
	});

	// A llama-swap upstream is started by the first provider request. Refresh
	// once its response headers arrive so `/running` exposes the proxy and we
	// can read the actual llama-server `/props` n_ctx for subsequent requests.
	// llama-swap may flip `/running` to "ready" slightly after the first
	// response arrives, so a refresh that still sees "starting" re-checks on
	// the next response until the tag catches up (see settled latch below).
	pi.on("after_provider_response", async (_event, ctx) => {
		const model = ctx.model;
		if (!model) {
			return;
		}
		const config = await loadConfigSafe(ctx.ui);
		if (!config) {
			return;
		}
		const instance = config.instances.find((inst) => inst.id === model.provider);
		if (!instance || model.id === settledModelByProvider.get(model.provider)) {
			return;
		}

		// Scoped to the instance behind the response. This pass exists to settle this
		// model's tag, and it repeats until the tag is stable, so probing providers
		// this session is not using here would pay for them on every response.
		const refresh = await refreshProvider(pi, config, { onlyInstanceId: instance.id });
		applyRefreshErrors(
			ctx.ui,
			refresh,
			new Set([instance.id]),
			new Set(config.instances.map((i) => i.id)),
			lastErrorByInstance,
		);
		// Settle by own instance only: a sibling instance's failure must not
		// keep re-probing. Fallback to the aggregate error for results that
		// carry no per-instance data.
		const ownError = refresh.errorsByInstance ? refresh.errorsByInstance[model.provider] : refresh.error;
		if (ownError) {
			return;
		}
		// Settle only once the model's process state is stable. A transient
		// state (starting/stopping) keeps re-checking on the next response so
		// the `[starting]` tag does not stick once the upstream is ready.
		const state = refresh.runningStates?.[`${model.provider}:${model.id}`];
		if (state !== "starting" && state !== "stopping") {
			settledModelByProvider.set(model.provider, model.id);
		}
	});

	// Pre-warm on model switch: re-probe running models so capability flags
	// (reasoning, vision, context) are fresh for models with cached capabilities
	// from a prior session. A never-run model's upstream isn't started yet, so
	// the post-response refresh still does the real work for that case.
	// Same-provider switches and the cooldown keep cycling from hammering the proxy.
	const PRE_WARM_COOLDOWN_MS = 30_000;
	let lastPreWarmAt = 0;
	pi.on("model_select", (event, ctx) => {
		const model = event.model;
		// One guard covers both paths below: a same-provider switch changes
		// nothing for the watcher and nothing for the pre-warm. Both run ahead
		// of the cooldown, which gates the pre-warm refresh only.
		if (model.provider === event.previousModel?.provider) {
			return;
		}
		// Watching stays interactive-only, so a print or rpc session never holds
		// an SSE connection; the HTTP pre-warm probe still runs in every mode.
		if (ctx.mode === "tui") {
			statusWatch.sync(instanceIdOfProvider(model.provider));
		}
		const now = Date.now();
		if (now - lastPreWarmAt < PRE_WARM_COOLDOWN_MS) {
			return;
		}
		lastPreWarmAt = now;
		void (async () => {
			const config = await loadConfigSafe(ctx.ui);
			if (!config?.instances.some((inst) => inst.id === model.provider)) {
				return;
			}
			const refresh = await refreshProvider(pi, config);
			// A full pass: every configured instance was probed, so this result may
			// declare any of them recovered.
			const allIds = new Set(config.instances.map((i) => i.id));
			applyRefreshErrors(ctx.ui, refresh, allIds, allIds, lastErrorByInstance);
		})().catch((err) => {
			console.warn(
				`[llama-swap] model_select refresh failed: ${err instanceof Error ? err.message : String(err)}`,
			);
		});
	});

	pi.registerCommand("llama-swap-refresh", {
		description: "Re-probe running llama-swap models and re-register capability flags (reasoning/vision/context)",
		handler: async (_args, ctx) => {
			try {
				const config = await loadConfigSafe(ctx.ui);
				if (!config) {
					return;
				}
				const refresh = await refreshProvider(pi, config);
				// Manual command: the status line below is the reply, so only update state.
				// A full pass: every configured instance was probed.
				const allIds = new Set(config.instances.map((i) => i.id));
				applyRefreshErrors(undefined, refresh, allIds, allIds, lastErrorByInstance);
				ctx.ui.notify(
					refresh.error
						? `[llama-swap] refresh finished with errors: ${refresh.error}`
						: `[llama-swap] refreshed ${refresh.modelCount} models`,
					refresh.error ? "warning" : "info",
				);
			} catch (err) {
				ctx.ui.notify(
					`[llama-swap] refresh failed: ${err instanceof Error ? err.message : String(err)}`,
					"error",
				);
			}
		},
	});

	pi.registerCommand("llama-swap-set-context-length", {
		description: "Set or clear context window override for the current model",
		handler: async (args, ctx) => {
			const model = ctx.model;
			if (!model) {
				ctx.ui.notify("No model selected. Use /model first.", "warning");
				return;
			}
			const config = await loadConfigSafe(ctx.ui);
			if (!config) {
				return;
			}
			const instance = config.instances.find((inst) => inst.id === model.provider);
			if (!instance) {
				ctx.ui.notify("No llama-swap model selected. Use /model first.", "warning");
				return;
			}

			const trimmed = args.trim();

			if (trimmed === "auto") {
				const ok = await ctx.ui.confirm(
					"Clear context override",
					`Clear context override for "${model.id}" (${instance.name})?`,
				);
				if (!ok) return;

				await saveContextOverride(instance.id, model.id, undefined);
				// ponyail: reload config + refresh to pick up removed override
				const config2 = await loadConfigSafe(ctx.ui);
				if (config2) {
					await refreshProvider(pi, config2);
				}
				ctx.ui.notify(`Context override removed for ${model.id}. Now auto-detected.`);
				return;
			}

			const ctxSize = Number(trimmed);
			if (!Number.isInteger(ctxSize) || ctxSize < 1) {
				ctx.ui.notify(
					'Invalid context size. Use a positive integer or "auto".\nExample: /llama-swap-set-context-length 32768',
					"error",
				);
				return;
			}

			const ok = await ctx.ui.confirm(
				"Set context override",
				`Set context window to ${ctxSize} for "${model.id}" (${instance.name})?`,
			);
			if (!ok) return;

			await saveContextOverride(instance.id, model.id, ctxSize);
			// ponyail: reload config + refresh to pick up new override
			const config2 = await loadConfigSafe(ctx.ui);
			if (config2) {
				await refreshProvider(pi, config2);
			}
			ctx.ui.notify(`Context window for ${model.id} set to ${ctxSize}.`);
		},
	});
}
