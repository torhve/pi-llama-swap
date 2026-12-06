/**
 * Lifecycle of the model status watcher.
 *
 * One watcher runs at a time, for the llama-swap instance that owns the model
 * the user selected. Watching every configured instance would pay one SSE
 * connection each and wake a provider refresh from a provider the session
 * never uses.
 *
 * The caller states what it wants with `sync(instanceId | null)`; this module
 * decides whether that is already true and otherwise switches the stream over.
 * When a stream never opened — a vhost that blocks /api/events, a refused
 * port — the manager warns once and leaves the instance alone for the rest of
 * the session: the catalog probes carry the model tags.
 */

import type { ModelEventEntry, startStatusWatcher } from "./events.js";
import { publishedModelIds } from "./provider.js";
import type { LlamaSwapConfig } from "./types.js";

/** Connects one instance's status stream; returns its cleanup function. */
export type StatusWatcherStarter = typeof startStatusWatcher;

export interface StatusWatchManagerOptions {
	/** Effective config, or undefined when it cannot be loaded. Injected for tests. */
	loadConfig: () => Promise<LlamaSwapConfig | undefined>;
	/** Connects one instance's stream. Injected so tests watch this boundary. */
	startStatusWatcher: StatusWatcherStarter;
	/** One line per lifecycle problem. The caller adds its own prefix. */
	logger: (message: string) => void;
	/** The watched stream reported a change that qualifies for a refresh, with the instance that owns the stream. */
	onTrigger: (instanceId: string) => void;
	/** Drop a pending trigger. Runs whenever a watcher stops or switches away. */
	onCancel: () => void;
	/**
	 * One instance's stream reported unavailable: the connect attempt failed and
	 * the watcher will not retry this session. The caller decides the surface —
	 * a notify toast, a footer status, nothing. The manager warns once per
	 * instance per session and then leaves the instance alone.
	 */
	onUnavailable?: (instanceId: string, reason: string) => void;
}

export interface StatusWatchManager {
	/**
	 * Point the watcher at `instanceId`, or stop watching at all with null.
	 * Already satisfied requests are a no-op; an id absent from the config is
	 * treated as null.
	 */
	sync: (instanceId: string | null) => void;
	/** Stop the watcher and forget the requested instance. Idempotent. */
	stop: () => void;
}

/**
 * Creates the single-watcher state machine.
 * @param options - Config loader, stream starter, logger, trigger and cancel callbacks.
 * @returns The manager the session handlers drive.
 */
export function createStatusWatchManager(options: StatusWatchManagerOptions): StatusWatchManager {
	const { loadConfig, startStatusWatcher, logger, onTrigger, onCancel, onUnavailable } = options;

	/** Instance whose config lookup is in flight; a repeat request while it runs is a no-op. */
	let startingInstanceId: string | null = null;
	/** Instance with a live stream right now. */
	let activeInstanceId: string | null = null;
	let abortController: AbortController | undefined;
	let cleanup: (() => void) | undefined;
	/** Bumped on every switch; an async start only lands on its own generation. */
	let generation = 0;
	/** Instances whose stream reported unavailable; warned once, then left alone. */
	const unavailable = new Set<string>();

	const stopActive = () => {
		abortController?.abort();
		abortController = undefined;
		cleanup?.();
		cleanup = undefined;
		activeInstanceId = null;
	};

	/**
	 * True when the request needs no action: this instance is watched or its
	 * config lookup is running; nothing runs when the request is null. A start
	 * that failed leaves neither marker set, so the next request runs the start
	 * path again; an instance whose stream reported unavailable is skipped there.
	 */
	const isSatisfied = (instanceId: string | null) => {
		if (instanceId === null) {
			return activeInstanceId === null && startingInstanceId === null;
		}
		return activeInstanceId === instanceId || startingInstanceId === instanceId;
	};

	/**
	 * Builds the change callback for one instance's stream.
	 * @param instanceId - Instance this stream belongs to.
	 * @returns The callback `startStatusWatcher` reports through.
	 */
	const buildOnModelStateChanged = (instanceId: string) => (changed: ModelEventEntry[], fullSnapshot: boolean) => {
		// A full snapshot is a reconciliation or a model leaving the
		// list; the latter names no vanished id, so it always counts.
		// A diff of a llama-swap snapshot may carry models this
		// instance never published — a peer, or an idle upstream you
		// do not list — and those must not wake the picker. Nothing
		// published yet: assume any change matters.
		if (!fullSnapshot) {
			const published = publishedModelIds(instanceId);
			if (published.size > 0 && !changed.some((entry) => published.has(entry.id))) {
				return;
			}
		}
		onTrigger(instanceId);
	};

	/**
	 * Looks the instance up in the config, then connects it.
	 * @param instanceId - Instance to watch.
	 * @param ownGeneration - Generation this start belongs to.
	 */
	const startAsync = async (instanceId: string, ownGeneration: number) => {
		let config: LlamaSwapConfig | undefined;
		let loadFailure: string | undefined;
		try {
			config = await loadConfig();
		} catch (err) {
			loadFailure = err instanceof Error ? err.message : String(err);
		}
		if (ownGeneration !== generation) {
			// A newer sync owns the watcher now. Leave its state alone.
			return;
		}
		startingInstanceId = null;
		if (!config) {
			// Nothing started and nothing pending: the next session_start or
			// model_select for this instance tries again.
			logger(
				`${instanceId}: no status watcher: the config could not be loaded${
					loadFailure ? ` (${loadFailure})` : ""
				}`,
			);
			return;
		}
		const instance = config.instances.find((candidate) => candidate.id === instanceId);
		if (!instance) {
			// Not a configured instance: watch nothing until the caller asks again.
			logger(`${instanceId}: no status watcher: not a configured instance`);
			return;
		}
		if (unavailable.has(instanceId)) {
			// Warned once already this session; stay quiet.
			return;
		}
		const abort = new AbortController();
		const stopStream = startStatusWatcher(instance, {
			signal: abort.signal,
			logger: (message) => logger(`${instanceId} status stream: ${message}`),
			onModelStateChanged: buildOnModelStateChanged(instanceId),
			onUnavailable: (reason) => {
				unavailable.add(instanceId);
				logger(
					`${instanceId}: status stream unavailable (${reason}); the watcher does not retry this session. Catalog probes still update the model tags — this is harmless`,
				);
				onUnavailable?.(instanceId, reason);
				if (activeInstanceId === instanceId) {
					// The failed watcher is done: the active slot goes free.
					stopActive();
				}
			},
		});
		// Only a stream that connected may occupy the active slot.
		abortController = abort;
		cleanup = stopStream;
		activeInstanceId = instanceId;
	};

	const sync = (instanceId: string | null) => {
		if (isSatisfied(instanceId)) {
			return;
		}
		generation += 1;
		const ownGeneration = generation;
		// A switch or a stop drops the old stream and any refresh it had
		// already scheduled: the model_select pre-warm covers that moment.
		stopActive();
		onCancel();
		if (!instanceId) {
			startingInstanceId = null;
			return;
		}
		startingInstanceId = instanceId;
		void startAsync(instanceId, ownGeneration).catch((err) => {
			// A newer sync owns the watcher now; this failure is stale.
			if (ownGeneration !== generation) {
				return;
			}
			// Last resort: a starter that throws must not hold the pending slot.
			startingInstanceId = null;
			logger(`${instanceId}: no status watcher: ${err instanceof Error ? err.message : String(err)}`);
		});
	};

	const stop = () => {
		generation += 1;
		startingInstanceId = null;
		// A stop forgets the session's watching, unavailable instances included:
		// the next sync gets every instance a fresh attempt.
		unavailable.clear();
		stopActive();
		onCancel();
	};

	return { sync, stop };
}
