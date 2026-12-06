/**
 * SSE client for llama-swap's /api/events stream.
 *
 * The stream is served by llama-swap itself, so it works the same for every
 * backend (basalt, llamacpp, strata): it reports model process states and,
 * only when the upstream health-check reports it, loading progress. A custom
 * backend that never reports progress still gets state transitions — that is
 * all the model tags need.
 *
 * The watcher makes one connect attempt per session and retries only a stream
 * that opened before. The cleanup function stops everything: it aborts the
 * in-flight request, the read loop, and any pending retry, so it needs no
 * caller signal.
 */

import type { LlamaSwapInstance } from "./types.js";
import { buildManagementBaseUrl } from "./url.js";

/** Minimum quiet period between a stream event and the refresh it triggers. */
const QUIET_PERIOD_MS = 300;
/** First retry delay after a dropped stream. */
const RETRY_BASE_DELAY_MS = 2_000;
/** Longest retry delay for a stream that keeps dropping. */
const RETRY_MAX_DELAY_MS = 60_000;
/** A retry delay is varied by up to this fraction either way, so several
 *  instances do not reconnect in step. */
const RETRY_JITTER_RATIO = 0.25;
/** How often a persistently failing stream is logged. */
const LOG_INTERVAL_MS = 60_000;

/** One model's state as seen on the /api/events stream. */
export interface ModelEventEntry {
	/** Model id as llama-swap names it. */
	id: string;
	/** Process state, e.g. "starting", "ready", "stopping", "stopped". */
	state: string;
}

export interface StatusWatcherOptions {
	/**
	 * Called with the models whose state appeared or changed since the previous
	 * call. `fullSnapshot` says the list is the whole snapshot rather than a
	 * diff: the first call after a (re)connect, and a call where a previously
	 * reported model left the snapshot. A caller that filters by its own model
	 * ids must not filter a full snapshot, because a removal carries no id of
	 * the model that vanished.
	 */
	onModelStateChanged(changed: ModelEventEntry[], fullSnapshot: boolean): void;
	/** Optional logger; receives one line per failure, rate-limited to once per LOG_INTERVAL_MS. */
	logger?: (message: string) => void;
	/**
	 * The stream never opened and the watcher gave up on it for this session.
	 * Fires at most once, with the reason. The catalog probes carry the model
	 * tags on from here; the caller decides what the user sees.
	 */
	onUnavailable?: (reason: string) => void;
	/** Aborts the stream (e.g. session shutdown). */
	signal?: AbortSignal;
}

/**
 * Parses one SSE frame. llama-swap sends frames of the form
 * `event:message\ndata:{"type":"modelStatus","data":"[...]"}` — the `data`
 * field is the payload JSON as a string. Frames of any other type and
 * malformed frames are skipped.
 * @param frame - One complete SSE frame (text between blank lines).
 * @returns The parsed envelope, or undefined when the frame is not a modelStatus payload.
 */
export function parseFrame(frame: string): { type: string; payload: unknown } | undefined {
	const dataLines = frame
		.split(/\r?\n/)
		.filter((line) => line.startsWith("data:"))
		.map((line) => line.slice("data:".length).replace(/^ /, ""));
	if (dataLines.length === 0) {
		return undefined;
	}
	try {
		const envelope = JSON.parse(dataLines.join("\n"));
		if (!envelope || typeof envelope.type !== "string" || typeof envelope.data !== "string") {
			return undefined;
		}
		return { type: envelope.type, payload: JSON.parse(envelope.data) };
	} catch {
		return undefined;
	}
}

/**
 * Extracts model state entries from a modelStatus payload. Anything that is
 * not a list of entries with a string id and state is dropped.
 * @param payload - Parsed modelStatus payload.
 * @returns Model state entries, or an empty list when nothing is usable.
 */
export function parseStatusSnapshot(payload: unknown): ModelEventEntry[] {
	if (!Array.isArray(payload)) {
		return [];
	}
	const entries: ModelEventEntry[] = [];
	for (const item of payload) {
		if (!item || typeof item !== "object") {
			continue;
		}
		const record = item as Record<string, unknown>;
		if (typeof record.id === "string" && typeof record.state === "string" && record.state !== "") {
			entries.push({ id: record.id, state: record.state });
		}
	}
	return entries;
}
/**
 * Coalesces repeated requests into one callback per quiet period. A call inside
 * an open window is folded into that window instead of restarting it, so the
 * callback cannot be postponed forever by a busy stream.
 * @param delayMs - Quiet period to wait before the callback runs.
 * @param onBatch - Runs once per window, at most.
 * @returns `schedule` opens or joins a window; `cancel` drops a pending window.
 */
export function createBatcher(delayMs: number, onBatch: () => void): { schedule(): void; cancel(): void } {
	let timer: ReturnType<typeof setTimeout> | undefined;
	return {
		schedule() {
			if (timer !== undefined) {
				return;
			}
			timer = setTimeout(() => {
				timer = undefined;
				onBatch();
			}, delayMs);
		},
		cancel() {
			if (timer !== undefined) {
				clearTimeout(timer);
				timer = undefined;
			}
		},
	};
}

/**
 * Connects to one instance's /api/events stream and fires the change callback
 * with the models whose state changed. Every (re)connect treats its first
 * snapshot as new — the whole snapshot is reported once — because stale live
 * tags are worse than one redundant refresh. Changes are coalesced (300 ms
 * quiet period). The first connect attempt gets one try: when the stream never
 * opens, the watcher reports through `onUnavailable` and stops, because the
 * catalog probes carry the model tags anyway. A stream that opened and later
 * dropped reconnects after a capped exponential backoff with jitter; a clean
 * end of stream counts as a drop.
 *
 * @param instance - The llama-swap instance to watch.
 * @param options - Change callback, logger, unavailable report, optional abort
 *   signal.
 * @returns A cleanup function that stops the stream, its retry loop, and any
 *   pending callback. It is idempotent.
 */
export function startStatusWatcher(instance: LlamaSwapInstance, options: StatusWatcherOptions): () => void {
	const { onModelStateChanged, logger, onUnavailable, signal } = options;
	const managementBase = buildManagementBaseUrl(instance);
	let closed = false;
	let retryTimer: ReturnType<typeof setTimeout> | undefined;
	let pending: ModelEventEntry[] | undefined;
	/** State per model id as of the last reported snapshot; cleared on (re)connect. */
	const lastStates = new Map<string, string>();
	let failures = 0;
	let lastLoggedAt = 0;
	/** True once a connection opened; only a later drop may then retry. */
	let everConnected = false;

	// A signal that is already aborted has nothing to watch.
	if (signal?.aborted) {
		return () => {};
	}

	const abort = new AbortController();

	const log = (message: string) => {
		if (!logger) {
			return;
		}
		const now = Date.now();
		if (now - lastLoggedAt < LOG_INTERVAL_MS) {
			return;
		}
		lastLoggedAt = now;
		logger(message);
	};

	/** Next retry delay: doubling from the base, capped, then jittered. */
	const nextRetryDelay = () => {
		const capped = Math.min(RETRY_BASE_DELAY_MS * 2 ** failures, RETRY_MAX_DELAY_MS);
		failures += 1;
		const jitter = capped * RETRY_JITTER_RATIO * (Math.random() * 2 - 1);
		return Math.round(capped + jitter);
	};

	/** Waits out the retry delay, ending early when the watcher stops. */
	const waitForRetry = (delayMs: number) =>
		new Promise<void>((resolve) => {
			function release() {
				abort.signal.removeEventListener("abort", release);
				if (retryTimer !== undefined) {
					clearTimeout(retryTimer);
					retryTimer = undefined;
				}
				resolve();
			}
			retryTimer = setTimeout(() => {
				retryTimer = undefined;
				abort.signal.removeEventListener("abort", release);
				resolve();
			}, delayMs);
			abort.signal.addEventListener("abort", release);
		});

	interface Diff {
		/** Entries that appeared or changed state. */
		changed: ModelEventEntry[];
		/** True when a previously reported model left the snapshot. */
		removal: boolean;
	}

	/**
	 * Compares a snapshot against the last reported one.
	 * @returns The entries that appeared or changed state, plus whether a model
	 *   previously reported is now gone. A removal carries no id of the model
	 *   that vanished, so callers must treat it as significant on its own.
	 */
	const diffSnapshot = (snapshot: ModelEventEntry[]): Diff => {
		const changed: ModelEventEntry[] = [];
		const seen = new Set<string>();
		for (const entry of snapshot) {
			seen.add(entry.id);
			if (lastStates.get(entry.id) !== entry.state) {
				changed.push(entry);
			}
		}
		let removal = false;
		for (const id of lastStates.keys()) {
			if (!seen.has(id)) {
				removal = true;
				break;
			}
		}
		return { changed, removal };
	};

	// Reports one coalesced snapshot.
	const fire = () => {
		const snapshot = pending;
		pending = undefined;
		if (closed || !snapshot) {
			return;
		}
		// lastStates is empty only right after a (re)connect: this snapshot is
		// the reconciliation, and everything in it counts as new.
		const reconciliation = lastStates.size === 0;
		const { changed, removal } = diffSnapshot(snapshot);
		if (changed.length === 0 && !removal) {
			return;
		}
		lastStates.clear();
		for (const entry of snapshot) {
			lastStates.set(entry.id, entry.state);
		}
		const fullSnapshot = reconciliation || removal;
		onModelStateChanged(fullSnapshot ? snapshot : changed, fullSnapshot);
	};

	const reporter = createBatcher(QUIET_PERIOD_MS, fire);

	const stop = () => {
		if (closed) {
			return;
		}
		closed = true;
		if (retryTimer !== undefined) {
			clearTimeout(retryTimer);
			retryTimer = undefined;
		}
		reporter.cancel();
		pending = undefined;
		signal?.removeEventListener("abort", onCallerAbort);
		abort.abort();
	};

	function onCallerAbort() {
		stop();
	}
	signal?.addEventListener("abort", onCallerAbort, { once: true });

	// Keeps the latest snapshot and reports it once the stream goes quiet for
	// the window. The window does not restart on a later frame, so a stream that
	// keeps reporting — loading progress during a long load — cannot postpone
	// the report forever.
	const coalesce = (snapshot: ModelEventEntry[]) => {
		pending = snapshot;
		reporter.schedule();
	};

	/**
	 * Reads one connection to the end.
	 * @returns How long the stream stayed open, in ms (0 when it never connected).
	 */
	const connectOnce = async (): Promise<number> => {
		// A (re)connect reports its first snapshot in full: it re-reconciles
		// against the currently published state, not the previous connection's.
		lastStates.clear();
		pending = undefined;
		const headers: Record<string, string> = { Accept: "text/event-stream" };
		if (instance.apiKey) {
			headers.Authorization = `Bearer ${instance.apiKey}`;
		}
		const response = await fetch(`${managementBase}/api/events`, {
			signal: abort.signal,
			headers,
		});
		if (!response.ok) {
			throw new Error(`GET /api/events failed: HTTP ${response.status}`);
		}
		if (!response.body) {
			throw new Error("GET /api/events returned no body");
		}
		// The stream opened: a later end of stream is a drop, not a failed
		// first attempt, and may retry.
		everConnected = true;
		const reader = response.body.getReader();
		const decoder = new TextDecoder();
		let buffer = "";
		const connectedAt = Date.now();
		try {
			for (;;) {
				const { done, value } = await reader.read();
				if (done) {
					break;
				}
				buffer += decoder.decode(value, { stream: true });
				let splitAt = buffer.indexOf("\n\n");
				while (splitAt !== -1) {
					const frame = buffer.slice(0, splitAt);
					buffer = buffer.slice(splitAt + 2);
					const parsed = parseFrame(frame);
					if (parsed?.type === "modelStatus") {
						const entries = parseStatusSnapshot(parsed.payload);
						if (entries.length > 0) {
							coalesce(entries);
						}
					}
					splitAt = buffer.indexOf("\n\n");
				}
			}
		} finally {
			// Releasing the body matters after an abort, which leaves it unread.
			void reader.cancel().catch(() => {});
		}
		return Date.now() - connectedAt;
	};

	const run = async () => {
		while (!closed) {
			let openMs = 0;
			try {
				openMs = await connectOnce();
			} catch (err) {
				if (closed || abort.signal.aborted) {
					return;
				}
				const message = err instanceof Error ? err.message : String(err);
				if (!everConnected) {
					// One connect attempt per session: a stream that never
					// opened is unavailable, not broken. Stop first, then
					// report; the catalog probes carry the tags.
					stop();
					onUnavailable?.(message);
					return;
				}
				log(`status stream disconnected (${message}); retrying`);
			}
			if (closed || abort.signal.aborted) {
				return;
			}
			// A stream that stayed open gets the short delay back; one that
			// dropped at once keeps backing off.
			if (openMs >= RETRY_BASE_DELAY_MS) {
				failures = 0;
			}
			await waitForRetry(nextRetryDelay());
		}
	};
	void run();

	return stop;
}
