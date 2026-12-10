/**
 * Resolve per-model context windows from llama-swap HTTP APIs only.
 */

import { withAbortTimeout } from "./abort.js";
import { LlamaSwapClientError } from "./client.js";
import type { DetectedEngine, LlamaSwapInstance, ModelCapabilities, OpenAIModelEntry } from "./types.js";
import { buildManagementBaseUrl } from "./url.js";

/** Default context when llama-swap APIs do not report one (256K). */
export const DEFAULT_CONTEXT_WINDOW = 262_144;

const REQUEST_TIMEOUT_MS = 5_000;

/** Running process entry from GET /running. */
interface RunningProcess {
	model: string;
	cmd?: string;
	proxy?: string;
	state?: string;
}

/** Response shape from GET /running. */
interface RunningResponse {
	running?: RunningProcess[];
}

/** Chat template capabilities from /props. */
interface ChatTemplateCaps {
	supports_preserve_reasoning?: boolean;
	[key: string]: unknown;
}

/** llama-server /props response (subset). */
interface LlamaServerProps {
	/** The engine's own build string, as llama.cpp and Strata write it. */
	build_info?: unknown;
	/** Present when llama-swap refused to answer for this model. */
	error?: unknown;
	default_generation_settings?: {
		n_ctx?: number;
	};
	chat_template_caps?: ChatTemplateCaps;
	chat_template?: string;
	capabilities?: unknown;
	modalities?: unknown;
	input?: unknown;
	vision?: unknown;
	supports_vision?: unknown;
	supports_images?: unknown;
	/** Basalt-specific props block. Absent on llama.cpp and on llama-swap's own props. */
	basalt?: {
		version?: unknown;
		capabilities?: unknown;
	};
}

/**
 * Coerces a value to a positive integer context size, or undefined if invalid.
 * @param value - Raw value from JSON.
 * @returns Valid context window or undefined.
 */
function toPositiveInt(value: unknown): number | undefined {
	if (typeof value === "number" && Number.isInteger(value) && value > 0) {
		return value;
	}
	if (typeof value === "string" && /^\d+$/.test(value)) {
		const n = Number(value);
		return n > 0 ? n : undefined;
	}
	return undefined;
}

/**
 * Resolves the max output-token override for a model id from a prefix map.
 * Keys are matched as prefixes (a model id matches any key it starts with);
 * the longest matching key wins, so `llama-3` beats `llama` for `llama-3-8b`.
 * @param overrides - Prefix map from the instance config.
 * @param modelId - Model id to resolve.
 * @returns The override in tokens, or undefined when nothing matches.
 */
export function resolvePrefixOverride(
	overrides: Record<string, number> | undefined,
	modelId: string,
): number | undefined {
	if (!overrides) {
		return undefined;
	}
	let best: number | undefined;
	let bestLength = 0;
	for (const [key, value] of Object.entries(overrides)) {
		if (key && modelId.startsWith(key) && key.length > bestLength) {
			best = value;
			bestLength = key.length;
		}
	}
	return best;
}

/**
 * Template markers that show a chat template renders a reasoning block.
 * Engines that are not llama.cpp answer /props without `chat_template_caps`, so
 * the template text is the only reasoning signal they give.
 */
const REASONING_TEMPLATE_MARKERS: RegExp[] = [
	/\benable_thinking\b/,
	/\bpreserve_thinking\b/,
	/\breasoning_content\b/,
	/\breasoning_effort\b/,
	/<\s*think(?:ing)?\s*>/,
	/<\|thinking\|>/,
];

/**
 * Returns whether chat template text renders a reasoning block.
 * @param template - `chat_template` from /props, when the engine reports one.
 */
function templateIndicatesReasoning(template: string | undefined): boolean {
	if (!template) {
		return false;
	}
	return REASONING_TEMPLATE_MARKERS.some((marker) => marker.test(template));
}

/**
 * Returns whether a model's engine supports reasoning (thinking).
 * `chat_template_caps.supports_preserve_reasoning` wins when the engine reports
 * it. Otherwise the chat template is read, because engines that are not
 * llama.cpp publish the template but no capability flags. An engine reporting
 * neither gives no signal, which is `undefined`: recording `false` there would
 * write a thinking model into the capabilities cache as text-only, and pi would
 * then refuse to think on it for every later pass.
 * @param props - Parsed /props of a running model.
 */
export function detectReasoning(props: LlamaServerProps): boolean | undefined {
	if (props.chat_template_caps?.supports_preserve_reasoning === true) {
		return true;
	}
	if (templateIndicatesReasoning(props.chat_template)) {
		return true;
	}
	if (props.chat_template_caps === undefined && props.chat_template === undefined) {
		return undefined;
	}
	return false;
}

/** The `reasoning_effort` tier names a Qwen chat template can quote. */
const EFFORT_TIER_NAMES = ["low", "medium", "high", "xhigh"] as const;

/**
 * Returns the `reasoning_effort` tier names a chat template quotes, in tier
 * order, or undefined when the template names no effort vocabulary. Qwen4
 * templates quote `low`, `high`, `xhigh` and no `medium`; older Qwen templates
 * quote `low`, `medium`, `high`. The list is what the template text shows, so
 * a template that never quotes a tier gives no answer.
 * @param template - `chat_template` from /props, when the engine reports one.
 */
export function detectReasoningEfforts(template: string | undefined): string[] | undefined {
	if (!template || !/\breasoning_effort\b/.test(template)) {
		return undefined;
	}
	const tiers = EFFORT_TIER_NAMES.filter((name) => new RegExp(`["']${name}["']`).test(template));
	return tiers.length > 0 ? tiers : undefined;
}

/** Off-words the engine always serves through its own switch, never as template levels. */
const CARD_OFF_EFFORTS = new Set(["none", "minimal"]);

/**
 * Returns the `reasoning_effort` levels an engine's model card publishes, or undefined.
 * Radiance probes its template at startup and writes the accepted levels into the
 * card's `capabilities.reasoning_efforts` (a JSON object or a JSON string). Its
 * `/props` hides the template text behind a local-operator gate, so the card is
 * `/props` hides the template text behind a local-operator gate, so the card is
 * the only reachable source. `none` and `minimal` are always served through the
 * engine's own off switch and never as template levels — the engine answers an
 * effort kwarg that sends them with a 400 `unsupported_value` — so they are
 * dropped; pi's off level goes through `enable_thinking`, not the effort kwarg.
 * @param card - Parsed body of GET /v1/models/<id>.
 */
export function extractReasoningEffortsFromCard(card: unknown): string[] | undefined {
	if (!card || typeof card !== "object" || Array.isArray(card)) {
		return undefined;
	}
	let caps: unknown = (card as { capabilities?: unknown }).capabilities;
	if (typeof caps === "string") {
		try {
			caps = JSON.parse(caps);
		} catch {
			return undefined;
		}
	}
	if (!caps || typeof caps !== "object" || Array.isArray(caps)) {
		return undefined;
	}
	const efforts = (caps as { reasoning_efforts?: unknown }).reasoning_efforts;
	if (!Array.isArray(efforts) || !efforts.every((v) => typeof v === "string" && v !== "")) {
		return undefined;
	}
	const levels = efforts.filter((v) => !CARD_OFF_EFFORTS.has(v));
	return levels.length > 0 ? levels : undefined;
}

/**
 * Fetches one model card and reads its published effort levels.
 * @param url - Absolute `/upstream/<id>/v1/models/<id>` URL.
 * @param headers - Request headers.
 * @param signal - Optional caller abort signal.
 * @returns The level list, or undefined when the card gives no answer.
 */
async function probeCardReasoningEfforts(
	url: string,
	headers: Record<string, string>,
	signal?: AbortSignal,
): Promise<string[] | undefined> {
	const { signal: requestSignal, cleanup } = withAbortTimeout(signal, REQUEST_TIMEOUT_MS);
	try {
		const response = await fetch(url, { method: "GET", headers, signal: requestSignal });
		if (!response.ok) {
			return undefined;
		}
		return extractReasoningEffortsFromCard(await response.json());
	} catch {
		return undefined;
	} finally {
		cleanup();
	}
}
/**
 * Returns whether the engine accepts `POST /v1/answer_now` to end a running
 * reply's thinking. Basalt advertises it as `basalt.capabilities` in /props.
 * An engine that gives no such signal returns `undefined`, matching
 * detectReasoning: recording `false` from a read that returned nothing would
 * cache a basalt model as unable to answer now.
 * @param props - Parsed /props of a running model.
 */
export function detectAnswerNow(props: LlamaServerProps): boolean | undefined {
	const block = props.basalt;
	if (!block || typeof block !== "object") {
		return undefined;
	}
	if (Array.isArray(block.capabilities)) {
		return block.capabilities.some((item) => item === "answer_now");
	}
	return false;
}

/** Longest `engineBuild` value stored in the config file. */
const ENGINE_BUILD_MAX_LENGTH = 120;

/**
 * Names the engine behind a model from the signals its `/props` carries, using
 * the same signals pi-answer-now reads: a `basalt` block names Basalt, a
 * `build_info` that starts with `strata` names Strata, and a `build_info` of the
 * form `b9468-354ebac8` names llama.cpp.
 *
 * Only a positive signal names an engine. A response that carries none returns
 * `undefined`, so a consumer has one absent state to fall back from. That covers
 * llama-swap's props stub for an engine it cannot reach, and the error body it
 * answers for a model it refused to load: neither proves anything about an engine.
 * @param props - Parsed /props of a running model.
 * @returns The engine name, and its build string when the engine gave one.
 */
export function detectEngine(props: LlamaServerProps): DetectedEngine | undefined {
	if (!props || typeof props !== "object" || "error" in props) {
		return undefined;
	}
	if (props.basalt && typeof props.basalt === "object") {
		return { id: "basalt" };
	}
	const build = toEngineBuild(props.build_info);
	if (build === undefined) {
		return undefined;
	}
	if (build.toLowerCase().startsWith("strata")) {
		return { id: "strata", build };
	}
	if (/^b\d+/i.test(build)) {
		return { id: "llamacpp", build };
	}
	return undefined;
}

/** Trims a raw `build_info` value to a storable size, or returns undefined. */
function toEngineBuild(value: unknown): string | undefined {
	if (typeof value !== "string") {
		return undefined;
	}
	const trimmed = value.trim();
	if (trimmed === "") {
		return undefined;
	}
	return trimmed.slice(0, ENGINE_BUILD_MAX_LENGTH);
}

/**
 * Returns whether a capability value advertises image/vision input.
 * Accepts lists such as `["text", "image"]` and maps such as `{ vision: true }`.
 */
function hasImageCapability(value: unknown): boolean {
	if (Array.isArray(value)) {
		return value.some((item) => typeof item === "string" && /^(?:image|images|vision|multimodal)$/i.test(item));
	}
	if (value && typeof value === "object") {
		return Object.entries(value).some(
			([key, supported]) => /^(?:image|images|vision|multimodal)$/i.test(key) && supported === true,
		);
	}
	return false;
}

/**
 * Returns whether a model property advertises image/vision input.
 * It checks a boolean `vision` and lists such as `capabilities: ["vision"]` or
 * `modalities: ["text", "image"]`.
 */
function supportsImageInput(props: LlamaServerProps): boolean {
	if (props.vision === true || props.supports_vision === true || props.supports_images === true) {
		return true;
	}

	return (
		hasImageCapability(props.capabilities) ||
		hasImageCapability(props.modalities) ||
		hasImageCapability(props.input)
	);
}

/**
 * Returns whether a GET /v1/models entry advertises image input. llama-swap
 * publishes this authoritatively per model — `capabilities.in: [text, image]`
 * surfaces as `architecture.input_modalities`, and `capabilities.vision` is
 * derived from it — independent of whether the model process is currently
 * running. Without this, an unloaded vision model is invisible to /props
 * (llama-swap never starts a server just to answer /props) and would be
 * registered as text-only, which makes pi strip every image from the request.
 * @param entry - Model object from llama-swap.
 * @returns Whether the entry declares image input.
 */
export function supportsImageInputEntry(entry: OpenAIModelEntry): boolean {
	const record = entry as Record<string, unknown>;
	const architecture = record.architecture;
	const architectureModalities =
		architecture && typeof architecture === "object"
			? (architecture as Record<string, unknown>).input_modalities
			: undefined;
	return (
		record.vision === true ||
		hasImageCapability(record.capabilities) ||
		hasImageCapability(record.modalities) ||
		hasImageCapability(record.input) ||
		hasImageCapability(record.input_modalities) ||
		hasImageCapability(architectureModalities)
	);
}

/**
 * Returns whether a GET /v1/models entry advertises reasoning (thinking)
 * support. An id absent from /running — a proxy alias, for example — gets
 * its only reasoning signal here. A strict `true` is the signal, and anything
 * else — a missing key, a `false`, a non-boolean — stays out, matching the
 * vision reader's shape.
 * @param entry - Model object from the models list.
 * @returns Whether the entry declares reasoning support.
 */
export function supportsReasoningEntry(entry: OpenAIModelEntry): boolean {
	const record = entry as Record<string, unknown>;
	const capabilities = record.capabilities;
	if (!capabilities || typeof capabilities !== "object" || Array.isArray(capabilities)) {
		return false;
	}
	return (capabilities as Record<string, unknown>).reasoning === true;
}

/**
 * Extracts context length from a /v1/models entry (top-level or nested metadata).
 * @param entry - Model object from llama-swap.
 * @returns Context window in tokens, or undefined.
 */
export function extractContextFromModelEntry(entry: OpenAIModelEntry): number | undefined {
	const topLevel =
		toPositiveInt(entry.context_length) ??
		toPositiveInt(entry.max_context_length) ??
		toPositiveInt(entry.context_window);

	if (topLevel) {
		return topLevel;
	}

	const meta = entry.meta;
	if (meta && typeof meta === "object") {
		const llamaswap = (meta as Record<string, unknown>).llamaswap;
		if (llamaswap && typeof llamaswap === "object") {
			const ls = llamaswap as Record<string, unknown>;
			const fromLs =
				toPositiveInt(ls.context_length) ??
				toPositiveInt(ls.context) ??
				toPositiveInt(ls.max_context) ??
				toPositiveInt(ls.max_context_length);
			if (fromLs) {
				return fromLs;
			}
		}
		const fromMeta = toPositiveInt((meta as Record<string, unknown>).n_ctx);
		if (fromMeta) {
			return fromMeta;
		}
	}

	const metadata = entry.metadata;
	if (metadata && typeof metadata === "object") {
		const md = metadata as Record<string, unknown>;
		const fromMd = toPositiveInt(md.context_length) ?? toPositiveInt(md.context);
		if (fromMd) {
			return fromMd;
		}
	}

	return undefined;
}

/**
 * Extracts max output tokens from a /v1/models entry when present.
 * @param entry - Model object from llama-swap.
 * @returns Max output tokens or undefined.
 */
export function extractMaxTokensFromModelEntry(entry: OpenAIModelEntry): number | undefined {
	const top = toPositiveInt(entry.output_length) ?? toPositiveInt(entry.max_tokens);
	if (top) {
		return top;
	}

	const meta = entry.meta;
	if (meta && typeof meta === "object") {
		const llamaswap = (meta as Record<string, unknown>).llamaswap;
		if (llamaswap && typeof llamaswap === "object") {
			const fromLs =
				toPositiveInt((llamaswap as Record<string, unknown>).output_length) ??
				toPositiveInt((llamaswap as Record<string, unknown>).max_tokens);
			if (fromLs) {
				return fromLs;
			}
		}
	}

	return undefined;
}

/**
 * Parses `-c` or `--ctx-size` from a llama-server command string.
 * @param cmd - Shell command (may span multiple lines).
 * @returns Context size in tokens, or undefined.
 */
export function parseContextFromCmd(cmd: string): number | undefined {
	const ctxSizeMatch = cmd.match(/(?:^|\s)--ctx-size(?:=|\s+)(\d+)/);
	if (ctxSizeMatch) {
		return Number(ctxSizeMatch[1]);
	}

	const cMatch = cmd.match(/(?:^|\s)-c(?:=|\s+)(\d+)/);
	if (cMatch) {
		return Number(cMatch[1]);
	}

	return undefined;
}

/** Outcome of one `/props` request. */
interface PropsProbe {
	/** Parsed body, absent when the response was not usable. */
	props?: LlamaServerProps;
	/** HTTP status, absent when the request never reached a response. */
	status?: number;
}

/**
 * Fetches and parses one `/props` response, keeping the status code.
 * @param url - Absolute `/props` URL.
 * @param headers - Optional request headers.
 * @param signal - Optional caller abort signal.
 * @returns The parsed props when the response was usable, and the status it carried.
 */
async function probeProps(
	url: URL | string,
	headers: Record<string, string> = { Accept: "application/json" },
	signal?: AbortSignal,
): Promise<PropsProbe> {
	const { signal: requestSignal, cleanup } = withAbortTimeout(signal, REQUEST_TIMEOUT_MS);
	try {
		const response = await fetch(url, { method: "GET", headers, signal: requestSignal });
		if (!response.ok) {
			return { status: response.status };
		}
		return { props: (await response.json()) as LlamaServerProps, status: response.status };
	} catch {
		return {};
	} finally {
		cleanup();
	}
}

/**
 * Info discovered for one running model.
 */
interface RunningModelInfo {
	/** n_ctx in tokens (upstream /props, else `-c`/`--ctx-size` in cmd). */
	ctx?: number;
	/** Parsed /props for capability detection (vision, reasoning). */
	/** Parsed /props for capability detection (vision, reasoning). */
	props?: LlamaServerProps;
	/** Effort levels from the engine's model card, when /props gave no template vocabulary. */
	cardEfforts?: string[];
	/** llama-swap process state ("ready", "starting", "stopping", ...). */
	state?: string;
}

/**
 * Fetches GET /running and discovers per-model info in a single pass.
 * For each running model, `/props` is tried at three URLs, in order: the
 * upstream `proxy` reported by `/running`; llama-swap's own `/props?model=…`;
 * and llama-swap's `/upstream/<model>/props`. The first fails for a remote
 * instance, where that proxy is a loopback port on the swap host. The second
 * fails when the engine serves `/props` only for its own model name: a Strata
 * backend names its backends engine-side, so it rejects a llama-swap id with
 * `model not found`. The third carries the llama-swap id in the path, so
 * llama-swap resolves the route and forwards a request
 * that names no model. The `?model=` probe carries `autoload=false`, so llama-swap answers 409
 * rather than loading a model that exited mid-pass. The `/upstream/…` probe follows only a 404
 * from that probe — the one answer that proves an engine rejected the name — and only for a model
 * `/running` reported ready, because `/upstream` honours no `autoload=false`. Only already-running
 * models are queried, so no model swap is started that could block Pi startup. A ready model
 * whose /props answered but named no template vocabulary is also asked for its model card
 * (`/upstream/<id>/v1/models/<id>`), because some engines publish their probed effort levels
 * only there; the same ready-and-answered gate applies, since the card route can start a load.
 * @param managementBase - llama-swap management base URL (mounted path, no `/v1`).
 * @param apiKey - Optional Bearer token.
 * @param signal - Optional caller abort signal; an abort leaves the per-model probes partial or empty.
 * @returns Map of model id → discovered info.
 * @throws {LlamaSwapClientError} When the /running read fails; a caller abort surfaces the same way.
 */
async function loadRunningModelInfo(
	managementBase: string,
	apiKey?: string,
	signal?: AbortSignal,
): Promise<Map<string, RunningModelInfo>> {
	const result = new Map<string, RunningModelInfo>();
	const url = `${managementBase}/running`;
	const headers: Record<string, string> = { Accept: "application/json" };
	if (apiKey) {
		headers.Authorization = `Bearer ${apiKey}`;
	}

	const { signal: requestSignal, cleanup } = withAbortTimeout(signal, REQUEST_TIMEOUT_MS);
	let response: Response;
	try {
		response = await fetch(url, { method: "GET", headers, signal: requestSignal });
	} catch (err) {
		const message = err instanceof Error ? err.message : String(err);
		throw new LlamaSwapClientError(`Cannot reach llama-swap management API at ${url}: ${message}`);
	} finally {
		cleanup();
	}
	if (!response.ok) {
		throw new LlamaSwapClientError(`llama-swap /running returned ${response.status}`, response.status);
	}

	let payload: RunningResponse;
	try {
		payload = (await response.json()) as RunningResponse;
	} catch {
		throw new LlamaSwapClientError("Invalid JSON from llama-swap /running");
	}
	if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
		throw new LlamaSwapClientError("Unexpected /running response: expected an object");
	}

	await Promise.all(
		(payload.running ?? []).map(async (proc) => {
			if (!proc.model) {
				return;
			}
			let props: LlamaServerProps | undefined;
			if (proc.proxy) {
				props = (await probeProps(`${proc.proxy.replace(/\/$/, "")}/props`, headers, signal)).props;
			}

			/**
			 * A 404 on llama-swap's own `/props?model=` route is the only answer that proves the
			 * request reached an engine and that the engine refused the name. Only then is the
			 * unguarded `/upstream/<id>/props` route worth taking: `/upstream` honours no
			 * `autoload=false`, so a request for a model that is no longer loaded loads it and can
			 * evict the model in use. `autoload=false` answers 409 when the model exited after
			 * `/running` was read, and a 5xx or a request that never got a response says nothing
			 * about names, so none of those fall through.
			 */
			let engineRejectedName = false;
			if (!props) {
				const probe = await probeProps(
					`${managementBase}/props?model=${encodeURIComponent(proc.model)}&autoload=false`,
					headers,
					signal,
				);
				props = probe.props;
				engineRejectedName = probe.status === 404;
			}
			if (!props && engineRejectedName && proc.state === "ready") {
				const upstreamPropsUrl = `${managementBase}/upstream/${encodeURIComponent(proc.model)}/props`;
				props = (await probeProps(upstreamPropsUrl, headers, signal)).props;
			}
			// Engines that hide their template behind a gate (radiance) still publish the
			// probed effort levels on their model card. The probe keeps the /upstream rule:
			// only a ready model whose /props already answered, because /upstream honours
			// no autoload=false and the route can start a load.
			let cardEfforts: string[] | undefined;
			if (proc.state === "ready" && props && detectReasoningEfforts(props.chat_template) === undefined) {
				const cardUrl = `${managementBase}/upstream/${encodeURIComponent(proc.model)}/v1/models/${encodeURIComponent(proc.model)}`;
				cardEfforts = await probeCardReasoningEfforts(cardUrl, headers, signal);
			}

			let ctx: number | undefined = toPositiveInt(props?.default_generation_settings?.n_ctx);
			if (!ctx && proc.cmd) {
				ctx = parseContextFromCmd(proc.cmd);
			}

			result.set(proc.model, { ctx, props, cardEfforts, state: proc.state });
		}),
	);

	return result;
}

/**
 * Builds per-model context and max-token maps from llama-swap APIs.
 * Merges the cached capabilities from the config file for models not
 * discovered live this pass (precedence: /v1/models entry < live /running +
 * /props < cache < user overrides). Image input is the exception: llama-swap
 * declares it per model in /v1/models even when the model is unloaded, so a
 * `true` from any source wins and a missing live flag never demotes it.
 * Also reports only the values actually discovered this pass
 * (`detectedByModel`) so callers can persist them. A failed `/running` read
 * sets `runningError` and leaves the running-derived maps empty, so the
 * caller can report it instead of reading the failure as "nothing running".
 * @param entries - Models from GET /v1/models.
 * @param config - Instance connection settings.
 * @param overrides - Per-model context overrides (highest precedence).
 * @param signal - Optional caller abort signal, passed to the live probes.
 * @returns Context/max-token/capability maps, discovered-only caps, running state per model id, and any /running read failure.
 */
export async function buildModelLimits(
	entries: OpenAIModelEntry[],
	config: LlamaSwapInstance,
	contextOverrides?: Record<string, number>,
	signal?: AbortSignal,
	maxTokensOverrides?: Record<string, number>,
): Promise<{
	contextByModel: Map<string, number>;
	maxTokensByModel: Map<string, number>;
	imageInputByModel: Map<string, boolean>;
	reasoningByModel: Map<string, boolean>;
	reasoningEffortsByModel: Map<string, string[]>;
	detectedByModel: Map<string, ModelCapabilities>;
	/** llama-swap process state per model id (from GET /running). */
	runningStateByModel: Map<string, string>;
	/** Error message when the /running read failed this pass; absent when it answered. */
	runningError?: string;
}> {
	const contextByModel = new Map<string, number>();
	const maxTokensByModel = new Map<string, number>();
	const imageInputByModel = new Map<string, boolean>();
	const detectedByModel = new Map<string, ModelCapabilities>();
	const runningStateByModel = new Map<string, string>();

	const recordDetected = (id: string, caps: ModelCapabilities): void => {
		if (Object.keys(caps).length === 0) {
			return;
		}
		detectedByModel.set(id, { ...detectedByModel.get(id), ...caps });
	};

	/** Models whose engine signals thinking support; a silent engine stays out. */
	const reasoningByModel = new Map<string, boolean>();
	/** The `reasoning_effort` levels a model accepts: from its chat template, else its model card. A model that gives neither stays out. */
	const reasoningEffortsByModel = new Map<string, string[]>();
	/** Effort levels the /v1/models card declares per id, held back so the live probe stays ahead of them. */
	const catalogEffortsById = new Map<string, string[]>();
	for (const entry of entries) {
		const fromEntry = extractContextFromModelEntry(entry);
		if (fromEntry) {
			contextByModel.set(entry.id, fromEntry);
			recordDetected(entry.id, { contextWindow: fromEntry });
		}
		const maxOut = extractMaxTokensFromModelEntry(entry);
		if (maxOut) {
			maxTokensByModel.set(entry.id, maxOut);
			recordDetected(entry.id, { maxTokens: maxOut });
		}
		// ponyail: /v1/models carries llama-swap's authoritative per-model vision
		// flag, so an unloaded vision model is detected without a /props probe.
		if (supportsImageInputEntry(entry)) {
			imageInputByModel.set(entry.id, true);
			recordDetected(entry.id, { imageInput: true });
		}
		// ponyail: an id never listed in /running, such as a proxy alias, gets
		// no /props probe. Its /v1/models card is the only reasoning path.
		if (supportsReasoningEntry(entry)) {
			reasoningByModel.set(entry.id, true);
			recordDetected(entry.id, { reasoning: true });
		}
		// ponyail: an id absent from /running never gets a /props probe, so the
		// /v1/models card is its only effort source. Hold the card's levels
		// back and apply them after the probe loop, so a loaded model's
		// template vocabulary still wins.
		const entryEfforts = extractReasoningEffortsFromCard(entry);
		if (entryEfforts !== undefined) {
			catalogEffortsById.set(entry.id, entryEfforts);
			recordDetected(entry.id, { reasoningEfforts: entryEfforts });
		}
	}

	const managementBase = buildManagementBaseUrl(config);
	const skipModels = contextOverrides ? new Set(Object.keys(contextOverrides)) : undefined;
	let runningError: string | undefined;
	let running: Map<string, RunningModelInfo>;
	try {
		running = await loadRunningModelInfo(managementBase, config.apiKey, signal);
	} catch (err) {
		if (signal?.aborted) {
			// A caller abort is a cancellation, not a failure: stay quiet.
			running = new Map();
		} else {
			running = new Map();
			runningError = err instanceof Error ? err.message : String(err);
		}
	}
	for (const [id, info] of running) {
		// ponyail: models with context overrides keep their user-chosen size
		if (!skipModels?.has(id) && info.ctx) {
			contextByModel.set(id, info.ctx);
		}
		if (info.ctx) {
			recordDetected(id, { contextWindow: info.ctx });
		}
		if (info.props) {
			// ponyail: live /props confirms the /v1/models flags. Either source
			// being true wins: an mmproj that is not loaded right now, or an older
			// llama-server that omits the flag, must not demote a model llama-swap
			// declares as vision-capable.
			const imageInput = supportsImageInput(info.props) || imageInputByModel.get(id) === true;
			if (imageInput) {
				imageInputByModel.set(id, true);
			}
			const reasoning = detectReasoning(info.props);
			if (reasoning === true) {
				reasoningByModel.set(id, true);
			}
			// The template vocabulary wins; the model card answers when no template was readable.
			const efforts = detectReasoningEfforts(info.props.chat_template) ?? info.cardEfforts;
			if (efforts !== undefined) {
				reasoningEffortsByModel.set(id, efforts);
			}
			// A model that gave no reasoning signal is recorded without one, so a
			// later pass cannot overwrite what the cache already knows about it.
			const caps: ModelCapabilities = { imageInput };
			if (reasoning !== undefined) {
				caps.reasoning = reasoning;
			}
			if (efforts !== undefined) {
				caps.reasoningEfforts = efforts;
			}
			const answerNow = detectAnswerNow(info.props);
			if (answerNow !== undefined) {
				caps.answerNow = answerNow;
			}
			const engine = detectEngine(info.props);
			if (engine !== undefined) {
				caps.engine = engine.id;
				if (engine.build !== undefined) {
					caps.engineBuild = engine.build;
				}
			}
			recordDetected(id, caps);
		}
		// Models listed by /running are live upstreams; tag them with their state.
		runningStateByModel.set(id, info.state ?? "running");
	}

	// The catalog's declared levels fill the gaps the live probe left: a
	// The card's declared levels fill the gaps the live probe left: an id
	// absent from /running, such as a proxy alias, gains a vocabulary here.
	// Only-if-not-set keeps the probe's template reading ahead of the card;
	// the cache below fills only what is still unset, so it stays behind both.
	for (const [id, efforts] of catalogEffortsById) {
		if (!reasoningEffortsByModel.has(id)) {
			reasoningEffortsByModel.set(id, efforts);
		}
	}

	// ponyail: cache fills gaps for models not discovered live this pass
	const cached = config.modelCapabilities;
	if (cached) {
		for (const [id, caps] of Object.entries(cached)) {
			if (caps.contextWindow !== undefined && !contextByModel.has(id)) {
				contextByModel.set(id, caps.contextWindow);
			}
			if (caps.maxTokens !== undefined && !maxTokensByModel.has(id)) {
				maxTokensByModel.set(id, caps.maxTokens);
			}
		}
	}

	// ponyail: user overrides beat all discovered values
	if (contextOverrides) {
		for (const [id, ctx] of Object.entries(contextOverrides)) {
			contextByModel.set(id, ctx);
		}
	}
	// ponyail: user max-token overrides beat all discovered values; keys are prefixes
	if (maxTokensOverrides) {
		for (const entry of entries) {
			const override = resolvePrefixOverride(maxTokensOverrides, entry.id);
			if (override !== undefined) {
				maxTokensByModel.set(entry.id, override);
			}
		}
	}

	// ponyail: cached capabilities apply to models not running this pass
	if (cached) {
		for (const [id, caps] of Object.entries(cached)) {
			if (caps.reasoning === true && !reasoningByModel.has(id)) {
				reasoningByModel.set(id, true);
			}
			if (caps.imageInput === true && !imageInputByModel.has(id)) {
				imageInputByModel.set(id, true);
			}
			if (caps.reasoningEfforts !== undefined && !reasoningEffortsByModel.has(id)) {
				reasoningEffortsByModel.set(id, caps.reasoningEfforts);
			}
		}
	}

	return {
		contextByModel,
		maxTokensByModel,
		imageInputByModel,
		reasoningByModel,
		reasoningEffortsByModel,
		detectedByModel,
		runningStateByModel,
		runningError,
	};
}

/**
 * Resolves context window for a model id from llama-swap APIs, else default 256K.
 * @param modelId - Model identifier.
 * @param contextByModel - Resolved context map.
 * @returns Context window in tokens.
 */
export function resolveContextWindow(modelId: string, contextByModel: Map<string, number>): number {
	return contextByModel.get(modelId) ?? DEFAULT_CONTEXT_WINDOW;
}

/**
 * Resolves max output tokens for a model id.
 * Defaults to half the context window: llama-swap servers typically run
 * llama.cpp with `n_predict -1` (unlimited output), so the real limit is
 * context space. A fixed small cap would also suppress pi's compact-and-retry
 * overflow recovery for long truncated responses.
 * @param modelId - Model identifier.
 * @param maxTokensByModel - Resolved max-token map.
 * @param contextWindow - Model context window.
 * @returns Max output tokens.
 */
export function resolveMaxTokens(
	modelId: string,
	maxTokensByModel: Map<string, number>,
	contextWindow: number,
): number {
	const configured = maxTokensByModel.get(modelId);
	if (configured !== undefined) {
		return configured;
	}
	return Math.floor(contextWindow / 2);
}
