import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const { readFileMock, openMock, renameMock, statMock, unlinkMock, fileHandle, getAgentDirMock } = vi.hoisted(() => {
	const handle = {
		writeFile: vi.fn(),
		sync: vi.fn(),
		close: vi.fn(),
	};
	return {
		readFileMock: vi.fn(),
		openMock: vi.fn(),
		renameMock: vi.fn(),
		statMock: vi.fn(),
		unlinkMock: vi.fn(),
		fileHandle: handle,
		getAgentDirMock: vi.fn(() => "/fake/home/.pi/agent"),
	};
});

vi.mock("node:fs/promises", () => ({
	readFile: readFileMock,
	open: openMock,
	rename: renameMock,
	stat: statMock,
	unlink: unlinkMock,
}));

vi.mock("@earendil-works/pi-coding-agent", () => ({
	getAgentDir: getAgentDirMock,
}));

import {
	agentDir,
	applyEnvOverrides,
	configPath,
	loadConfig,
	resolvePreserveThinking,
	saveContextOverride,
	saveModelCapabilities,
} from "../lib/config.js";
import type { LlamaSwapConfig } from "../lib/types.js";

const FAKE_HOME = "/fake/home";
const FAKE_AGENT_DIR = join(FAKE_HOME, ".pi", "agent");
const CONFIG_PATH = join(FAKE_AGENT_DIR, "pi-llama-swap.json");

/** An ENOENT error, the shape fs rejects with when a file is missing. */
function enoent(): NodeJS.ErrnoException {
	const err = new Error("ENOENT: no such file or directory") as NodeJS.ErrnoException;
	err.code = "ENOENT";
	return err;
}

/** Reads the JSON that the most recent save wrote through the temp file. */
function lastWritten(): Record<string, unknown> {
	const calls = fileHandle.writeFile.mock.calls;
	return JSON.parse(calls[calls.length - 1][0] as string);
}

/** The temp file path the most recent save opened. */
function lastTempPath(): string {
	return openMock.mock.calls[openMock.mock.calls.length - 1][0] as string;
}

function baseConfig(): LlamaSwapConfig {
	return {
		instances: [
			{ id: "llama-swap", name: "Llama Swap", origin: "http://127.0.0.1", port: 8080, basePath: "/v1" },
			{ id: "llama-swap-2", name: "Llama Swap 2", origin: "http://127.0.0.1", port: 8081, basePath: "/v1" },
		],
	};
}

beforeEach(() => {
	vi.clearAllMocks();
	getAgentDirMock.mockReturnValue(FAKE_AGENT_DIR);
	statMock.mockRejectedValue(enoent());
	openMock.mockResolvedValue(fileHandle);
	renameMock.mockResolvedValue(undefined);
	unlinkMock.mockResolvedValue(undefined);
	fileHandle.writeFile.mockResolvedValue(undefined);
	fileHandle.sync.mockResolvedValue(undefined);
	fileHandle.close.mockResolvedValue(undefined);
});

afterEach(() => {
	vi.unstubAllEnvs();
});

describe("agentDir", () => {
	it("uses the agent directory pi resolves", () => {
		expect(agentDir()).toBe(FAKE_AGENT_DIR);
	});

	it("follows PI_CODING_AGENT_DIR through pi", () => {
		getAgentDirMock.mockReturnValue("/custom/agent");
		expect(agentDir()).toBe("/custom/agent");
	});
});

describe("configPath", () => {
	it("points to <agent-dir>/pi-llama-swap.json", () => {
		expect(configPath()).toBe(CONFIG_PATH);
	});

	it("writes inside PI_CODING_AGENT_DIR when pi reports one", () => {
		getAgentDirMock.mockReturnValue("/custom/agent");
		expect(configPath()).toBe("/custom/agent/pi-llama-swap.json");
	});
});

describe("loadConfig", () => {
	it("returns the default single instance when the config file is missing", async () => {
		readFileMock.mockRejectedValue(enoent());
		const config = await loadConfig();

		expect(config.instances).toHaveLength(1);
		const inst = config.instances[0];
		expect(inst.id).toBe("llama-swap");
		expect(inst.name).toBe("Llama Swap");
		expect(inst.origin).toBe("http://127.0.0.1");
		expect(inst.port).toBe(8080);
		expect(inst.basePath).toBe("/v1");
		expect(inst.apiKey).toBeUndefined();
	});

	it("parses the legacy single-instance shape", async () => {
		readFileMock.mockResolvedValue(
			JSON.stringify({
				origin: "http://10.0.0.5",
				port: 9090,
				apiKey: "legacy-key",
				contextOverrides: { "model-a": 8192 },
			}),
		);
		const config = await loadConfig();

		expect(config.instances).toHaveLength(1);
		const inst = config.instances[0];
		expect(inst.id).toBe("llama-swap");
		expect(inst.name).toBe("Llama Swap");
		expect(inst.origin).toBe("http://10.0.0.5");
		expect(inst.port).toBe(9090);
		expect(inst.apiKey).toBe("legacy-key");
		expect(inst.contextOverrides).toEqual({ "model-a": 8192 });
	});
	it("keeps a known engine name and drops an engine it cannot name from the cache", async () => {
		readFileMock.mockResolvedValue(
			JSON.stringify({
				instances: [
					{
						id: "llama-swap",
						modelCapabilities: {
							"basalt-model": { engine: "basalt" },
							"odd-model": { engine: "audiocpp" },
							"num-model": { engine: 42 },
							"build-model": { engine: "llamacpp", engineBuild: "  b9468-354ebac8  " },
							"empty-build": { engine: "llamacpp", engineBuild: "   " },
						},
					},
				],
			}),
		);

		const config = await loadConfig();
		const caps = config.instances[0].modelCapabilities ?? {};

		expect(caps["basalt-model"]).toEqual({ engine: "basalt" });
		expect(caps["odd-model"]).toBeUndefined();
		expect(caps["num-model"]).toBeUndefined();
		expect(caps["build-model"]).toEqual({ engine: "llamacpp", engineBuild: "b9468-354ebac8" });
		expect(caps["empty-build"]).toEqual({ engine: "llamacpp" });
	});

	it("parses the multi-instance shape, generating ids and names for entries that lack them", async () => {
		readFileMock.mockResolvedValue(
			JSON.stringify({
				instances: [
					{ origin: "http://127.0.0.1", port: 8080 },
					{ origin: "http://127.0.0.1", port: 8081 },
				],
			}),
		);
		const config = await loadConfig();

		expect(config.instances).toHaveLength(2);
		expect(config.instances[0].id).toBe("llama-swap");
		expect(config.instances[0].name).toBe("Llama Swap");
		expect(config.instances[0].port).toBe(8080);
		expect(config.instances[1].id).toBe("llama-swap-2");
		expect(config.instances[1].name).toBe("Llama Swap 2");
		expect(config.instances[1].port).toBe(8081);
	});

	it("keeps explicit ids and names in the multi-instance shape", async () => {
		readFileMock.mockResolvedValue(
			JSON.stringify({
				instances: [{ id: "my-swap", name: "My Swap", origin: "http://127.0.0.1", port: 8080 }],
			}),
		);
		const config = await loadConfig();

		expect(config.instances[0].id).toBe("my-swap");
		expect(config.instances[0].name).toBe("My Swap");
	});

	it("generates a unique id when an explicit id collides with an auto-generated one", async () => {
		readFileMock.mockResolvedValue(
			JSON.stringify({
				instances: [{ id: "llama-swap-2", origin: "http://a" }, { origin: "http://b" }],
			}),
		);
		const config = await loadConfig();

		// index 1 would normally generate "llama-swap-2", but that id is taken,
		// so it falls back to "llama-swap-2-2".
		expect(config.instances[0].id).toBe("llama-swap-2");
		expect(config.instances[1].id).toBe("llama-swap-2-2");
	});

	it("ignores invalid connection fields and falls back to defaults", async () => {
		readFileMock.mockResolvedValue(JSON.stringify({ origin: "http://127.0.0.1", port: 99999, basePath: "  " }));
		const config = await loadConfig();

		const inst = config.instances[0];
		expect(inst.origin).toBe("http://127.0.0.1");
		// port 99999 is out of range -> dropped -> default 8080.
		expect(inst.port).toBe(8080);
		// blank basePath -> dropped -> default /v1.
		expect(inst.basePath).toBe("/v1");
	});

	it("throws on a malformed JSON file", async () => {
		readFileMock.mockResolvedValue("{ not valid json");
		await expect(loadConfig()).rejects.toThrow();
	});

	it("reads preserveThinking true and false from the instances array", async () => {
		readFileMock.mockResolvedValue(
			JSON.stringify({
				instances: [
					{ id: "llama-swap", preserveThinking: true },
					{ id: "llama-swap-2", preserveThinking: false },
				],
			}),
		);
		const config = await loadConfig();

		expect(config.instances[0].preserveThinking).toBe(true);
		expect(config.instances[1].preserveThinking).toBe(false);
	});

	it("reads preserveThinking from the legacy single-instance shape", async () => {
		readFileMock.mockResolvedValue(JSON.stringify({ preserveThinking: false }));
		const config = await loadConfig();

		expect(config.instances[0].preserveThinking).toBe(false);
	});

	it("keeps only boolean entries in a preserveThinkingOverrides map", async () => {
		readFileMock.mockResolvedValue(
			JSON.stringify({
				instances: [
					{
						id: "llama-swap",
						preserveThinkingOverrides: {
							"model-a": false,
							"model-b": "yes",
							"model-c": true,
							"model-d": 42,
						},
					},
				],
			}),
		);
		const config = await loadConfig();

		expect(config.instances[0].preserveThinkingOverrides).toEqual({ "model-a": false, "model-c": true });
	});

	it("reads a preserveThinkingOverrides map from the legacy single-instance shape", async () => {
		readFileMock.mockResolvedValue(
			JSON.stringify({ preserveThinkingOverrides: { "model-a": false, "model-b": true } }),
		);
		const config = await loadConfig();

		expect(config.instances[0].preserveThinkingOverrides).toEqual({ "model-a": false, "model-b": true });
	});

	it("drops a non-boolean preserveThinking value", async () => {
		readFileMock.mockResolvedValue(JSON.stringify({ preserveThinking: "false" }));
		const config = await loadConfig();

		expect(config.instances[0].preserveThinking).toBeUndefined();
	});

	it("drops an empty preserveThinkingOverrides map", async () => {
		readFileMock.mockResolvedValue(
			JSON.stringify({ instances: [{ id: "llama-swap", preserveThinkingOverrides: { "model-a": 42 } }] }),
		);
		const config = await loadConfig();

		expect(config.instances[0].preserveThinkingOverrides).toBeUndefined();
	});

	it("applies environment overrides to the first instance", async () => {
		readFileMock.mockRejectedValue(enoent());
		vi.stubEnv("LLAMA_SWAP_URL", "http://10.1.1.1:9999/api");
		vi.stubEnv("LLAMA_SWAP_API_KEY", "env-key");
		const config = await loadConfig();

		const inst = config.instances[0];
		expect(inst.origin).toBe("http://10.1.1.1");
		expect(inst.port).toBe(9999);
		expect(inst.basePath).toBe("/api/v1");
		expect(inst.apiKey).toBe("env-key");
	});
});

describe("resolvePreserveThinking", () => {
	const base = { id: "llama-swap", name: "Llama Swap", origin: "http://127.0.0.1", port: 8080 };

	it("returns undefined when nothing is set", () => {
		expect(resolvePreserveThinking({ ...base }, "model-a")).toBeUndefined();
	});

	it("returns the instance-level value when no override is present", () => {
		expect(resolvePreserveThinking({ ...base, preserveThinking: false }, "model-a")).toBe(false);
		expect(resolvePreserveThinking({ ...base, preserveThinking: true }, "model-a")).toBe(true);
	});

	it("prefers a per-model override over the instance value", () => {
		const instance = { ...base, preserveThinking: true, preserveThinkingOverrides: { "model-a": false } };
		expect(resolvePreserveThinking(instance, "model-a")).toBe(false);
		expect(resolvePreserveThinking(instance, "model-b")).toBe(true);
	});

	it("honors a true override over an instance-level false", () => {
		const instance = { ...base, preserveThinking: false, preserveThinkingOverrides: { "model-a": true } };
		expect(resolvePreserveThinking(instance, "model-a")).toBe(true);
		expect(resolvePreserveThinking(instance, "model-b")).toBe(false);
	});
});

describe("applyEnvOverrides", () => {
	it("overrides origin, port, and basePath on the first instance via LLAMA_SWAP_URL", () => {
		vi.stubEnv("LLAMA_SWAP_URL", "http://10.1.1.1:9999/api");
		const result = applyEnvOverrides(baseConfig());

		expect(result.instances[0].origin).toBe("http://10.1.1.1");
		expect(result.instances[0].port).toBe(9999);
		expect(result.instances[0].basePath).toBe("/api/v1");
	});

	it("LLAMA_SWAP_PORT takes precedence over the port embedded in LLAMA_SWAP_URL", () => {
		vi.stubEnv("LLAMA_SWAP_URL", "http://10.1.1.1:9999/api");
		vi.stubEnv("LLAMA_SWAP_PORT", "7777");
		const result = applyEnvOverrides(baseConfig());

		expect(result.instances[0].origin).toBe("http://10.1.1.1");
		expect(result.instances[0].port).toBe(7777);
		expect(result.instances[0].basePath).toBe("/api/v1");
	});

	it("overrides apiKey via LLAMA_SWAP_API_KEY", () => {
		vi.stubEnv("LLAMA_SWAP_API_KEY", "env-key");
		const result = applyEnvOverrides(baseConfig());
		expect(result.instances[0].apiKey).toBe("env-key");
	});

	it("only touches the first instance", () => {
		vi.stubEnv("LLAMA_SWAP_URL", "http://10.1.1.1:9999");
		const config = baseConfig();
		const result = applyEnvOverrides(config);

		expect(result.instances[0].origin).toBe("http://10.1.1.1");
		// The second instance is returned untouched (same reference).
		expect(result.instances[1]).toBe(config.instances[1]);
	});

	it("returns the config unchanged when no env vars are set", () => {
		const config = baseConfig();
		const result = applyEnvOverrides(config);
		// No merge happens, so the first instance is the same reference.
		expect(result.instances[0]).toBe(config.instances[0]);
	});

	it("returns the same config when there are no instances", () => {
		const config: LlamaSwapConfig = { instances: [] };
		vi.stubEnv("LLAMA_SWAP_URL", "http://10.1.1.1:9999");
		expect(applyEnvOverrides(config)).toBe(config);
	});
});

describe("saveContextOverride", () => {
	it("sets a context override on an existing instance (multi shape)", async () => {
		readFileMock.mockResolvedValue(
			JSON.stringify({ instances: [{ id: "llama-swap", origin: "http://127.0.0.1", port: 8080 }] }),
		);

		await saveContextOverride("llama-swap", "model-a", 8192);

		expect(openMock).toHaveBeenCalledTimes(1);
		expect(lastTempPath().startsWith(`${CONFIG_PATH}.`)).toBe(true);
		expect(renameMock).toHaveBeenCalledTimes(1);
		expect(renameMock.mock.calls[0]).toEqual([lastTempPath(), CONFIG_PATH]);
		expect(lastWritten().instances).toEqual([
			expect.objectContaining({ id: "llama-swap", contextOverrides: { "model-a": 8192 } }),
		]);
	});

	it("clears an override when ctxSize is undefined", async () => {
		readFileMock.mockResolvedValue(
			JSON.stringify({
				instances: [{ id: "llama-swap", contextOverrides: { "model-a": 8192, "model-b": 4096 } }],
			}),
		);

		await saveContextOverride("llama-swap", "model-a", undefined);

		expect(lastWritten().instances).toEqual([expect.objectContaining({ contextOverrides: { "model-b": 4096 } })]);
	});

	it("appends a new instance entry when the id is not present", async () => {
		readFileMock.mockResolvedValue(JSON.stringify({ instances: [{ id: "other" }] }));

		await saveContextOverride("llama-swap", "model-a", 8192);

		const instances = lastWritten().instances as Record<string, unknown>[];
		expect(instances).toHaveLength(2);
		const entry = instances.find((i) => i.id === "llama-swap");
		expect(entry).toEqual({ id: "llama-swap", contextOverrides: { "model-a": 8192 } });
	});

	it("writes the legacy top-level shape when there is no instances array", async () => {
		readFileMock.mockResolvedValue(JSON.stringify({ origin: "http://127.0.0.1", port: 8080 }));

		await saveContextOverride("llama-swap", "model-a", 8192);

		expect(lastWritten().contextOverrides).toEqual({ "model-a": 8192 });
		expect(lastWritten()).not.toHaveProperty("instances");
	});

	it("starts from an empty object when the file is missing", async () => {
		readFileMock.mockRejectedValue(enoent());

		await saveContextOverride("llama-swap", "model-a", 8192);

		expect(lastWritten().contextOverrides).toEqual({ "model-a": 8192 });
	});
});

describe("saveModelCapabilities", () => {
	it("merges discovered caps per field, keeping previously cached fields", async () => {
		readFileMock.mockResolvedValue(
			JSON.stringify({
				instances: [{ id: "llama-swap", modelCapabilities: { "model-a": { reasoning: true } } }],
			}),
		);

		await saveModelCapabilities("llama-swap", {
			"model-a": { contextWindow: 4096 },
			"model-b": { imageInput: true },
		});

		expect(lastWritten().instances).toEqual([
			expect.objectContaining({
				modelCapabilities: {
					"model-a": { reasoning: true, contextWindow: 4096 },
					"model-b": { imageInput: true },
				},
			}),
		]);
	});

	it("does not demote a cached true capability when the live probe reports false", async () => {
		readFileMock.mockResolvedValue(
			JSON.stringify({
				instances: [
					{ id: "llama-swap", modelCapabilities: { "model-a": { imageInput: true, reasoning: true } } },
				],
			}),
		);

		await saveModelCapabilities("llama-swap", {
			"model-a": { imageInput: false, reasoning: false, contextWindow: 8192 },
		});

		// /props without a vision field, or an mmproj that is not loaded right now,
		// must not turn a known vision/reasoning model into a text-only one.
		expect(lastWritten().instances).toEqual([
			expect.objectContaining({
				modelCapabilities: { "model-a": { imageInput: true, reasoning: true, contextWindow: 8192 } },
			}),
		]);
	});

	it("keeps a cached reasoningEfforts when a fresh read names no template", async () => {
		readFileMock.mockResolvedValue(
			JSON.stringify({
				instances: [
					{
						id: "llama-swap",
						modelCapabilities: { "model-a": { reasoningEfforts: ["low", "high", "xhigh"] } },
					},
				],
			}),
		);

		await saveModelCapabilities("llama-swap", { "model-a": { contextWindow: 8192 } });

		expect(lastWritten().instances).toEqual([
			expect.objectContaining({
				modelCapabilities: { "model-a": { reasoningEfforts: ["low", "high", "xhigh"], contextWindow: 8192 } },
			}),
		]);
	});

	it("keeps a cached engine when a fresh read names none", async () => {
		readFileMock.mockResolvedValue(
			JSON.stringify({
				instances: [
					{
						id: "llama-swap",
						modelCapabilities: { "model-a": { engine: "llamacpp", engineBuild: "b9468-354ebac8" } },
					},
				],
			}),
		);

		await saveModelCapabilities("llama-swap", { "model-a": { contextWindow: 8192 } });

		expect(lastWritten().instances).toEqual([
			expect.objectContaining({
				modelCapabilities: {
					"model-a": { engine: "llamacpp", engineBuild: "b9468-354ebac8", contextWindow: 8192 },
				},
			}),
		]);
	});

	it("replaces a cached engine when a fresh read names another one", async () => {
		readFileMock.mockResolvedValue(
			JSON.stringify({
				instances: [
					{
						id: "llama-swap",
						modelCapabilities: { "model-a": { engine: "llamacpp", engineBuild: "b9468-354ebac8" } },
					},
				],
			}),
		);

		await saveModelCapabilities("llama-swap", { "model-a": { engine: "strata", engineBuild: "strata 0.2.0" } });

		expect(lastWritten().instances).toEqual([
			expect.objectContaining({
				modelCapabilities: { "model-a": { engine: "strata", engineBuild: "strata 0.2.0" } },
			}),
		]);
	});

	it("drops a cached build string when the engine changes and the new read gives none", async () => {
		readFileMock.mockResolvedValue(
			JSON.stringify({
				instances: [
					{
						id: "llama-swap",
						modelCapabilities: { "model-a": { engine: "llamacpp", engineBuild: "b9468-354ebac8" } },
					},
				],
			}),
		);

		await saveModelCapabilities("llama-swap", { "model-a": { engine: "basalt" } });

		expect(lastWritten().instances).toEqual([
			expect.objectContaining({ modelCapabilities: { "model-a": { engine: "basalt" } } }),
		]);
	});

	it("writes a discovered false when nothing cached it as true", async () => {
		readFileMock.mockResolvedValue(JSON.stringify({ instances: [{ id: "llama-swap" }] }));

		await saveModelCapabilities("llama-swap", { "model-a": { imageInput: false } });

		expect(lastWritten().instances).toEqual([
			expect.objectContaining({ modelCapabilities: { "model-a": { imageInput: false } } }),
		]);
	});

	it("does not write when caps is empty", async () => {
		readFileMock.mockResolvedValue(JSON.stringify({ instances: [] }));

		await saveModelCapabilities("llama-swap", {});

		expect(openMock).not.toHaveBeenCalled();
		expect(renameMock).not.toHaveBeenCalled();
	});

	it("appends a new instance entry when the id is not present", async () => {
		readFileMock.mockResolvedValue(JSON.stringify({ instances: [{ id: "other" }] }));

		await saveModelCapabilities("llama-swap", { "model-a": { reasoning: true } });

		const instances = lastWritten().instances as Record<string, unknown>[];
		const entry = instances.find((i) => i.id === "llama-swap");
		expect(entry).toEqual({ id: "llama-swap", modelCapabilities: { "model-a": { reasoning: true } } });
	});

	it("writes the legacy top-level shape when there is no instances array", async () => {
		readFileMock.mockResolvedValue(JSON.stringify({ origin: "http://127.0.0.1" }));

		await saveModelCapabilities("llama-swap", { "model-a": { reasoning: true } });

		expect(lastWritten().modelCapabilities).toEqual({ "model-a": { reasoning: true } });
	});
});

describe("atomic save", () => {
	it("writes a temp file beside the config and renames it over the target", async () => {
		readFileMock.mockResolvedValue(JSON.stringify({ instances: [] }));

		await saveContextOverride("llama-swap", "model-a", 8192);

		expect(openMock).toHaveBeenCalledTimes(1);
		expect(lastTempPath().startsWith(`${CONFIG_PATH}.`)).toBe(true);
		expect(renameMock).toHaveBeenCalledWith(lastTempPath(), CONFIG_PATH);
	});

	it("flushes and closes the temp file before renaming", async () => {
		readFileMock.mockResolvedValue(JSON.stringify({}));
		const order: string[] = [];
		fileHandle.sync.mockImplementation(async () => {
			order.push("sync");
		});
		fileHandle.close.mockImplementation(async () => {
			order.push("close");
		});
		renameMock.mockImplementation(async () => {
			order.push("rename");
		});

		await saveContextOverride("llama-swap", "model-a", 8192);

		expect(order).toEqual(["sync", "close", "rename"]);
	});

	it("keeps the mode of an existing config file", async () => {
		readFileMock.mockResolvedValue(JSON.stringify({}));
		statMock.mockResolvedValue({ mode: 0o100644 });

		await saveContextOverride("llama-swap", "model-a", 8192);

		expect(openMock.mock.calls[0][2]).toBe(0o644);
	});

	it("creates a missing config file with mode 0600", async () => {
		readFileMock.mockRejectedValue(enoent());

		await saveContextOverride("llama-swap", "model-a", 8192);

		expect(openMock.mock.calls[0][2]).toBe(0o600);
	});

	it("removes the temp file and keeps the old config when the write fails", async () => {
		readFileMock.mockResolvedValue(JSON.stringify({ instances: [] }));
		fileHandle.writeFile.mockRejectedValue(new Error("disk full"));

		await expect(saveContextOverride("llama-swap", "model-a", 8192)).rejects.toThrow("disk full");

		expect(renameMock).not.toHaveBeenCalled();
		expect(fileHandle.close).toHaveBeenCalled();
		expect(unlinkMock).toHaveBeenCalledWith(lastTempPath());
	});

	it("removes the temp file when the rename fails", async () => {
		readFileMock.mockResolvedValue(JSON.stringify({}));
		renameMock.mockRejectedValue(new Error("rename failed"));

		await expect(saveContextOverride("llama-swap", "model-a", 8192)).rejects.toThrow("rename failed");

		expect(unlinkMock).toHaveBeenCalledWith(lastTempPath());
	});
});
