/**
 * The watcher against a real HTTP server on a loopback port. Mocked fetch proves
 * the parsing; this proves the URL — a mounted instance is reached at
 * `{mount}/api/events` — and that a frame arriving over a socket reaches the
 * callback.
 */
import http from "node:http";
import type { AddressInfo } from "node:net";
import { afterAll, beforeAll, describe, expect, it } from "vitest";

import { startStatusWatcher } from "../lib/events.js";
import type { LlamaSwapInstance } from "../lib/types.js";
import { buildManagementBaseUrl } from "../lib/url.js";

let server: http.Server;
let port = 0;
const seenUrls: string[] = [];
let sendFrame: (payload: unknown) => void = () => {};

beforeAll(async () => {
	server = http.createServer((req, res) => {
		seenUrls.push(req.url ?? "");
		if (req.url === "/llama/api/events") {
			res.writeHead(200, { "Content-Type": "text/event-stream", "X-Accel-Buffering": "no" });
			const frame = (payload: unknown) => {
				const envelope = JSON.stringify({ type: "modelStatus", data: JSON.stringify(payload) });
				res.write(`event:message\ndata:${envelope}\n\n`);
			};
			sendFrame = frame;
			req.on("close", () => {
				sendFrame = () => {};
				res.end();
			});
			return;
		}
		if (req.url === "/llama/running") {
			res.writeHead(200, { "Content-Type": "application/json" });
			res.end(JSON.stringify({ running: [] }));
			return;
		}
		res.writeHead(404).end("not found");
	});
	await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
	port = (server.address() as AddressInfo).port;
});

afterAll(async () => {
	await new Promise<void>((resolve) => server.close(() => resolve()));
});

describe("watcher against a real HTTP server", () => {
	it("reaches /api/events under the mount and reports a real frame", async () => {
		const instance = {
			id: "llama-swap",
			name: "Llama Swap",
			origin: "http://127.0.0.1",
			port,
			basePath: "/llama/v1",
		} as LlamaSwapInstance;
		expect(buildManagementBaseUrl(instance)).toBe(`http://127.0.0.1:${port}/llama`);

		const changes: string[][] = [];
		const cleanup = startStatusWatcher(instance, {
			onModelStateChanged: (entries) => changes.push(entries.map((e) => `${e.id}:${e.state}`)),
		});

		// Wait for the connection, then push a frame over the real socket.
		for (let i = 0; i < 100 && !seenUrls.some((u) => u === "/llama/api/events"); i++) {
			await new Promise((r) => setTimeout(r, 20));
		}
		expect(seenUrls).toContain("/llama/api/events");
		sendFrame([{ id: "qwen", state: "starting" }]);

		for (let i = 0; i < 100 && changes.length === 0; i++) {
			await new Promise((r) => setTimeout(r, 20));
		}
		cleanup();
		expect(changes).toEqual([["qwen:starting"]]);
	});
});
