# pi-llama-swap

Pi coding agent extension that registers a **llama-swap** provider and discovers models from a running [llama-swap](https://github.com/mostlygeek/llama-swap) instance.

## What it does

- Injects provider `llama-swap` with models from `GET /v1/models`
- Picks up models added to llama-swap after startup **without a restart**: pi refreshes provider catalogs when you open the `/model` picker (and at startup, on `/models`, and on `pi update --models`), and this extension answers that refresh with a live `GET /v1/models` — so a new model appears while you are choosing. A probe from the last second is reused rather than repeated, and a failed probe keeps the `[⛔ down]` list instead of emptying the picker.
- Resolves per-model context from llama-swap APIs (`/v1/models`, `/running`) with 256K default — see [Context window](#context-window-per-model)
- Enables image input for models that advertise vision support — from the `GET /v1/models` entry (`capabilities.vision` / `architecture.input_modalities`, so it works for models llama-swap has **not loaded yet**) and from a running model's `/props` (`vision`, `image`, or `multimodal`)
- Marks models as reasoning-capable (thinking) when `/props` reports `chat_template_caps.supports_preserve_reasoning`, or when the `chat_template` itself renders a think block (`enable_thinking`, `preserve_thinking`, `reasoning_content`, `reasoning_effort`, or a `<think>` tag). Engines that are not llama.cpp publish the template but no capability flags, so the template is the only signal they give. An engine that reports neither leaves the cached thinking support untouched rather than recording `false`.
- Tags models that are running on llama-swap in the `/model` picker name via `GET /running` process state (e.g. `Qwen3-8B [🟢 running]`, `[🟡 starting]`, `[🟠 stopping]`), so you can tell which upstream is loaded at a glance — updates on every refresh
- Keeps a downed instance's models in the picker tagged ` [⛔ down]` instead of dropping them, and notifies at most once per failure (plus one recovery notice) — see [Instance health](#instance-health)
- Watches `GET /api/events` on the instance behind the selected model and re-registers providers when a model's state changes, so a model that starts loading shows `[🟡 starting]` and a ready one `[🟢 running]` as soon as llama-swap reports it, without waiting for a response. One stream per session, whatever number of instances you configure: a provider you are not using is not watched, and its tags refresh when a catalog probe reaches it. A stream that never opens is tried once per session; the extension then warns once that this is harmless and leaves the instance alone. A dropped stream retries with backoff (see [Live status tags](#live-status-tags))
- Persists the last known catalog through pi's own models store, so a fresh or offline session shows the current model list instead of an empty one
- Caches discovered capabilities (thinking, vision, context window, max tokens) in the config file so pi knows them between runs, even for models that are not currently running — see [Model capabilities cache](#model-capabilities-cache)
- For reasoning models, drives the chat template via `chat_template_kwargs` (`enable_thinking` + `reasoning_effort`). The effort tiers come from the model's chat template when `/props` names one: Qwen4 templates list `low`, `high`, `xhigh` and no `medium`, so pi's `medium` maps to `high` there. Templates that name no vocabulary keep the default mapping: off → thinking disabled, minimal/low → `low`, medium → `medium`, high → `xhigh`.
- Uses OpenAI Chat Completions API (`openai-completions`) for streaming
- Reads optional config from `<agent-dir>/pi-llama-swap.json` to override defaults — `<agent-dir>` is pi's agent directory, `~/.pi/agent` unless `PI_CODING_AGENT_DIR` sets another location

## Model catalog refresh
Pi has no "the model picker was opened" event. Instead it refreshes every provider's catalog at that moment (`ModelSelectorComponent` renders the cached snapshot immediately, then refreshes in the background with a 15s cap and cancels it if you close the picker). This extension registers a `refreshModels` hook, so opening `/model` re-reads `GET /v1/models` and pi publishes the returned list — a model llama-swap gained after startup shows up while you are choosing, with no restart or `/reload`.

Deliberate choices:
- **`context.allowNetwork` is honoured.** Pi passes `allowNetwork: false` for the offline restore phase of a refresh (`PI_OFFLINE`, cache-only restore). In that phase the hook neither probes nor registers: it serves the newest catalog it knows — this process's own probe when it is newer than pi's stored snapshot, the stored snapshot otherwise, then the last list it published — and an empty list when nothing was ever discovered. pi's own llama.cpp extension follows the same rule.
- **The extension's own boot and event probes stay live under `PI_OFFLINE`.** The hook above honors pi's `allowNetwork: false`, but the startup probe that populates the picker (and the response-driven re-probes) run in the extension itself, not through pi's refresh contract — pi does not expose `PI_OFFLINE` to extensions. llama-swap is a local service, so those probes are treated as local. A catalog opened offline still works: it serves the last published list.
- **A probe from the last second is reused** (per instance) instead of repeated. Pi refreshes right after startup and twice per refresh, and a re-probe of a dead instance would otherwise cost another 3s timeout. `force` (e.g. `pi update --models`) always re-probes. Tradeoff: a picker opened within a second of a background probe can show a ≤1s stale list.
- **Cancelling is not an outage.** An aborted refresh propagates to pi without down-tagging or caching, so a later refresh cannot inherit stale ` [⛔ down]` tags.
- **No in-flight dedupe** between this hook and the event-driven probes; two refreshes racing can fetch twice. `/llama-swap-refresh` and the event handlers share one in-flight registration pass. A call joins the running pass only when that pass probes everything the call asks for: an unscoped pass covers a scoped call, but a pass limited to another instance is too narrow, so the caller waits for it to settle and then runs its own full pass.

## Live status tags

Open one `GET /api/events` stream, for the llama-swap instance behind the model you selected, in the interactive (TUI) session only — the picker does not exist in print or JSON mode. Switching to a model of another llama-swap instance moves the stream to that instance; switching to a model this extension does not own closes it. A multi-instance config therefore pays one connection, and a provider you are not using costs nothing: it is never watched, so a dead one cannot sit there reconnecting, and a healthy one cannot wake your picker.

The trade-off is staleness on the providers you are not using. A pass triggered by a status report, or by the first response from a model, probes only the instance behind it and re-registers that one provider. The others keep the tags their last catalog probe left them, so a model that starts loading in an idle provider shows its new tag on the next of those — opening `/model`, `/models`, `pi update --models`, a provider switch, or `/llama-swap-refresh` — not at once.

llama-swap serves the stream from its own process, so it reports the same thing for every backend — basalt, llamacpp, strata — and for the models behind a proxy. The stream carries the full status snapshot of every configured model on that instance. On connect and on every reconnect, the first snapshot fires one reconciliation refresh — stale live tags are worse than one extra fetch, and it is what catches a model that changed state before the stream opened. After that the watcher reports only the models whose state changed, and a state change in a model this instance never published is ignored: a peer, or an idle upstream you do not list, cannot wake the picker. That instance's provider then re-registers a beat later, so the picker shows `[🟡 starting]` and `[🟢 running]` as the engine progresses, without waiting for the next provider response. Reports are coalesced into one refresh (300 ms window), and the window does not slide, so a busy stream cannot postpone it.

The stream is best-effort: the extension makes one connect attempt per session. A stream that never opens — a vhost that blocks `/api/events`, a refused port — gets that one attempt. The extension shows one warning toast that live model tags are off and that this is harmless, logs the same line to stderr, and leaves the instance alone for the rest of the session: the catalog probes keep the model tags current. This covers transient failures too: a rig still asleep at session start, or a network blip, ends the live tags for that session. The next session tries again.

A stream that opened and later dropped is retried after a capped exponential backoff (2 s, doubling to a 60 s cap, with ±25 % jitter so two sessions watching the same instance do not reconnect in step). A stream that stayed open gets the short delay back. Closing the session, or switching away from the watched instance, aborts the in-flight request and stops the retry loop. Loading progress (`loadingProgress`, `loadingMessage`) only appears when the upstream reports it — llama.cpp health checks report that shape, and a custom backend may not. The model tags do not need it.

## Catalog persistence

Every successful network refresh writes the catalog it just registered through pi's own `context.publish({ persist })` hook — a tag-free snapshot (`id`, `name`, `api`, `baseUrl`, capabilities, `checkedAt`). pi stores it provider-scoped and hands it back as `context.stored` on later refreshes. An offline restore therefore shows the last known catalog even in a fresh session, instead of an empty picker. The persisted copy never carries `[🟢 running]` tags: re-tagging happens from the live state, and a stale tag in a stored list would lie about a model that is not running. An offline restore serves the newest catalog this process knows: when this session already probed the instance after `checkedAt`, its own list wins, tags included. Persisting is best-effort — a store failure logs a warning and leaves the live refresh untouched.

## Instance health
A catalog refresh probes every configured instance independently, so one dead instance doesn't spam errors or block the healthy ones. Status-driven and first-response probes reach only the one instance behind the report or the response, so a provider you are not using is left alone on those passes; its tags refresh when a catalog probe reaches it:

- **` [⛔ down]` tag**: when an instance fails a refresh, its last known model list is re-registered with a trailing ` [⛔ down]` tag (replacing the `[🟢 running]`/`[🟡 starting]`/`[🟠 stopping]` tag). The tag drops automatically once the instance answers again. An instance that never succeeded (e.g. down at boot) registers empty, and each catalog refresh then reports the failure through pi's own refresh error instead of inventing tags. Cancelling a refresh (closing the picker) is not treated as an outage.
- **One warning per failure**: a new or changed per-instance error fires a single warning notification; the same error repeating stays silent. An instance that recovers gets one info notice.
- **Failures at boot are quiet**: an instance already down when pi starts is not warned about — it shows via the `[⛔ down]` picker tag (or an empty provider) and you get the recovery notice once it comes back.
- **Response-driven retries (no background timers)**: while the *own* instance of a model is down, or its process state is still `starting`/`stopping`, the next provider response re-probes — that instance only, not its siblings. Each retry costs up to the 3s fetch timeout until the instance recovers. Probes also run at startup, when pi refreshes catalogs (opening the `/model` picker, `/models`, `pi update --models`), on provider switch (30s cooldown), and via `/llama-swap-refresh`; those passes probe every instance.
- A sibling instance's failure never blocks settling or re-probing of a healthy instance — health is judged per instance. `/llama-swap-refresh` always replies with a status line, even for an already-warned error.
## Requirements

- [pi](https://github.com/earendil-works/pi) coding agent (`@earendil-works/pi-coding-agent`) — see its docs for the Node.js requirement
- [llama-swap](https://github.com/mostlygeek/llama-swap) running and reachable

## Quick start

```bash
# Terminal 1: start llama-swap (example)
llama-swap --config ~/llama-swap/config.yaml --listen 127.0.0.1:8080

# Terminal 2: load extension
cd /path/to/pi-llama-swap
pi -e .
```

In pi: `/model` → pick `llama-swap/your-model-id`.

### Commands

| Command | Args | Description |
|---------|------|-------------|
| `/llama-swap-refresh` | — | Re-probe running llama-swap models and re-register capability flags (reasoning, vision, context). Also re-reads the config file, so no restart is needed after edits. |
| `/llama-swap-set-context-length` | `<number>` or `auto` | Override context window for the current model (`auto` removes override and uses auto-detection) |

Verify from CLI:

```bash
pi -e . --list-models | grep llama-swap
curl http://127.0.0.1:8080/v1/models
```

## Configuration

### Defaults

| Setting | Default |
|---------|---------|
| Origin | `http://127.0.0.1` |
| Port | `8080` |
| Base URL | `http://127.0.0.1:8080/v1` |

No config file needed when llama-swap runs on the defaults above.

### Config file

Create `<agent-dir>/pi-llama-swap.json` to override defaults. `<agent-dir>` is pi's agent directory: `~/.pi/agent`, or wherever `PI_CODING_AGENT_DIR` points. One instance (legacy shape):

```json
{
  "origin": "http://127.0.0.1",
  "port": 8080,
  "apiKey": "optional-key",
  "preserveThinking": false,
  "contextOverrides": {
    "my-model": 32768
  },
  "maxTokensOverrides": {
    "my-model": 8192
  }
}
```

Multiple llama-swap servers — use the `instances` array. Each entry registers its own pi provider (visible in `/model`):

```json
{
  "instances": [
    { "id": "llama-swap", "origin": "http://192.168.1.10", "port": 8080, "apiKey": "key-1" },
    { "id": "llama-swap-big", "name": "Llama Swap Big", "origin": "http://192.168.1.11", "port": 8081 }
  ]
}
```

| Field | Description |
|-------|-------------|
| `id` | Provider id registered in pi (unique). Default: `llama-swap`, `llama-swap-2`, … |
| `name` | Provider name shown in pi. Default: `Llama Swap`, `Llama Swap 2`, … |
| `origin` | Scheme + host (e.g. `http://192.168.1.10`) |
| `port` | TCP port (1–65535) |
| `basePath` | API path prefix (default `/v1`; normalized to end with `/v1`). The path in front of `/v1` is the mount: management probes (`/running`, `/props`, `/upstream`, `/api/events`) are reached under it too, so `/llama/v1` probes `/llama/running`. |
| `apiKey` | Bearer token when llama-swap uses `apiKeys` |
| `contextOverrides` | Per-model context overrides (model id → tokens). Use `/llama-swap-set-context-length` instead of editing manually. |
| `maxTokensOverrides` | Per-model max output-token overrides (model id prefix → tokens). `maxTokens` is the output budget pi reads; the default is half the context window, which doubles as the budget for models nothing reports. Longest matching prefix wins; beats every discovered value. |
| `preserveThinking` | Set `false` to stop replaying past assistant thinking into each request. Absent or `true` keeps today's behaviour. Only `false` sends the `preserve_thinking` / `preserve_reasoning` chat-template kwargs — see [Preserve thinking](#preserve-thinking). |
| `preserveThinkingOverrides` | Per-model override of `preserveThinking` (model id → boolean). Wins over the instance-level value for the models it names. |
| `modelCapabilities` | Auto-generated cache of discovered capabilities (model id → `{reasoning, reasoningEfforts, imageInput, contextWindow, maxTokens, answerNow, engine, engineBuild}`). Written by the extension; safe to edit or delete. |

Load order: **defaults → `<agent-dir>/pi-llama-swap.json` → environment variables**.

### Context window (per model)

Context size is auto-detected from llama-swap's `/v1/models` and `/running` endpoints, with previously discovered values cached in `modelCapabilities` filling in for models that are not running, and a default of **256K** when nothing reports a value. User overrides set via `/llama-swap-set-context-length` take precedence over all auto-detected values.

### Model capabilities cache

Discovered per-model capabilities — reasoning (thinking) support, the `reasoning_effort` levels the chat template or the engine's model card names, image input, context window, max output tokens, the answer-now capability, and the engine name and build string — are cached in the config file under `modelCapabilities` (per instance). The cache is:

- **Written** on every successful provider refresh: at startup (from the `/v1/models` entries, which cover models that are not loaded, plus `/props` for models already running) and after the first response of each model (once it is loaded and `/props` is readable).
- **Used** at startup for models that are not currently running, so pi knows e.g. thinking support *before* the first request.
- **Merged** per field: previously cached fields are kept unless re-discovered. A discovered `false` or a field the engine did not report never overwrites a cached `true` — `/props` has no vision field on older llama-server builds, a model whose multimodal projector is not loaded right now reports `false`, and a non-llama.cpp engine reports nothing about thinking, none of which should demote a capable model.

For a running model, `/props` is fetched from three URLs in order, and the first answer wins: the
engine's own `proxy` address from `/running`, then llama-swap's `/props?model=<id>`, then llama-swap's
`/upstream/<id>/props`. The proxy address is a loopback port on the llama-swap host, so it fails when
llama-swap runs on another machine. llama-swap passes `/props?model=<id>` to the engine with the model
id unchanged, so an engine that names its backends on the engine side rejects it and answers `model
not found`; a Strata backend does this. The third URL
carries the llama-swap id in the path, so llama-swap selects the backend and forwards a request that
names no model. Neither probe loads a model: `?model=` carries `autoload=false`, which makes llama-swap
answer 409 instead of starting one, and `/upstream/<id>/props` runs only after that probe answers 404
for a model `/running` reported ready. A reverse proxy in front of llama-swap must forward
`/upstream/<id>/props` for that probe to work.
A ready model whose `/props` answered but named no template vocabulary is also asked for its
model card at `/upstream/<id>/v1/models/<id>`: engines that hide the template text behind a
local-operator gate (radiance does) publish the effort levels they probed at startup there
instead. The same ready-and-answered gate applies, and the reverse proxy must forward the
`/upstream/` prefix for the probe to work. The probe costs one request per refresh for every
ready model whose `/props` names no template vocabulary.
Precedence (highest wins): user `contextOverrides` > live detection (`/running` + `/props`) > `/v1/models` entries > cache > defaults (256K context; max tokens default to half the context window, since servers typically run llama.cpp with `n_predict -1`). Image input is the exception: a `true` from **any** source wins, because llama-swap declares it per model in `/v1/models` even when the model is unloaded.

Max output tokens have a second user override: `maxTokensOverrides`, a prefix map of model id → tokens. Keys are prefixes — a model id matches any key it starts with — and the longest matching key wins, so `"llama": 8192` covers `llama-3-8b` and `"llama-3": 16384` beats it for `llama-3-8b`. The override beats every discovered value, including the cached one, and is re-applied to a restored catalog on a later offline session. It is not written to the `modelCapabilities` cache — it is a static setting, not a discovered fact. An unknown model id with no matching prefix is unchanged.

Two guardrails. First, prefixes are broad: a key like `"llama"` applies to every `llama*` model, so keep keys as tight as your list allows — the exact model id is the narrowest. Second, pi's own `models.json` `modelOverrides` win over this extension: pi merges user-config overrides after the extension returns the model list, so an `maxTokens` you set there for the same model replaces the extension's value. Set the extension's override for backbone-wide values, and pi's override for per-model exceptions.

Values are validated at load: a non-integer or non-positive entry is dropped, not honoured.

You can delete the `modelCapabilities` block at any time — it rebuilds as models are used.

### Preserve thinking

In a long tool loop, llama.cpp replays each assistant turn's thinking into the next request. The
model then reads its own earlier guesses as things it already proved. Local Qwen models start
inventing facts about the session: "the user keeps repeating", "junk is injected between my calls".
State one of those once and the model keeps citing it for the rest of the session.

Set `preserveThinking: false` to stop the replay. The extension then adds two chat-template kwargs to
each request: `preserve_thinking: false` and `preserve_reasoning: false`. I checked both names against
the engines I run: llama.cpp Qwen templates read the first, and the basalt and strata serve wrappers
read the second. An engine that knows neither ignores both, so one key covers every engine tested
here. These are template kwargs, not sampling overrides, and they do not change what pi sends for
reasoning effort.

Set the key on the instance, or per model with `preserveThinkingOverrides`. The per-model value wins
for the ids it names:

```json
{
  "preserveThinking": false,
  "preserveThinkingOverrides": {
    "llama-swap/qwen3.8-flash-next": true
  }
}
```

Set `preserveThinking: false` for llama.cpp Qwen and for `*-basalt` / `*-strata` models. Leave the key
out, or set it to `true`, and every request stays byte for byte what this extension sent before.

Set the key if long sessions drift. In my own long sessions, replayed thinking is where those false
premises came from, and turning it off removed them there. Each assistant turn that had replayed
thinking also came back 565 prompt tokens smaller. These are observations from one machine and one
model, not a benchmark. Another template can answer differently.

Two limits:

- **The model must be a thinking model.** The extension adds these kwargs only to the compat block it
  builds for a model it detects as reasoning-capable. A model registered as text-only gets no compat
  block, so the key does nothing there. The extension caches `modelCapabilities.<model>.reasoning`,
  and a cached `true` survives a probe that reads nothing, so check that field before you debug.
- **`models.json` has the last word.** Pi merges your `compat.chatTemplateKwargs` and your
  `modelOverrides` over the extension's, so a `preserve_thinking` you set there wins for that model.
  Remove those two keys from `models.json` when you turn this on. A `models[]` entry for a model id
  replaces the model outright, so do not add one for a model you set `preserveThinking` on.

The Inkling 2 template I tested keeps replaying thinking. It writes `message.reasoning_content` into
every request with both kwargs present, and this extension cannot rewrite the messages pi already
built. Its `/props` even reports `supports_preserve_reasoning: true`, so do not read that flag as a
promise.

Pi reads model metadata when the `/model` picker opens. Open `/model` or restart pi after you edit the
config; a session already in flight keeps the setting it started with.

### Engine

pi-llama-swap names the engine behind a model from the signals its `/props` shows, and caches that name in `modelCapabilities.<model>.engine`.

| Signal in `/props` | Cached value |
|--------------------|--------------|
| A `basalt` block | `basalt` |
| `build_info` starting with `strata` | `strata` |
| `build_info` like `b9468-354ebac8` | `llamacpp` |
| None of these | Nothing is written |

The build string is cached as written in `modelCapabilities.<model>.engineBuild`, for a named engine only. Nothing here parses it, so another extension can read the build number itself. `pi-answer-now` reads `engine`, `engineBuild`, and `answerNow` from this file to choose how to end a running reply's thinking.

The name is the last engine detected. It goes stale when an alias is swapped to a backend that sends no engine signal, because pi-llama-swap then has nothing to write. An absent field means no engine signal was read — not that the engine is known to be something else. The signals are heuristics: a fork that copies llama.cpp's `b<digits>` build string is named `llamacpp`.

pi-llama-swap does not configure the engine. It sends no reasoning budget and no other sampling override. A reasoning budget belongs in the engine's own config, such as `basalt_config.json`, or in pi's `modelOverrides` under `samplingParams`:

```json
"modelOverrides": {
  "llama-swap/qwen3.8-flash-next": {
    "samplingParams": { "reasoning_budget_tokens": 8192 }
  }
}
```

Keep the budget below pi's `max_tokens` when the engine caps the whole reply at it. Basalt stops the decode pass at the budget, so a budget near or above `max_tokens` truncates the answer, and no budget at all lets a model that keeps thinking use the whole window and return no answer.

### Environment variables

Optional runtime overrides (highest precedence):

| Variable | Purpose |
|----------|---------|
| `LLAMA_SWAP_URL` | Origin URL (scheme + host, optional port/path) — applied to the first instance |
| `LLAMA_SWAP_PORT` | Port override — applied to the first instance |
| `LLAMA_SWAP_API_KEY` | API key override — applied to the first instance |

## Auth

If llama-swap uses `apiKeys` in its config, set `"apiKey"` in `pi-llama-swap.json` or `LLAMA_SWAP_API_KEY`.

Without a key, extension uses placeholder `local-no-auth` so models appear in `/model`. Pi may send `Authorization: Bearer local-no-auth`; most unsecured local installs ignore it.

When the config file stores API keys, restrict its permissions:

```bash
chmod 600 "${PI_CODING_AGENT_DIR:-$HOME/.pi/agent}/pi-llama-swap.json"
```

## Troubleshooting

| Symptom | What to try |
|---------|-------------|
| `Cannot reach llama-swap` | Start llama-swap; check `origin`/`port` in config file |
| HTTP 401 | Set `apiKey` in config or `LLAMA_SWAP_API_KEY` |
| 0 models | Ensure models in llama-swap config; `curl http://127.0.0.1:8080/v1/models` |
| Extension loads but chat fails | Confirm model id; first request may load model (slow) |
| Models show ` [⛔ down]` | That instance didn't answer the last probe; check it's running. Recovers automatically on the next probe |
| Config ignored | File must be `<agent-dir>/pi-llama-swap.json`; run `/llama-swap-refresh` after edits (or `/reload`/restart pi) |
| Images vanish from requests (`(image omitted: model does not support images)` in the llama-swap trace) | pi strips them when the model is registered text-only. Declare vision in llama-swap (`capabilities.in: [text, image]`) so `/v1/models` reports `architecture.input_modalities`, then run `/llama-swap-refresh` |

## Project layout

```
pi-llama-swap/
├── index.ts          # Extension entry
├── lib/
│   ├── config.ts     # Load <agent-dir>/pi-llama-swap.json
│   ├── url.ts        # URL building
│   ├── client.ts     # GET /v1/models
│   ├── context.ts    # Context window from llama-swap APIs
│   ├── provider.ts   # registerProvider
│   └── types.ts
├── package.json
├── biome.json        # Lint + format config (Biome)
└── README.md
```

## Testing

The extension ships with a [Vitest](https://vitest.dev) unit-test suite under `tests/` — one file per module in `lib/` plus the extension entry. Tests assert the *intent* of each function (its documented contract and edge cases), not merely that the current implementation passes, so a behaviour change that breaks a contract fails the suite.

```bash
npm test        # run the full suite
npm run check   # lint (Biome) + tests + type-check
npm run lint    # Biome lint + format check only
npm run lint:fix  # apply Biome fixes
npm run format  # Biome formatting only
```

Strategy:

- **Pure functions** (`lib/url.ts`, the resolvers and mappers in `lib/context.ts`) are tested directly against their contracts, including edge cases (out-of-range ports, malformed entries, numeric-string coercion).
- **External boundaries are mocked, never hit for real:** global `fetch` is stubbed for the model client and the `/running`/`/props` probes, `node:fs/promises` + `node:os` for the config file, and `vi.mock` covers the `client`/`config`/`provider` module seams. No test touches the network, the real filesystem, or a live llama-swap.
- **Stateful modules** (`config.ts`, `provider.ts`, `index.ts`) hold module-level singletons (write lock, in-flight refresh, warned-once flag). Tests reset module state with `vi.resetModules()` and re-import fresh instances so that state cannot leak between tests.

`tests/`, `vitest.config.ts`, and `TODO.md` are excluded from the published npm package via the `files` field in `package.json`.

## License

Apache-2.0 — see [LICENSE](LICENSE).
