# Changelog

Pi shows this package's changelog on the launch after an update. It reads `CHANGELOG.md` from the
package root and prints the version sections newer than the version it last recorded, under
"Extension Updates". It matches `## ` followed by three dot-separated numbers, so keep the heading
form `## X.Y.Z — YYYY-MM-DD` and put the newest section first. `## Unreleased` is not an entry: it
is staging for the next release. See `AGENTS.md` for the rules.

## 0.8.0 — 2026-12-10

- A model id that never appears in `/running` — a proxy alias, for example —
  now registers as thinking-capable when its `/v1/models` card answers
  `capabilities.reasoning` true. Before, only a live `/props` probe under the
  exact id could grant thinking, so the alias stayed text-only and pi refused
  to think on it. A strict `true` is the signal; a missing key, a `false`, or
  a non-boolean leaves the model unchanged.
- An alias now also gains the right thinking-level vocabulary. The extension
  reads `capabilities.reasoning_efforts` from the `/v1/models` card and maps
  pi's thinking levels onto those tiers. Before, the vocabulary came only
  from a live `/props` probe, which never runs under an id absent from
  `/running`, so the alias kept the default low/medium/xhigh map: a pi
  `medium` on a Qwen4 engine — whose template lists low/high/xhigh and no
  medium — sent a `medium` the template does not list. It now maps to `high`.
  The live probe still wins over the card for a loaded model, and the
  persisted cache fills only what the card leaves unset. As with the
  `reasoning` flag, a removed declaration leaves the levels the cache
  already holds in place.
- A closed model picker, or a newer refresh that supersedes an in-flight one,
  no longer logs "failed to persist the model catalog". Pi rejects the pending
  publish with an abort error in that case. The abort is routine, and the next
  refresh stores the catalog as before.
- The "status stream unavailable" line is gone. A stream that never opens
  is now a silent no-op: the watcher still tries once per session, but it
  logs nothing, and live model tags stay off for that session. Catalog
  probes still refresh the tags.
- A failed `/running` read is no longer silent. When the service is
  unreachable, answers with an error status, or returns an unusable body, the
  extension logs one line to stderr and leaves the running tags off. A later
  successful read re-arms the warning, so a new failure warns again. Before,
  the failure looked like "no models running": the catalog refreshed without
  tags, and nothing said why.

## 0.7.0 — 2026-12-06

- A model whose `/props` hides its chat template (radiance) no longer gets a
  guessed effort vocabulary. The extension now reads the effort levels from
  the engine's model card (`/upstream/<id>/v1/models/<id>`) when no template
  vocabulary was readable. A pi `medium` on such a model maps to the next
  lower level the template takes — `high` on radiance's low/high/xhigh ladder —
  instead of a `medium` the engine rejects.
- A dropped status stream no longer logs a retry line to stderr. The retry
  itself is unchanged: capped exponential backoff with jitter.
- A config load failure during a model switch prints one stderr line naming
  the instance, instead of two: the status watcher loads the config directly
  and reports the failure itself.

## 0.6.0 — 2026-12-06

- The status stream gets one connect attempt per session. When a stream never
  opens — a vhost that blocks `/api/events`, a refused port — the extension
  shows one warning toast that live model tags are off and that this is
  harmless, and leaves the instance alone for the rest of the session; the catalog probes
  keep the tags current. This covers transient failures too: a rig still
  asleep at session start, or a network blip, ends the live tags for that
  session. The next session tries again. A stream that opened and later
  dropped still retries after a capped exponential backoff.

## 0.5.0 — 2026-12-04

- Save `pi-llama-swap.json` atomically: a save writes a temporary file beside
  the config, flushes it to disk, and renames it over the target. A crash
  mid-save, or a second pi process saving at the same moment, can no longer
  leave a truncated or mixed config file behind; pi always reads either the
  old file or the new one in full.

- Watch the `/api/events` status stream of one instance instead of every configured one: the
  instance behind the model you selected. A multi-instance config pays a single connection, and a
  provider you are not using no longer reconnects when it is down or wakes your picker when it is
  not. Switching to a model of another llama-swap instance moves the stream; switching to a model
  of another provider closes it. Trade-off: the status tags (`[🟢 running]`, `[🟡 starting]`) of a
  provider you are not using stay as the last catalog probe left them, so they refresh when you
  switch to that provider or when a catalog refresh runs — opening `/model`, `/models`,
  `pi update --models`, or `/llama-swap-refresh`.

- Probe only the instance behind a status report or behind a model's first response, instead of
  every configured instance. A two-instance config sent a `/v1/models` probe, a `/running` probe
  and one `/props` per running model to both instances on each of those passes; it now sends them
  to one. Opening `/model` still probes every instance, because that goes through pi's catalog
  refresh and not through this path. Trade-off: a provider you are not switching to is left alone
  on those passes, so its `[⛔ down]` and `[🟢 running]` tags refresh when you switch to it, open
  the picker, or run `/llama-swap-refresh` — the same list the single status stream already
  follows. A provider recorded as down also keeps that record across a pass that did not probe it,
  so one outage warns once instead of once per pass.
- Read the `reasoning_effort` tiers from each model's chat template: the extension reads the
  tiers the template's text quotes, and maps pi's values onto the vocabulary it finds. A
  Qwen4-style template that lists `low`, `high` and `xhigh` with no `medium` gets `medium` mapped
  to `high` instead of sending a value the template does not list. Templates that name no
  vocabulary keep the default mapping: minimal/low → `low`, medium → `medium`, high → `xhigh`.
  The detected vocabulary is cached in `modelCapabilities.<model>.reasoningEfforts` and survives
  a probe that reads no template.

## 0.4.0 — 2026-11-26

- The catalog refresh hook now honours `context.allowNetwork`. Pi passes `allowNetwork: false`
  for the offline restore phase of a refresh (`PI_OFFLINE`, cache-only restore). There the hook
  neither probes nor registers: it serves the newest catalog it knows — this process's own probe
  when it is newer than pi's stored snapshot, the stored snapshot otherwise, then the last list it
  published — and an empty list when nothing was ever discovered. pi's own llama.cpp extension
  follows the same rule.
- Persist the catalog. A successful network refresh writes the list it registered through pi's own
  models store (tag-free, with `checkedAt`), so a fresh or offline session shows the current model
  list instead of an empty picker. Persisting is best-effort: a store failure is logged and the
  live refresh is kept.
- Watch `GET /api/events` for model state changes on the instance behind the model you selected.
  When a model starts loading or stops, the providers re-register a beat later, so the picker tags
  it `[🟡 starting]` / `[🟢 running]` as soon as llama-swap reports it, without waiting for the
  next response. Only the models whose state changed are reported, and a change in a model that
  instance never published starts no refresh. Reports share one 300 ms window, so one burst
  re-registers once. On connect and on every reconnect the watcher fires one reconciliation
  refresh. The stream is never fatal to a refresh. It reports the same status for every backend —
  basalt, llamacpp, strata — because llama-swap serves it, not the engines; loading progress still
  only appears when the upstream health-check reports it.
- Management probes (`/running`, `/props`, `/upstream`, `/api/events`) now use the mount the API
  base path sits under. Set `basePath` to `/llama/v1` and they reach `/llama/running` instead of
  `/running`, so an instance behind a proxy prefix works as well as the OpenAI API already did.
- A dropped `/api/events` stream retries with capped exponential backoff: 2 s, doubling to 60 s,
  with ±25 % jitter. A stream that stayed open gets the short delay back.
- New `maxTokensOverrides` config: model id prefix → tokens. Keys are prefixes, the longest
  matching key wins, and the override beats every discovered value (including the cached one). A
  model id with no matching prefix is unchanged. It is not written to the `modelCapabilities` cache.

## 0.3.0 — 2026-11-26

- Add `preserveThinking` and `preserveThinkingOverrides`. Set `preserveThinking: false` and the
  extension sends `preserve_thinking: false` and `preserve_reasoning: false` to the chat template of
  a reasoning-capable model, so llama.cpp stops replaying past assistant thinking into each request.
  That replay made long tool loops cite their own earlier guesses as fact. Absent or `true` keeps
  every request byte for byte as before. `preserveThinkingOverrides` sets the value for one model id
  and wins over the instance key. Set `false` for llama.cpp Qwen and `*-basalt` / `*-strata` models.
  Inkling 2 keeps replaying thinking: its template reads no kwarg.

- Name the engine behind a model. The extension reads each running model's `/props` and caches
  `engine` in `modelCapabilities` as `basalt`, `strata`, or `llamacpp`, with the engine's own build
  string in `engineBuild`. Other extensions read both fields from `pi-llama-swap.json` instead of
  probing the engine themselves; `pi-answer-now` uses them to pick its interrupt route and to arm a
  llama.cpp request. An absent `engine` means no engine signal was read, which is not the same as a
  model being known to run something else. A cached name is the last one detected: swapping an
  alias to a backend that sends no engine signal leaves the old name in place.
- The extension sends no sampling overrides to any model. A reasoning budget is set in the engine's
  own config, such as `basalt_config.json`, or in pi's `modelOverrides` under `samplingParams`. Keep
  a budget below pi's `max_tokens` when the engine caps the whole reply at it.
- Reads a running model's `/props` through llama-swap's `/upstream/<id>/props` when the engine's proxy
  address and llama-swap's `/props?model=<id>` both give no answer. llama-swap forwards that query to
  the engine unchanged, so an engine that serves `/props` only under its own model name rejects it —
  Strata answers `model not found` for a llama-swap id — and the model was left with no thinking
  support in pi. Neither probe loads a model: the `?model=` probe carries `autoload=false`, and the
  `/upstream/…` probe runs only after that one answers 404, and only for a model `/running` reported
  ready. A reverse proxy in front of llama-swap must forward that path.

