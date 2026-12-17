# STT-Suite

Speech-to-text as a small HTTP service in Docker, built on
[faster-whisper](https://github.com/SYSTRAN/faster-whisper) and NVIDIA
[Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3). One running container serves
every client on the machine — [AIfred Intelligence](https://github.com/Peuqui/AIfred-Intelligence)
and [Agent-Orc](https://github.com/Peuqui/Agent-Orc) use it for voice input.

STT-Suite is one half of a pair: it listens, [TTS-Suite](https://github.com/Peuqui/TTS-Suite)
speaks. Each is a service of its own that any program can use through a few HTTP calls, and
neither depends on the programs that use it. They share conventions: a `GET /health` on every
service, errors as JSON, and a README in German and in English. (The Docker container is called
`stt-suite`.)

[Deutsche Version](README.de.md)

- **Two engines, any mix per device:** Whisper (a size from `tiny` to `large-v3`) or Parakeet (fp32 or
  int8), set for the CPU and for the GPU independently: Parakeet int8 on the CPU and Whisper large-v3 on
  the GPU is as possible as the other way round. A request can override engine, model and precision.
- **CPU and GPU, chosen per request.** The CPU model stays loaded all the time (no load time,
  no VRAM). The GPU model is loaded on demand into the card with the most free VRAM and
  released again after a configurable idle time.
- **Exactly the model you chose.** `device=cuda` loads the configured GPU model or answers `503` when no
  card has the free VRAM it needs (`vram_mib.json`); nothing is substituted silently.
- **`device=auto` for a fallback you ask for:** it goes through a list you set (`auto_chain` in the
  configuration, on the web page under Configuration: entries of device, engine and model that can be
  moved, switched off, changed and added; at first the configured GPU model and then the configured CPU
  model). An entry has `host`, `device`, `engine`, `model` and `enabled`; `host` is `null` (this machine) or the name of a
  machine in `hosts` (see below). The first entry whose model is already loaded takes the request: an entry in front of it whose
  model is not (say the GPU worker ended after its idle time) is passed over for this recording, so that nobody waits
  for the load, and is loaded in the background for the next one once this recording is transcribed (the first of those that loads; on another machine
  through its `POST /warm`). If no entry is loaded, the list is walked from the top and loads as it goes. Whether an
  entry can load is decided from the table of VRAM needs and one `nvidia-smi` query, without loading anything on trial, and
  before a model in memory is let go: a model that cannot be loaded never costs the one that is. The answer names what
  transcribed and lists in `fallback` what could not and why, the entries passed over for a model that is not loaded
  included. `device=cpu` and `device=cuda` always load and wait as before.
- **A table of VRAM needs you measure.** The shipped values are estimates. The web page (tab Engines) has a burn-in
  button per model, like the TTS-Suite's: it loads the model onto a GPU, transcribes the recording that comes with the
  service (a good minute of speech, longer than the longest piece Parakeet works on) and takes the highest rise of the
  used memory; the result replaces the estimate and is kept in the state volume. A margin (`headroom_mib`, default
  256 MiB, tab Configuration) is added to every need and kept free on the card; make it smaller when a model just no
  longer fits, or let the list go on to the next smaller one.
- **Optional speaker diarization** with pyannote, on a second GPU, per request.
- A web page at `/` (it goes to `/ui/`; German and English, light and dark, like the TTS-Suite's): the models with their
  state on the CPU and the GPU, their need and buttons to release them and for the burn-in, the runtime configuration, and a test that
  transcribes a file or a recording from the microphone on the chosen device. It is plain HTML, CSS and JavaScript in
  `ui/` and uses the same HTTP calls as any other client.
- **The dictation button for every program that records speech.** The STT-Suite's logo as a round badge with its three
  phases (ready, taking speech in, transcribing) and the small GPU mark, in `ui/badge/` (`badge.svg`, `badge.css`; the
  colours are CSS variables a program sets). It is the one source: `python3 scripts/sync_ui.py` hands it (and the TTS-Suite's speaker button) to the programs in
  `scripts/ui-consumers.json` (which also lists who uses the service), `--check` shows where a copy is out of date. A program
  that needs it as picture files (a tray icon, a program icon) gets them from `scripts/render_badge_icons.py` (Chrome and Pillow).

## Requirements

- Docker with Compose
- For GPU use: an NVIDIA GPU and the NVIDIA Container Toolkit
- For speaker diarization only: a Hugging Face token with access to the pyannote models,
  stored in `~/.cache/huggingface/token` (for example via `huggingface-cli login`)

The compose file mounts `~/.cache/huggingface` read-only and reads the token from there.
Without a token file everything except diarization works as usual; add the token any time
and restart the container.

## Start

```
git clone https://github.com/Peuqui/STT-Suite.git && cd STT-Suite
docker compose up -d --build
curl http://localhost:5080/health
```

Without an NVIDIA GPU, or without its driver in Docker, the base file stops with “could not select device
driver "nvidia"”: add the CPU file, `docker compose -f docker-compose.yml -f docker-compose.cpu.yml up -d --build`
(it takes the GPU reservation away).

The service listens on port **5080**, by default on `127.0.0.1` only (for other machines see [Security](#security)). The
container shares the machine's network (`network_mode: host`), so that the service sees the address a request comes from.
Models are cached in the Docker volume `stt_suite_models` and survive rebuilds. The container restarts with Docker (`restart: unless-stopped`).

If the container loses the GPU it reached at its start (for example after Windows resumed from hibernation: `nvidia-smi` then fails), it answers the request without a GPU (503, or the next entry of the auto list) and restarts itself, so that Docker gives the new container the GPU access again. A GPU that was not reached at the start causes no restart.

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/transcribe` | Transcribe an audio file (multipart form, see below) |
| GET | `/health` | Readiness: `machine` (this machine's name, the hostname; also in `/status`), `version` (the suite's version, from the file `VERSION`; also in `/status`, the web page shows it in its header), `status`, `model_loaded`, loaded models per device (`gpu_loaded` is true only once the GPU worker is ready to transcribe, not while it still loads; `cpu_engine`/`cpu_model` and `gpu_engine`/`gpu_model` name the model in memory, else the configured one, the model as `large-v3` or `parakeet-fp32`), `gpu_busy`, `gpu_ttl_remaining_seconds` (null: no GPU worker or it never expires; a job in flight holds the whole idle time; the same in `/status`) |
| GET | `/status` | Detailed status and the full runtime configuration. `gpu_workers`: the GPU workers a dictation can run on, `[{"host", "engine", "model", "busy", "ttl_remaining_seconds"}]`: this machine's first (`host` = `machine`), then each machine of `hosts` that an enabled `cuda` entry of `auto_chain` uses and whose `GET /health` shows a loaded GPU worker (a machine that does not answer is missing). `gpu_loaded` and the other fields stay this machine's own |
| GET/POST | `/config` | Read or change the runtime configuration (JSON) |
| POST | `/replacements/sync` | Fetch the replacement list of the machines of `hosts` now and take over the newer one; answers `{"replacements_version"}`. A suite whose list was just changed asks the others with it. Needs the token |
| POST | `/replace` | A text through a replacement list without changing anything: JSON `{"text", "replacements"}` (the draft to try; left out: the saved list) answers `{"text"}`; `400` for a bad list. See [Replacements](#replacements) |
| GET | `/hosts` | The machines of `hosts` and whether their suite answers, asked in parallel (limit `host_probe_timeout_ms`): `{"hosts": [{"name", "url", "reachable", "error", "health"}]}`, `health` is the other side's `GET /health`, `error` the reason when it does not answer |
| GET | `/hosts/<name>/engines`, `/hosts/<name>/burn-in` | The other suite's `GET /engines` and `GET /burn-in` for the machine `<name>` (from `hosts`), passed through; the wait is `host_probe_timeout_ms`. Unknown name: `404` `unknown_host`; machine not reachable: `502` `host_unreachable` with the reason |
| POST | `/hosts/<name>/burn-in` | Starts the burn-in on that machine's suite (JSON `{"engine", "model"}`). It changes something, so it needs this service's token also on loopback. A refusal of the other side (`409` `burn_in_running`, `409` `gpu_busy`, `400` …) comes back with its status and body |
| GET | `/engines` | Every model of every engine: `engine`, `model`, `loaded_on` (devices), `needed_mib` (what a card must have free: need plus margin), `measured` (by a burn-in, else an estimate). Like the TTS-Suite's catalog |
| POST | `/warm` | Load a model on this machine without a recording, so that the next one finds it ready. JSON `{"device": "cpu" \| "cuda", "engine", "model", "quality"}`, the last three as for `/transcribe` (left out: the configured value of the device). Answers `200` `{"loaded": {"engine", "model"}}` when the model is in memory, `503` with the reason when it cannot be loaded now (the same rules as for a recording: no room, a big model loading, a burn-in), `400` for bad input. The suite of another machine calls it from its walk of the auto list; same access rules as `/transcribe` |
| POST | `/unload` | Unload the CPU models (the GPU workers: `/gpu/release`) |
| GET | `/gpu/holders` | The GPU workers that run (one that is still loading too, it already holds its card): `item`, `gpu_uuids` (the card it was started on), `memory_mib` (what the worker holds on its card now, CUDA context included), `busy` |
| POST | `/gpu/release` | JSON `{"items": ["gpu-worker", "diarize-worker"] \| "all", "force": false, "reason": "…"}`. One result per item: `released` (the process is proven ended), `not_running`, `busy` (left alone without force), `failed`. `200`, `409` when one is busy, `500` when one failed. With `force` a running transcription is told the reason and counts as "GPU unavailable": with `device=auto` it goes on on the CPU, with `device=cuda` it answers `503` with the reason. The common release API of the suites, used by [GPU-Orc](https://github.com/Peuqui/GPU-Orc) |
| POST, GET | `/burn-in` | `POST` with JSON `{"engine", "model"}` starts the measurement of one model in the background, `202`; `GET` shows how it stands (`running`, `engine`, `model`, `peak_mib`, `error`). `409` (`burn_in_running`, `gpu_busy`) while one runs or the GPU is transcribing. Like the TTS-Suite's |
| GET | `/`, `/ui/` | Web page: engines, configuration, test |

`POST /transcribe` takes a multipart form:

| Field | Meaning |
|---|---|
| `file` | Audio file (WAV, MP3, M4A, OGG, FLAC, WebM) |
| `device` | `cpu` (default), `cuda`, or `auto` (the fallback list above) |
| `language` | Language code such as `de` or `en`; default from the configuration |
| `diarize` | `1` to label speakers (default off) |
| `num_speakers` | Optional hint when the number of speakers is known |
| `speech_span` | `1` to get `speech_start` and `speech_end` in the answer: seconds from the start of the recording to the beginning of the first and the end of the last recognised word (both `null` when no word was recognised); default off |
| `replace` | `0` to get the text as the engine wrote it, without the [replacement list](#replacements); default on |
| `engine` | `whisper` or `parakeet`; default the engine configured for the device (`cpu_engine`, `gpu_engine`) |
| `model` | Whisper only: a size such as `medium`; default `cpu_model` or `gpu_model`, by device |
| `quality` | Parakeet only: `fp32` or `int8`; default `cpu_quality` or `gpu_quality`, by device |

The answer is JSON with `text`, the time taken, the device and the engine used and its model (`model` for
Whisper, `quality` for Parakeet) and `host`, the machine that transcribed (always a name: the hostname, `machine` in `/health`, for this machine, else the name from `hosts`); after a fallback also
`fallback`, the list of what could not take the request, each with `tried` (another machine's name in front) and
`reason`. Errors: `400` for a missing file or an invalid value, `503` when no candidate can take the request (the GPU has
no room or is busy with another model, another machine is off or refuses; `detail` names all reasons), `500` otherwise. A refusal is JSON `{"error": <code>, "detail": <text>}`,
like the TTS-Suite's; the codes are `bad_request`, `unauthorized` (`401`, see [Security](#security)), `unavailable`, `gpu_busy`,
`model_loading`, `burn_in_running`, `decode_failed` and `transcription_failed`.

```
curl -F file=@speech.webm -F device=cuda http://localhost:5080/transcribe
```

## Updating from before 22 November 2026

Every entry of a saved `auto_chain` needs a `host` now (`null` = this machine). The service does not mend an older list: it stops
at the start and says so; add `"host": null` to each entry in the state volume's `config.json`.

## Updating from before 5 November 2026

The container runs in the machine's network instead of behind a published port, and `host.docker.internal` no longer exists
in it: set `STT_GPU_ORC_URL=http://127.0.0.1:5070` in your `.env`. A call that changes something (`POST /config`,
`POST /burn-in`) now needs the token, also from the same machine; without a token file the service refuses it (see
[Security](#security)). Then `docker compose up -d --build`.

## Updating from before 12 October 2026

Engine, model and precision are now set per device: `STT_ENGINE` became `STT_CPU_ENGINE` and `STT_GPU_ENGINE`, and
`WHISPER_GPU_MIN_MODEL` is gone (the GPU no longer steps down by itself; `device=auto` and its list do that when you
ask). Rename the variable in your `.env`. The settings of the whole service lost their `WHISPER_` prefix too: `WHISPER_GPU_TTL_MINUTES`, `WHISPER_LANGUAGE`, `WHISPER_EAGER_LOAD`, `WHISPER_GPU_RESULT_TIMEOUT_S` and `WHISPER_NUM_SPEAKERS` are now `STT_GPU_TTL_MINUTES`, `STT_LANGUAGE`, `STT_EAGER_LOAD`, `STT_GPU_RESULT_TIMEOUT_S` and `STT_NUM_SPEAKERS` (those that only concern the Whisper engine, such as `WHISPER_MODEL`, keep their names). Settings already saved in the state volume (`/state/config.json`) hold the old
key `engine`, which the service refuses at start: replace it by `cpu_engine` and `gpu_engine` with the same value, or
delete the file to return to the `.env`. The container, the image and the volumes were renamed as well: `whisper-stt` became `stt-suite`, `whisper_models` became
`stt_suite_models` and `whisper_state` became `stt_suite_state`. Remove the old container (`docker rm -f whisper-stt`), start the
new one once (`docker compose up --no-start`, which makes the new volumes) and copy the contents of the two old volumes into
them (for example `docker run --rm -v whisper_models:/from:ro -v stt_suite_models:/to --entrypoint cp stt-suite -a /from/. /to/`),
or the models are downloaded again and the settings start from the `.env`. A fresh installation has nothing to change.

## Configuration

Set in `docker-compose.yml` or as environment variables when starting compose:

Tests: `python3 -m venv .venv && .venv/bin/pip install -r requirements-test.txt && .venv/bin/python -m pytest tests`.

| Variable | Default | Meaning |
|---|---|---|
| `WHISPER_MODEL` | `medium` | Model on the CPU (and the GPU default when `WHISPER_GPU_MODEL` is unset) |
| `WHISPER_CPU_MODEL` | `WHISPER_MODEL` | Model on the CPU |
| `WHISPER_GPU_MODEL` | `large-v3` | Whisper size on the GPU |
| `STT_GPU_TTL_MINUTES` | `30` | Idle minutes until the GPU worker is stopped and its VRAM freed; `0` keeps it |
| `STT_GPU_PLACEMENT_LOCK` | unset | Lock file (inside the container, e.g. `/gpu-placement/placement.lock`, in the directory `STT_GPU_PLACEMENT_DIR` of the host mounted there) that this service and the TTS-Suite lock with `flock` while they choose a card and load onto it. Two services starting together then do not pick the same card. Unset = off; the file must exist and be writable |
| `STT_HOST` | `127.0.0.1` | Where the service listens. Another address (`0.0.0.0` for all) lets other machines in and requires the token; without a token file the service then does not start |
| `STT_PORT` | `5080` | The service's port (not 5052: the container shares the machine's network) |
| `STT_TOKEN_DIR` / `STT_TOKEN_FILE` | unset | Directory of the token file on the machine (mounted read-only at `/stt-token`) and the file inside the container, e.g. `~/.config/stt-suite` and `/stt-token/token`. See [Security](#security) |
| `STT_GPU_ORC_URL` | unset | The GPU-Orc of this machine (`http://127.0.0.1:5070`; one on another address also needs `STT_GPU_ORC_DIR` and `STT_GPU_ORC_TOKEN_FILE`): before a model goes on a card the suite asks `GET /loading` (through `gpu_orc_client.py`, a copy of the shared client from [GPU-Orc](https://github.com/Peuqui/GPU-Orc), `clients/python/`; change it there, not here). While a big model loads, somebody holds the cards (`POST /hold`) or without a usable answer the GPU counts as unavailable: `device=auto` goes on down to the CPU, `device=cuda` answers `503` |
| `STT_LANGUAGE` | `de` | Default language (`auto` detects it) |
| `STT_EAGER_LOAD` | `1` | Load the CPU model at start |
| `STT_CONFIG_FILE` | `/state/config.json` | Where settings changed via `/config` are kept (volume `stt_suite_state`). The environment only gives the first defaults; once this file exists it wins. Delete it to return to the environment |
| `WHISPER_CPU_COMPUTE` / `WHISPER_GPU_COMPUTE` | `int8` / `float16` | Compute types |
| `DIARIZE_MODEL` | `pyannote/speaker-diarization-community-1` | Diarization pipeline |
| `STT_CPU_ENGINE` / `STT_GPU_ENGINE` | `whisper` / `whisper` | Engine on the CPU / the GPU when a request names none: `whisper` or `parakeet` |
| `STT_CPU_QUALITY` / `STT_GPU_QUALITY` | `fp32` / `fp32` | Parakeet precision on the CPU / the GPU when a request names none: `fp32` or `int8` |
| `PARAKEET_CHUNK_S` / `PARAKEET_MERGE_SILENCE_MS` | `60` / `5000` | Parakeet cuts audio at speech pauses into chunks of at most this length, merging pauses shorter than this |
| `PARAKEET_BATCH` | `1` | How many chunks Parakeet recognizes at once. At 1 a long recording needs no more VRAM than one chunk, and the burn-in (with a recording of at least `PARAKEET_CHUNK_S`) measures exactly that bound; above 1 the need grows with the length, up to that multiple |
| `STT_VRAM_FILE` | `vram_mib.json` | Free VRAM (MiB) a card needs before a model is loaded on it, per Whisper size and Parakeet precision: estimates, replaced by what a burn-in measured |
| `STT_VRAM_MEASURED_FILE` | `/state/vram_measured.json` | Where the measured needs are kept (volume `stt_suite_state`); delete it to return to the estimates |
| `STT_HOST_PROBE_TIMEOUT_MS` | `300` | First value of `host_probe_timeout_ms`: how long the suite waits for another machine's `GET /health`; a machine that is off never answers, the short limit decides that fast (at least 50) |
| `STT_REPLACEMENTS_SYNC_INTERVAL_S` | `60` | First value of `replacements_sync_interval_s`: how often (s) the suite asks the machines of `hosts` for their [replacement list](#replacements) (at least 5) |
| `STT_HOST_TIMEOUT_S` | as `STT_GPU_RESULT_TIMEOUT_S` | First value of `host_timeout_s`: how long another machine may take for the transcription (at least 1) |
| `STT_HEADROOM_MIB` | `256` | The margin: free VRAM kept on a card beyond what a model needs; also set on the web page |
| `STT_MEMORY_LIMIT` | `16g` | Memory the container may use, with no swap on top: the CPU model stays in RAM instead of being swapped out in pauses (which made the first dictation after a pause seconds slower). Hard limit: above it the kernel ends a process in the container, so keep it well above the peak |

Available models: `tiny`, `base`, `small`, `medium`, `large-v3`.

## Choosing an engine

Measured on four one-minute excerpts of German audiobooks (different narrators); seconds per
minute of audio, lower is better:

| Engine | Device | Time (s) |
|---|---|---|
| Parakeet fp32 | GPU (V100) | 0.25 |
| Whisper large-v3 | GPU | 2.0–3.7 |
| Parakeet int8 | CPU | 2.5–3.8 |
| Parakeet fp32 | CPU | 2.8–5.1 |
| Whisper medium | CPU | 12.5–22.7 |

Quality, read by hand: Whisper large-v3 is best on names and grammar, but on one excerpt it
(and Whisper medium) dropped half the text. Parakeet fp32 came close to large-v3 and never
dropped anything; int8 makes more word errors (about Whisper medium's level). Parakeet covers
25 European languages and detects the language itself — for other languages use Whisper.

Parakeet needs no Hugging Face token; its model (≈3 GB, both qualities) is downloaded into
the model volume on first use.

## Security

As at the TTS-Suite: a caller on this machine (loopback) transcribes and asks (every `GET`, and `/unload` and `/gpu/release`)
without a token. A command that changes something (`POST /config`, `POST /burn-in`) always needs the token, also on this machine,
since every program there reaches localhost. A caller on another machine needs it for everything except the web page and
`/health`. The token goes in the header `X-STT-Suite-Token` (not `Authorization`: behind a reverse proxy with its own login that
header belongs to the proxy); on the web page it is entered once at the top and kept in that browser.

Make the token (Python only, nothing to install) and put it into the `.env`:

```
python3 auth.py token ~/.config/stt-suite/token
```

```
STT_TOKEN_DIR=/home/<you>/.config/stt-suite
STT_TOKEN_FILE=/stt-token/token
```

Only with a token can the service be opened to other machines: `STT_HOST=0.0.0.0` (or one address). Without one it refuses that at
the start. The connection itself is not encrypted; outside a trusted network put it behind a reverse proxy with HTTPS.

## Other machines

The auto list can hand a recording to the same suite on another machine (Aragon, say, when a large model fills
this machine's graphics memory). The setting `hosts` lists them: `[{"name": "Aragon", "url": "http://aragon:5080",
"token_file": "/path/to/token"}]` (the token file holds that machine's token; see [Security](#security)). An entry of
`auto_chain` with `"host": "Aragon"` goes there: the suite asks `GET /health` (limit `host_probe_timeout_ms`), then sends the
recording to `POST /transcribe` with the entry's `device`, `engine` and `model`, and takes the answer over (limit
`host_timeout_s`). That `GET /health` is asked once per machine and recording: the walk of the auto list asks it first, to see whether the entry's model is loaded there (see `device=auto` above), and the hand-over uses the same answer; a machine that does not answer has all its entries passed over and none of them warmed, and a model that is not loaded there is loaded by `POST /warm` in the background (wait `host_timeout_s`). If the machine is off, does not answer in time or answers with anything but `200`, the list goes on with
the next entry. A machine that does not answer `GET /health` at all is not asked again within the same request: its other
entries are passed over too (one that answers but refuses, such as a `503` for a full card, keeps them). Speaker labels (`diarize=1`) and the speech span (`speech_span=1`) are made by the machine that transcribes. `device=cuda` and `device=cpu`
always mean this machine. On the web page: tab Configuration, section "Machines" (name, address, token file as a path inside
the container, the two waits) and in the automatic list a choice of machine per entry; an entry using a machine missing above is
marked and Save is greyed out. Tab Engines: one section per machine, all built alike ("This machine", then the names from `hosts`) with reachable or not (with the reason and the address; `GET /hosts`, refreshed with the rest), the progress of a burn-in and the model table (engine, model, state, need, source, buttons); the measurement runs on that machine. "Release" and "Release all" exist only in this machine's section; another machine's models are released by its GPU-Orc. One burn-in per machine is enough, not one per card: Parakeet fp32 measured 3720 MiB on the 3090 Ti and 3714 MiB on the Mini. Tab Test: the answer names the machine and lists the fallback. Background and plan, in German: [docs/PLAN-ANDERE-RECHNER.de.md](docs/PLAN-ANDERE-RECHNER.de.md).

## Replacements

Words the recognition gets wrong, names above all (`Falscode` instead of `VS Code`), are corrected by the setting
`replacements`: a list of rules, each with `replacement` (what is written instead) and either `variants` (whole words, case
ignored, any whitespace between the words of a variant: `{"variants": ["Komm mit", "Kommit"], "replacement": "commit"}`) or
`pattern` (a regular expression in Python's `re` syntax, for what variants cannot say: `{"pattern": "(?i)\\bagent[ -]?org?\\b",
"replacement": "Agent-Orc"}`). The rules go over the text from the top down, each over the result of the one before; a `$` or a
backslash in the replacement is written as it stands. A rule with neither or both of `variants` and `pattern`, an empty variant,
an empty pattern or a pattern that is no regular expression is refused (`400`), and so is a saved list that has one.

The list goes over `text` and `text_speakers` of every answer the machine transcribed itself, right before it is returned. What
another machine of `hosts` transcribed comes back as it is and is passed on unchanged: that machine applied its own list, so
every machine is set up alike (same code, same list), in whichever direction a recording travels. The request's `replace` goes
along with the recording, so a request with `replace=0` gets the text as the engine wrote it, on any machine. (A machine without
this feature ignores it and returns the plain text.) `POST /replace` tries a list on a text without saving it.
The setting `replacements_in_prompt` also appends the words the rules write to Whisper's initial prompt, so that the engine gets
them right by itself more often (no effect on Parakeet).
The list keeps itself alike on the machines of `hosts`: every change through `/config` counts `replacements_version` up, and every
`replacements_sync_interval_s` seconds (first value from `STT_REPLACEMENTS_SYNC_INTERVAL_S`, default 60, at least 5) the suite asks
those machines for their list and takes over the newer one (the higher version) and saves it. A change also reaches the others at once:
the suite that was changed asks each machine of `hosts` (`POST /replacements/sync`, needs the token) to fetch the list now; the round
only catches up a machine that was off. Do not change the list on two machines at the same time: then one of the two changes is lost (the machine
that gives way writes it to the log; at the same version the list that sorts later wins, so both end up alike). Every suite has to
list the other one under `hosts` (with its token file), also if the auto list uses none of its entries.
On the web page: tab Configuration, section "Replacements": a row per rule (words or regular expression, moved up and down),
the switch for the prompt and a field to try a text through the list as it stands in the form, before it is saved.
[Mundwerk](https://github.com/Peuqui/Mundwerk) used to have this list itself and now relies on the suite's.

## Troubleshooting

If the service stops answering (not even `GET /health`), ask it where its threads are:

```
docker kill -s USR1 stt-suite
```

Every thread's Python stack then lands in `docker logs stt-suite`, also when a thread holds the interpreter lock (it is written
by `faulthandler`, from C). The service goes on running; its own handling of the signal (gunicorn reopens its log files) still runs.
The two child processes (GPU worker, diarization worker) are started through the `forkserver` start method, never by fork:
forking this multi-threaded process can deadlock.

## Star History

![Star History](https://raw.githubusercontent.com/Peuqui/Traffic/main/data/STT-Suite/star-history.svg)

<sub>Recorded daily in [Peuqui/Traffic](https://github.com/Peuqui/Traffic), together with views and clones. GitHub restricted the stargazer API to repo admins on 2026-06-30, so external chart services now need a token with write access.</sub>

## License

[PolyForm Noncommercial 1.0.0](LICENSE)
