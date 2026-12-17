"""
STT-Suite — speech to text as an HTTP service, with the engines faster-whisper (Whisper) and Parakeet.

Supports dual-device operation:
- CPU: runs in main process (permanent, no VRAM)
- GPU: runs in a separate child process (killed after TTL to fully release
  CUDA context + VRAM, enabling GPU P8 power state)

Device is selected per request. Model and parameters are changeable at
runtime via the Web-UI or /config endpoint.

`device=auto` walks the auto list (config `auto_chain`): each entry is a device, engine and model on THIS
machine or on another one (config `hosts`) where the same suite runs; an entry that cannot transcribe now
(no card has room, machine off or busy) passes to the next. See remote.py. An entry whose model is not loaded
(e.g. the GPU worker ended after its idle time) is passed over for this recording when a later one is ready, and
loaded in the background for the next one.

Endpoints:
    GET  /          — Web-UI (status, model management, settings)
    GET  /health    — Health check (model status, device info; `machine` names this machine, `version` the suite's version, also in /status)
    POST /transcribe — Transcribe audio file (multipart/form-data); the answer names the `host` that did
                       (always a name: this machine's own, `machine` in /health, or the other's)
    GET  /status    — Detailed status (model info, memory usage)
    GET  /hosts     — The other machines of the auto list and what their suite reports
    GET  /hosts/<name>/engines, GET|POST /hosts/<name>/burn-in — that machine's model table and burn-in,
                       passed through to its suite
    POST /warm      — Load a model on this machine without a recording (the other machine's `device=auto`
                       asks for it, so that the next recording finds the model ready)
    POST /unload    — Unload model(s) to free memory
    GET  /config    — Get current configuration
    POST /config    — Update configuration (JSON body)

Access: see auth.py (loopback without a token except for the commands that change something).
"""

from __future__ import annotations

import contextlib
import faulthandler
import fcntl
import gc
import itertools
import json
import multiprocessing
import os
import queue
import signal
import socket
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Any, Protocol

from flask import Flask, jsonify, redirect, request, send_from_directory

import replace
from auth import TOKEN_HEADER, access_for, read_token
from gpu_orc_client import GpuOrc, GpuOrcError
from remote import (
    CandidateUnavailable,
    Host,
    HostUnreachable,
    RemoteUnavailable,
    request_json,
)
from remote import health as host_health
from remote import transcribe as transcribe_on_host
from remote import warm as warm_on_host
from workers import (
    diarize_worker,
    gpu_worker,
    load_parakeet,
    run_parakeet,
    run_whisper,
)

# A hung service (even /health silent) is diagnosed with `docker kill -s USR1 stt-suite`: every thread's Python
# stack lands in `docker logs stt-suite`. faulthandler writes from C, so it works while a thread holds the GIL,
# where a Python-level handler would never run. gunicorn's master forwards USR1 to its worker, whose own
# handler (reopen the log files) goes on running: chain=True calls it after the dump, and it is installed
# before the app is imported, so faulthandler sees it as the previous handler.
faulthandler.register(signal.SIGUSR1, all_threads=True, chain=True)

app = Flask(__name__)

# What this machine is called, in /health, /status and the `host` of every answer: the container shares the
# machine's network, so this is the machine's name, and the other suites and programs read the same one.
MACHINE = socket.gethostname()

# The one version number of the suite: the file VERSION (the Dockerfile copies it into the image next to this file).
VERSION = (Path(__file__).parent / "VERSION").read_text(encoding="utf-8").strip()


def _error(status: int, code: str, detail: str) -> tuple:
    """A refused request, shaped like the TTS-Suite's: a code for programs, a text for people."""
    return jsonify({"error": code, "detail": detail}), status

# ── Configuration (mutable at runtime via /config) ───────────

AVAILABLE_MODELS = ["tiny", "base", "small", "medium", "large-v3"]
# Engines per request: Whisper (faster-whisper) or NVIDIA Parakeet TDT 0.6B v3
# (onnx-asr). Parakeet quality: fp32 (full) or int8 (smaller, more word errors).
ENGINES = ["whisper", "parakeet"]
PARAKEET_QUALITIES = ["fp32", "int8"]

# Max wait for one GPU transcription result. Long meeting recordings need
# minutes even on GPU (medium ≈ 10-20x realtime → 2 h audio ≈ 6-12 min);
# matches the AIfred-side WHISPER_TRANSCRIBE_TIMEOUT_S.
_GPU_RESULT_TIMEOUT_S = int(os.environ.get("STT_GPU_RESULT_TIMEOUT_S", "1800"))

_default_model = os.environ.get("WHISPER_MODEL", "medium")

_config: dict[str, Any] = {
    "cpu_model": os.environ.get("WHISPER_CPU_MODEL", _default_model),
    "gpu_model": os.environ.get("WHISPER_GPU_MODEL", _default_model),
    "cpu_compute": os.environ.get("WHISPER_CPU_COMPUTE", "int8"),
    "gpu_compute": os.environ.get("WHISPER_GPU_COMPUTE", "float16"),
    "gpu_ttl_minutes": int(os.environ.get("STT_GPU_TTL_MINUTES", "30")),
    "language": os.environ.get("STT_LANGUAGE", "de"),
    "vad_filter": os.environ.get("WHISPER_VAD_FILTER", "1") in ("1", "true"),
    "beam_size": int(os.environ.get("WHISPER_BEAM_SIZE", "5")),
    # Carries the transcript so far into the next 30 s window. Without it the
    # initial_prompt below only styles the FIRST window and everything after
    # falls back to unpunctuated staccato (measured on a 2.5 h interview).
    # Known trade-off: on very long files this is what can trigger Whisper's
    # repetition loops — switch it off in the STT tab if that ever shows up.
    "condition_on_previous_text": os.environ.get(
        "WHISPER_CONDITION_ON_PREVIOUS", "1") in ("1", "true"),
    # "auto" = built-in per-language style primer, "" = off, anything else
    # is used verbatim. See _resolve_initial_prompt for why this exists.
    "initial_prompt": os.environ.get("WHISPER_INITIAL_PROMPT", "auto"),
    # Default speaker-count hint for diarization; 0 = let pyannote estimate.
    # Per-request num_speakers still wins. Set to 2 before transcribing an
    # interview and the greeting ping-pong stops collapsing into one speaker.
    "num_speakers": int(os.environ.get("STT_NUM_SPEAKERS", "0")),
    # Each device has its own engine, and with it its own model: a Whisper size
    # (cpu_model / gpu_model) or a Parakeet precision (cpu_quality / gpu_quality).
    # Any mix works, e.g. Parakeet int8 on the CPU and Whisper large-v3 on the GPU.
    # A request without engine, model or quality uses these for the device it asks for.
    "cpu_engine": os.environ.get("STT_CPU_ENGINE", "whisper"),
    "gpu_engine": os.environ.get("STT_GPU_ENGINE", "whisper"),
    "cpu_quality": os.environ.get("STT_CPU_QUALITY", "fp32"),
    "gpu_quality": os.environ.get("STT_GPU_QUALITY", "fp32"),
    # What `device=auto` tries, top to bottom: entries of host (null = this machine, else the name of an entry
    # of `hosts`), device, engine and model (a Whisper size or a Parakeet precision), each one switched on or
    # off. None until the first start fills it (see _default_auto_chain).
    "auto_chain": None,
    # Other machines running this suite: [{"name", "url", "token_file"}]; the auto list refers to them by name.
    "hosts": [],
    # Words the recognition gets wrong, especially names: [{"variants" or "pattern", "replacement"}], applied to the
    # text of every answer (replace.py); a request can switch it off with replace=0.
    "replacements": [],
    # Counts the changes of `replacements`: of two machines the list with the higher version is the newer one, and the
    # other machine takes it over (_adopt_newer_replacements). Only a change through /config counts up.
    "replacements_version": 0,
    # How often (s) this suite asks the machines of `hosts` for their list.
    "replacements_sync_interval_s": int(os.environ.get("STT_REPLACEMENTS_SYNC_INTERVAL_S", "60")),
    # Whisper's initial prompt also gets what the replacements write (the names it should get right by itself).
    "replacements_in_prompt": False,
    # A machine that is off answers nothing: the probe's short limit (ms) decides that, instead of the
    # connection attempt's several seconds. A machine that is on gets host_timeout_s (s) for the transcription,
    # as long as the own GPU does.
    "host_probe_timeout_ms": int(os.environ.get("STT_HOST_PROBE_TIMEOUT_MS", "300")),
    "host_timeout_s": int(os.environ.get("STT_HOST_TIMEOUT_S", _GPU_RESULT_TIMEOUT_S)),
    # Free VRAM (MiB) a card must keep beyond what a model takes before it is loaded there.
    "headroom_mib": int(os.environ.get("STT_HEADROOM_MIB", "256")),
}

# Settings changed through /config survive a restart: the container cannot write the
# host's .env, so they live in a file on a volume. The environment only supplies the
# first defaults; once the file exists it wins. Delete the file to return to the .env.
_CONFIG_FILE = Path(os.environ.get("STT_CONFIG_FILE", "/state/config.json"))


def _load_saved_config() -> None:
    if not _CONFIG_FILE.exists():
        return
    saved = json.loads(_CONFIG_FILE.read_text(encoding="utf-8"))
    unknown = set(saved) - set(_config)
    if unknown:
        raise SystemExit(f"{_CONFIG_FILE}: unknown settings {sorted(unknown)} — delete the file or fix it")
    _config.update(saved)
    print(f"[STT] Settings restored from {_CONFIG_FILE}", flush=True)


def _save_config() -> None:
    """Write all settings atomically; raises on failure so /config answers 500, not 200."""
    _CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = _CONFIG_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(_config, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(_CONFIG_FILE)


_load_saved_config()


def _default_auto_chain() -> list[dict]:
    """The list `device=auto` starts with: the configured GPU model, then the configured CPU model. From
    then on the list is the user's to change (more steps, other engines)."""
    gpu_engine, cpu_engine = _config["gpu_engine"], _config["cpu_engine"]
    gpu = _config["gpu_quality"] if gpu_engine == "parakeet" else _config["gpu_model"]
    cpu = _config["cpu_quality"] if cpu_engine == "parakeet" else _config["cpu_model"]
    return [{"host": None, "device": "cuda", "engine": gpu_engine, "model": gpu, "enabled": True},
            {"host": None, "device": "cpu", "engine": cpu_engine, "model": cpu, "enabled": True}]


if _config["auto_chain"] is None:
    _config["auto_chain"] = _default_auto_chain()

# Whisper continues whatever "style" the transcript has so far. At the very
# start there is no transcript, so the first 30 s window decides — and fast
# dialogue ping-pong (greetings, "right", "yeah") reliably tips it into an
# unpunctuated staccato that then sticks. Seeding a well-punctuated sentence
# as fake history locks in written style with punctuation instead. The
# primer text itself never appears in the output.
_INITIAL_PROMPTS = {
    "de": "Schön, Sie wiederzusehen. Wir haben heute viel zu besprechen, nicht wahr? Ja, absolut.",
    "en": "Well, it's great to see you again. We have a lot to talk about today, don't we? Yes, absolutely.",
}


def _resolve_initial_prompt(language: str) -> str | None:
    """Effective initial_prompt for a request, or None to send nothing.

    With language "auto" no primer is used: Whisper detects the language
    from the first window, and a primer in the wrong language could tip
    that detection.
    """
    configured = _config["initial_prompt"]
    if configured == "auto":
        configured = _INITIAL_PROMPTS.get(language, "")
    if _config["replacements_in_prompt"]:
        configured = " ".join(filter(None, [configured, ", ".join(replace.written_words(_config["replacements"]))]))
    return configured or None
EAGER_LOAD = os.environ.get("STT_EAGER_LOAD", "1") in ("1", "true", "True")

# Free VRAM (MiB) a card needs for each model before it is loaded there: the shipped estimates
# (vram_mib.json), overridden by what a burn-in measured on this machine (kept next to the settings,
# in the state volume). A model that fits no card is not loaded: the request gets 503, or in `auto`
# mode the next entry.
_VRAM_FILE = Path(os.environ.get("STT_VRAM_FILE", Path(__file__).parent / "vram_mib.json"))
_VRAM_MEASURED_FILE = Path(os.environ.get("STT_VRAM_MEASURED_FILE", "/state/vram_measured.json"))


def _read_vram_tables() -> tuple[dict, dict]:
    """The needs per engine and model (estimates with the measured ones laid over), and the measured ones."""
    needs = {engine: dict(models) for engine, models in json.loads(_VRAM_FILE.read_text(encoding="utf-8")).items()
             if not engine.startswith("_")}  # keys with "_" are notes in the file
    measured = json.loads(_VRAM_MEASURED_FILE.read_text(encoding="utf-8")) if _VRAM_MEASURED_FILE.exists() else {}
    for engine, models in measured.items():
        needs[engine].update(models)
    return needs, measured


_VRAM_MIB, _VRAM_MEASURED = _read_vram_tables()


def _vram_needed_mib(engine: str, model: str, quality: str) -> int:
    """Free VRAM a card needs for this model, a Whisper size or a Parakeet precision: what it takes plus
    the headroom. The one place the headroom is added."""
    return _VRAM_MIB[engine][quality if engine == "parakeet" else model] + _config["headroom_mib"]


# ── Speaker diarization (optional, own worker on its own GPU) ─
# Off by default: 99 % of requests are short voice commands where speaker
# labels are pointless and would only cost load time. Only long recordings
# (interviews, meetings) ask for it via diarize=1 per request.
# pyannote 4.x ships "community-1" as its current pipeline; the older 3.1
# identifier just redirects there, so name it directly.
DIARIZE_MODEL = os.environ.get("DIARIZE_MODEL", "pyannote/speaker-diarization-community-1")
# pyannote 3.1 ≈ 1 GiB VRAM — noticeably less than Whisper needs.
_DIARIZE_MIN_VRAM_MIB = int(os.environ.get("DIARIZE_MIN_VRAM_MIB", "1500"))
_DIARIZE_TTL_MINUTES = int(os.environ.get("DIARIZE_TTL_MINUTES", "10"))
# 0 = every GPU qualifies, which holds as long as torch is pinned to the
# CUDA 12 build (see Dockerfile): its cuDNN still supports Volta, so the
# V100s are usable. Should torch ever move to CUDA 13, sm_70 aborts with
# "cuDNN version ... not compatible with devices with SM < 7.5" — set this
# to 7.5 then to keep diarization on Turing or newer.
_DIARIZE_MIN_COMPUTE_CAP = float(os.environ.get("DIARIZE_MIN_COMPUTE_CAP", "0"))
_HF_TOKEN = os.environ.get("HF_TOKEN", "")


# ── CPU Model (main process, permanent) ──────────────────────

_model_cpu = None
_cpu_lock = threading.Lock()


_cpu_model_name: str = ""  # Track which model is actually loaded on CPU


def _load_cpu_model(model_name: str):
    """Load a Whisper model on CPU in the main process."""
    global _model_cpu, _cpu_model_name
    from faster_whisper import WhisperModel

    compute = _config["cpu_compute"]
    t0 = time.monotonic()
    print(f"[STT] Loading model '{model_name}' on cpu ({compute})...", flush=True)
    _model_cpu = WhisperModel(model_name, device="cpu", compute_type=compute)
    _cpu_model_name = model_name
    print(f"[STT] Model loaded on cpu in {time.monotonic() - t0:.1f}s", flush=True)


def _ensure_cpu_model(model_name: str) -> Any:
    """The Whisper CPU model of this size; the caller holds _cpu_lock. Loads when nothing is
    loaded or another size is."""
    if _model_cpu is None or _cpu_model_name != model_name:
        _load_cpu_model(model_name)
    return _model_cpu


def _whisper_settings(language: str) -> dict[str, Any]:
    """How Whisper decodes a recording, the same on the CPU and in the GPU worker (workers.run_whisper)."""
    return {"vad_filter": _config["vad_filter"], "beam_size": _config["beam_size"],
            "condition_on_previous_text": _config["condition_on_previous_text"],
            "initial_prompt": _resolve_initial_prompt(language)}


def _transcribe_cpu(audio_path: str, language: str, return_segments: bool,
                    model_name: str) -> dict:
    """Transcribe using the Whisper CPU model of this size (main process)."""
    with _cpu_lock:
        model = _ensure_cpu_model(model_name)
    return run_whisper(model, audio_path, language, _whisper_settings(language), return_segments, "cpu")


# ── Parakeet on the CPU (main process) ───────────────────────
#
# The model code (loading, chunking, word times) is shared with the GPU worker: workers.py.

_parakeet_cpu = None
_parakeet_cpu_quality = ""
_parakeet_cpu_lock = threading.Lock()


def _ensure_parakeet_cpu(quality: str) -> Any:
    """The Parakeet CPU model of this precision (main process, stays loaded like Whisper's). Loads when nothing is
    loaded or another precision is."""
    global _parakeet_cpu, _parakeet_cpu_quality
    with _parakeet_cpu_lock:
        if _parakeet_cpu is None or _parakeet_cpu_quality != quality:
            _parakeet_cpu = load_parakeet(quality, "CPUExecutionProvider")
            _parakeet_cpu_quality = quality
        return _parakeet_cpu


def _transcribe_parakeet_cpu(wav_path: str, language: str, quality: str,
                             return_segments: bool = False) -> dict:
    """Parakeet on the CPU."""
    return run_parakeet(_ensure_parakeet_cpu(quality), wav_path, language, quality, return_segments, "cpu")


# ── GPU Worker (child process, killed after TTL) ─────────────

# How both child processes (GPU worker, diarization worker) are started: through the forkserver, never by
# fork. This process has ~135 threads (onnxruntime pools, gunicorn); forking a multi-threaded process can
# deadlock on a lock another thread held at that moment (Python 3.12 warns about it, 3.14 changes its default
# for this reason). On Aragon the service hung, /health included, while a GPU worker started next to a running
# CPU transcription. The forkserver is a fresh interpreter started by fork+exec, so it has no threads, and
# every child is forked from it. It imports workers.py once up front, so a start does not import again.
_PROCESSES = multiprocessing.get_context("forkserver")
_PROCESSES.set_forkserver_preload(["workers"])


class JobChannel(Protocol):
    """What WorkerJobs needs of a worker's queue (its multiprocessing queues, or a test's stand-in)."""

    def put(self, item: Any, /) -> None: ...

    def get(self) -> Any: ...

    def close(self) -> None: ...


class WorkerJobs:
    """The jobs in flight on one worker process (the GPU worker or the diarization worker), and their results.

    Several requests can hand the same worker a job at once (two dictations with the same model). The worker works
    them in turn, but whichever request read the shared result queue first took the first result, also someone
    else's. So every job gets a number, the worker sends it back with the result (workers.py), and one reader thread
    hands each result to the request that waits for it. No lock of its own: the dict of waiting jobs is only added to
    by the request that submits (under the worker's lock), removed from by that same request, and read by the reader;
    each of those dict operations is atomic in CPython.
    """

    def __init__(self, label: str, requests: JobChannel, results: JobChannel) -> None:
        self._label = label
        self._requests = requests
        self._results = results
        self._numbers = itertools.count(1)
        self._waiting: dict[int, queue.Queue[dict]] = {}
        threading.Thread(target=self._hand_out, daemon=True, name=f"{label} results").start()

    @property
    def busy(self) -> bool:
        """Whether a job is in flight: from its submission until its request has its result (or gave up). Counted, so
        that the first of two jobs to finish does not make the worker look free while the second still runs."""
        return bool(self._waiting)

    def submit(self, job: dict) -> int:
        """Hand the worker a job; its number is what `result` waits for. The caller holds the worker's lock."""
        number = next(self._numbers)
        self._waiting[number] = queue.Queue()
        self._requests.put({**job, "job": number})
        return number

    def result(self, number: int, timeout: float) -> dict:
        """The result of this job, or ``{"withdrawn": reason}`` when the worker was ended; :class:`queue.Empty` when
        nothing comes within `timeout`. Either way the job is no longer in flight afterwards."""
        try:
            return self._waiting[number].get(timeout=timeout)
        finally:
            del self._waiting[number]

    def end(self, reason: str) -> None:
        """The worker was ended: every job still waiting gets the reason, and the reader stops."""
        for waiting in list(self._waiting.values()):
            waiting.put({"withdrawn": reason})
        self._results.put(None)  # wakes the reader, which the dead worker never will

    def _hand_out(self) -> None:
        while (result := self._results.get()) is not None:
            number = result.pop("job")
            waiting = self._waiting.get(number)
            if waiting is None:
                # Its request gave up (timeout, the worker was then ended) or never existed: nobody can take it.
                print(f"[STT] {self._label}: result of job {number}, which nobody waits for, dropped: {result}",
                      flush=True)
            else:
                waiting.put(result)
        self._requests.close()
        self._results.close()


_gpu_process: BaseProcess | None = None
_gpu_jobs: WorkerJobs | None = None  # from the worker's ready message until it is ended
# The worker process exists from its start on, but only after its "ready" message does it hold the model and take
# a job. /health and the auto list's readiness walk must not call a loading worker "loaded".
_gpu_ready = False
_gpu_lock = threading.Lock()

# Lock file shared with the TTS-Suite (mounted into the container). Whoever chooses a card holds the lock
# until its model sits in VRAM, so the next one sees the real free memory instead of choosing the same
# card at the same moment. Unset = no other program to coordinate with.
_PLACEMENT_LOCK_FILE = os.environ.get("STT_GPU_PLACEMENT_LOCK", "")

# The GPU-Orc of this machine (the container shares the host's network: http://127.0.0.1:5070). Before
# a model goes on a card it says whether a big model is loading: the cards then look emptier than they are
# about to be, and a worker placed there would take the model's room. The free VRAM still comes from
# nvidia-smi alone. Empty = no GPU-Orc on this machine.
_GPU_ORC_URL = os.environ.get("STT_GPU_ORC_URL", "")
_GPU_ORC_TOKEN_FILE = os.environ.get("STT_GPU_ORC_TOKEN_FILE", "")


def _loading_refusal() -> str | None:
    """Why nothing may go on a card right now, None when it may: a big model is loading, somebody holds the
    cards, or GPU-Orc gives no usable answer (nobody can then say that the cards really are as empty as they look)."""
    if not _GPU_ORC_URL:
        return None
    try:
        token = Path(_GPU_ORC_TOKEN_FILE).read_text(encoding="utf-8").strip() if _GPU_ORC_TOKEN_FILE else None
        light = GpuOrc(_GPU_ORC_URL, token).loading()
    except (OSError, GpuOrcError) as error:
        return f"GPU-Orc at {_GPU_ORC_URL} gave no usable answer: {error!r}"
    if light.loading:
        return f"{', '.join(light.loading)} is loading"
    if light.held:
        return f"the cards are held: {light.held.reason}"
    return None


@contextlib.contextmanager
def _placement_lock():
    """Choosing a card and loading the model onto it, one program at a time across the machine.

    A worker started inside the lock does not keep it: flock holds the lock while any copy of the descriptor
    is open, but the forkserver gives a child none of this process's descriptors (found 25.10.2026 with fork:
    the TTS-Suite could not start an engine while the STT GPU worker lived).
    """
    if not _PLACEMENT_LOCK_FILE:
        yield
        return
    with open(_PLACEMENT_LOCK_FILE, "a") as lock_file:  # closing the file (or dying) releases the lock
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        yield


_gpu_ttl_timer: threading.Timer | None = None
_last_gpu_request = 0.0
_gpu_device_index: int | None = None
_gpu_uuid: str = ""  # UUID of the card Whisper sits on (diarization avoids it)
_gpu_model_name: str = ""  # Track which model is loaded on GPU
_gpu_engine: str = ""  # whisper | parakeet — the worker holds one engine
_gpu_quality: str = ""  # Parakeet quality of the loaded worker
_gpu_host_pid: int | None = None  # The worker as nvidia-smi names it (host PID): its memory is read there


def _nvidia_smi(*arguments: str) -> str:
    """stdout of nvidia-smi: the one place it is called. Exit != 0 (CalledProcessError) on a machine whose card was
    reachable at the start means the GPU is gone (the container lost the access, e.g. after Windows resumed from
    hibernation, which only a new container start restores): :class:`GpuLost`, and the service restarts."""
    try:
        return subprocess.run(["nvidia-smi", *arguments], capture_output=True, text=True, timeout=5, check=True).stdout
    except subprocess.CalledProcessError as error:
        if not _gpu_seen_at_start:
            raise  # a failure that was there from the start: a restart would not help (e.g. driver/library mismatch)
        reason = f"nvidia-smi exit {error.returncode}: {(error.stderr or '').strip()}"
        print(f"[STT] GPU lost since the start ({reason}) — restarting the service", flush=True)
        _request_restart()
        raise GpuLost(f"the GPU is lost ({reason})") from error


def _reaches_gpu() -> bool:
    """Whether nvidia-smi lists a card now (not: no nvidia-smi in the image, or it fails)."""
    try:
        return bool(_nvidia_smi("-L").strip())
    except (subprocess.SubprocessError, OSError):
        return False


_gpu_seen_at_start = False  # set once below, after the helpers it needs
_restart_requested = False


def _stop_master() -> None:
    os.kill(os.getppid(), signal.SIGTERM)


def _request_restart() -> None:
    """End the container so that Docker (`restart: unless-stopped`) starts it again with a working GPU access. gunicorn's
    master is PID 1 and replaces a worker that ends on its own inside the same container, so the master gets SIGTERM:
    running requests finish (graceful), then the container ends. Once: a second loss while stopping asks for nothing new."""
    global _restart_requested
    if _restart_requested:
        return
    _restart_requested = True
    _stop_master()


def _find_best_gpu(min_vram_mib: int,
                   exclude_uuid: str | None = None,
                   min_compute_cap: float = 0.0,
                   tag: str = "Whisper") -> tuple[int, str] | None:
    """Find the GPU with the most free VRAM. Prefers completely empty GPUs.

    Returns (nvidia-smi index, GPU UUID). The worker pins the card via its
    UUID — same SSOT technique as the llama-swap profiles — so the CUDA
    enumeration order (FASTEST_FIRST vs PCI) can never select a different
    card than the one reported here.

    ``exclude_uuid`` skips a card already taken by another worker, so the
    diarization model lands on a different GPU than Whisper instead of both
    fighting over the same scraps of free VRAM.

    ``min_compute_cap`` filters by GPU generation. PyTorch's bundled cuDNN
    dropped Volta: anything below 7.5 aborts with "cuDNN version ... is not
    compatible with devices with SM < 7.5" the moment a model is moved to
    that card. Whisper/CTranslate2 is unaffected and still uses every GPU.
    """
    min_vram = min_vram_mib
    try:
        output = _nvidia_smi("--query-gpu=index,uuid,memory.free,memory.used,name,compute_cap",
                             "--format=csv,noheader,nounits")
        best: tuple[int, str] | None = None
        best_free, best_used = 0, float("inf")
        for line in output.strip().split("\n"):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                idx, uuid = int(parts[0]), parts[1]
                free, used = int(parts[2]), int(parts[3])
                name = parts[4]
                cap = float(parts[5]) if len(parts) >= 6 else 0.0
                print(f"[{tag}]   GPU {idx}: {name} (sm_{cap}) — {free} MiB free, "
                      f"{used} MiB used", flush=True)
                if uuid == exclude_uuid:
                    continue
                if min_compute_cap and cap < min_compute_cap:
                    continue
                if free < min_vram:
                    continue
                if best is None or used == 0 and best_used > 0 or (used == 0) == (best_used == 0) and free > best_free:
                    best, best_free, best_used = (idx, uuid), free, used
        if best is not None:
            print(f"[{tag}] Selected GPU {best[0]} ({best[1]}, "
                  f"free={best_free} MiB, used={int(best_used)} MiB)", flush=True)
        else:
            print(f"[{tag}] No GPU with >= {min_vram} MiB free VRAM", flush=True)
        return best
    except (subprocess.SubprocessError, OSError, ValueError) as e:
        print(f"[{tag}] GPU detection failed: {e}", flush=True)
        return None


def _detect_gpu_compute(gpu_idx: int) -> str:
    """Detect best compute type for a GPU based on Compute Capability."""
    try:
        output = _nvidia_smi("--query-gpu=index,compute_cap", "--format=csv,noheader,nounits")
        for line in output.strip().split("\n"):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and int(parts[0]) == gpu_idx:
                cc = float(parts[1])
                if cc >= 7.0:
                    return _config["gpu_compute"]
                print(f"[STT] GPU {gpu_idx} CC {cc} < 7.0 → using int8", flush=True)
                return "int8"
    except (subprocess.SubprocessError, OSError, ValueError) as error:
        print(f"[STT] Compute capability of GPU {gpu_idx} unknown ({error}) → using int8", flush=True)
    return "int8"


def _free_per_card_mib() -> dict[int, int]:
    """Free VRAM (MiB) per card, by nvidia-smi index; empty without an NVIDIA driver. :class:`GpuUnavailable` when
    nvidia-smi fails (on a machine whose GPU was not reachable at the start, else it is :class:`GpuLost`)."""
    try:
        output = _nvidia_smi("--query-gpu=index,memory.free", "--format=csv,noheader,nounits")
    except FileNotFoundError:
        return {}  # no NVIDIA driver in this container: no card has anything free
    except (subprocess.SubprocessError, OSError) as error:
        raise GpuUnavailable(f"nvidia-smi failed: {error}") from error
    return {int(index): int(free) for index, free in (line.split(",") for line in output.strip().splitlines())}


def _refusal(need: int, free_mib: int) -> str:
    return (f"needs {need} MiB free ({_config['headroom_mib']} MiB headroom included), "
            f"the card with the most has {free_mib} MiB")


def _start_gpu_worker(engine: str, model: str, quality: str, check_fit: bool = True) -> str | None:
    """Start the GPU child process with exactly this model on the card with the most free VRAM.

    Nothing is substituted: a model that no card has room for is not loaded (`check_fit=False` is for
    the burn-in, which measures what a model needs). Returns None when the worker is ready, else the
    reason it is not.
    """
    need = _vram_needed_mib(engine, model, quality) if check_fit else 0
    with _placement_lock():
        selected = _find_best_gpu(min_vram_mib=need, tag="Parakeet" if engine == "parakeet" else "Whisper")
        if selected is None:
            return _refusal(need, max(_free_per_card_mib().values(), default=0))
        name = _model_name(engine, model, quality)
        compute = "" if engine == "parakeet" else _detect_gpu_compute(selected[0])
        if not _spawn_gpu_worker(selected, name, compute, engine, quality):
            return f"the worker for {name} did not start"
    return None


def _room_after_release(need: int) -> str | None:
    """Whether a card has `need` MiB free once the loaded worker has let go of its memory; None when
    it does, else the reason. Decided from the table before the worker is stopped, so a model that
    cannot be loaded never costs the one that is."""
    free = _free_per_card_mib()
    if _gpu_device_index in free:
        # What the worker holds now comes free; unknown, nothing is counted (a load may be refused, never overbooked).
        free[_gpu_device_index] += _process_vram_mib(_gpu_uuid, _gpu_host_pid) or 0
    best = max(free.values(), default=0)
    return None if best >= need else _refusal(need, best)


def _spawn_gpu_worker(selected: tuple[int, str], model_name: str, compute: str,
                      engine: str, quality: str) -> bool:
    """Start the worker process on the chosen card and wait until it is ready."""
    global _gpu_process, _gpu_jobs, _gpu_device_index, _gpu_model_name, _gpu_uuid
    global _gpu_engine, _gpu_quality, _gpu_host_pid, _gpu_ready
    gpu_idx, gpu_uuid = selected
    pids_before = set(_card_processes(gpu_uuid))
    _gpu_ready = False
    _gpu_device_index = gpu_idx
    _gpu_uuid = gpu_uuid
    _gpu_model_name = model_name
    _gpu_engine = engine
    _gpu_quality = quality if engine == "parakeet" else ""

    requests, results = _PROCESSES.Queue(), _PROCESSES.Queue()
    _gpu_process = _PROCESSES.Process(
        target=gpu_worker,
        args=(requests, results, gpu_idx, gpu_uuid, model_name, compute, engine, quality),
        daemon=True,
        name=f"{engine}-gpu-{gpu_idx}",
    )
    _gpu_process.start()

    # Wait for ready signal (the first Parakeet start also downloads the model)
    try:
        msg = results.get(timeout=600 if engine == "parakeet" else 120)
        if msg.get("status") == "ready":
            _gpu_host_pid = _new_process(gpu_uuid, pids_before, "GPU worker")
            memory = _process_vram_mib(gpu_uuid, _gpu_host_pid)
            print(f"[STT] GPU worker ({engine}) ready on GPU {gpu_idx}, {memory} MiB", flush=True)
            _gpu_jobs = WorkerJobs("GPU worker", requests, results)
            _gpu_ready = True
            return True
    except queue.Empty:
        print(f"[STT] GPU worker ({engine}) did not report ready in time", flush=True)

    print(f"[STT] GPU worker ({engine}) failed to start", flush=True)
    _kill_gpu_worker()
    requests.close()
    results.close()
    return False


# How long a worker gets to end after SIGKILL before its end counts as unproven.
_WORKER_END_TIMEOUT_S = 10


def _end_worker(process: BaseProcess, label: str) -> str:
    """End ``process`` and prove it: "" when it is gone, else what still runs. kill() on a process that
    already ended does nothing, so this also proves a worker that died by itself."""
    process.kill()
    process.join(timeout=_WORKER_END_TIMEOUT_S)
    if process.is_alive():
        message = f"{label} PID {process.pid} still alive {_WORKER_END_TIMEOUT_S} s after SIGKILL"
        print(f"[STT] {message}", flush=True)
        return message
    return ""


def _kill_gpu_worker(withdrawn: str = "") -> str:
    """End the GPU child process to release its CUDA context and VRAM.

    Returns what still runs ("" when the worker is proven gone; then the state is cleared). A
    transcription running on the worker is told ``withdrawn`` (or that the worker was ended): it counts as
    "GPU unavailable", so a request with ``device=auto`` goes on on the CPU.
    """
    global _gpu_process, _gpu_jobs, _gpu_device_index, _gpu_model_name, _gpu_uuid
    global _gpu_engine, _gpu_quality, _gpu_host_pid, _gpu_ready

    _gpu_ready = False
    if _gpu_process is not None:
        print(f"[STT] Ending GPU worker (PID {_gpu_process.pid}, GPU {_gpu_device_index})", flush=True)
        still_running = _end_worker(_gpu_process, "GPU worker")
        if still_running:
            return still_running
        _gpu_process = None
        print("[STT] GPU worker ended — VRAM released", flush=True)

    if _gpu_jobs is not None:
        # Every /transcribe request waiting on the worker reads the reason instead of sitting out the result timeout.
        _gpu_jobs.end(withdrawn or "the GPU worker was ended")
        _gpu_jobs = None
    _gpu_device_index = None
    _gpu_uuid = ""
    _gpu_model_name = ""
    _gpu_engine = ""
    _gpu_quality = ""
    _gpu_host_pid = None
    return ""


def _arm_gpu_ttl(seconds: float) -> None:
    """Start the idle timer anew (the one before it is cancelled)."""
    global _gpu_ttl_timer
    if _gpu_ttl_timer is not None:
        _gpu_ttl_timer.cancel()
    _gpu_ttl_timer = threading.Timer(seconds, _end_idle_gpu_worker)
    _gpu_ttl_timer.daemon = True
    _gpu_ttl_timer.start()


def _end_idle_gpu_worker() -> None:
    """What the idle timer does when it runs out. Only the timer armed last may end the worker (one that was cancelled
    just as it fired, or replaced by a result at the same moment, may not), and never while a job runs: the timer of the
    last result keeps running while the next recording transcribes, and that one re-arms it with its result."""
    with _gpu_lock:
        if threading.current_thread() is _gpu_ttl_timer and not _gpu_busy():
            _kill_gpu_worker()


def _reset_gpu_ttl():
    """Reset the GPU auto-kill timer."""
    global _last_gpu_request
    _last_gpu_request = time.monotonic()
    ttl = _config["gpu_ttl_minutes"]
    if ttl > 0:
        _arm_gpu_ttl(ttl * 60)


def _gpu_ttl_remaining_s() -> float | None:
    """Seconds until the idle timer ends the GPU worker, None when no worker lives or it never expires.
    While a job runs it holds the whole idle time (the timer counts again from its result, see _reset_gpu_ttl)."""
    ttl_seconds = _config["gpu_ttl_minutes"] * 60
    if _loaded()["gpu"] is None or ttl_seconds <= 0:
        return None
    if _gpu_busy():
        return ttl_seconds
    return max(0, round(ttl_seconds - (time.monotonic() - _last_gpu_request)))


def _rearm_gpu_ttl():
    """Apply a changed gpu_ttl_minutes to the running timer at once, counted from the
    last GPU request (idle time already beyond the new TTL releases the GPU now). A job
    in flight needs nothing: its result re-arms the timer."""
    global _gpu_ttl_timer
    if _gpu_ttl_timer is not None:
        _gpu_ttl_timer.cancel()
        _gpu_ttl_timer = None
    ttl = _config["gpu_ttl_minutes"]
    if ttl <= 0 or _gpu_busy() or not _gpu_worker_alive():
        return
    # Through the timer also when the time is up already: it ends the worker under the lock and leaves a job alone.
    _arm_gpu_ttl(max(0.0, ttl * 60 - (time.monotonic() - _last_gpu_request)))


class GpuUnavailable(CandidateUnavailable):
    """The GPU cannot take this model now: no card has room, or the worker is busy with another one."""


class GpuLost(CandidateUnavailable):
    """The GPU that was there at the start cannot be reached any more (nvidia-smi fails): this request gets none, and
    the service restarts. Not a :class:`GpuUnavailable`, that one is "not now"."""


class GpuWithdrawn(GpuUnavailable):
    """The card was taken back during the transcription (GPU-Orc before a model load): this request
    gets no GPU any more, not even with another model."""


def _models_of(engine: str) -> list[str]:
    """What an engine offers to choose: Whisper sizes, or Parakeet precisions."""
    return PARAKEET_QUALITIES if engine == "parakeet" else AVAILABLE_MODELS


def _model_name(engine: str, model: str, quality: str) -> str:
    """How a loaded model is named: a Whisper size, or "parakeet-<precision>"."""
    return f"parakeet-{quality}" if engine == "parakeet" else model


def _gpu_busy() -> bool:
    """Whether a transcription job is in flight on the GPU worker."""
    return _gpu_jobs is not None and _gpu_jobs.busy


def _gpu_worker_alive() -> bool:
    """The worker process exists (it may still be loading its model: _gpu_ready says whether it takes a job)."""
    return _gpu_process is not None and _gpu_process.is_alive()


def _ensure_gpu_worker(engine: str, model: str, quality: str, measuring: bool) -> None:
    """Bring exactly this model into the GPU worker: nothing to do when it holds it, a swap when it holds another
    one, a start when there is none. :class:`GpuUnavailable` when that is not possible now. The caller holds
    `_gpu_lock`: a transcription puts its job in the queue under the same hold, so nobody ends or swaps the worker
    in between, and a warm-up (_warm_gpu) is subject to the same rules as a load for a recording."""
    if _burn_in["running"] and not measuring:
        raise GpuUnavailable("a burn-in is measuring on the GPU")
    alive = _gpu_worker_alive()
    wanted = _model_name(engine, model, quality)
    if (not alive or (_gpu_engine, _gpu_model_name) != (engine, wanted)) and (refusal := _loading_refusal()):
        raise GpuUnavailable(refusal)  # decided before a loaded model is let go
    # The worker holds one model; another one means a swap — unless a job is still
    # running on it, then this request is refused like one without room.
    if alive and (_gpu_engine, _gpu_model_name) != (engine, wanted):
        if _gpu_busy():
            raise GpuUnavailable(f"the GPU is busy with {_gpu_model_name}")
        if not measuring and (refusal := _room_after_release(_vram_needed_mib(engine, model, quality))):
            raise GpuUnavailable(refusal)  # decided before the loaded model is let go
        if still_running := _kill_gpu_worker():
            raise GpuUnavailable(still_running)
        alive = False
    if not alive:
        refusal = _start_gpu_worker(engine, model, quality, check_fit=not measuring)
        if refusal is not None:
            raise GpuUnavailable(refusal)


def _warm_gpu(engine: str, model: str, quality: str) -> None:
    """Load this model into the GPU worker without a recording, so that the next one finds it there. The idle
    timer starts like after a result: a model warmed for nothing leaves again after the TTL."""
    with _gpu_lock:
        _ensure_gpu_worker(engine, model, quality, measuring=False)
    _reset_gpu_ttl()


def _transcribe_gpu(audio_path: str, language: str, return_segments: bool,
                    engine: str, model: str, quality: str, measuring: bool = False) -> dict:
    """Transcribe with exactly this model in the GPU child process. :class:`GpuUnavailable`
    when it cannot be loaded now; the caller decides what that means."""
    with _gpu_lock:
        _ensure_gpu_worker(engine, model, quality, measuring)
        jobs = _gpu_jobs
        assert jobs is not None  # the worker is alive here
        number = jobs.submit({"audio_path": audio_path, "language": language,
                              "whisper": _whisper_settings(language), "return_segments": return_segments})

    # Waited for outside the lock: a release (GPU-Orc) can take the card back meanwhile, the job then hears why.
    try:
        result = jobs.result(number, _GPU_RESULT_TIMEOUT_S)
        if "withdrawn" in result:
            # The card was taken back for something else (GPU-Orc before a model load): to the plan this
            # is "no GPU now", so device=auto goes on on the CPU and device=cuda answers 503 with the reason.
            raise GpuWithdrawn(f"the GPU was withdrawn: {result['withdrawn']}")
        _reset_gpu_ttl()
        return result
    except queue.Empty:
        # The worker would still put this result in the queue, and the next recording would take it as its own.
        with _gpu_lock:
            if _gpu_jobs is jobs:  # not a worker started since
                _kill_gpu_worker(f"no result within {_GPU_RESULT_TIMEOUT_S} s")
        return {"error": f"GPU worker timeout ({_GPU_RESULT_TIMEOUT_S}s)"}


def _decode_to_wav16k(src_path: str) -> str:
    """Decode audio once to 16 kHz mono WAV — the format BOTH engines want.

    Whisper and pyannote each resample to 16 kHz mono internally, so without
    this the same MP3 gets decoded twice in parallel: two CPU cores busy for
    the same result, and on a 2.5 h recording that is a minute of pure waste
    before either GPU sees data. Decoding once up front makes it a shared
    input (and both engines then just read PCM).

    Returns the WAV path, or the original path if conversion failed (logged
    loudly — the engines can still decode it themselves).
    """
    wav_path = f"{src_path}.16k.wav"
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", src_path,
             "-ar", "16000", "-ac", "1", "-f", "wav", "-y", wav_path],
            capture_output=True, text=True, timeout=1800, check=False,  # the return code is read below
        )
        if proc.returncode == 0 and Path(wav_path).exists():
            size_mb = Path(wav_path).stat().st_size / 1024 / 1024
            print(f"[STT] Decoded once to 16 kHz mono WAV "
                  f"({size_mb:.0f} MB, {time.monotonic() - t0:.1f}s) — shared by both engines",
                  flush=True)
            return wav_path
        print(f"[STT] ffmpeg pre-decode FAILED (rc={proc.returncode}): "
              f"{proc.stderr[:200]} — engines will decode separately", flush=True)
    except (subprocess.SubprocessError, OSError) as e:
        print(f"[STT] ffmpeg pre-decode FAILED: {e} — engines will decode separately",
              flush=True)
    return src_path


# ── Burn-in: measuring what a model needs ───────────────────

# Speech of a good minute that comes with the service, so a burn-in needs no file: more than the longest
# piece Parakeet works on. Spoken by Piper's Thorsten voice from the text of the TTS-Suite's burn-in.
_BURN_IN_RECORDING = Path(os.environ.get("STT_BURN_IN_RECORDING", Path(__file__).parent / "burn_in_speech.wav"))
_BURN_IN_LANGUAGE = "de"

# The burn-in under way or the last one, for the page; one at a time, and while it runs the GPU is its own.
# `peak_mib` is the peak so far, at the end what the model takes.
_burn_in: dict = {"running": False, "engine": None, "model": None, "peak_mib": 0, "error": None}


# What nvidia-smi writes in a field it cannot fill.
_NOT_KNOWN = "[N/A]"


def _used_per_card_mib() -> dict[int, int]:
    """Used VRAM (MiB) per card, by nvidia-smi index."""
    output = _nvidia_smi("--query-gpu=index,memory.used", "--format=csv,noheader,nounits")
    return {int(index): int(used) for index, used in (line.split(",") for line in output.strip().splitlines())}


def _card_processes(gpu_uuid: str) -> dict[int, int | None]:
    """The processes on one card: PID → used VRAM (MiB), None where nvidia-smi does not know it. nvidia-smi names
    host PIDs, also inside the container, so a worker is recognised by appearing there when it starts, not by its
    own PID."""
    output = _nvidia_smi("--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits")
    rows = ([field.strip() for field in line.split(",")] for line in output.strip().splitlines())
    # Under WSL the driver lists the processes but never their memory: it reads "[N/A]" there.
    return {int(pid): None if used == _NOT_KNOWN else int(used) for uuid, pid, used in rows if uuid == gpu_uuid}


def _new_process(gpu_uuid: str, pids_before: set[int], label: str) -> int | None:
    """The one process that came onto the card since `pids_before`: the worker just started. Two new ones (another
    program loaded at the same moment) cannot be told apart: said in the log, and its memory stays unreported."""
    new = set(_card_processes(gpu_uuid)) - pids_before
    if len(new) == 1:
        return new.pop()
    print(f"[STT] {label}: its process on the card is not clear (new there: {sorted(new) or 'none'}); "
          "its memory is not reported", flush=True)
    return None


def _process_vram_mib(gpu_uuid: str, host_pid: int | None) -> int | None:
    """What the process holds on the card now (CUDA context included); None when it is not known."""
    if host_pid is None:
        return None
    return _card_processes(gpu_uuid).get(host_pid)


def _measure(engine: str, model: str) -> int:
    """Load this model on a GPU, transcribe the recording, and take the highest rise of the used memory
    on the card it sits on (sampled every 0.1 s). Another program growing on that card meanwhile counts too."""
    quality = model if engine == "parakeet" else _config["gpu_quality"]
    whisper_size = _config["gpu_model"] if engine == "parakeet" else model
    with _gpu_lock:
        # A loaded model would be part of the starting point.
        if still_running := _kill_gpu_worker():
            raise RuntimeError(f"cannot measure: {still_running}")
    time.sleep(2)  # the card has let go of its memory
    before = _used_per_card_mib()
    peaks = dict(before)
    stop = threading.Event()

    def rise() -> int:
        return 0 if _gpu_device_index is None else peaks[_gpu_device_index] - before[_gpu_device_index]

    def sample() -> None:
        while not stop.is_set():
            for index, used in _used_per_card_mib().items():
                peaks[index] = max(peaks[index], used)
            _burn_in["peak_mib"] = rise()
            stop.wait(0.1)

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    try:
        result = _transcribe_gpu(str(_BURN_IN_RECORDING), _BURN_IN_LANGUAGE, False, engine, whisper_size, quality,
                                 measuring=True)
    finally:
        stop.set()
        sampler.join()
    if "error" in result:
        raise RuntimeError(result["error"])
    return rise()


def _save_measured(engine: str, model: str, mib: int) -> None:
    """Keep a measurement: it replaces the estimate from now on, and survives a restart."""
    _VRAM_MEASURED.setdefault(engine, {})[model] = mib
    _VRAM_MIB[engine][model] = mib
    _VRAM_MEASURED_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = _VRAM_MEASURED_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(_VRAM_MEASURED, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(_VRAM_MEASURED_FILE)


def _burn_in_job(engine: str, model: str) -> None:
    """The measurement, in a thread of its own; the peak becomes what the model takes."""
    try:
        _burn_in["peak_mib"] = _measure(engine, model)
        _save_measured(engine, model, _burn_in["peak_mib"])
        print(f"[Burn-in] {engine} {model}: {_burn_in['peak_mib']} MiB", flush=True)
    except Exception as error:  # noqa: BLE001 — the burn-in shows any failure on its page instead of dying
        _burn_in["error"] = str(error)
        print(f"[Burn-in] failed: {error}", flush=True)
    finally:
        with _gpu_lock:
            _kill_gpu_worker()
        _burn_in["running"] = False


# ── Speaker Diarization (own worker process, own GPU) ────────
#
# Transcription and diarization are fully independent: both only read the
# same audio FILE, no tensors are shared. That is why the pyannote model can
# sit on a different card than Whisper — and why both jobs can run at the
# same time. They only meet at the end, on the CPU, where each Whisper
# segment gets the speaker whose turn overlaps it most.

_diarize_process: BaseProcess | None = None
_diarize_jobs: WorkerJobs | None = None  # from the worker's ready message until it is ended
_diarize_lock = threading.Lock()
_diarize_ttl_timer: threading.Timer | None = None
_diarize_device_index: int | None = None
_diarize_uuid: str = ""  # UUID of the card the diarization worker sits on
_diarize_host_pid: int | None = None  # The worker as nvidia-smi names it (host PID): its memory is read there
# A submitted diarization: the worker's jobs it went to and its number there (see _diarize_collect).
DiarizeTicket = tuple[WorkerJobs, int]


def _diarize_busy() -> bool:
    """Whether a diarization job is in flight (submitted and its result not yet collected)."""
    return _diarize_jobs is not None and _diarize_jobs.busy


def _start_diarize_worker() -> bool:
    if refusal := _loading_refusal():
        print(f"[Diarize] Not started: {refusal}", flush=True)
        return False
    with _placement_lock():
        return _choose_card_and_spawn_diarize_worker()


def _choose_card_and_spawn_diarize_worker() -> bool:
    """Start the diarization child process, avoiding Whisper's GPU."""
    global _diarize_process, _diarize_jobs, _diarize_device_index, _diarize_uuid, _diarize_host_pid

    selected = _find_best_gpu(min_vram_mib=_DIARIZE_MIN_VRAM_MIB,
                              exclude_uuid=_gpu_uuid or None,
                              min_compute_cap=_DIARIZE_MIN_COMPUTE_CAP, tag="Diarize")
    if selected is None and _gpu_uuid:
        # No second card with room — sharing Whisper's GPU is still better
        # than failing outright, as long as it has enough headroom left.
        print("[Diarize] No separate GPU free — retrying on Whisper's card", flush=True)
        selected = _find_best_gpu(min_vram_mib=_DIARIZE_MIN_VRAM_MIB,
                                  min_compute_cap=_DIARIZE_MIN_COMPUTE_CAP, tag="Diarize")
    if selected is None:
        return False
    gpu_idx, gpu_uuid = selected
    pids_before = set(_card_processes(gpu_uuid))

    _diarize_device_index = gpu_idx
    _diarize_uuid = gpu_uuid
    requests, results = _PROCESSES.Queue(), _PROCESSES.Queue()
    _diarize_process = _PROCESSES.Process(
        target=diarize_worker,
        args=(requests, results, gpu_idx, gpu_uuid, DIARIZE_MODEL, _HF_TOKEN),
        daemon=True,
        name=f"diarize-gpu-{gpu_idx}",
    )
    _diarize_process.start()

    try:
        msg = results.get(timeout=300)  # first run downloads models
        if msg.get("status") == "ready":
            _diarize_host_pid = _new_process(gpu_uuid, pids_before, "diarization worker")
            memory = _process_vram_mib(gpu_uuid, _diarize_host_pid)
            print(f"[Diarize] Worker ready on GPU {gpu_idx}, {memory} MiB", flush=True)
            _diarize_jobs = WorkerJobs("diarization worker", requests, results)
            return True
        print(f"[Diarize] Worker failed: {msg.get('error')}", flush=True)
    except queue.Empty:
        print("[Diarize] Worker failed to start (timeout)", flush=True)

    _kill_diarize_worker()
    requests.close()
    results.close()
    return False


def _kill_diarize_worker(withdrawn: str = "") -> str:
    """End the diarization process to release its VRAM; returns what still runs ("" when proven gone).
    Every job in flight gets ``withdrawn`` as its error, so its transcript comes without speakers."""
    global _diarize_process, _diarize_jobs, _diarize_device_index, _diarize_uuid, _diarize_host_pid

    if _diarize_process is not None:
        print(f"[Diarize] Ending worker (PID {_diarize_process.pid}, GPU {_diarize_device_index})", flush=True)
        still_running = _end_worker(_diarize_process, "diarization worker")
        if still_running:
            return still_running
        _diarize_process = None

    if _diarize_jobs is not None:
        _diarize_jobs.end(withdrawn or "the worker was ended")
        _diarize_jobs = None
    _diarize_device_index = None
    _diarize_uuid = ""
    _diarize_host_pid = None
    return ""


def _reset_diarize_ttl():
    """Reset the diarization auto-kill timer."""
    global _diarize_ttl_timer
    if _DIARIZE_TTL_MINUTES <= 0:
        return
    if _diarize_ttl_timer is not None:
        _diarize_ttl_timer.cancel()
    _diarize_ttl_timer = threading.Timer(_DIARIZE_TTL_MINUTES * 60, _end_idle_diarize_worker)
    _diarize_ttl_timer.daemon = True
    _diarize_ttl_timer.start()


def _end_idle_diarize_worker() -> None:
    """What the idle timer does when it runs out: as for the GPU worker (_end_idle_gpu_worker)."""
    with _diarize_lock:
        if threading.current_thread() is _diarize_ttl_timer and not _diarize_busy():
            _kill_diarize_worker()


def _diarize_submit(audio_path: str, num_speakers: int = 0) -> DiarizeTicket | None:
    """Queue a diarization job — returns immediately so Whisper can run in parallel on its own card; None when no
    worker can be started. The result is picked up by _diarize_collect() with the ticket."""
    with _diarize_lock:
        if (_diarize_process is None or not _diarize_process.is_alive()) and not _start_diarize_worker():
            return None
        jobs = _diarize_jobs
        assert jobs is not None  # the worker is alive here
        return jobs, jobs.submit({"audio_path": audio_path, "num_speakers": num_speakers})


def _diarize_collect(ticket: DiarizeTicket, timeout: int) -> dict:
    """Wait for the result of this diarization job: its turns and speakers, or its error."""
    jobs, number = ticket
    try:
        result = jobs.result(number, timeout)
    except queue.Empty:
        # The worker would still deliver the result late; it is ended, as the GPU worker after its timeout.
        with _diarize_lock:
            if _diarize_jobs is jobs:  # not a worker started since
                _kill_diarize_worker(f"no result within {timeout} s")
        return {"error": f"Diarization timeout ({timeout}s)"}
    if "withdrawn" in result:
        return {"error": f"diarization withdrawn: {result['withdrawn']}"}
    _reset_diarize_ttl()
    return result


def _smooth_speakers(merged: list, min_run: int = 2) -> list:
    """Drop speaker runs shorter than ``min_run`` words.

    Word-level assignment reacts to every flicker in the diarization: a
    single "yeah" landing on the other speaker would split a sentence into
    three blocks. Runs below the threshold are absorbed into the surrounding
    speaker, which keeps real turn changes (always several words) intact.
    """
    if not merged:
        return merged

    # Group into consecutive runs of the same speaker
    runs: list[list] = [[merged[0]]]
    for item in merged[1:]:
        if item[3] == runs[-1][0][3]:
            runs[-1].append(item)
        else:
            runs.append([item])

    for i, run in enumerate(runs):
        # Words the diarization left uncovered (gaps between turns) always
        # join a neighbour — a bare "SPEAKER_?" block would only chop the
        # sentence apart without adding information.
        if run[0][3] is not None and len(run) >= min_run:
            continue
        # Absorb into whichever neighbour exists (prefer the previous one,
        # so a stray word joins the sentence it interrupts).
        neighbour = None
        if i > 0:
            neighbour = runs[i - 1][0][3]
        elif i + 1 < len(runs):
            neighbour = runs[i + 1][0][3]
        if neighbour is not None:
            runs[i] = [(s, e, t, neighbour) for s, e, t, _ in run]

    return [item for run in runs for item in run]


def _merge_speakers(segments: list, turns: list) -> list:
    """Attach a speaker label to each Whisper segment by largest overlap.

    Both lists are time-sorted, so a moving index keeps this linear instead
    of comparing every segment against every turn (a 2.5 h recording has
    thousands of each).
    """
    turns = sorted(turns, key=lambda t: t[0])
    merged = []
    idx = 0
    for start, end, text in segments:
        # Turns that end before this segment starts can never match a later
        # segment either — skip them permanently.
        while idx < len(turns) and turns[idx][1] < start:
            idx += 1
        best_speaker, best_overlap = None, 0.0
        probe = idx
        while probe < len(turns) and turns[probe][0] < end:
            overlap = min(end, turns[probe][1]) - max(start, turns[probe][0])
            if overlap > best_overlap:
                best_overlap, best_speaker = overlap, turns[probe][2]
            probe += 1
        merged.append((start, end, text, best_speaker))
    return merged


def _format_speaker_text(merged: list) -> str:
    """Render merged pieces as speaker-labelled blocks.

    Consecutive pieces of the same speaker are joined into one block, so the
    result reads like a dialogue transcript instead of one label per word.

    Pieces are single words when diarizing (Whisper's word timestamps carry
    their own leading space, so they are concatenated verbatim — inserting
    another space would double every gap).
    """
    blocks: list[str] = []
    current: str | None = None
    buf: list[str] = []

    def flush() -> None:
        if buf:
            blocks.append(f"[{current}] {''.join(buf).strip()}")

    for _start, _end, text, speaker in merged:
        label = speaker or "SPEAKER_?"
        if label != current:
            flush()
            current, buf = label, []
        # Whisper words start with a space; segment fallbacks may not, so
        # add one where it would otherwise glue two pieces together.
        piece = text if (text.startswith(" ") or not buf) else f" {text}"
        buf.append(piece)
    flush()
    return "\n\n".join(blocks)


# ── Web-UI ───────────────────────────────────────────────────

def _log_client(action: str, **details: str) -> None:
    """Who asked for what — the service has no access log, and the caller of a GPU load
    would otherwise stay unknown."""
    fields = " ".join(f"{key}={value}" for key, value in details.items())
    print(f"[Request] {action} {fields} from={request.remote_addr} "
          f"agent={request.user_agent.string!r}", flush=True)


# The web page (plain HTML, CSS and JavaScript in ui/, no build step). It holds no data of its own: it
# asks /status, /config, /unload and /transcribe, like any other client.
UI_DIR = Path(__file__).parent / "ui"
UI_PREFIX = "/ui"
# It may only load its own files and talk to this service; no-cache so that a fixed page arrives at once
# (the ETag decides, an unchanged file costs one short answer).
UI_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": "no-cache",
}


# ── Access (the rules are in auth.py) ────────────────────────

# Where gunicorn listens (gunicorn.conf.py reads the same variables): beyond loopback only with the token.
LISTEN_HOST = os.environ["STT_HOST"]
_TOKEN_FILE = os.environ.get("STT_TOKEN_FILE", "")
_access = access_for(LISTEN_HOST, read_token(Path(_TOKEN_FILE)) if _TOKEN_FILE else None)
# The commands that change something: they need the token also on this machine.
# By route, so that a name in the path (<name>) does not make a command of its own.
_CHANGING = {("POST", "/config"), ("POST", "/burn-in"), ("POST", "/hosts/<name>/burn-in"), ("POST", "/replacements/sync")}


def _open_to_all(path: str) -> bool:
    """The page itself (it sends the token entered on it) and the health check, as at the TTS-Suite."""
    return path in ("/", "/health") or path.startswith(f"{UI_PREFIX}/")


@app.before_request
def _check_access():
    if _open_to_all(request.path):
        return None
    route = request.url_rule.rule if request.url_rule else request.path
    changes_something = (request.method, route) in _CHANGING
    refusal = _access.refusal(request.headers.get(TOKEN_HEADER, ""), changes_something, request.remote_addr)
    if refusal is None:
        return None
    _log_client("refused", path=request.path)
    return _error(401, "unauthorized", refusal)


@app.route("/", methods=["GET"])
def index():
    # Relative, so that it also works behind a reverse proxy that serves the service under a prefix (/stt-suite/).
    return redirect("ui/")


@app.route(f"{UI_PREFIX}/", defaults={"filename": "index.html"})
@app.route(f"{UI_PREFIX}/<path:filename>")
def ui(filename: str):
    response = send_from_directory(UI_DIR, filename)
    response.headers.update(UI_HEADERS)
    return response


# ── API Endpoints ────────────────────────────────────────────

def _loaded() -> dict:
    """What is in memory per device: engine and model name ("parakeet-fp32", "large-v3"), or None. The GPU only
    counts once its worker is ready: "loaded" means "takes a recording now" (a loading worker still holds its card,
    see /gpu/holders)."""
    gpu_ready = _gpu_ready and _gpu_worker_alive()
    if _parakeet_cpu is not None:
        cpu = {"engine": "parakeet", "model": _model_name("parakeet", "", _parakeet_cpu_quality)}
    elif _model_cpu is not None:
        cpu = {"engine": "whisper", "model": _cpu_model_name}
    else:
        cpu = None
    gpu = {"engine": _gpu_engine, "model": _gpu_model_name} if gpu_ready else None
    return {"cpu": cpu, "gpu": gpu}


def _held_or_configured(loaded: dict | None, prefix: str) -> dict:
    """What /health names for a device: the model in memory, else the configured one, both as engine and model name
    ("parakeet-fp32", "large-v3")."""
    if loaded is not None:
        return loaded
    engine = _config[f"{prefix}_engine"]
    return {"engine": engine, "model": _model_name(engine, _config[f"{prefix}_model"], _config[f"{prefix}_quality"])}


@app.route("/health", methods=["GET"])
def health():
    """Health check — reports model status per device."""
    loaded = _loaded()
    cpu, gpu = _held_or_configured(loaded["cpu"], "cpu"), _held_or_configured(loaded["gpu"], "gpu")
    if loaded["cpu"] or loaded["gpu"]:
        status, model_loaded = "ok", True
    elif EAGER_LOAD:
        status, model_loaded = "loading", False
    else:
        status, model_loaded = "idle", False

    return jsonify({
        "machine": MACHINE,
        "version": VERSION,
        "status": status,
        "model_loaded": model_loaded,
        "cpu_loaded": loaded["cpu"] is not None,
        "cpu_engine": cpu["engine"],
        "cpu_model": cpu["model"],
        "gpu_loaded": loaded["gpu"] is not None,
        "gpu_engine": gpu["engine"],
        "gpu_model": gpu["model"],
        "gpu_device_index": _gpu_device_index,
        "gpu_ttl_minutes": _config["gpu_ttl_minutes"],
        "gpu_busy": _gpu_busy(),
        "gpu_ttl_remaining_seconds": _gpu_ttl_remaining_s(),
    })


# ── Choosing what transcribes ────────────────────────────────

DEVICES = ["cpu", "cuda", "auto"]


def _candidate(device: str, engine: str | None, model: str | None, quality: str | None) -> dict:
    """One thing that could transcribe: a device with an engine and its model. What a request
    does not name is the configured value of that device."""
    prefix = "gpu" if device == "cuda" else "cpu"
    return {
        "host": None,  # device=cuda means this machine; another one only comes in through the auto list
        "device": device,
        "engine": engine or _config[f"{prefix}_engine"],
        "model": model or _config[f"{prefix}_model"],
        "quality": quality or _config[f"{prefix}_quality"],
    }


def _chain_candidate(entry: dict) -> dict:
    """An entry of the auto list as a candidate: its model is a Whisper size or a Parakeet precision."""
    prefix = "gpu" if entry["device"] == "cuda" else "cpu"
    parakeet = entry["engine"] == "parakeet"
    return {
        "host": entry["host"],
        "device": entry["device"],
        "engine": entry["engine"],
        "model": _config[f"{prefix}_model"] if parakeet else entry["model"],
        "quality": entry["model"] if parakeet else _config[f"{prefix}_quality"],
    }


def _plan(device: str, engine: str | None, model: str | None, quality: str | None) -> list[dict]:
    """What to try, in order. `cpu` and `cuda` name exactly one candidate (what the device is set to,
    or what the request names); `auto` tries the entries of the configured list from the top."""
    if device != "auto":
        return [_candidate(device, engine, model, quality)]
    return [_chain_candidate(entry) for entry in _config["auto_chain"] if entry["enabled"]]


def _label(candidate: dict) -> str:
    """The candidate for messages and answers: "cuda whisper large-v3", "Aragon cpu parakeet int8"."""
    detail = candidate["quality"] if candidate["engine"] == "parakeet" else candidate["model"]
    where = f"{candidate['host']} " if candidate["host"] else ""
    return f"{where}{candidate['device']} {candidate['engine']} {detail}"


# What each other machine answered to `GET /health` during one recording, or why it did not (see _ask_host).
HostAnswers = dict[str, dict | RemoteUnavailable]


@dataclass
class Job:
    """One recording on its way through the plan."""
    upload_path: str  # the recording as sent: what another machine gets
    work_path: str  # 16 kHz WAV when decoded (diarization, Parakeet), else the upload
    language: str
    diarize: bool
    num_speakers: int
    speech_span: bool = False
    replace: bool = True  # the replacement list goes over the text before it is returned
    diarize_ticket: DiarizeTicket | None = None  # the local diarization, once queued
    diarize_tried: bool = False
    hosts_asked: HostAnswers = field(default_factory=dict)

    @property
    def diarize_queued(self) -> bool:
        return self.diarize_ticket is not None

    @property
    def wants_segments(self) -> bool:
        """Whether the engine must return the word times: for the speaker labels and for the speech span."""
        return self.diarize_queued or self.speech_span

    def start_diarization(self) -> None:
        """Queue the local diarization, at most once: only when the plan reaches a candidate on this machine,
        since another machine's answer brings its own. Called right before that candidate runs, so the
        two still run in parallel on their own cards."""
        if not self.diarize or self.diarize_tried:
            return
        self.diarize_tried = True
        # The worker reads the decoded PCM, so a failed conversion means no speaker labels, never a broken run; so does
        # a GPU lost while its card is sought (the restart is under way), also for a candidate on the CPU.
        try:
            self.diarize_ticket = _diarize_submit(self.work_path, self.num_speakers) if self.work_path != self.upload_path else None
        except GpuLost:
            self.diarize_ticket = None
        if not self.diarize_queued:
            print("[Diarize] Could not start — returning plain transcript", flush=True)

    def take_diarization(self) -> DiarizeTicket | None:
        """The queued local diarization, handed out once: whoever takes it collects its result."""
        ticket, self.diarize_ticket = self.diarize_ticket, None
        return ticket

    def drop_diarization(self) -> None:
        """A local diarization nobody took (another machine transcribed, nothing could, an error): its job is waited
        for briefly and then let go, so that it does not count as in flight any more (_diarize_collect)."""
        if (ticket := self.take_diarization()) is not None:
            _diarize_collect(ticket, timeout=10)


def _speech_span(segments: list) -> tuple[float | None, float | None]:
    """Where the speech lies in the recording: start of the first and end of the last word, in seconds."""
    if not segments:
        return None, None
    return round(min(start for start, _, _ in segments), 2), round(max(end for _, end, _ in segments), 2)


def _host_named(name: str) -> Host:
    return Host(**next(host for host in _config["hosts"] if host["name"] == name))


def _engine_fields(candidate: dict) -> dict[str, str]:
    """What names this entry to the suite on the other machine (/transcribe and /warm take the same fields):
    its device, engine and model, the model being a Whisper size or a Parakeet precision."""
    fields = {"device": candidate["device"], "engine": candidate["engine"]}
    if candidate["engine"] == "parakeet":
        fields["quality"] = candidate["quality"]
    else:
        fields["model"] = candidate["model"]
    return fields


def _remote_fields(candidate: dict, job: Job) -> dict[str, str]:
    """The form the suite on the other machine gets: this entry's device, engine and model, and the wish
    for speaker labels and for the speech span, which that suite then fulfils itself."""
    fields = _engine_fields(candidate) | {"language": job.language}
    if job.diarize:
        fields |= {"diarize": "1", "num_speakers": str(job.num_speakers)}
    if job.speech_span:
        fields["speech_span"] = "1"
    # The wish goes along: the machine that transcribes applies its list, and what comes back is passed on as it is.
    return fields | {"replace": "1" if job.replace else "0"}


def _run_on_host(candidate: dict, job: Job) -> dict:
    """Hand the recording to the suite on another machine. :class:`RemoteUnavailable` when it cannot
    take it; its answer is taken over as it is."""
    host = _host_named(candidate["host"])
    _ask_host(host.name, job.hosts_asked)  # a machine that is off is known from its short limit, not the long one below
    print(f"[STT] Handing over to {host.name}: {_label(candidate)}", flush=True)
    started = time.monotonic()
    result = transcribe_on_host(host, job.upload_path, _remote_fields(candidate, job), _config["host_timeout_s"])
    print(f"[STT] {host.name} transcribed in {time.monotonic() - started:.2f}s", flush=True)
    return result


def _run_candidate(candidate: dict, job: Job) -> dict:
    """Transcribe with this candidate. :class:`CandidateUnavailable` when it cannot take it now."""
    if candidate["host"]:
        return _run_on_host(candidate, job)
    job.start_diarization()
    engine, model, quality = candidate["engine"], candidate["model"], candidate["quality"]
    if candidate["device"] == "cuda":
        result = _transcribe_gpu(job.work_path, job.language, job.wants_segments, engine, model, quality)
    elif engine == "parakeet":
        result = _transcribe_parakeet_cpu(job.work_path, job.language, quality, job.wants_segments)
    else:
        result = _transcribe_cpu(job.work_path, job.language, job.wants_segments, model)
    if "error" not in result:
        # The answer names what really transcribed.
        result["device"] = candidate["device"]
        result["engine"] = engine
        if engine == "parakeet":
            result["quality"] = quality
        else:
            result["model"] = model
    return result


class NotLoaded(CandidateUnavailable):
    """This entry's model is not in memory: a recording would wait for the load. Only the readiness walk of
    `device=auto` raises it, so that the recording goes to an entry that is ready (_skip_unloaded)."""


def _is_loaded_here(candidate: dict) -> bool:
    """Whether this machine holds the candidate's model now. Takes no lock: a warm-up may hold the GPU's for the
    seconds a load takes, and a wrong guess only means the walk of the plan as it was before."""
    engine, model, quality = candidate["engine"], candidate["model"], candidate["quality"]
    if candidate["device"] == "cuda":
        return _loaded()["gpu"] == {"engine": engine, "model": _model_name(engine, model, quality)}
    if engine == "parakeet":
        return _parakeet_cpu is not None and _parakeet_cpu_quality == quality
    return _model_cpu is not None and _cpu_model_name == model


def _is_loaded_on_host(candidate: dict, health: dict) -> bool:
    """Whether the other machine holds the candidate's model, by its /health (`gpu_loaded` there means ready; a
    loaded CPU model is named by `cpu_model`, "parakeet-int8" or a Whisper size)."""
    name = _model_name(candidate["engine"], candidate["model"], candidate["quality"])
    if candidate["device"] == "cuda":
        return health["gpu_loaded"] and health["gpu_engine"] == candidate["engine"] and health["gpu_model"] == name
    return health["cpu_loaded"] and health["cpu_model"] == name


def _ask_host(name: str, hosts_asked: HostAnswers) -> dict:
    """The `GET /health` answer of that machine (within the probe's short limit); :class:`RemoteUnavailable` when it
    does not answer. Each machine is asked once per recording (`hosts_asked`, kept by the Job): the walk of the auto
    list and the hand-over share the answer, and a failure is raised again without asking anew."""
    if name not in hosts_asked:
        try:
            hosts_asked[name] = host_health(_host_named(name), _config["host_probe_timeout_ms"] / 1000)
        except RemoteUnavailable as unavailable:
            hosts_asked[name] = unavailable
    answer = hosts_asked[name]
    if isinstance(answer, RemoteUnavailable):
        raise answer
    return answer


def _require_loaded(candidate: dict, hosts_asked: HostAnswers) -> None:
    """:class:`NotLoaded` unless the candidate's model is in memory, :class:`RemoteUnavailable` when its machine
    does not answer (_ask_host)."""
    if candidate["host"]:
        loaded = _is_loaded_on_host(candidate, _ask_host(candidate["host"], hosts_asked))
    else:
        loaded = _is_loaded_here(candidate)
    if not loaded:
        raise NotLoaded("not loaded — loading in the background for the next recording")


def _skip_unloaded(plan: list[dict], hosts_asked: HostAnswers) -> tuple[list[dict], list[dict], list[dict]]:
    """`device=auto` should not wait for a load when an entry further down is ready (the GPU worker ended after its
    idle time, the model of the other machine is gone). Walks the plan to the first entry whose model is in memory.
    Returns the plan from there, the entries in front of it that are left out (with the reason: not loaded, or the
    machine does not answer) and, of those, the ones to load in the background (_warm_for_next_recording). Without
    a loaded entry the plan stays as it is: it loads as it goes."""
    skipped: list[dict] = []
    cold: list[dict] = []
    for position, candidate in enumerate(plan):
        try:
            _require_loaded(candidate, hosts_asked)
        except NotLoaded as unloaded:
            cold.append(candidate)
            skipped.append({"tried": _label(candidate), "reason": str(unloaded)})
        except RemoteUnavailable as unavailable:
            skipped.append({"tried": _label(candidate), "reason": str(unavailable)})
        else:
            for index, entry in enumerate(skipped):
                _log_not_possible(entry["tried"], entry["reason"], _label(plan[index + 1]))
            return plan[position:], skipped, cold
    return plan, [], []


def _warm_local(candidate: dict) -> None:
    """Load the candidate's model on this machine without a recording. :class:`CandidateUnavailable` when it
    cannot be loaded now."""
    engine, model, quality = candidate["engine"], candidate["model"], candidate["quality"]
    if candidate["device"] == "cuda":
        _warm_gpu(engine, model, quality)
    elif engine == "parakeet":
        _ensure_parakeet_cpu(quality)
    else:
        with _cpu_lock:
            _ensure_cpu_model(model)


def _warm_candidate(candidate: dict) -> None:
    """Load the candidate's model, here or on its machine (whose suite loads it on `POST /warm`)."""
    if candidate["host"]:
        warm_on_host(_host_named(candidate["host"]), _engine_fields(candidate), _config["host_timeout_s"])
    else:
        _warm_local(candidate)


def _warm_for_next_recording(candidates: list[dict]) -> None:
    """Load the first of these entries that can be loaded now; the next recording then finds it ready. Runs in a
    thread of its own, started by the plan once this recording is transcribed (_run_plan)."""
    for candidate in candidates:
        try:
            _warm_candidate(candidate)
        except CandidateUnavailable as unavailable:
            print(f"[STT] {_label(candidate)} not warmed ({unavailable})", flush=True)
        else:
            print(f"[STT] Warmed {_label(candidate)} for the next recording", flush=True)
            return


def _log_not_possible(label: str, reason: str, following: str | None) -> None:
    print(f"[STT] {label} not possible ({reason})" + (f" — next: {following}" if following else ""), flush=True)


def _run_plan(plan: list[dict], job: Job) -> tuple[dict, list[dict], dict]:
    """Walk the plan until one candidate transcribes. Returns its result, the entries that
    could not take it (with the reason), so an answer after a fallback says what happened, and the
    candidate that did it (its `host` tells this machine from another one).
    Entries whose model is not loaded are left out when a later one is ready (_skip_unloaded), and loaded in the
    background once this recording is transcribed: started earlier, the load could take the place of the very model
    the recording goes to (two entries on one device of one machine), and it would hold the placement lock a local
    diarization needs to start. Raises :class:`CandidateUnavailable` when no candidate could (a single candidate, or a
    list that does not end with the CPU)."""
    plan, skipped, cold = _skip_unloaded(plan, job.hosts_asked)
    try:
        return _first_that_transcribes(plan, job, skipped)
    finally:
        if cold:
            threading.Thread(target=_warm_for_next_recording, args=(cold,), daemon=True, name="warm").start()


def _first_that_transcribes(plan: list[dict], job: Job, skipped: list[dict]) -> tuple[dict, list[dict], dict]:
    """The walk of `_run_plan` over the entries that are left: `skipped` gets what could not take the recording."""
    remaining = list(plan)
    while remaining:
        candidate = remaining.pop(0)
        try:
            return _run_candidate(candidate, job), skipped, candidate
        except CandidateUnavailable as unavailable:
            skipped.append({"tried": _label(candidate), "reason": str(unavailable)})
            if isinstance(unavailable, (GpuWithdrawn, GpuLost)):
                # Another GPU model would take the card straight back from whoever freed it (withdrawn), or
                # the GPU is gone (lost). The cards of other machines are not meant by that.
                withdrawn = [c for c in remaining if c["device"] == "cuda" and not c["host"]]
                skipped += [{"tried": _label(c), "reason": str(unavailable)} for c in withdrawn]
                remaining = [c for c in remaining if c not in withdrawn]
            elif isinstance(unavailable, HostUnreachable):
                # Its other entries would only meet the same failure (_ask_host keeps it for this recording).
                # A machine that answers but refuses (503: its card is full) keeps its other entries.
                unreachable = [c for c in remaining if c["host"] == candidate["host"]]
                skipped += [{"tried": _label(c), "reason": str(unavailable)} for c in unreachable]
                remaining = [c for c in remaining if c not in unreachable]
            _log_not_possible(_label(candidate), str(unavailable), _label(remaining[0]) if remaining else None)
    raise CandidateUnavailable("; ".join(f"{entry['tried']}: {entry['reason']}" for entry in skipped))


def _host_state(host: dict) -> dict:
    """One configured machine as the page shows it: reachable with what its suite reports, or why not."""
    state = {"name": host["name"], "url": host["url"], "reachable": True, "error": None, "health": None}
    try:
        state["health"] = host_health(Host(**host), _config["host_probe_timeout_ms"] / 1000)
    except RemoteUnavailable as unavailable:
        state.update(reachable=False, error=str(unavailable))
    return state


@app.route("/hosts", methods=["GET"])
def hosts_state():
    """The other machines of the config and whether their suite answers `GET /health`, asked in parallel so
    that a machine that is off does not hold up the others."""
    hosts = list(_config["hosts"])
    if not hosts:
        return jsonify({"hosts": []})
    with ThreadPoolExecutor(max_workers=len(hosts)) as pool:
        return jsonify({"hosts": list(pool.map(_host_state, hosts))})


def _through_host(name: str, method: str, path: str, body: dict | None = None):
    """What the suite of the machine `name` answers to this request, with its status and body: the page
    shows a refusal (a burn-in already running, the GPU busy) as it does for this machine's own."""
    if name not in [host["name"] for host in _config["hosts"]]:
        return _error(404, "unknown_host", f"No machine named {name!r} in hosts")
    try:
        status, answer = request_json(_host_named(name), method, path, _config["host_probe_timeout_ms"] / 1000, body)
        return jsonify(answer), status
    except HostUnreachable as unreachable:
        return _error(502, "host_unreachable", str(unreachable))
    except RemoteUnavailable as refused:
        if refused.body is not None and refused.status is not None:
            return jsonify(refused.body), refused.status
        return _error(refused.status or 502, "host_unreachable", str(refused))


@app.route("/hosts/<name>/engines", methods=["GET"])
def host_engines(name: str):
    return _through_host(name, "GET", "/engines")


@app.route("/hosts/<name>/burn-in", methods=["GET"])
def host_burn_in_status(name: str):
    return _through_host(name, "GET", "/burn-in")


@app.route("/hosts/<name>/burn-in", methods=["POST"])
def host_burn_in_start(name: str):
    """Start the burn-in on that machine's suite: one per machine is enough, what a model takes is the same on
    each of its cards."""
    body = request.get_json(silent=True)
    return _through_host(name, "POST", "/burn-in", body if isinstance(body, dict) else {})


def _invalid_choice(device: str, engine: str | None, model: str | None, quality: str | None) -> str | None:
    """What is wrong with the choice a request makes (/transcribe, /warm), None when it is valid. What a
    request leaves out (None) is the configured value."""
    for name, value, allowed in (("device", device, DEVICES), ("engine", engine, ENGINES),
                                 ("model", model, AVAILABLE_MODELS), ("quality", quality, PARAKEET_QUALITIES)):
        if value is not None and value not in allowed:
            return f"Invalid {name}: {value}. Use one of {allowed}"
    return None


@app.route("/warm", methods=["POST"])
def warm():
    """Load a model on this machine without a recording, so that the next one finds it ready: the other
    machine's `device=auto` asks for it when its walk of the auto list finds this model cold. JSON body:
    {"device": "cpu" | "cuda", "engine", "model", "quality"}, the last three as for /transcribe (what is left out is
    the configured value of the device). Answers when the model is in memory (200), 503 when it cannot be
    loaded now (no card has room, a burn-in measures, ...)."""
    body = request.get_json(silent=True)
    if not isinstance(body, dict) or set(body) - {"device", "engine", "model", "quality"}:
        return _error(400, "bad_request", "body: {device, engine, model, quality}")
    device, engine, model, quality = (body.get(name) for name in ("device", "engine", "model", "quality"))
    if device not in ("cpu", "cuda"):
        return _error(400, "bad_request", f"Invalid device: {device}. Use one of ['cpu', 'cuda']")
    if invalid := _invalid_choice(device, engine, model, quality):
        return _error(400, "bad_request", invalid)
    candidate = _candidate(device, engine, model, quality)
    _log_client("warm", device=device, engine=candidate["engine"])
    try:
        _warm_local(candidate)
    except CandidateUnavailable as unavailable:
        return _error(503, "unavailable", f"Unavailable: {unavailable}")
    return jsonify({"loaded": _loaded()["gpu" if device == "cuda" else "cpu"]})


@app.route("/transcribe", methods=["POST"])
def transcribe():
    """Transcribe audio file.

    Form data:
        file:         Audio file (WAV, MP3, M4A, OGG, FLAC, WebM)
        device:       "cpu" or "cuda" (default: "cpu"): exactly the configured model of that
                      device ON THIS MACHINE, or a 503 when the GPU has no room for it. "auto":
                      the entries of the auto list from the top, on this machine or another
                      one running this suite, starting with the first whose model is loaded (the
                      ones before it load in the background); the answer lists what could not take it
                      (`fallback`) and names the machine that did (`host`, always a name: this machine's own or the other's).
        language:     Language code, e.g. "de", "en" (default: from config)
        diarize:      "1" to label speakers (default: off — pointless for
                      short voice commands, only worth it for interviews)
        num_speakers: Optional hint if the speaker count is known
        replace:      "0" to get the text as the engine wrote it, without the replacement list of the
                      settings (default: "1"). Over `text` and `text_speakers` of what this machine transcribed itself;
                      the wish also goes to another machine that takes the recording.
        speech_span:  "1" to get `speech_start` and `speech_end` in the answer: seconds from the start
                      of the recording to the first word's beginning and the last word's end
                      (both null when no word was recognised)
        engine:       "whisper" or "parakeet" (default: the engine configured for the device)
        model:        Whisper only — a size from `available_models` for this request
                      (default: cpu_model / gpu_model, by device)
        quality:      Parakeet only — "fp32" or "int8" for this request
                      (default: cpu_quality / gpu_quality, by device)
    """
    if "file" not in request.files:
        return _error(400, "bad_request", "No file provided")

    audio_file = request.files["file"]
    device = request.form.get("device", "cpu")
    language = request.form.get("language", _config["language"])
    diarize = request.form.get("diarize", "0") in ("1", "true", "True")
    speech_span = request.form.get("speech_span", "0") in ("1", "true", "True")
    replacing = request.form.get("replace", "1") in ("1", "true", "True")
    try:
        num_speakers = int(request.form.get("num_speakers", "0"))
    except ValueError:
        num_speakers = 0
    # Request wins; otherwise the configured default (UI: "Sprecheranzahl").
    if num_speakers <= 0:
        num_speakers = _config["num_speakers"]

    engine = request.form.get("engine") or None
    model = request.form.get("model") or None
    quality = request.form.get("quality") or None
    if invalid := _invalid_choice(device, engine, model, quality):
        return _error(400, "bad_request", invalid)
    if device == "auto" and (engine or model or quality):
        return _error(400, "bad_request", "engine, model and quality do not apply to device=auto: it follows the auto list")
    plan = _plan(device, engine, model, quality)

    _log_client("transcribe", device=device, engine=plan[0]["engine"], diarize=str(diarize))

    suffix = Path(audio_file.filename or "audio.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        audio_file.save(tmp)
        tmp_path = tmp.name

    work_path = tmp_path
    try:
        # With diarization both engines need the same 16 kHz mono audio —
        # decode it once here instead of twice in parallel (SSOT for the
        # decoded audio). Without diarization Whisper decodes internally as
        # before, so nothing changes for the common short-command case.
        # Parakeet (onnx-asr) reads only WAV, so it always gets the decoded file.
        # Another machine decodes by itself: only entries on this one count.
        local = [candidate for candidate in plan if not candidate["host"]]
        parakeet_possible = any(candidate["engine"] == "parakeet" for candidate in local)
        if local and (diarize or parakeet_possible):
            work_path = _decode_to_wav16k(tmp_path)
            if parakeet_possible and work_path == tmp_path:
                return _error(500, "decode_failed", "Audio could not be decoded to 16 kHz WAV")

        # The local diarization is queued by the plan right before the first local candidate runs (so it
        # runs on its own card while that one transcribes, and not at all when another machine does it).
        job = Job(upload_path=tmp_path, work_path=work_path, language=language, diarize=diarize, num_speakers=num_speakers,
                  speech_span=speech_span, replace=replacing)
        try:
            return _answer(plan, job)
        finally:
            job.drop_diarization()  # whatever ended the request, a diarization nobody took is let go
    finally:
        Path(tmp_path).unlink(missing_ok=True)
        if work_path != tmp_path:
            Path(work_path).unlink(missing_ok=True)


def _answer(plan: list[dict], job: Job):
    """The answer to /transcribe once the recording is saved and decoded: walk the plan, then lay the speech span and
    the local speaker labels over the result."""
    try:
        result, skipped, done_by = _run_plan(plan, job)
    except CandidateUnavailable as unavailable:
        # 503 (not 500): tells the client "nothing can take this now" — distinct from real errors.
        # Which device to use instead is the client's choice (or `device=auto`).
        return _error(503, "unavailable", f"Unavailable: {unavailable}")
    if "error" in result:
        return _error(500, "transcription_failed", result["error"])

    result["host"] = done_by["host"] or MACHINE
    # Another machine's answer carries its own speaker labels and speech span; a local diarization, started before
    # the plan came to it, is of no use (transcribe() lets it go).
    if not done_by["host"]:
        if job.speech_span:
            result["speech_start"], result["speech_end"] = _speech_span(result["segments"])
        if (ticket := job.take_diarization()) is not None:
            _add_speakers(result, ticket)
    result.pop("segments", None)
    # Only a text this machine transcribed: another machine's answer is passed on as it came (it applied its own list).
    if job.replace and not done_by["host"]:
        for key in ("text", "text_speakers"):
            if key in result:
                result[key] = replace.apply(_config["replacements"], result[key])
    if skipped:
        result["fallback"] = skipped
    return jsonify(result)


def _add_speakers(result: dict, ticket: DiarizeTicket) -> None:
    """The speaker labels of the local diarization, laid over the word times of this machine's transcript; when the
    diarization failed, the reason instead (the plain transcript is still valid, so the request does not fail)."""
    dia = _diarize_collect(ticket, timeout=_GPU_RESULT_TIMEOUT_S)
    segments = result.get("segments")
    if "turns" in dia and segments:
        merged = _smooth_speakers(_merge_speakers(segments, dia["turns"]))
        result["text_speakers"] = _format_speaker_text(merged)
        result["speakers"] = dia["speakers"]
        result["diarize_time"] = dia["time"]
    else:
        result["diarize_error"] = dia.get("error", "no word times to lay the speakers over")


def _gpu_worker_entry(host: str, engine: str, model: str, busy: bool, ttl_remaining_seconds: float | None) -> dict:
    return {"host": host, "engine": engine, "model": model, "busy": busy, "ttl_remaining_seconds": ttl_remaining_seconds}


def _other_gpu_worker(host: dict) -> dict | None:
    """The GPU worker of another machine as `/status` lists it, None when it is off or has no worker loaded."""
    try:
        answer = host_health(Host(**host), _config["host_probe_timeout_ms"] / 1000)
    except RemoteUnavailable:
        return None
    if not answer["gpu_loaded"]:
        return None
    return _gpu_worker_entry(host["name"], answer["gpu_engine"], answer["gpu_model"],
                             answer["gpu_busy"], answer["gpu_ttl_remaining_seconds"])


def _gpu_workers(loaded: dict) -> list[dict]:
    """The GPU workers a dictation can run on now: this machine's, then those of the machines whose GPU
    an enabled auto-list entry uses. They are asked in parallel with `GET /health` (never `/status`: two
    machines listing each other would ask in a circle)."""
    workers = []
    if loaded["gpu"] is not None:
        workers.append(_gpu_worker_entry(MACHINE, loaded["gpu"]["engine"], loaded["gpu"]["model"],
                                         _gpu_busy(), _gpu_ttl_remaining_s()))
    gpu_hosts = {entry["host"] for entry in _config["auto_chain"] if entry["enabled"] and entry["device"] == "cuda"}
    hosts = [host for host in _config["hosts"] if host["name"] in gpu_hosts]
    if hosts:
        with ThreadPoolExecutor(max_workers=len(hosts)) as pool:
            workers += [worker for worker in pool.map(_other_gpu_worker, hosts) if worker is not None]
    return workers


@app.route("/status", methods=["GET"])
def status():
    """Detailed status including memory usage and full config."""
    loaded = _loaded()
    gpu_ready = loaded["gpu"] is not None
    gpu_holds_card = _gpu_worker_alive()  # a loading worker already holds its card
    diarize_alive = _diarize_process is not None and _diarize_process.is_alive()
    result = {
        **_config,
        "machine": MACHINE,
        "version": VERSION,
        # What is in memory now (a configured model can differ: it loads on the next request).
        "cpu_loaded": loaded["cpu"] is not None,
        "cpu_loaded_engine": loaded["cpu"]["engine"] if loaded["cpu"] else None,
        "cpu_loaded_model": loaded["cpu"]["model"] if loaded["cpu"] else None,
        "gpu_loaded": gpu_ready,
        "gpu_loaded_engine": loaded["gpu"]["engine"] if gpu_ready else None,
        "gpu_loaded_model": loaded["gpu"]["model"] if gpu_ready else None,
        "gpu_busy": _gpu_busy(),
        "gpu_ttl_remaining_seconds": _gpu_ttl_remaining_s(),
        # The GPU workers a dictation can run on (this machine's first, host == machine), so that a program
        # shows its GPU sign also when the card is on another machine; gpu_loaded etc. stay this machine's own.
        "gpu_workers": _gpu_workers(loaded),
        "gpu_device_index": _gpu_device_index,
        "gpu_worker_pid": _gpu_process.pid if gpu_holds_card else None,
        # Which card holds what, by UUID (indices differ between machines and containers), and what the
        # worker holds there now. GPU-Orc reads these to free cards without guessing.
        "gpu_uuid": _gpu_uuid if gpu_holds_card else None,
        "gpu_memory_mib": _process_vram_mib(_gpu_uuid, _gpu_host_pid) if gpu_holds_card else None,
        "diarize_loaded": diarize_alive,
        "diarize_gpu_uuid": _diarize_uuid if diarize_alive else None,
        # SSOT for clients building a dropdown (AIfred STT tab, the web page).
        "available_models": AVAILABLE_MODELS,
        "engines": ENGINES,
        "parakeet_qualities": PARAKEET_QUALITIES,
        "devices": DEVICES,
    }

    if _last_gpu_request > 0:
        result["gpu_idle_seconds"] = round(time.monotonic() - _last_gpu_request, 0)

    return jsonify(result)


@app.route("/engines", methods=["GET"])
def engines():
    """Every model of every engine: on which devices it is loaded, what a card needs free for it (what it
    takes plus the headroom; the one figure a client plans with) and whether a burn-in measured that on
    this machine (else it is an estimate)."""
    loaded = _loaded()

    def row(engine: str, model: str) -> dict:
        name = {"engine": engine, "model": _model_name(engine, model, model)}
        return {"engine": engine, "model": model,
                "loaded_on": [device for device, held in loaded.items() if held == name],
                "needed_mib": _vram_needed_mib(engine, model, model),
                "measured": model in _VRAM_MEASURED.get(engine, {})}

    return jsonify([row(engine, model) for engine in ENGINES for model in _models_of(engine)])


@app.route("/burn-in", methods=["GET"])
def burn_in_status():
    """How the measurement stands: running, the model it works on, the peak so far, an error."""
    return jsonify(_burn_in)


@app.route("/burn-in", methods=["POST"])
def burn_in_start():
    """Measure what one model takes on a GPU: JSON {"engine", "model"}, a Whisper size or a Parakeet
    precision. It transcribes the recording that comes with the service, in the background (GET
    /burn-in); the peak replaces the estimate. The GPU model in memory is released for it, and nothing
    else uses the GPU meanwhile (409 for a second burn-in or while the GPU is transcribing)."""
    body = request.get_json(silent=True)
    engine, model = (body.get("engine"), body.get("model")) if isinstance(body, dict) else (None, None)
    if engine not in ENGINES or model not in _models_of(engine):
        return _error(400, "bad_request", f"Invalid engine or model: {engine} {model}")
    if _burn_in["running"]:
        return _error(409, "burn_in_running", "a burn-in is running, one at a time")
    if _gpu_busy():
        return _error(409, "gpu_busy", "the GPU is transcribing")
    if refusal := _loading_refusal():
        return _error(409, "model_loading", refusal)
    _burn_in.update(running=True, engine=engine, model=model, peak_mib=0, error=None)
    threading.Thread(target=_burn_in_job, args=(engine, model), daemon=True, name="burn-in").start()
    return jsonify(_burn_in), 202


@app.route("/unload", methods=["POST"])
def unload():
    """Unload the CPU models. The GPU workers are released through /gpu/release only (one way)."""
    global _model_cpu, _parakeet_cpu, _parakeet_cpu_quality
    if request.args:
        return _error(400, "bad_request", "/unload takes no parameters; GPU workers: POST /gpu/release")
    unloaded = []
    _log_client("unload")
    if _model_cpu is not None:
        _model_cpu = None
        gc.collect()
        unloaded.append("cpu")
    if _parakeet_cpu is not None:
        _parakeet_cpu = None
        _parakeet_cpu_quality = ""
        gc.collect()
        unloaded.append("parakeet-cpu")

    return jsonify({"success": True, "unloaded": unloaded})


# The suites' common GPU release API (also TTS-Suite; GPU-Orc uses it): what the service holds on the
# GPUs of this machine, and releasing it. Released means the worker process is proven ended.
_GPU_ITEMS = ("gpu-worker", "diarize-worker")


def _memory_by_card(gpu_uuid: str, host_pid: int | None) -> dict[str, int] | None:
    memory = _process_vram_mib(gpu_uuid, host_pid)
    return {gpu_uuid: memory} if memory else None


@app.route("/gpu/holders", methods=["GET"])
def gpu_holders():
    """The GPU workers that run, with the card each was started on (from its configuration, always
    known), the memory each holds there now (CUDA context included), and whether it works right now."""
    holders = []
    if _gpu_worker_alive():
        holders.append({"item": "gpu-worker", "gpu_uuids": [_gpu_uuid],
                        "memory_mib": _memory_by_card(_gpu_uuid, _gpu_host_pid), "busy": _gpu_busy()})
    if _diarize_process is not None and _diarize_process.is_alive():
        holders.append({"item": "diarize-worker", "gpu_uuids": [_diarize_uuid],
                        "memory_mib": _memory_by_card(_diarize_uuid, _diarize_host_pid), "busy": _diarize_busy()})
    return jsonify({"holders": holders})


@app.route("/gpu/release", methods=["POST"])
def gpu_release():
    """Release GPU workers: ``{"items": [...] | "all", "force": bool, "reason": str}``.

    One result per item: ``released`` (the worker process is proven ended), ``not_running``, ``busy``
    (working and left alone, only without force) or ``failed`` (the end could not be proven). HTTP 200
    when everything is released or was not running, 409 when an item is busy, 500 when one failed.
    With force a transcription in flight is told the reason and counts as "GPU unavailable".
    """
    body = request.get_json(silent=True)
    if not isinstance(body, dict) or set(body) - {"items", "force", "reason"}:
        return _error(400, "bad_request", "body: {items, force, reason}")
    items, force, reason = body.get("items"), body.get("force", False), body.get("reason")
    if items == "all":
        items = list(_GPU_ITEMS)
    if (not isinstance(items, list) or not items or len(set(items)) != len(items)
            or any(item not in _GPU_ITEMS for item in items)):
        return _error(400, "bad_request", f'items: "all" or a list of {list(_GPU_ITEMS)}')
    if not isinstance(force, bool) or not isinstance(reason, str) or not reason.strip():
        return _error(400, "bad_request", "force must be true or false, and reason is required")
    _log_client("gpu/release", items=",".join(items), force=str(force), reason=reason)
    results = [_release_gpu_item(item, force, reason) for item in items]
    outcomes = {result["outcome"] for result in results}
    status = 500 if "failed" in outcomes else 409 if "busy" in outcomes else 200
    return jsonify({"results": results}), status


def _release_gpu_item(item: str, force: bool, reason: str) -> dict:
    if item == "gpu-worker":
        lock, kill = _gpu_lock, _kill_gpu_worker
    else:
        lock, kill = _diarize_lock, _kill_diarize_worker
    with lock:
        process = _gpu_process if item == "gpu-worker" else _diarize_process
        busy = _gpu_busy() if item == "gpu-worker" else _diarize_busy()
        if process is None or not process.is_alive():
            return {"item": item, "outcome": "not_running", "detail": "nothing runs"}
        if busy and not force:
            return {"item": item, "outcome": "busy", "detail": "a job is running on it"}
        still_running = kill(withdrawn=reason)
    if still_running:
        return {"item": item, "outcome": "failed", "detail": still_running}
    return {"item": item, "outcome": "released", "detail": f"PID {process.pid} ended"}


# The settings that name one of a fixed set of values, and the set.
_CHOICES = {
    "cpu_engine": ENGINES, "gpu_engine": ENGINES,
    "cpu_model": AVAILABLE_MODELS, "gpu_model": AVAILABLE_MODELS,
    "cpu_quality": PARAKEET_QUALITIES, "gpu_quality": PARAKEET_QUALITIES,
}
# The other settings, and how to bring a received value into its type.
_NUMBERS = {
    "gpu_ttl_minutes": lambda value: max(0, int(value)),
    "beam_size": lambda value: max(1, min(20, int(value))),
    "num_speakers": lambda value: max(0, min(10, int(value))),
    "headroom_mib": lambda value: max(0, int(value)),
    "host_probe_timeout_ms": lambda value: max(50, int(value)),
    "host_timeout_s": lambda value: max(1, int(value)),
    "replacements_sync_interval_s": lambda value: max(5, int(value)),
}
_FLAGS = ("vad_filter", "condition_on_previous_text", "replacements_in_prompt")
_TEXTS = ("language", "initial_prompt")


_HOST_KEYS = {"name", "url", "token_file"}


def _valid_hosts(hosts: object) -> str | None:
    """Why this is no list of hosts (None when it is one): dicts with a name (unique), a URL starting with
    http:// or https:// and the file holding that machine's token."""
    if not isinstance(hosts, list):
        return "hosts must be a list"
    names: list[object] = []
    for host in hosts:
        if not isinstance(host, dict) or set(host) != _HOST_KEYS:
            return f"hosts entry {host!r}: needs exactly name, url and token_file"
        if not all(isinstance(host[key], str) for key in _HOST_KEYS):
            return f"hosts entry {host!r}: name, url and token_file are texts"
        if not host["name"] or not host["token_file"]:
            return f"hosts entry {host!r}: name and token_file must not be empty"
        if not host["url"].startswith(("http://", "https://")):
            return f"hosts entry {host!r}: url must start with http:// or https://"
        if host["name"] in names:
            return f"hosts: the name {host['name']!r} is used twice"
        names.append(host["name"])
    return None


def _valid_auto_chain(chain: object, hosts: list[dict]) -> str | None:
    """Why this is no auto list (None when it is one): a list of entries with a host (null = this machine,
    else the name of one of `hosts`), a device, an engine, a model that engine has — a Whisper size or a
    Parakeet precision — and whether it is switched on; at least one on."""
    if not isinstance(chain, list) or not any(isinstance(entry, dict) and entry.get("enabled") is True for entry in chain):
        return "auto_chain must be a list with at least one entry that is enabled"
    host_names = [host["name"] for host in hosts]
    for entry in chain:
        if not isinstance(entry, dict) or set(entry) != {"host", "device", "engine", "model", "enabled"}:
            return f"auto_chain entry {entry!r}: needs host, device, engine, model and enabled"
        if entry["host"] is not None and entry["host"] not in host_names:
            return f"auto_chain entry {entry!r}: host is null (this machine) or the name of one of hosts {host_names}"
        if (entry["device"] not in ("cpu", "cuda") or entry["engine"] not in ENGINES or entry["model"] not in _models_of(entry["engine"])
                or not isinstance(entry["enabled"], bool)):
            return (f"auto_chain entry {entry!r}: device is cpu or cuda, engine one of {ENGINES}, model a Whisper "
                    f"size {AVAILABLE_MODELS} or a Parakeet precision {PARAKEET_QUALITIES}, enabled true or false")
    return None


@app.route("/config", methods=["GET", "POST"])
def config_endpoint():
    """Get or update runtime configuration. A setting this service does not know, or a value
    outside its set, is answered with 400 and nothing is changed."""
    if request.method == "GET":
        return jsonify({**_config, "available_models": AVAILABLE_MODELS, "engines": ENGINES,
                        "parakeet_qualities": PARAKEET_QUALITIES, "devices": DEVICES})

    data = request.get_json(silent=True) or {}
    unknown = sorted(set(data) - set(_CHOICES) - set(_NUMBERS) - set(_FLAGS) - set(_TEXTS) - {"auto_chain", "hosts", "replacements"})
    if unknown:
        return _error(400, "bad_request", f"Unknown settings: {unknown}")
    for key, allowed in _CHOICES.items():
        if key in data and data[key] not in allowed:
            return _error(400, "bad_request", f"Invalid {key}: {data[key]!r}. Use one of {allowed}")
    if "hosts" in data and (invalid := _valid_hosts(data["hosts"])):
        return _error(400, "bad_request", invalid)
    if "replacements" in data and (invalid := replace.invalid(data["replacements"])):
        return _error(400, "bad_request", invalid)
    # The list is checked against the hosts that hold after this request, also when only the hosts change:
    # a machine the list still uses cannot go.
    if ("auto_chain" in data or "hosts" in data) and (
            invalid := _valid_auto_chain(data.get("auto_chain", _config["auto_chain"]), data.get("hosts", _config["hosts"]))):
        return _error(400, "bad_request", invalid)
    try:
        received = {key: _NUMBERS[key](data[key]) for key in _NUMBERS if key in data}
    except (TypeError, ValueError) as error:
        return _error(400, "bad_request", f"Not a number: {error}")
    received |= {key: data[key] for key in _CHOICES if key in data}
    received |= {key: bool(data[key]) for key in _FLAGS if key in data}
    received |= {key: str(data[key]) for key in _TEXTS if key in data}
    received |= {key: data[key] for key in ("auto_chain", "hosts", "replacements") if key in data}

    if "replacements" in received and received["replacements"] != _config["replacements"]:
        received["replacements_version"] = _config["replacements_version"] + 1
    changed = [key for key, value in received.items() if _config[key] != value]
    _config.update(received)
    if changed:
        _save_config()
    if "replacements" in changed:
        threading.Thread(target=_ask_hosts_to_sync, daemon=True, name="replacements-push").start()
    if "gpu_ttl_minutes" in changed:
        _rearm_gpu_ttl()
    # The CPU model stays resident: a changed engine, model or precision loads now, so the
    # next request does not wait for it.
    if EAGER_LOAD and {"cpu_engine", "cpu_model", "cpu_quality"} & set(changed):
        threading.Thread(target=_preload_cpu, daemon=True, name="cpu-preload").start()

    print(f"[STT] Config updated: {', '.join(changed)}", flush=True)
    return jsonify({"success": True, "changed": changed, "config": _config})


def _newer_replacements_of(host: Host) -> tuple[int, list[dict]]:
    """The replacement list and its version as the suite of `host` has them; :class:`RemoteUnavailable` when it sends
    none (a suite without this feature) or one that is no list."""
    _, answer = request_json(host, "GET", "/config", _config["host_probe_timeout_ms"] / 1000)
    version = answer.get("replacements_version") if isinstance(answer, dict) else None
    rules = answer.get("replacements") if isinstance(answer, dict) else None
    if not isinstance(version, int) or isinstance(version, bool):
        raise RemoteUnavailable(f"{host.name} sends no replacement list version (a suite without this feature?)")
    problem = replace.invalid(rules)
    if problem or not isinstance(rules, list):  # the second test only tells the type checker what invalid() ruled out
        raise RemoteUnavailable(f"{host.name} sends no usable replacement list: {problem}")
    return version, rules


def _adopt_newer_replacements(host: Host) -> None:
    """Take over the list of the suite of `host` when it is the newer one (the higher version; at the same version
    but another list, the one replace.rank puts first: then one of the two changes is lost, and the log says so)."""
    version, rules = _newer_replacements_of(host)
    if replace.rank(version, rules) <= replace.rank(_config["replacements_version"], _config["replacements"]):
        return
    separate_change = version == _config["replacements_version"]
    _config.update(replacements=rules, replacements_version=version)
    _save_config()
    print(f"[STT] Replacement list taken over from {host.name} (version {version})"
          + (": both machines had changed it, the change made here is gone" if separate_change else ""), flush=True)


# What went wrong with which machine in the last round, so that a trouble is logged once and not every round.
_sync_problems: dict[str, str] = {}


def _sync_replacements_once() -> None:
    """One round over the machines of `hosts`. A machine that is off is the normal case and stays quiet; any other
    trouble is logged once per kind, so a wrong token does not fill the log every round."""
    for entry in list(_config["hosts"]):
        name = entry["name"]
        try:
            _adopt_newer_replacements(Host(**entry))
            _sync_problems.pop(name, None)
        except HostUnreachable:
            _sync_problems.pop(name, None)
        except (RemoteUnavailable, OSError) as trouble:  # OSError: the list could not be saved
            if _sync_problems.get(name) != str(trouble):
                _sync_problems[name] = str(trouble)
                print(f"[STT] Replacement list not synchronised with {name}: {trouble}", flush=True)


def _sync_replacements_forever() -> None:
    """The catch-up for a machine that was off when the list changed; a change reaches the others at once
    (_ask_hosts_to_sync)."""
    while True:
        _sync_replacements_once()
        time.sleep(_config["replacements_sync_interval_s"])


def _ask_hosts_to_sync() -> None:
    """After a change of the list: the other machines fetch it now instead of in their next round."""
    for entry in list(_config["hosts"]):
        try:
            request_json(Host(**entry), "POST", "/replacements/sync", _config["host_probe_timeout_ms"] / 1000, {})
        except HostUnreachable:
            pass  # off: it catches up when it is back
        except RemoteUnavailable as trouble:
            print(f"[STT] {entry['name']} was not asked to fetch the replacement list: {trouble}", flush=True)


@app.route("/replacements/sync", methods=["POST"])
def sync_replacements_now():
    """Fetch the list of the other machines now (what a machine that just changed its list asks of the others)."""
    _sync_replacements_once()
    return jsonify({"replacements_version": _config["replacements_version"]})


@app.route("/replace", methods=["POST"])
def try_replacements():
    """Run a text through a replacement list without changing anything: the list in the body (to try a draft before
    it is saved), else the saved one. Body: {"text": "...", "replacements": [...]}."""
    data = request.get_json(silent=True) or {}
    text = data.get("text")
    if not isinstance(text, str):
        return _error(400, "bad_request", "text is required")
    rules = data.get("replacements", _config["replacements"])
    if invalid := replace.invalid(rules):
        return _error(400, "bad_request", invalid)
    return jsonify({"text": replace.apply(rules, text)})


# ── Startup ──────────────────────────────────────────────────

_invalid = {key: _config[key] for key, allowed in _CHOICES.items() if _config[key] not in allowed}
if _invalid:
    raise SystemExit(f"Invalid settings {_invalid}: " + ", ".join(f"{key} one of {allowed}" for key, allowed in _CHOICES.items()))


def _require_valid_lists() -> None:
    """A saved list in an older shape (an auto list without `host`) is not mended: the service stops and says so."""
    problem = (_valid_hosts(_config["hosts"]) or _valid_auto_chain(_config["auto_chain"], _config["hosts"])
               or replace.invalid(_config["replacements"]))
    if problem:
        raise SystemExit(f"{_CONFIG_FILE}: {problem} — fix or delete the file")


_require_valid_lists()


def _preload_cpu():
    """Load the CPU model of the configured engine now and drop the other engine's CPU
    model, which would only sit in RAM. SSOT for the start and for config changes."""
    global _model_cpu, _cpu_model_name, _parakeet_cpu, _parakeet_cpu_quality
    if _config["cpu_engine"] == "parakeet":
        with _cpu_lock:
            _model_cpu, _cpu_model_name = None, ""
        _ensure_parakeet_cpu(_config["cpu_quality"])
    else:
        with _parakeet_cpu_lock:
            _parakeet_cpu, _parakeet_cpu_quality = None, ""
        with _cpu_lock:
            _ensure_cpu_model(_config["cpu_model"])


if EAGER_LOAD:
    def _eager_load():
        time.sleep(2)
        _preload_cpu()
    threading.Thread(target=_eager_load, daemon=True).start()

threading.Thread(target=_sync_replacements_forever, daemon=True, name="replacements-sync").start()

_gpu_seen_at_start = _reaches_gpu()
print(f"[STT] GPU {'reached' if _gpu_seen_at_start else 'not reached'} by nvidia-smi at the start", flush=True)
print(f'[STT] Server starting — version={VERSION}, cpu={_config["cpu_engine"]} {_config["cpu_model"]}/{_config["cpu_quality"]}, '
      f'gpu={_config["gpu_engine"]} {_config["gpu_model"]}/{_config["gpu_quality"]}, '
      f'eager_load={EAGER_LOAD}, gpu_ttl={_config["gpu_ttl_minutes"]}min', flush=True)
