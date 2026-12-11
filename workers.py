"""What the two child processes run: the GPU worker (Whisper or Parakeet) and the diarization worker.

Kept apart from server.py because the children are started through the `forkserver` start method (server.py,
`_PROCESSES`): the forkserver imports this module once, so it must not import server.py (Flask, the placement,
a lot of module state) and must do nothing at import: no thread, no subprocess, no model. The engines (onnx_asr,
faster_whisper, torch, pyannote) are imported inside the functions: a worker sets CUDA_VISIBLE_DEVICES first,
and the CUDA libraries read it when they load.

The Parakeet helpers sit here as well, because the GPU worker needs them and the service's own CPU Parakeet
uses the very same ones.
"""
from __future__ import annotations

import multiprocessing.queues
import os
import threading
import time
from pathlib import Path
from typing import Any

# The queues a worker gets from the parent's start context (server.py `_PROCESSES`).
JobQueue = multiprocessing.queues.Queue[Any]


# ── Parakeet (onnx-asr) ──────────────────────────────────────
#
# Measured on German audiobooks (4 × 60 s): fp32 matches Whisper large-v3
# closely and never dropped text where Whisper skipped half a paragraph;
# CPU ≈ 5 s per audio minute (Whisper medium 12–23 s), V100 ≈ 0.25 s.

_PARAKEET_REPO = "istupakov/parakeet-tdt-0.6b-v3-onnx"
# A real directory inside the HF volume: onnxruntime refuses the fp32
# encoder's external weight file behind the HF cache's blob symlinks.
_PARAKEET_DIR = Path(os.environ.get("PARAKEET_DIR", "/root/.cache/huggingface/parakeet-tdt-0.6b-v3"))
# Audio is cut at speech pauses into chunks of at most this length, so VRAM
# does not grow with the recording. Short pieces hurt: below ~20 s the model
# loses context (names garbled, stray English words), so pauses shorter
# than PARAKEET_MERGE_SILENCE_MS are merged up to the chunk length.
PARAKEET_CHUNK_S = float(os.environ.get("PARAKEET_CHUNK_S", "60"))
_PARAKEET_MERGE_SILENCE_MS = float(os.environ.get("PARAKEET_MERGE_SILENCE_MS", "5000"))
# Chunks recognized at once. onnx_asr batches 8 by default: a long recording then held up to eight
# chunks on the card while the burn-in (one chunk) measured a single one, and a 10-min file ran out
# of VRAM on a card the placement had judged big enough (25.10.2026). One chunk at a time keeps VRAM
# at what the burn-in measures, whatever the length.
_PARAKEET_BATCH = int(os.environ.get("PARAKEET_BATCH", "1"))
_parakeet_download_lock = threading.Lock()


def _parakeet_model_dir() -> str:
    """The model files, downloaded once into the HF volume."""
    with _parakeet_download_lock:
        if not (_PARAKEET_DIR / "config.json").exists():
            from huggingface_hub import snapshot_download
            print(f"[Parakeet] Downloading {_PARAKEET_REPO} → {_PARAKEET_DIR}", flush=True)
            snapshot_download(_PARAKEET_REPO, local_dir=str(_PARAKEET_DIR))
    return str(_PARAKEET_DIR)


def load_parakeet(quality: str, provider: str):
    """Parakeet with VAD chunking and timestamps on one onnxruntime provider.

    onnxruntime falls back to the CPU silently when CUDA cannot load (wrong
    CUDA/cuDNN) — checked here, so a "GPU" worker never computes on the CPU.
    """
    import onnx_asr
    t0 = time.monotonic()
    model = onnx_asr.load_model(
        "nemo-parakeet-tdt-0.6b-v3", _parakeet_model_dir(),
        quantization="int8" if quality == "int8" else None, providers=[provider],
    )
    active = model.asr._encoder.get_providers()[0]
    if active != provider:
        raise RuntimeError(f"Parakeet runs on {active}, not {provider}")
    vad = onnx_asr.load_vad("silero", providers=["CPUExecutionProvider"])
    print(f"[Parakeet] Loaded {quality} on {provider} in {time.monotonic() - t0:.1f}s", flush=True)
    return model.with_vad(vad, batch_size=_PARAKEET_BATCH, max_speech_duration_s=PARAKEET_CHUNK_S,
                          min_silence_duration_ms=_PARAKEET_MERGE_SILENCE_MS).with_timestamps()


def parakeet_transcribe(model, wav_path: str, want_words: bool) -> tuple[str, list]:
    """Text, plus (start, end, word) for the speaker merge and the speech span when asked.

    Tokens are word pieces; a new word starts with a space. Token times are
    relative to their chunk, so the chunk start is added. A punctuation token
    joins a word's text but not its times: fp32 puts a closing full stop at
    the end of the chunk, after the silence that follows the speech (30.11.2026:
    '.' at 7.3 s, the last word at 5.5 s), and the speech span would end there.
    Punctuation after a word boundary (an opening quote " „") belongs to the
    word that follows it, whose first piece then has no space of its own.
    """
    texts: list[str] = []
    words: list[tuple[float, float, str]] = []
    for seg in model.recognize(wav_path):
        if seg.text.strip():
            texts.append(seg.text.strip())
        if not want_words:
            continue
        current: list | None = None
        opening = ""  # punctuation after a word boundary, waiting for the word it opens
        for token, rel in zip(seg.tokens, seg.timestamps):
            at = seg.start + rel
            if not any(character.isalnum() for character in token):
                if current is None or opening or token.startswith(" "):
                    opening += token
                else:
                    current[2] += token
                continue
            if current is None or opening or token.startswith(" "):
                if current:
                    words.append(tuple(current))
                current = [at, at, opening + token]
                opening = ""
            else:
                current[1] = at
                current[2] += token
        if current:
            current[2] += opening  # closing punctuation with a space of its own, at the end of the chunk
            words.append(tuple(current))
    return " ".join(texts), words


def run_parakeet(model, wav_path: str, language: str, quality: str, want_words: bool, device: str) -> dict:
    """One recording through Parakeet, as the answer of /transcribe has it; the same for the CPU and the GPU worker."""
    t0 = time.monotonic()
    text, words = parakeet_transcribe(model, wav_path, want_words)
    elapsed = time.monotonic() - t0
    print(f"[Parakeet] Transcribed ({device}, {quality}, {elapsed:.2f}s): {text[:80]}...", flush=True)
    payload = {"text": text, "time": round(elapsed, 3), "device": device, "engine": "parakeet", "quality": quality,
               # Parakeet detects the language itself and reports none.
               "language": language, "language_probability": None}
    if want_words:
        payload["segments"] = words
    return payload


def run_whisper(model, audio_path: str, language: str, settings: dict[str, Any], want_words: bool, device: str) -> dict:
    """One recording through faster-whisper, as the answer of /transcribe has it; the same for the CPU and the GPU
    worker. `settings` are the decoding settings of the service (server.py `_whisper_settings`)."""
    t0 = time.monotonic()
    segments, info = model.transcribe(
        audio_path,
        language=language if language != "auto" else None,
        # Word timestamps only when asked (speaker labels, speech span): a Whisper segment can span 10+ seconds and
        # contain BOTH speakers, so segment-level assignment smears turns together. Per-word stamps let the merge cut
        # exactly where the speaker changes.
        word_timestamps=want_words,
        **settings,
    )
    # Materialise once: ``segments`` is a generator, a second pass would be empty.
    pieces: list[tuple[float, float, str]] = []
    text_parts = []
    for segment in segments:
        text_parts.append(segment.text)
        if want_words and segment.words:
            pieces.extend((word.start, word.end, word.word) for word in segment.words)
        elif want_words:
            pieces.append((segment.start, segment.end, segment.text))
    text = " ".join(text_parts).strip()
    elapsed = time.monotonic() - t0
    print(f"[STT] Transcribed ({device}, {elapsed:.2f}s): {text[:80]}...", flush=True)
    payload = {"text": text, "time": round(elapsed, 3), "device": device, "language": info.language,
               "language_probability": round(info.language_probability, 3)}
    if want_words:
        payload["segments"] = pieces
    return payload


def gpu_worker(req_queue: JobQueue, res_queue: JobQueue,
               gpu_idx: int, gpu_uuid: str, model_name: str, compute: str, engine: str, quality: str) -> None:
    """Child process: load model on GPU, process requests until killed."""
    # Pin by UUID (SSOT, same as llama-swap profiles) — immune to CUDA's
    # enumeration order, which differs from nvidia-smi on mixed-GPU hosts.
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    print(f"[STT/GPU] Worker started on GPU {gpu_idx} ({gpu_uuid}, PID {os.getpid()})", flush=True)

    t0 = time.monotonic()
    try:
        if engine == "parakeet":
            model = load_parakeet(quality, "CUDAExecutionProvider")
        else:
            from faster_whisper import WhisperModel
            print(f"[STT/GPU] Loading model '{model_name}' ({compute})...", flush=True)
            model = WhisperModel(model_name, device="cuda", compute_type=compute, device_index=0)
    except Exception as e:  # noqa: BLE001 — whatever the load raises, the parent must hear of it
        print(f"[STT/GPU] Loading {engine} failed: {e}", flush=True)
        res_queue.put({"status": "failed", "error": str(e)})
        return
    print(f"[STT/GPU] {engine} loaded in {time.monotonic() - t0:.1f}s", flush=True)

    # Signal parent that we're ready
    res_queue.put({"status": "ready"})

    # Until the service kills it (idle time, a swap, a release): it ends a worker with SIGKILL, never by a message.
    while True:
        job = req_queue.get()
        try:
            if engine == "parakeet":
                result = run_parakeet(model, job["audio_path"], job["language"], quality, job["return_segments"], "cuda")
            else:
                result = run_whisper(model, job["audio_path"], job["language"], job["whisper"], job["return_segments"],
                                     "cuda")
        except Exception as e:  # noqa: BLE001 — a failed job is the caller's answer, the worker goes on
            result = {"error": str(e)}
        res_queue.put({**result, "job": job["job"]})  # its number: the service hands it to the request that waits


def diarize_worker(req_queue: JobQueue, res_queue: JobQueue,
                   gpu_idx: int, gpu_uuid: str, model_name: str, hf_token: str) -> None:
    """Child process: load the pyannote pipeline on its own GPU."""
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    print(f"[Diarize] Worker started on GPU {gpu_idx} ({gpu_uuid}, PID {os.getpid()})", flush=True)

    import wave

    import numpy as np
    import torch
    from pyannote.audio import Pipeline

    def load_wav16k(path: str):
        """Read the pre-decoded WAV into a (channel, time) float tensor.

        Deliberately bypasses pyannote's own decoder (torchcodec): that one
        is built against a different CUDA generation than the torch we pin
        for Volta support and fails on missing libs. Since ffmpeg already
        produced 16 kHz mono PCM upstream, handing the samples over directly
        is both simpler and one decode cheaper.
        """
        with wave.open(path, "rb") as w:
            sample_rate = w.getframerate()
            channels = w.getnchannels()
            raw = w.readframes(w.getnframes())
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if channels > 1:
            data = data.reshape(-1, channels).mean(axis=1)
        return torch.from_numpy(data.copy()).unsqueeze(0), sample_rate

    t0 = time.monotonic()
    print(f"[Diarize] Loading pipeline '{model_name}'...", flush=True)
    try:
        # pyannote 4.x renamed the auth parameter to ``token``. Passing None
        # lets huggingface_hub fall back to the mounted token file.
        pipeline = Pipeline.from_pretrained(model_name, token=hf_token or None)
        if pipeline is None:
            raise RuntimeError(f"Pipeline '{model_name}' could not be loaded "
                               "(gated model — check HF_TOKEN and licence acceptance)")
        pipeline.to(torch.device("cuda"))
    except Exception as e:  # noqa: BLE001 — whatever the load raises, the parent must hear of it (as the GPU worker)
        print(f"[Diarize] Loading failed: {e}", flush=True)
        res_queue.put({"status": "failed", "error": str(e)})
        return
    print(f"[Diarize] Pipeline loaded in {time.monotonic() - t0:.1f}s", flush=True)

    res_queue.put({"status": "ready"})

    while True:  # until the service kills it, as the GPU worker
        job = req_queue.get()
        try:
            t0 = time.monotonic()
            kwargs = {"num_speakers": job["num_speakers"]} if job["num_speakers"] else {}  # 0: pyannote estimates
            waveform, sample_rate = load_wav16k(job["audio_path"])
            output = pipeline({"waveform": waveform, "sample_rate": sample_rate},
                              **kwargs)
            # pyannote 4 returns a DiarizeOutput. Its "exclusive" variant
            # resolves overlapping speech to a single speaker per instant,
            # which is exactly what assigning transcript words to one speaker needs.
            turns = [(seg.start, seg.end, spk)
                     for seg, _, spk in output.exclusive_speaker_diarization.itertracks(yield_label=True)]
            speakers = sorted({t[2] for t in turns})
            elapsed = time.monotonic() - t0
            print(f"[Diarize] {len(turns)} turns, {len(speakers)} speaker(s) "
                  f"({elapsed:.1f}s)", flush=True)
            result = {"turns": turns, "speakers": speakers, "time": round(elapsed, 3)}
        except Exception as e:  # noqa: BLE001 — a failed job is the caller's answer, the worker goes on
            result = {"error": str(e)}
        res_queue.put({**result, "job": job["job"]})  # its number, as the GPU worker
