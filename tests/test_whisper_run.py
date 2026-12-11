"""One Whisper run for the CPU and the GPU worker (``workers.run_whisper``), with the service's settings."""
import itertools
import queue
import time
from types import SimpleNamespace
from typing import Any

import pytest

import server
import workers


class FakeWhisper:
    def __init__(self) -> None:
        self.asked: dict[str, Any] = {}

    def transcribe(self, audio_path: str, **options: Any) -> Any:
        self.asked = options
        words = [SimpleNamespace(start=0.5, end=0.9, word=" Hallo"), SimpleNamespace(start=1.0, end=1.4, word=" Welt.")]
        segments = iter([SimpleNamespace(text=" Hallo Welt.", start=0.0, end=2.0, words=words)])
        return segments, SimpleNamespace(language="de", language_probability=0.98765)


def test_the_cpu_run_takes_the_settings_and_returns_the_words(monkeypatch: pytest.MonkeyPatch) -> None:
    model = FakeWhisper()
    monkeypatch.setattr(server, "_ensure_cpu_model", lambda name: model)
    result = server._transcribe_cpu("a.wav", "de", True, "tiny")
    assert model.asked == {"language": "de", "word_timestamps": True, **server._whisper_settings("de")}
    assert result["text"] == "Hallo Welt." and result["device"] == "cpu" and result["language_probability"] == 0.988
    assert result["segments"] == [(0.5, 0.9, " Hallo"), (1.0, 1.4, " Welt.")]


def test_auto_language_is_left_to_whisper_and_no_words_without_the_wish() -> None:
    model = FakeWhisper()
    result = workers.run_whisper(model, "a.wav", "auto", {}, False, "cuda")
    assert model.asked["language"] is None and model.asked["word_timestamps"] is False
    assert "segments" not in result and result["device"] == "cuda"


def test_a_clock_set_back_during_a_run_gives_no_negative_time(monkeypatch: pytest.MonkeyPatch) -> None:
    # Seen under WSL: the wall clock is synced backwards while a recording is transcribed.
    wall_clock = itertools.count(1000.0, -2.0)
    monkeypatch.setattr(time, "time", lambda: next(wall_clock))
    monkeypatch.setattr(workers, "parakeet_transcribe", lambda *args: ("Hallo", []))
    assert workers.run_whisper(FakeWhisper(), "a.wav", "de", {}, False, "cuda")["time"] >= 0
    assert workers.run_parakeet(object(), "a.wav", "de", "fp32", False, "cuda")["time"] >= 0


def test_the_gpu_job_carries_the_same_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[dict[str, Any]] = []
    class Queue(queue.Queue[Any]):
        def close(self) -> None:
            pass

    results = Queue()

    class Worker(Queue):
        """The worker's request queue: records the job and answers it at once."""

        def put(self, job: Any, block: bool = True, timeout: float | None = None) -> None:
            sent.append(job)
            results.put({"text": "x", "job": job["job"]})

    monkeypatch.setattr(server, "_ensure_gpu_worker", lambda *args: None)
    monkeypatch.setattr(server, "_gpu_jobs", server.WorkerJobs("GPU worker", Worker(), results))
    monkeypatch.setattr(server, "_reset_gpu_ttl", lambda: None)
    server._transcribe_gpu("a.wav", "en", True, "whisper", "tiny", "fp32")
    results.put(None)  # stops its reader
    assert sent == [{"audio_path": "a.wav", "language": "en", "whisper": server._whisper_settings("en"), "return_segments": True,
                     "job": 1}]
