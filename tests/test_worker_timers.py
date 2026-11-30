"""The idle timers and the result timeouts of the two workers: a worker that works is never ended by its idle timer,
and a job nobody waits for any more cannot hand its result to the next one."""
import queue
import threading
from collections.abc import Callable
from typing import Any

import pytest

import server


class _Process:
    pid = 4711

    def __init__(self) -> None:
        self.alive = True

    def kill(self) -> None:
        self.alive = False

    def join(self, timeout: float | None = None) -> None:
        pass

    def is_alive(self) -> bool:
        return self.alive


class _Results:
    """A result queue: answers what it holds, else it times out like an empty multiprocessing queue."""

    def __init__(self, *items: Any) -> None:
        self.items = list(items)
        self.put_items: list[Any] = []

    def get(self, timeout: float | None = None) -> Any:
        if not self.items:
            raise queue.Empty
        return self.items.pop(0)

    def put(self, item: Any) -> None:
        self.put_items.append(item)

    def close(self) -> None:
        pass


@pytest.fixture
def instant_timers(monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    """Every idle timer fires at once; the returned function waits for those that were started."""
    real_timer = threading.Timer
    started: list[threading.Timer] = []

    def timer(interval: float, function: Callable[[], None]) -> threading.Timer:
        made = real_timer(0, function)
        started.append(made)
        return made

    monkeypatch.setattr(server.threading, "Timer", timer)

    def fired() -> None:
        for made in started:
            made.join(5)
    return fired


@pytest.fixture
def gpu_worker(monkeypatch: pytest.MonkeyPatch) -> _Process:
    process = _Process()
    for name, value in {"_gpu_process": process, "_gpu_ready": True, "_gpu_busy": False, "_gpu_engine": "whisper",
                        "_gpu_model_name": "tiny", "_gpu_device_index": 0, "_gpu_uuid": "GPU-0", "_gpu_host_pid": None,
                        "_gpu_request_queue": _Results(), "_gpu_result_queue": _Results(), "_gpu_ttl_timer": None}.items():
        monkeypatch.setattr(server, name, value)
    monkeypatch.setattr(server, "_config", {**server._config, "gpu_ttl_minutes": 30})
    return process


@pytest.fixture
def diarize_worker(monkeypatch: pytest.MonkeyPatch) -> _Process:
    process = _Process()
    for name, value in {"_diarize_process": process, "_diarize_busy": False, "_diarize_device_index": 1,
                        "_diarize_uuid": "GPU-1", "_diarize_host_pid": None, "_diarize_request_queue": _Results(),
                        "_diarize_result_queue": _Results(), "_diarize_ttl_timer": None}.items():
        monkeypatch.setattr(server, name, value)
    return process


def test_the_idle_timer_does_not_end_a_gpu_worker_that_works(
        gpu_worker: _Process, instant_timers: Callable[[], None], monkeypatch: pytest.MonkeyPatch) -> None:
    # The timer of the last result runs out while the next recording, sent shortly before, is still transcribed.
    monkeypatch.setattr(server, "_gpu_busy", True)
    server._reset_gpu_ttl()
    instant_timers()
    assert gpu_worker.alive


def test_the_idle_timer_ends_an_idle_gpu_worker(gpu_worker: _Process, instant_timers: Callable[[], None]) -> None:
    server._reset_gpu_ttl()
    instant_timers()
    assert not gpu_worker.alive


def test_a_shorter_idle_time_ends_an_idle_gpu_worker_through_its_timer(
        gpu_worker: _Process, instant_timers: Callable[[], None], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "_last_gpu_request", 0.0)  # idle for longer than any idle time
    server._rearm_gpu_ttl()
    instant_timers()
    assert not gpu_worker.alive


def test_the_idle_timer_does_not_end_a_diarization_worker_that_works(
        diarize_worker: _Process, instant_timers: Callable[[], None], monkeypatch: pytest.MonkeyPatch) -> None:
    if server._DIARIZE_TTL_MINUTES <= 0:
        pytest.skip("diarization never idles out")
    monkeypatch.setattr(server, "_diarize_busy", True)
    server._reset_diarize_ttl()
    instant_timers()
    assert diarize_worker.alive


def test_a_gpu_result_that_does_not_come_in_time_ends_the_worker(gpu_worker: _Process, monkeypatch: pytest.MonkeyPatch) -> None:
    # Left running, the worker would put this recording's text in the queue later, and the next recording would get it.
    monkeypatch.setattr(server, "_ensure_gpu_worker", lambda *args: None)
    result = server._transcribe_gpu("a.wav", "de", False, "whisper", "tiny", "fp32")
    assert "timeout" in result["error"]
    assert not gpu_worker.alive and server._gpu_process is None


def test_a_diarization_result_that_does_not_come_in_time_ends_the_worker(diarize_worker: _Process) -> None:
    result = server._diarize_collect(timeout=0)
    assert result is not None and "timeout" in result["error"]
    assert not diarize_worker.alive and server._diarize_process is None
