"""Two requests at once on the same worker (GPU or diarization): each gets its own result, and while one of them still
runs, neither a release nor the idle timer takes the worker away."""
from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

import pytest

import server


class _Queue(queue.Queue[Any]):
    def close(self) -> None:
        pass


class _Worker:
    """Stands in for a worker process: says ready, then keeps every job until the test lets it answer."""

    def __init__(self, answer: Callable[[dict[str, Any]], dict[str, Any]]) -> None:
        self.answer_for = answer
        self.jobs: queue.Queue[dict[str, Any]] = queue.Queue()
        self.results: Any = None

    def __call__(self, requests: Any, results: Any, *rest: Any) -> None:
        self.results = results
        results.put({"status": "ready"})
        while True:
            self.jobs.put(requests.get())

    def next_job(self) -> dict[str, Any]:
        job = self.jobs.get(timeout=5)
        time.sleep(0.1)  # the request that sent it is waiting for its result now
        return job

    def answer(self, job: dict[str, Any]) -> None:
        self.results.put({**self.answer_for(job), "job": job["job"]})  # the job number goes back with the result


class _Process:
    pid = 4711

    def __init__(self, worker: _Worker, args: tuple[Any, ...]) -> None:
        self.thread = threading.Thread(target=worker, args=args, daemon=True)
        self.alive = True

    def start(self) -> None:
        self.thread.start()

    def is_alive(self) -> bool:
        return self.alive

    def kill(self) -> None:
        self.alive = False

    def join(self, timeout: float | None = None) -> None:
        pass


class _Context:
    def __init__(self, worker: _Worker) -> None:
        self.worker = worker

    def Queue(self) -> _Queue:
        return _Queue()

    def Process(self, target: Any, args: tuple[Any, ...], daemon: bool, name: str) -> _Process:
        return _Process(self.worker, args)


_STATE = ("_gpu_process", "_gpu_jobs", "_gpu_ready", "_gpu_device_index", "_gpu_uuid", "_gpu_model_name", "_gpu_engine",
          "_gpu_quality", "_gpu_host_pid", "_gpu_ttl_timer", "_diarize_process", "_diarize_jobs",
          "_diarize_device_index", "_diarize_uuid", "_diarize_host_pid", "_diarize_ttl_timer")


@pytest.fixture
def worker_state(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The worker state is put back afterwards."""
    for name in _STATE:
        monkeypatch.setattr(server, name, getattr(server, name))
    monkeypatch.setattr(server, "_card_processes", lambda uuid: {})
    monkeypatch.setattr(server, "_new_process", lambda *args: 99)
    monkeypatch.setattr(server, "_process_vram_mib", lambda *args: 100)
    monkeypatch.setattr(server, "_burn_in", {"running": False})
    monkeypatch.setattr(server, "_loading_refusal", lambda: None)
    monkeypatch.setattr(server, "_find_best_gpu", lambda **kwargs: (1, "GPU-1"))
    monkeypatch.setattr(server, "_config", {**server._config, "gpu_ttl_minutes": 30})
    yield
    with server._gpu_lock:
        server._kill_gpu_worker()
    with server._diarize_lock:
        server._kill_diarize_worker()


def _gpu(monkeypatch: pytest.MonkeyPatch) -> _Worker:
    worker = _Worker(lambda job: {"text": job["audio_path"], "time": 0.1})
    monkeypatch.setattr(server, "_PROCESSES", _Context(worker))
    assert server._spawn_gpu_worker((0, "GPU-0"), "tiny", "float16", "whisper", "fp32")
    return worker


def _in_thread(target: Callable[[], Any]) -> tuple[threading.Thread, list[Any]]:
    got: list[Any] = []
    thread = threading.Thread(target=lambda: got.append(target()), daemon=True)
    thread.start()
    return thread, got


def _transcribe(name: str) -> Callable[[], dict[str, Any]]:
    return lambda: server._transcribe_gpu(f"{name}.wav", "de", False, "whisper", "tiny", "fp32")


def test_two_gpu_jobs_finishing_the_other_way_round_each_get_their_own_result(
        worker_state: None, monkeypatch: pytest.MonkeyPatch) -> None:
    worker = _gpu(monkeypatch)
    monkeypatch.setattr(server, "_reset_gpu_ttl", lambda: None)
    first, first_got = _in_thread(_transcribe("a"))
    job_a = worker.next_job()
    second, second_got = _in_thread(_transcribe("b"))
    job_b = worker.next_job()
    worker.answer(job_b)  # the first one to wait would have taken it
    worker.answer(job_a)
    first.join(5)
    second.join(5)
    assert first_got[0]["text"] == "a.wav" and second_got[0]["text"] == "b.wav"
    assert "job" not in first_got[0]  # the number stays between the service and its worker


def test_while_one_of_two_gpu_jobs_runs_neither_release_nor_idle_timer_ends_the_worker(
        worker_state: None, monkeypatch: pytest.MonkeyPatch, instant_timers: Callable[[], None]) -> None:
    worker = _gpu(monkeypatch)
    first, first_got = _in_thread(_transcribe("a"))
    job_a = worker.next_job()
    second, second_got = _in_thread(_transcribe("b"))
    job_b = worker.next_job()
    worker.answer(job_a)
    first.join(5)
    assert first_got[0]["text"] == "a.wav"
    server._reset_gpu_ttl()  # the timer of the first result runs out while the second job still runs
    instant_timers()
    assert server._gpu_worker_alive()
    assert server._release_gpu_item("gpu-worker", False, "test")["outcome"] == "busy"
    worker.answer(job_b)
    second.join(5)
    assert second_got[0]["text"] == "b.wav"
    instant_timers()  # the second result's timer: now nothing runs, and it ends the worker
    assert not server._gpu_worker_alive()


def _diarization(monkeypatch: pytest.MonkeyPatch) -> _Worker:
    worker = _Worker(lambda job: {"turns": [(0.0, 1.0, job["audio_path"])], "speakers": [job["audio_path"]], "time": 0.1})
    monkeypatch.setattr(server, "_PROCESSES", _Context(worker))
    monkeypatch.setattr(server, "_reset_diarize_ttl", lambda: None)
    return worker


def _submit(path: str) -> server.DiarizeTicket:
    ticket = server._diarize_submit(path, 0)
    assert ticket is not None
    return ticket


def test_two_diarizations_finishing_the_other_way_round_each_get_their_own_result(
        worker_state: None, monkeypatch: pytest.MonkeyPatch) -> None:
    worker = _diarization(monkeypatch)
    ticket_a = _submit("a.wav")
    job_a = worker.next_job()
    ticket_b = _submit("b.wav")
    job_b = worker.next_job()
    first, first_got = _in_thread(lambda: server._diarize_collect(ticket_a, timeout=5))
    time.sleep(0.1)
    second, second_got = _in_thread(lambda: server._diarize_collect(ticket_b, timeout=5))
    time.sleep(0.1)
    worker.answer(job_b)
    worker.answer(job_a)
    first.join(5)
    second.join(5)
    assert first_got[0]["speakers"] == ["a.wav"] and second_got[0]["speakers"] == ["b.wav"]


def test_while_one_of_two_diarizations_runs_the_release_leaves_the_worker_alone(
        worker_state: None, monkeypatch: pytest.MonkeyPatch) -> None:
    worker = _diarization(monkeypatch)
    ticket_a = _submit("a.wav")
    job_a = worker.next_job()
    ticket_b = _submit("b.wav")
    job_b = worker.next_job()
    worker.answer(job_a)
    assert server._diarize_collect(ticket_a, timeout=5)["speakers"] == ["a.wav"]
    assert server._release_gpu_item("diarize-worker", False, "test")["outcome"] == "busy"
    worker.answer(job_b)
    assert server._diarize_collect(ticket_b, timeout=5)["speakers"] == ["b.wav"]
    assert server._release_gpu_item("diarize-worker", False, "test")["outcome"] == "released"


def test_a_released_worker_tells_every_waiting_job(worker_state: None, monkeypatch: pytest.MonkeyPatch) -> None:
    worker = _gpu(monkeypatch)
    first, first_got = _in_thread(lambda: _withdrawn(_transcribe("a")))
    worker.next_job()
    second, second_got = _in_thread(lambda: _withdrawn(_transcribe("b")))
    worker.next_job()
    assert server._release_gpu_item("gpu-worker", True, "GPU-Orc: loading X")["outcome"] == "released"
    first.join(5)
    second.join(5)
    assert first_got == second_got == ["the GPU was withdrawn: GPU-Orc: loading X"]


def _withdrawn(transcribe: Callable[[], dict[str, Any]]) -> str:
    with pytest.raises(server.GpuWithdrawn) as raised:
        transcribe()
    return str(raised.value)
