"""The suites' common GPU release API: /gpu/holders and /gpu/release; /unload is for the CPU models only."""
import queue
import threading
from collections.abc import Iterator
from typing import Any

import pytest

import server


class FakeProcess:
    """A worker process; a stubborn one survives SIGKILL (the end cannot be proven)."""

    def __init__(self, pid: int, stubborn: bool = False) -> None:
        self.pid = pid
        self.alive = True
        self.stubborn = stubborn

    def kill(self) -> None:
        if not self.stubborn:
            self.alive = False

    def join(self, timeout: float | None = None) -> None:
        pass

    def is_alive(self) -> bool:
        return self.alive


class FakeQueue(queue.Queue[Any]):
    """A worker's queue as the service sees it: a queue that can be closed."""

    def __init__(self) -> None:
        super().__init__()
        self.closed = threading.Event()

    def close(self) -> None:
        self.closed.set()


# nvidia-smi's processes per card (host PIDs): the GPU worker, another program, the diarization worker.
CARD_PROCESSES = {"GPU-bbbb": {9001: 3720, 555: 20000}, "GPU-cccc": {9002: 1800}}


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    for name, value in {
        "_gpu_process": None, "_gpu_jobs": None, "_gpu_uuid": "", "_gpu_host_pid": None,
        "_diarize_process": None, "_diarize_jobs": None, "_diarize_uuid": "", "_diarize_host_pid": None,
    }.items():
        monkeypatch.setattr(server, name, value)
    server.app.testing = True
    with server.app.test_client() as test_client:
        yield test_client
    if server._gpu_jobs is not None:
        server._gpu_jobs.end("the test is over")  # stops its reader


class Worker:
    """A GPU worker's jobs and its queues; a busy one has a job in flight."""

    def __init__(self, busy: bool) -> None:
        self.requests, self.results = FakeQueue(), FakeQueue()
        self.jobs = server.WorkerJobs("GPU worker", self.requests, self.results)
        self.number = self.jobs.submit({"audio_path": "a.wav"}) if busy else None


def gpu_worker(monkeypatch: pytest.MonkeyPatch, busy: bool = False, stubborn: bool = False) -> Worker:
    worker = Worker(busy)
    monkeypatch.setattr(server, "_gpu_process", FakeProcess(4711, stubborn))
    monkeypatch.setattr(server, "_gpu_jobs", worker.jobs)
    monkeypatch.setattr(server, "_gpu_uuid", "GPU-bbbb")
    monkeypatch.setattr(server, "_gpu_host_pid", 9001)
    monkeypatch.setattr(server, "_card_processes", lambda uuid: CARD_PROCESSES.get(uuid, {}))
    return worker


def release(client: Any, **body: Any) -> tuple[int, list[tuple[str, str]]]:
    response = client.post("/gpu/release", json={"items": "all", "force": False, "reason": "test", **body})
    return response.status_code, [(r["item"], r["outcome"]) for r in response.get_json()["results"]]


def test_holders_name_the_card_the_memory_and_whether_it_works(client: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    assert client.get("/gpu/holders").get_json() == {"holders": []}
    gpu_worker(monkeypatch, busy=True)
    monkeypatch.setattr(server, "_diarize_process", FakeProcess(4712))
    monkeypatch.setattr(server, "_diarize_uuid", "GPU-cccc")
    monkeypatch.setattr(server, "_diarize_host_pid", 9002)
    assert client.get("/gpu/holders").get_json() == {"holders": [
        {"item": "gpu-worker", "gpu_uuids": ["GPU-bbbb"], "memory_mib": {"GPU-bbbb": 3720}, "busy": True},
        {"item": "diarize-worker", "gpu_uuids": ["GPU-cccc"], "memory_mib": {"GPU-cccc": 1800}, "busy": False},
    ]}


def test_holders_leave_out_the_memory_of_a_worker_whose_process_is_not_known(
    client: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    gpu_worker(monkeypatch)
    monkeypatch.setattr(server, "_gpu_host_pid", None)
    assert client.get("/gpu/holders").get_json()["holders"][0]["memory_mib"] is None


def test_nothing_running(client: Any) -> None:
    assert release(client) == (200, [("gpu-worker", "not_running"), ("diarize-worker", "not_running")])


def test_busy_worker_is_left_alone_without_force(client: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    gpu_worker(monkeypatch, busy=True)
    assert release(client, items=["gpu-worker"]) == (409, [("gpu-worker", "busy")])
    assert server._gpu_process is not None and server._gpu_process.is_alive()


def test_force_ends_a_busy_worker_and_tells_the_transcription(client: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    worker = gpu_worker(monkeypatch, busy=True)
    assert worker.number is not None
    assert release(client, items=["gpu-worker"], force=True, reason="loading X") == (200, [("gpu-worker", "released")])
    assert server._gpu_process is None and server._gpu_uuid == ""
    # The waiting /transcribe reads the reason and treats it as "GPU unavailable".
    assert worker.jobs.result(worker.number, 1) == {"withdrawn": "loading X"}


def test_idle_worker_released_and_queues_closed(client: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    worker = gpu_worker(monkeypatch)
    assert release(client, items=["gpu-worker"]) == (200, [("gpu-worker", "released")])
    assert worker.results.closed.wait(5) and worker.requests.closed.wait(5)  # closed by its reader as it stops


def test_a_worker_that_survives_the_kill_is_failed_not_released(client: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    gpu_worker(monkeypatch, stubborn=True)
    monkeypatch.setattr(server, "_WORKER_END_TIMEOUT_S", 0)
    status, outcomes = release(client, items=["gpu-worker"])
    assert (status, outcomes) == (500, [("gpu-worker", "failed")])
    # The state stays: the worker still holds its card and is still reported.
    assert server._gpu_process is not None and client.get("/gpu/holders").get_json()["holders"]


@pytest.mark.parametrize("body", [
    {"items": "all"},                                              # no reason
    {"items": ["gpu-worker"], "force": "yes", "reason": "r"},
    {"items": ["cpu"], "reason": "r"},
    {"items": [], "reason": "r"},
    {"items": "all", "reason": "r", "extra": 1},
])
def test_bad_release_requests(client: Any, body: dict[str, Any]) -> None:
    assert client.post("/gpu/release", json=body).status_code == 400


def test_unload_is_for_the_cpu_models_only(client: Any) -> None:
    assert client.post("/unload?device=cuda").status_code == 400
    response = client.post("/unload")
    assert response.status_code == 200 and response.get_json()["success"] is True


class WithdrawingQueue(FakeQueue):
    """The worker's request queue: as the job arrives, GPU-Orc takes the card back."""

    def put(self, item: Any, block: bool = True, timeout: float | None = None) -> None:
        assert server._gpu_jobs is not None
        server._gpu_jobs.end("GPU-Orc: loading X")


def test_a_withdrawn_gpu_counts_as_unavailable_so_auto_goes_on_on_the_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "_gpu_process", FakeProcess(4711))
    monkeypatch.setattr(server, "_gpu_engine", "whisper")
    monkeypatch.setattr(server, "_gpu_model_name", "large-v3")
    monkeypatch.setattr(server, "_gpu_jobs", server.WorkerJobs("GPU worker", WithdrawingQueue(), FakeQueue()))
    with pytest.raises(server.GpuWithdrawn, match="withdrawn: GPU-Orc: loading X"):
        server._transcribe_gpu("audio.wav", "de", False, "whisper", "large-v3", "fp32")
    assert not server._gpu_busy()


_JOB = server.Job("audio.wav", "audio.wav", "de", diarize=False, num_speakers=0)


def test_after_a_withdrawal_auto_skips_the_other_gpu_entries(monkeypatch: pytest.MonkeyPatch) -> None:
    # Found live (25.10.): after the release, auto took the next cuda entry and loaded a new worker on the freed card.
    plan = [
        {"host": None, "device": "cuda", "engine": "parakeet", "model": "medium", "quality": "fp32"},
        {"host": None, "device": "cuda", "engine": "whisper", "model": "medium", "quality": "float16"},
        {"host": None, "device": "cpu", "engine": "parakeet", "model": "medium", "quality": "fp32"},
    ]
    tried: list[str] = []

    def run(candidate: dict[str, Any], *_: Any) -> dict[str, Any]:
        tried.append(server._label(candidate))
        if candidate["device"] == "cuda":
            raise server.GpuWithdrawn("the GPU was withdrawn: GPU-Orc: loading X")
        return {"text": "ok"}

    monkeypatch.setattr(server, "_run_candidate", run)
    result, skipped, _ = server._run_plan(plan, _JOB)
    assert tried == ["cuda parakeet fp32", "cpu parakeet fp32"]
    assert result == {"text": "ok"}
    assert [entry["tried"] for entry in skipped] == ["cuda parakeet fp32", "cuda whisper medium"]


def test_without_room_auto_still_tries_the_next_gpu_model(monkeypatch: pytest.MonkeyPatch) -> None:
    plan = [
        {"host": None, "device": "cuda", "engine": "whisper", "model": "large-v3", "quality": "float16"},
        {"host": None, "device": "cuda", "engine": "whisper", "model": "medium", "quality": "float16"},
    ]
    tried: list[str] = []

    def run(candidate: dict[str, Any], *_: Any) -> dict[str, Any]:
        tried.append(server._label(candidate))
        if candidate["model"] == "large-v3":
            raise server.GpuUnavailable("no card has room")
        return {"text": "ok"}

    monkeypatch.setattr(server, "_run_candidate", run)
    assert server._run_plan(plan, _JOB)[0] == {"text": "ok"}
    assert tried == ["cuda whisper large-v3", "cuda whisper medium"]
