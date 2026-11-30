"""The GPU worker and the diarization worker start through the forkserver, never by fork (a multi-threaded process can
deadlock in fork), and a hung service can be made to show its thread stacks."""
import json
import queue
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

import forkserver_target
import pytest

import server
import workers

REPOSITORY = Path(__file__).resolve().parent.parent


class _Queue(queue.Queue[Any]):
    def close(self) -> None:
        pass


class _RecordedStart:
    """Stands in for the forkserver context: records every Process it is asked for. Its start() answers the parent's
    wait for "ready" with a failure, so nothing blocks and no worker lives."""

    def __init__(self) -> None:
        self.processes: list[_RecordedProcess] = []

    def Queue(self) -> _Queue:
        return _Queue()

    def Process(self, **kwargs: Any) -> "_RecordedProcess":
        process = _RecordedProcess(**kwargs)
        self.processes.append(process)
        return process


class _RecordedProcess:
    pid = 4711

    def __init__(self, target: Any, args: tuple[Any, ...], daemon: bool, name: str) -> None:
        self.target = target
        self.args = args

    def start(self) -> None:
        self.args[1].put({"status": "failed", "error": "a test, no worker"})

    def kill(self) -> None:
        pass

    def join(self, timeout: float | None = None) -> None:
        pass

    def is_alive(self) -> bool:
        return False


@pytest.fixture
def recorded_start(monkeypatch: pytest.MonkeyPatch) -> _RecordedStart:
    """The worker state is put back after the test (the starts that fail end by clearing it anyway)."""
    for name in ("_gpu_process", "_gpu_request_queue", "_gpu_result_queue", "_gpu_device_index", "_gpu_model_name",
                 "_gpu_uuid", "_gpu_engine", "_gpu_quality", "_gpu_host_pid",
                 "_diarize_process", "_diarize_request_queue", "_diarize_result_queue", "_diarize_device_index",
                 "_diarize_uuid", "_diarize_host_pid"):
        monkeypatch.setattr(server, name, getattr(server, name))
    monkeypatch.setattr(server, "_card_processes", lambda uuid: {})
    monkeypatch.setattr(server, "_find_best_gpu", lambda **kwargs: (1, "GPU-test"))
    context = _RecordedStart()
    monkeypatch.setattr(server, "_PROCESSES", context)
    return context


def test_the_context_both_workers_start_with_is_the_forkserver() -> None:
    assert server._PROCESSES.get_start_method() == "forkserver"


def test_the_gpu_worker_is_started_by_the_forkserver_context(recorded_start: _RecordedStart) -> None:
    server._spawn_gpu_worker((1, "GPU-test"), "tiny", "int8", "whisper", "fp32")
    [process] = recorded_start.processes
    assert process.target is workers.gpu_worker


def test_the_diarization_worker_is_started_by_the_forkserver_context(recorded_start: _RecordedStart) -> None:
    server._choose_card_and_spawn_diarize_worker()
    [process] = recorded_start.processes
    assert process.target is workers.diarize_worker


def test_a_child_started_through_the_forkserver_answers_and_ends() -> None:
    results = server._PROCESSES.Queue()
    child = server._PROCESSES.Process(target=forkserver_target.answer, args=(results, "hello"), daemon=True)
    child.start()
    answer = results.get(timeout=30)
    child.join(30)
    assert answer["value"] == "hello"
    assert child.exitcode == 0
    assert answer["pid"] == child.pid != server.os.getpid()
    # The forkserver imported workers up front (set_forkserver_preload) and has nothing of the service in it.
    assert answer["workers_preloaded"]
    assert not answer["server_imported"]


def _run_python(code: str, **kwargs: Any) -> subprocess.CompletedProcess[str]:
    """A fresh interpreter in the repository directory, so that `import workers` finds the module as in the image."""
    return subprocess.run([sys.executable, "-c", code], cwd=REPOSITORY, capture_output=True, text=True, timeout=60,
                          check=False, **kwargs)


def test_importing_workers_loads_no_engine_and_the_service_and_starts_no_thread() -> None:
    answer = _run_python(
        "import json, sys, threading\n"
        "import workers\n"
        "heavy = ['server', 'flask', 'onnx_asr', 'faster_whisper', 'torch', 'pyannote', 'numpy']\n"
        "print(json.dumps({'loaded': [name for name in heavy if name in sys.modules],"
        " 'threads': threading.active_count()}))\n"
    )
    assert answer.returncode == 0, answer.stderr
    assert json.loads(answer.stdout) == {"loaded": [], "threads": 1}


_SERVICE_WAITING_FOR_SIGUSR1 = (
    "import signal, sys, time\n"
    "got = []\n"
    "signal.signal(signal.SIGUSR1, lambda *args: got.append(1))\n"  # what gunicorn's worker has installed before the import
    "import server\n"
    "print('ready', flush=True)\n"
    "while not got:\n"
    "    time.sleep(0.05)\n"
    "print('handler ran', flush=True)\n"
)


def test_sigusr1_writes_the_stacks_of_all_threads_and_the_services_own_handler_still_runs() -> None:
    # The registration happens when server.py is imported. Without it SIGUSR1 reaches only the handler, no stack is written.
    service = subprocess.Popen([sys.executable, "-c", _SERVICE_WAITING_FOR_SIGUSR1], cwd=REPOSITORY,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert service.stdout is not None
        lines = iter(service.stdout.readline, "")  # server.py prints other lines while it is imported
        assert any(line.strip() == "ready" for line in lines)
        service.send_signal(signal.SIGUSR1)
        out, err = service.communicate(timeout=30)
    finally:
        service.kill()
    assert "most recent call first" in err
    assert "handler ran" in out


def test_a_diarization_worker_whose_pipeline_cannot_load_says_so_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    # Without the message the service waited out the whole start limit (300 s) before the transcription began.
    class Pipeline:
        @staticmethod
        def from_pretrained(name: str, token: str | None) -> None:
            raise OSError("no connection to the Hub")

    fakes = {"numpy": object(), "torch": object(), "pyannote": object(),
             "pyannote.audio": type("audio", (), {"Pipeline": Pipeline})}
    for name, module in fakes.items():
        monkeypatch.setitem(sys.modules, name, module)
    results: queue.Queue[Any] = queue.Queue()
    workers.diarize_worker(queue.Queue(), results, 1, "GPU-1", "pyannote/x", "")  # type: ignore[arg-type]
    assert results.get_nowait() == {"status": "failed", "error": "no connection to the Hub"}
