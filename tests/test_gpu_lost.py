"""The GPU that was there at the start is gone (e.g. the container lost the access after Windows hibernation)."""
import io
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest

import server

LOST = "Failed to initialize NVML: GPU access blocked by the operating system"


def _smi(monkeypatch: pytest.MonkeyPatch, returncode: int | None, stdout: str = "GPU 0: Card (UUID: GPU-0)\n") -> None:
    """nvidia-smi: absent (None), or ending with this exit code."""
    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if returncode is None:
            raise FileNotFoundError("nvidia-smi")
        if returncode:
            raise subprocess.CalledProcessError(returncode, command, "", LOST)
        return subprocess.CompletedProcess(command, 0, stdout, "")
    monkeypatch.setattr(subprocess, "run", run)


@pytest.fixture
def restarts(_no_restart: list[str]) -> list[str]:
    return _no_restart


# a) the start check
@pytest.mark.parametrize(("returncode", "seen"), [(None, False), (255, False), (0, True)])
def test_the_start_check_sees_the_gpu_only_when_nvidia_smi_lists_a_card(
        monkeypatch: pytest.MonkeyPatch, restarts: list[str], returncode: int | None, seen: bool) -> None:
    _smi(monkeypatch, returncode)
    assert server._reaches_gpu() is seen
    assert restarts == []  # a check that fails at the start restarts nothing


@pytest.fixture
def seen_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "_gpu_seen_at_start", True)
    monkeypatch.setattr(server, "_burn_in", {"running": False})
    monkeypatch.setattr(server, "_loading_refusal", lambda: None)


def _transcribe(client: Any, device: str) -> Any:
    return client.post("/transcribe", data={"file": (io.BytesIO(b"audio"), "a.wav"), "device": device})


@pytest.fixture
def client() -> Any:
    return server.app.test_client()


# b) loss with a seen GPU
def test_a_lost_gpu_answers_503_and_restarts_once(
        monkeypatch: pytest.MonkeyPatch, client: Any, seen_gpu: None, restarts: list[str]) -> None:
    _smi(monkeypatch, 255)
    monkeypatch.setattr(server, "_decode_to_wav16k", lambda path: path)
    first = _transcribe(client, "cuda")
    assert first.status_code == 503
    assert "GPU is lost" in first.get_data(as_text=True)
    assert restarts == ["stop"]
    assert _transcribe(client, "cuda").status_code == 503
    assert restarts == ["stop"]  # a second loss while stopping asks for nothing new


# c) auto goes on on the CPU
def test_auto_goes_on_on_the_cpu_after_the_loss(
        monkeypatch: pytest.MonkeyPatch, client: Any, seen_gpu: None, restarts: list[str]) -> None:
    _smi(monkeypatch, 255)
    monkeypatch.setattr(server, "_decode_to_wav16k", lambda path: path)
    monkeypatch.setattr(server, "_transcribe_cpu", lambda *args, **kwargs: {"text": "cpu", "time": 0.1, "segments": []})
    monkeypatch.setattr(server, "_transcribe_parakeet_cpu", lambda *args, **kwargs: {"text": "cpu", "time": 0.1, "segments": []})
    chain = [{"host": None, "device": "cuda", "engine": "whisper", "model": "small", "enabled": True},
             {"host": None, "device": "cpu", "engine": "whisper", "model": "small", "enabled": True}]
    monkeypatch.setattr(server, "_plan", lambda *args, **kwargs: [
        {**entry, "quality": "fp32"} for entry in chain])
    answer = _transcribe(client, "auto")
    assert answer.status_code == 200
    body = answer.get_json()
    assert body["device"] == "cpu"
    assert "GPU is lost" in str(body["fallback"])
    assert restarts == ["stop"]


def test_a_cpu_dictation_with_speakers_goes_on_without_them_after_the_loss(
        monkeypatch: pytest.MonkeyPatch, client: Any, seen_gpu: None, restarts: list[str]) -> None:
    _smi(monkeypatch, 255)
    monkeypatch.setattr(server, "_decode_to_wav16k", lambda path: f"{path}.16k.wav")
    monkeypatch.setattr(server, "_diarize_process", None)
    monkeypatch.setattr(server, "_transcribe_cpu", lambda *args, **kwargs: {"text": "cpu", "time": 0.1, "segments": []})
    monkeypatch.setattr(server, "_transcribe_parakeet_cpu", lambda *args, **kwargs: {"text": "cpu", "time": 0.1, "segments": []})
    answer = client.post("/transcribe", data={"file": (io.BytesIO(b"audio"), "a.wav"), "device": "cpu", "diarize": "1"})
    assert answer.status_code == 200 and answer.get_json()["text"] == "cpu"
    assert restarts == ["stop"]


# d) GPU not seen at the start
def test_without_a_gpu_seen_at_the_start_nothing_restarts(
        monkeypatch: pytest.MonkeyPatch, restarts: list[str]) -> None:
    _smi(monkeypatch, 255)
    with pytest.raises(subprocess.CalledProcessError):
        server._nvidia_smi("-L")
    assert restarts == []


# e) one place
def test_nvidia_smi_is_called_in_one_place_only() -> None:
    source = Path(server.__file__).read_text(encoding="utf-8")
    assert len(re.findall(r'\["nvidia-smi"', source)) == 1


# f) nvidia-smi fails from the start (a container started while the GPU access was blocked)
def test_a_gpu_failing_since_the_start_is_unavailable_not_an_error(
        monkeypatch: pytest.MonkeyPatch, client: Any, restarts: list[str]) -> None:
    _smi(monkeypatch, 255)
    monkeypatch.setattr(server, "_burn_in", {"running": False})
    monkeypatch.setattr(server, "_loading_refusal", lambda: None)
    monkeypatch.setattr(server, "_gpu_process", None)
    monkeypatch.setattr(server, "_decode_to_wav16k", lambda path: path)
    monkeypatch.setattr(server, "_transcribe_cpu", lambda *args, **kwargs: {"text": "cpu", "time": 0.1, "segments": []})
    cuda = _transcribe(client, "cuda")
    assert cuda.status_code == 503 and "nvidia-smi" in cuda.get_json()["detail"]
    chain = [{"host": None, "device": "cuda", "engine": "whisper", "model": "small", "enabled": True},
             {"host": None, "device": "cpu", "engine": "whisper", "model": "small", "enabled": True}]
    monkeypatch.setattr(server, "_plan", lambda *args, **kwargs: [{**entry, "quality": "fp32"} for entry in chain])
    auto = _transcribe(client, "auto")
    assert auto.status_code == 200 and auto.get_json()["device"] == "cpu"
    assert restarts == []
