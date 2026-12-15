"""The auto list with entries on other machines: handing over, passing on, the diarization, /config and the start."""
import copy
import io
import queue
import threading
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest

import remote
import server

TOKEN = {"X-STT-Suite-Token": "test-token"}
HOSTS = [{"name": "Aragon", "url": "http://aragon:5080", "token_file": "/x/token"}]
NOTHING_LOADED = {"cpu_loaded": False, "cpu_model": "tiny", "gpu_loaded": False, "gpu_engine": "whisper", "gpu_model": "tiny"}


def entry(host: str | None, device: str, engine: str = "parakeet", model: str = "fp32") -> dict[str, Any]:
    return {"host": host, "device": device, "engine": engine, "model": model, "enabled": True}


class Calls:
    """What the stand-ins for the other machine and for the local engines were asked."""

    def __init__(self) -> None:
        self.sent: list[dict[str, str]] = []
        self.local: list[str] = []
        self.diarize_submitted: list[tuple[str, int]] = []
        self.collected: list[int] = []
        # What the other machine's /health says (a dict, or the exception its asking raises); asked machines are listed.
        self.health_of_host: dict[str, dict[str, Any] | Exception] = {}
        self.health_asked: list[str] = []


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> Calls:
    seen = Calls()
    monkeypatch.setattr(server, "_config", copy.deepcopy(server._config))
    monkeypatch.setattr(server, "MACHINE", "Mini")
    server._config["hosts"] = copy.deepcopy(HOSTS)
    monkeypatch.setattr(server, "_decode_to_wav16k", lambda path: path + ".16k.wav")
    monkeypatch.setattr(server, "_burn_in", {"running": False})

    def local(device: str) -> Any:
        def run(*args: Any, **kwargs: Any) -> dict[str, Any]:
            seen.local.append(device)
            return {"text": f"local {device}", "time": 0.1, "segments": [(0.0, 1.0, "hallo")]}
        return run

    monkeypatch.setattr(server, "_transcribe_cpu", lambda path, language, segments, model: local("cpu")(segments))
    monkeypatch.setattr(server, "_transcribe_parakeet_cpu", lambda path, language, quality, segments: local("cpu")(segments))
    monkeypatch.setattr(server, "_transcribe_gpu", lambda *args, **kwargs: local("cuda")())

    def submit(path: str, num_speakers: int = 0) -> Any:
        seen.diarize_submitted.append((path, num_speakers))
        return ("jobs", len(seen.diarize_submitted))  # a ticket

    def collect(ticket: Any, timeout: int) -> dict[str, Any]:
        seen.collected.append(timeout)
        return {"turns": [(0.0, 1.0, "SPEAKER_00")], "speakers": ["SPEAKER_00"], "time": 0.5}

    monkeypatch.setattr(server, "_diarize_submit", submit)
    monkeypatch.setattr(server, "_diarize_collect", collect)

    def host_health(host: remote.Host, timeout_s: float) -> dict[str, Any]:
        seen.health_asked.append(host.name)
        answer = seen.health_of_host.get(host.name, NOTHING_LOADED)
        if isinstance(answer, Exception):
            raise answer
        return answer

    # The readiness walk of device=auto asks every machine it reaches for its /health; by default nothing is loaded there.
    monkeypatch.setattr(server, "host_health", host_health)
    return seen


@pytest.fixture
def host_answers(calls: Calls, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Install the other machine's behaviour: what its /health raises (`probe`), and its answer to the recording, a dict
    to answer with or an exception to raise."""
    def install(probe: Exception | None = None, answer: dict[str, Any] | Exception | None = None) -> None:
        if probe:
            calls.health_of_host["Aragon"] = probe

        def transcribe_on_host(host: remote.Host, file_path: str, fields: dict[str, str], timeout_s: float) -> dict[str, Any]:
            calls.sent.append({"file": file_path, **fields})
            if isinstance(answer, Exception):
                raise answer
            return dict(answer or {"text": "from aragon", "device": fields["device"], "host": None})

        monkeypatch.setattr(server, "transcribe_on_host", transcribe_on_host)
    return install


@pytest.fixture
def client() -> Iterator[Any]:
    server.app.config["TESTING"] = True
    with server.app.test_client() as test_client:
        yield test_client


def post(client: Any, chain: list[dict[str, Any]], **form: str) -> Any:
    server._config["auto_chain"] = chain
    return client.post("/transcribe", data={"file": (io.BytesIO(b"audio"), "a.wav"), "device": "auto", **form})


# ---- handing over -------------------------------------------------------------------------


def test_an_entry_with_a_host_transcribes_there_and_no_local_candidate_runs(client: Any, calls: Calls, host_answers: Any) -> None:
    host_answers()
    answer = post(client, [entry("Aragon", "cuda"), entry(None, "cpu")])
    assert answer.status_code == 200
    assert answer.json["host"] == "Aragon"
    assert answer.json["text"] == "from aragon"
    assert calls.local == []
    assert calls.health_asked == ["Aragon"]  # once, for the walk and the hand-over
    assert "fallback" not in answer.json


def test_the_fields_and_the_original_recording_go_to_the_host(client: Any, calls: Calls, host_answers: Any) -> None:
    host_answers()
    post(client, [entry("Aragon", "cuda", "parakeet", "int8")], language="en")
    post(client, [entry("Aragon", "cpu", "whisper", "large-v3")], language="en")
    first, second = calls.sent
    for sent in (first, second):  # the upload, not the 16 kHz copy the decoder stand-in makes
        assert not sent.pop("file").endswith(".16k.wav")
    # The wish for the replacement list goes along (default on): the machine that transcribes applies its list.
    assert first == {"device": "cuda", "engine": "parakeet", "language": "en", "quality": "int8", "replace": "1"}
    assert second == {"device": "cpu", "engine": "whisper", "language": "en", "model": "large-v3", "replace": "1"}


def test_a_local_answer_names_no_host(client: Any, calls: Calls) -> None:
    answer = post(client, [entry(None, "cpu")])
    assert answer.status_code == 200
    assert answer.json["host"] == "Mini"  # always a name, this machine's own
    assert answer.json["device"] == "cpu"


@pytest.mark.parametrize("failure", [
    remote.RemoteUnavailable("Aragon answered 503: GPU unavailable: no room"),
    remote.RemoteUnavailable("Aragon answered 500"),
    remote.RemoteUnavailable("Aragon unreachable: timed out"),
])
def test_a_host_that_cannot_hands_the_recording_to_the_next_entry(client: Any, calls: Calls, host_answers: Any, failure: Exception) -> None:
    host_answers(answer=failure)
    answer = post(client, [entry("Aragon", "cuda"), entry(None, "cpu")])
    assert answer.status_code == 200
    assert answer.json["host"] == "Mini"
    assert calls.local == ["cpu"]
    assert answer.json["fallback"] == [{"tried": "Aragon cuda parakeet fp32", "reason": str(failure)}]


def test_a_host_that_is_off_is_not_sent_the_recording(client: Any, calls: Calls, host_answers: Any) -> None:
    host_answers(probe=remote.HostUnreachable("Aragon unreachable: timed out"))
    answer = post(client, [entry("Aragon", "cuda"), entry(None, "cpu")])
    assert answer.json["fallback"][0]["reason"] == "Aragon unreachable: timed out"
    assert calls.sent == []


def test_a_host_that_is_off_is_asked_once_and_its_other_entries_pass(client: Any, calls: Calls, host_answers: Any) -> None:
    # Found live (22.11.2026): with Aragon's suite down, its CPU entry waited out the probe a second time.
    host_answers(probe=remote.HostUnreachable("Aragon unreachable: timed out"))
    answer = post(client, [entry("Aragon", "cuda"), entry(None, "cuda"), entry("Aragon", "cpu"), entry(None, "cpu")])
    assert calls.health_asked == ["Aragon"]
    assert calls.local == ["cuda"]
    assert answer.json["fallback"] == [
        {"tried": "Aragon cuda parakeet fp32", "reason": "Aragon unreachable: timed out"},
        {"tried": "Aragon cpu parakeet fp32", "reason": "Aragon unreachable: timed out"},
    ]


def test_a_host_whose_card_is_full_still_gets_its_cpu_entry(client: Any, calls: Calls, host_answers: Any) -> None:
    host_answers(answer=remote.RemoteUnavailable("Aragon answered 503: GPU unavailable: no room"))
    post(client, [entry("Aragon", "cuda"), entry("Aragon", "cpu"), entry(None, "cpu")])
    assert [sent["device"] for sent in calls.sent] == ["cuda", "cpu"]


def test_when_everything_fails_it_is_503_with_all_reasons(client: Any, calls: Calls, host_answers: Any) -> None:
    host_answers(answer=remote.RemoteUnavailable("Aragon answered 503"))
    answer = post(client, [entry("Aragon", "cuda"), entry("Aragon", "cpu")])
    assert answer.status_code == 503
    assert answer.json["error"] == "unavailable"
    assert answer.json["detail"].count("Aragon answered 503") == 2
    assert "Aragon cuda parakeet fp32" in answer.json["detail"] and "Aragon cpu parakeet fp32" in answer.json["detail"]


def test_a_withdrawn_local_gpu_keeps_the_cuda_entries_of_a_host(calls: Calls, monkeypatch: pytest.MonkeyPatch) -> None:
    plan = [
        {**server._chain_candidate(entry(None, "cuda"))},
        {**server._chain_candidate(entry("Aragon", "cuda"))},
        {**server._chain_candidate(entry(None, "cuda", "whisper", "medium"))},
    ]
    tried: list[str] = []

    def run(candidate: dict[str, Any], _job: Any) -> dict[str, Any]:
        tried.append(server._label(candidate))
        if not candidate["host"]:
            raise server.GpuWithdrawn("the GPU was withdrawn: GPU-Orc: loading X")
        return {"text": "ok"}

    monkeypatch.setattr(server, "_run_candidate", run)
    job = server.Job("a.wav", "a.wav", "de", diarize=False, num_speakers=0)
    result, skipped, done_by = server._run_plan(plan, job)
    assert done_by["host"] == "Aragon"
    assert tried == ["cuda parakeet fp32", "Aragon cuda parakeet fp32"]
    assert result == {"text": "ok"}
    assert [item["tried"] for item in skipped] == ["cuda parakeet fp32", "cuda whisper medium"]


def test_the_label_names_the_host_in_front() -> None:
    assert server._label(server._chain_candidate(entry("Aragon", "cuda", "whisper", "large-v3"))) == "Aragon cuda whisper large-v3"
    assert server._label(server._chain_candidate(entry(None, "cuda", "whisper", "large-v3"))) == "cuda whisper large-v3"


def test_a_requested_device_always_means_this_machine() -> None:
    assert server._candidate("cuda", None, None, None)["host"] is None


# ---- diarization --------------------------------------------------------------------------


def test_a_host_that_transcribes_gets_the_wish_and_no_local_diarization_starts(client: Any, calls: Calls, host_answers: Any) -> None:
    host_answers(answer={"text": "from aragon", "text_speakers": "[A] hi", "speakers": ["A"], "diarize_time": 1.0})
    answer = post(client, [entry("Aragon", "cuda"), entry(None, "cpu")], diarize="1", num_speakers="3")
    assert calls.sent[0]["diarize"] == "1" and calls.sent[0]["num_speakers"] == "3"
    assert calls.diarize_submitted == []
    assert answer.json["text_speakers"] == "[A] hi"
    assert answer.json["host"] == "Aragon"


def test_without_the_wish_no_diarize_field_goes_to_the_host(client: Any, calls: Calls, host_answers: Any) -> None:
    host_answers()
    post(client, [entry("Aragon", "cuda")])
    assert "diarize" not in calls.sent[0] and "num_speakers" not in calls.sent[0]


def test_after_a_host_failed_the_local_diarization_starts_once_before_the_local_entry(
    client: Any, calls: Calls, host_answers: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    host_answers(answer=remote.RemoteUnavailable("Aragon answered 503"))
    monkeypatch.setattr(server, "_transcribe_gpu", lambda *a, **k: (_ for _ in ()).throw(server.GpuUnavailable("no room")))
    answer = post(client, [entry("Aragon", "cuda"), entry(None, "cuda"), entry(None, "cpu")], diarize="1")
    assert answer.status_code == 200
    assert len(calls.diarize_submitted) == 1
    assert calls.diarize_submitted[0][0].endswith(".16k.wav")
    assert answer.json["text_speakers"]
    assert answer.json["diarize_time"] == 0.5


def test_a_local_diarization_whose_plan_ends_at_a_host_is_drained_and_dropped(client: Any, calls: Calls, host_answers: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    host_answers(answer={"text": "from aragon"})
    monkeypatch.setattr(server, "_transcribe_gpu", lambda *a, **k: (_ for _ in ()).throw(server.GpuUnavailable("no room")))
    answer = post(client, [entry(None, "cuda"), entry("Aragon", "cpu")], diarize="1")
    assert len(calls.diarize_submitted) == 1
    assert calls.collected == [10]
    assert "text_speakers" not in answer.json and "diarize_error" not in answer.json
    assert answer.json["host"] == "Aragon"


def test_when_everything_fails_a_started_diarization_is_drained(client: Any, calls: Calls, host_answers: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    host_answers(answer=remote.RemoteUnavailable("down"))
    monkeypatch.setattr(server, "_transcribe_gpu", lambda *a, **k: (_ for _ in ()).throw(server.GpuUnavailable("no room")))
    answer = post(client, [entry(None, "cuda"), entry("Aragon", "cpu")], diarize="1")
    assert answer.status_code == 503
    assert calls.collected == [10]


# ---- /config ------------------------------------------------------------------------------


@pytest.fixture
def config_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "_config", copy.deepcopy(server._config))
    server._config["hosts"] = copy.deepcopy(HOSTS)
    server._config["auto_chain"] = [entry("Aragon", "cuda"), entry(None, "cpu")]


def config(client: Any, **data: Any) -> Any:
    return client.post("/config", json=data, headers=TOKEN)


def test_hosts_are_set_through_config(client: Any, config_state: None) -> None:
    hosts = [*HOSTS, {"name": "Mini", "url": "https://mini", "token_file": "t"}]
    answer = config(client, hosts=hosts)
    assert answer.status_code == 200 and server._config["hosts"] == hosts


@pytest.mark.parametrize(("hosts", "reason"), [
    ("Aragon", "hosts must be a list"),
    ([{"name": "A", "url": "http://a"}], "needs exactly name, url and token_file"),
    ([{"name": "A", "url": "http://a", "token_file": "t", "port": 1}], "needs exactly name, url and token_file"),
    ([{"name": "", "url": "http://a", "token_file": "t"}], "must not be empty"),
    ([{"name": "A", "url": "ftp://a", "token_file": "t"}], "must start with http:// or https://"),
    ([{"name": "A", "url": "http://a", "token_file": ""}], "must not be empty"),
    ([{"name": "A", "url": 5, "token_file": "t"}], "are texts"),
    ([{"name": "A", "url": "http://a", "token_file": "t"}, {"name": "A", "url": "http://b", "token_file": "t"}], "used twice"),
    (["A"], "needs exactly name, url and token_file"),
])
def test_invalid_hosts_are_refused_with_their_reason(client: Any, config_state: None, hosts: object, reason: str) -> None:
    answer = config(client, hosts=hosts)
    assert answer.status_code == 400
    assert reason in answer.json["detail"]
    assert server._config["hosts"] == HOSTS


def test_a_list_with_an_unknown_host_is_refused(client: Any, config_state: None) -> None:
    answer = config(client, auto_chain=[entry("Mars", "cuda"), entry(None, "cpu")])
    assert answer.status_code == 400
    assert "host is null (this machine) or the name of one of hosts" in answer.json["detail"]


def test_hosts_and_list_sent_together_count_with_the_new_hosts(client: Any, config_state: None) -> None:
    hosts = [{"name": "Mars", "url": "http://mars", "token_file": "t"}]
    answer = config(client, hosts=hosts, auto_chain=[entry("Mars", "cuda"), entry(None, "cpu")])
    assert answer.status_code == 200
    assert server._config["hosts"] == hosts


def test_a_host_the_list_still_uses_cannot_go(client: Any, config_state: None) -> None:
    answer = config(client, hosts=[])
    assert answer.status_code == 400
    assert "host is null (this machine) or the name of one of hosts" in answer.json["detail"]
    assert server._config["hosts"] == HOSTS


def test_an_entry_without_host_is_refused(client: Any, config_state: None) -> None:
    without = {"device": "cpu", "engine": "whisper", "model": "tiny", "enabled": True}
    answer = config(client, auto_chain=[without])
    assert answer.status_code == 400
    assert "needs host, device, engine, model and enabled" in answer.json["detail"]


def test_the_timeouts_have_limits(client: Any, config_state: None) -> None:
    config(client, host_probe_timeout_ms=1, host_timeout_s=0)
    assert server._config["host_probe_timeout_ms"] == 50
    assert server._config["host_timeout_s"] == 1


def test_the_default_list_has_a_host_key_set_to_null() -> None:
    assert all(item["host"] is None for item in server._default_auto_chain())


# ---- the start ----------------------------------------------------------------------------


def test_a_saved_list_without_host_stops_the_start(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "_config", {**server._config, "auto_chain": [
        {"device": "cpu", "engine": "whisper", "model": "tiny", "enabled": True}]})
    with pytest.raises(SystemExit, match="needs host"):
        server._require_valid_lists()


def test_a_valid_saved_list_lets_the_start_go_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "_config", {**server._config, "hosts": HOSTS, "auto_chain": [entry("Aragon", "cuda")]})
    server._require_valid_lists()


# ---- GET /hosts ---------------------------------------------------------------------------


def test_hosts_state_shows_reachable_unreachable_and_refusing_machines(
    client: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Any,
) -> None:
    monkeypatch.setattr(server, "_config", copy.deepcopy(server._config))
    server._config["hosts"] = [
        {"name": "On", "url": "http://on", "token_file": "t"},
        {"name": "Off", "url": "http://off", "token_file": "t"},
        {"name": "Busy", "url": "http://busy", "token_file": "t"},
    ]

    def health(host: remote.Host, timeout_s: float) -> dict[str, Any]:
        assert timeout_s == server._config["host_probe_timeout_ms"] / 1000
        if host.name == "Off":
            raise remote.RemoteUnavailable("Off unreachable: timed out")
        if host.name == "Busy":
            raise remote.RemoteUnavailable("Busy answered 503")
        return {"status": "ok", "gpu_loaded": False}

    monkeypatch.setattr(server, "host_health", health)
    answer = client.get("/hosts")
    assert answer.status_code == 200
    by_name = {item["name"]: item for item in answer.json["hosts"]}
    assert by_name["On"] == {"name": "On", "url": "http://on", "reachable": True, "error": None, "health": {"status": "ok", "gpu_loaded": False}}
    assert by_name["Off"]["reachable"] is False and by_name["Off"]["error"] == "Off unreachable: timed out" and by_name["Off"]["health"] is None
    assert by_name["Busy"]["error"] == "Busy answered 503"


def test_without_hosts_the_state_is_empty(client: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "_config", {**server._config, "hosts": []})
    assert client.get("/hosts").json == {"hosts": []}


# ---- the machine's own name ---------------------------------------------------------------


def test_health_and_status_name_this_machine(client: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "MACHINE", "Mini")
    assert client.get("/health").json["machine"] == "Mini"
    assert client.get("/status").json["machine"] == "Mini"


def test_the_machine_is_the_hostname() -> None:
    import socket

    assert socket.gethostname() == server.MACHINE


def test_a_local_diarized_answer_names_this_machine_and_keeps_its_speakers(client: Any, calls: Calls) -> None:
    answer = post(client, [entry(None, "cpu")], diarize="1")
    assert answer.json["host"] == "Mini" and answer.json["text_speakers"]
    assert calls.collected == [server._GPU_RESULT_TIMEOUT_S]


# ---- warming: device=auto passes over an entry whose model is not loaded --------------------------------


class _LiveProcess:
    pid = 1

    def __init__(self) -> None:
        self.alive = True

    def is_alive(self) -> bool:
        return self.alive

    def kill(self) -> None:
        self.alive = False

    def join(self, timeout: float | None = None) -> None:
        pass


@pytest.fixture
def warmed(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """The thread that warms is started by the plan; its work is recorded (the labels it was given)."""
    given: list[list[str]] = []
    monkeypatch.setattr(server, "_warm_for_next_recording", lambda candidates: given.append([server._label(c) for c in candidates]))
    return given


def warm_threads_done() -> None:
    for thread in threading.enumerate():
        if thread.name == "warm":
            thread.join(timeout=5)


def loaded_on_cpu(monkeypatch: pytest.MonkeyPatch, quality: str = "int8") -> None:
    monkeypatch.setattr(server, "_parakeet_cpu", object())
    monkeypatch.setattr(server, "_parakeet_cpu_quality", quality)


def loaded_on_gpu(monkeypatch: pytest.MonkeyPatch, engine: str, name: str, ready: bool = True) -> None:
    monkeypatch.setattr(server, "_gpu_process", _LiveProcess())
    monkeypatch.setattr(server, "_gpu_ready", ready)
    monkeypatch.setattr(server, "_gpu_engine", engine)
    monkeypatch.setattr(server, "_gpu_model_name", name)


COLD_REASON = "not loaded — loading in the background for the next recording"


def test_a_cold_first_entry_is_passed_over_for_a_loaded_one_and_warmed_for_the_next_recording(
    client: Any, calls: Calls, warmed: list[list[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded_on_cpu(monkeypatch)
    answer = post(client, [entry(None, "cuda"), entry(None, "cpu", "parakeet", "int8")])
    warm_threads_done()
    assert answer.status_code == 200 and answer.json["device"] == "cpu"
    assert calls.local == ["cpu"]  # the GPU load was not waited for
    assert answer.json["fallback"] == [{"tried": "cuda parakeet fp32", "reason": COLD_REASON}]
    assert warmed == [["cuda parakeet fp32"]]


def test_nothing_loaded_walks_the_whole_plan_as_before(client: Any, calls: Calls, warmed: list[list[str]]) -> None:
    answer = post(client, [entry(None, "cuda"), entry(None, "cpu", "parakeet", "int8")])
    warm_threads_done()
    assert calls.local == ["cuda"]  # the first entry loads as it goes
    assert "fallback" not in answer.json
    assert warmed == []


def test_nothing_loaded_and_a_failing_first_entry_goes_on_with_the_next_as_before(
    client: Any, calls: Calls, warmed: list[list[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(server, "_transcribe_gpu", lambda *a, **k: (_ for _ in ()).throw(server.GpuUnavailable("no room")))
    answer = post(client, [entry(None, "cuda"), entry(None, "cpu", "parakeet", "int8")])
    assert answer.json["fallback"] == [{"tried": "cuda parakeet fp32", "reason": "no room"}]
    assert calls.local == ["cpu"] and warmed == []


def test_a_loaded_first_entry_is_used_directly(client: Any, calls: Calls, warmed: list[list[str]], monkeypatch: pytest.MonkeyPatch) -> None:
    loaded_on_gpu(monkeypatch, "parakeet", "parakeet-fp32")
    loaded_on_cpu(monkeypatch)
    answer = post(client, [entry(None, "cuda"), entry(None, "cpu", "parakeet", "int8")])
    warm_threads_done()
    assert calls.local == ["cuda"]
    assert "fallback" not in answer.json and warmed == []


def test_a_worker_that_is_still_loading_is_not_ready(client: Any, calls: Calls, warmed: list[list[str]], monkeypatch: pytest.MonkeyPatch) -> None:
    loaded_on_gpu(monkeypatch, "parakeet", "parakeet-fp32", ready=False)
    loaded_on_cpu(monkeypatch)
    answer = post(client, [entry(None, "cuda"), entry(None, "cpu", "parakeet", "int8")])
    warm_threads_done()
    assert calls.local == ["cpu"] and warmed == [["cuda parakeet fp32"]]
    assert answer.json["fallback"][0]["reason"] == COLD_REASON


def test_a_worker_holding_another_model_is_cold(client: Any, calls: Calls, warmed: list[list[str]], monkeypatch: pytest.MonkeyPatch) -> None:
    loaded_on_gpu(monkeypatch, "whisper", "large-v3")
    loaded_on_cpu(monkeypatch)
    post(client, [entry(None, "cuda"), entry(None, "cpu", "parakeet", "int8")])
    warm_threads_done()
    assert calls.local == ["cpu"] and warmed == [["cuda parakeet fp32"]]


def test_a_cpu_model_of_another_precision_is_cold(client: Any, calls: Calls, warmed: list[list[str]], monkeypatch: pytest.MonkeyPatch) -> None:
    loaded_on_cpu(monkeypatch, "fp32")
    monkeypatch.setattr(server, "_model_cpu", object())
    monkeypatch.setattr(server, "_cpu_model_name", "small")
    post(client, [entry(None, "cpu", "parakeet", "int8"), entry(None, "cpu", "whisper", "tiny"), entry(None, "cpu", "whisper", "small")])
    warm_threads_done()
    assert warmed == [["cpu parakeet int8", "cpu whisper tiny"]]  # fp32 is loaded, int8 is asked for; whisper small is the ready one
    assert calls.local == ["cpu"]


def test_the_walk_does_not_wait_for_the_lock_of_a_loading_gpu(calls: Calls, monkeypatch: pytest.MonkeyPatch) -> None:
    loaded_on_cpu(monkeypatch)
    plan = [server._chain_candidate(entry(None, "cuda")), server._chain_candidate(entry(None, "cpu", "parakeet", "int8"))]
    walked: list[Any] = []
    with server._gpu_lock:  # a warm-up is loading the model right now
        thread = threading.Thread(target=lambda: walked.append(server._skip_unloaded(plan, {})))
        thread.start()
        thread.join(timeout=5)
        assert not thread.is_alive()
    assert walked[0][0] == plan[1:]


def test_a_remote_entry_with_nothing_loaded_is_passed_over_and_warmed_there(
    client: Any, calls: Calls, host_answers: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    host_answers()
    loaded_on_cpu(monkeypatch)
    warm_requests: list[tuple[str, dict[str, str], float]] = []

    def warm_on_host(host: remote.Host, fields: dict[str, str], timeout_s: float) -> dict[str, Any]:
        warm_requests.append((host.name, fields, timeout_s))
        return {}

    monkeypatch.setattr(server, "warm_on_host", warm_on_host)
    answer = post(client, [entry("Aragon", "cuda", "whisper", "large-v3"), entry(None, "cpu", "parakeet", "int8")])
    warm_threads_done()
    assert answer.json["host"] == "Mini" and calls.local == ["cpu"] and calls.sent == []
    assert answer.json["fallback"] == [{"tried": "Aragon cuda whisper large-v3", "reason": COLD_REASON}]
    assert warm_requests == [("Aragon", {"device": "cuda", "engine": "whisper", "model": "large-v3"}, server._config["host_timeout_s"])]
    assert calls.health_asked == ["Aragon"]


@pytest.mark.parametrize(("health", "ready"), [
    ({"gpu_loaded": True, "gpu_engine": "whisper", "gpu_model": "large-v3"}, True),
    ({"gpu_loaded": True, "gpu_engine": "whisper", "gpu_model": "small"}, False),
    ({"gpu_loaded": True, "gpu_engine": "parakeet", "gpu_model": "large-v3"}, False),
    ({"gpu_loaded": False, "gpu_engine": "whisper", "gpu_model": "large-v3"}, False),
])
def test_a_remote_cuda_entry_is_ready_when_its_health_names_the_model(
    client: Any, calls: Calls, host_answers: Any, warmed: list[list[str]], monkeypatch: pytest.MonkeyPatch,
    health: dict[str, Any], ready: bool,
) -> None:
    host_answers()
    monkeypatch.setattr(server, "_model_cpu", object())  # the ready one when the other machine is not
    monkeypatch.setattr(server, "_cpu_model_name", "tiny")
    calls.health_of_host["Aragon"] = {**NOTHING_LOADED, **health}
    answer = post(client, [entry("Aragon", "cuda", "whisper", "large-v3"), entry(None, "cpu", "whisper", "tiny")])
    warm_threads_done()
    assert (answer.json["host"] == "Aragon") is ready
    assert (warmed == []) is ready


def test_a_remote_cpu_entry_is_ready_when_its_cpu_model_is_the_one(
    client: Any, calls: Calls, host_answers: Any, warmed: list[list[str]],
) -> None:
    host_answers()
    calls.health_of_host["Aragon"] = {**NOTHING_LOADED, "cpu_loaded": True, "cpu_model": "parakeet-int8"}
    answer = post(client, [entry("Aragon", "cuda"), entry("Aragon", "cpu", "parakeet", "int8")])
    warm_threads_done()
    assert answer.json["host"] == "Aragon" and calls.sent[0]["device"] == "cpu"
    assert answer.json["fallback"] == [{"tried": "Aragon cuda parakeet fp32", "reason": COLD_REASON}]
    assert warmed == [["Aragon cuda parakeet fp32"]]
    assert calls.health_asked == ["Aragon"]  # asked once for both entries and the hand-over


def test_a_host_that_is_off_during_the_walk_is_skipped_with_its_reason_and_not_warmed(
    client: Any, calls: Calls, host_answers: Any, warmed: list[list[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    host_answers()
    loaded_on_cpu(monkeypatch)
    calls.health_of_host["Aragon"] = remote.HostUnreachable("Aragon unreachable: timed out")
    answer = post(client, [entry("Aragon", "cuda"), entry("Aragon", "cpu"), entry(None, "cpu", "parakeet", "int8")])
    warm_threads_done()
    assert answer.json["host"] == "Mini" and calls.sent == []
    assert answer.json["fallback"] == [
        {"tried": "Aragon cuda parakeet fp32", "reason": "Aragon unreachable: timed out"},
        {"tried": "Aragon cpu parakeet fp32", "reason": "Aragon unreachable: timed out"},
    ]
    assert calls.health_asked == ["Aragon"]  # asked once for both entries
    assert warmed == []


def test_the_walk_logs_what_it_passes_over_like_the_plan_does(
    client: Any, calls: Calls, warmed: list[list[str]], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    loaded_on_cpu(monkeypatch)
    post(client, [entry(None, "cuda"), entry(None, "cpu", "parakeet", "int8")])
    assert f"[STT] cuda parakeet fp32 not possible ({COLD_REASON}) — next: cpu parakeet int8" in capsys.readouterr().out


def test_the_warm_thread_stops_after_the_first_entry_that_loads(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    plan = [server._chain_candidate(entry(None, "cuda")), server._chain_candidate(entry("Aragon", "cuda", "whisper", "large-v3")),
            server._chain_candidate(entry(None, "cpu", "parakeet", "int8"))]
    tried: list[str] = []

    def warm(candidate: dict[str, Any]) -> None:
        tried.append(server._label(candidate))
        if not candidate["host"]:
            raise server.GpuUnavailable("no card has room")

    monkeypatch.setattr(server, "_warm_candidate", warm)
    server._warm_for_next_recording(plan)
    assert tried == ["cuda parakeet fp32", "Aragon cuda whisper large-v3"]  # the CPU entry is left alone
    log = capsys.readouterr().out
    assert "cuda parakeet fp32 not warmed (no card has room)" in log
    assert "Warmed Aragon cuda whisper large-v3 for the next recording" in log


def test_the_warm_thread_tries_all_when_none_loads(monkeypatch: pytest.MonkeyPatch) -> None:
    plan = [server._chain_candidate(entry(None, "cuda")), server._chain_candidate(entry("Aragon", "cuda"))]
    tried: list[str] = []

    def warm(candidate: dict[str, Any]) -> None:
        tried.append(server._label(candidate))
        raise remote.RemoteUnavailable("no")

    monkeypatch.setattr(server, "_warm_candidate", warm)
    server._warm_for_next_recording(plan)
    assert len(tried) == 2


def test_a_lost_gpu_during_a_warm_ends_that_entry_only(monkeypatch: pytest.MonkeyPatch) -> None:
    tried: list[str] = []

    def warm(candidate: dict[str, Any]) -> None:
        tried.append(server._label(candidate))
        if candidate["device"] == "cuda":
            raise server.GpuLost("the GPU is lost")

    monkeypatch.setattr(server, "_warm_candidate", warm)
    server._warm_for_next_recording([server._chain_candidate(entry(None, "cuda")), server._chain_candidate(entry(None, "cpu", "parakeet", "int8"))])
    assert tried == ["cuda parakeet fp32", "cpu parakeet int8"]


def test_a_candidate_is_warmed_where_it_belongs(calls: Calls, monkeypatch: pytest.MonkeyPatch) -> None:
    done: list[tuple[Any, ...]] = []
    monkeypatch.setattr(server, "_warm_gpu", lambda *args: done.append(("gpu", *args)))
    monkeypatch.setattr(server, "_ensure_parakeet_cpu", lambda quality: done.append(("parakeet-cpu", quality)))
    monkeypatch.setattr(server, "_ensure_cpu_model", lambda model: done.append(("whisper-cpu", model)))

    def warm_on_host(host: remote.Host, fields: dict[str, str], timeout_s: float) -> dict[str, Any]:
        done.append(("host", host.name, fields))
        return {}

    monkeypatch.setattr(server, "warm_on_host", warm_on_host)
    for chosen in (entry(None, "cuda", "whisper", "small"), entry(None, "cpu", "parakeet", "int8"),
                   entry(None, "cpu", "whisper", "tiny"), entry("Aragon", "cpu", "parakeet", "int8")):
        server._warm_candidate(server._chain_candidate(chosen))
    assert done == [("gpu", "whisper", "small", "fp32"), ("parakeet-cpu", "int8"), ("whisper-cpu", "tiny"),
                    ("host", "Aragon", {"device": "cpu", "engine": "parakeet", "quality": "int8"})]


def test_an_explicit_device_never_walks_the_plan(client: Any, calls: Calls, warmed: list[list[str]], monkeypatch: pytest.MonkeyPatch) -> None:
    loaded_on_cpu(monkeypatch)
    answer = client.post("/transcribe", data={"file": (io.BytesIO(b"audio"), "a.wav"), "device": "cuda"})
    warm_threads_done()
    assert answer.status_code == 200 and calls.local == ["cuda"]  # nothing is loaded on the GPU: it loads and waits
    assert "fallback" not in answer.json and warmed == [] and calls.health_asked == []


# ---- the GPU worker is ready only after its ready message ----------------------------------------


def test_health_calls_a_loading_worker_not_loaded(client: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    loaded_on_gpu(monkeypatch, "whisper", "tiny", ready=False)
    health = client.get("/health").json
    assert health["gpu_loaded"] is False and health["model_loaded"] is False
    status = client.get("/status").json
    assert status["gpu_loaded"] is False and status["gpu_workers"] == []
    assert status["gpu_worker_pid"] == 1  # it already holds a card: /gpu/holders and the release keep seeing it
    assert [holder["item"] for holder in client.get("/gpu/holders").json["holders"]] == ["gpu-worker"]
    monkeypatch.setattr(server, "_gpu_ready", True)
    assert client.get("/health").json["gpu_loaded"] is True


class _ReadyQueue(queue.Queue[Any]):
    """The worker's result queue: asked for the ready message, it says what the service reports at that moment.
    After that it is an ordinary queue (the reader of the worker's results waits on it)."""

    def __init__(self, message: dict[str, Any] | None, while_loading: list[Any], client: Any) -> None:
        super().__init__()
        self.message, self.while_loading, self.client = message, while_loading, client

    def get(self, block: bool = True, timeout: float | None = None) -> Any:
        if self.client is None:  # the ready message is through: the reader of the worker's results waits here
            return super().get(block, timeout)
        self.while_loading.append(self.client.get("/health").json["gpu_loaded"])
        self.client = None
        if self.message is None:
            raise queue.Empty
        return self.message

    def close(self) -> None:
        pass


@pytest.mark.parametrize(("message", "ready_after"), [({"status": "ready"}, True), (None, False)])
def test_the_spawn_sets_ready_only_with_the_ready_message(
    client: Any, monkeypatch: pytest.MonkeyPatch, message: dict[str, Any] | None, ready_after: bool,
) -> None:
    while_loading: list[Any] = []
    monkeypatch.setattr(server, "_gpu_process", None)
    monkeypatch.setattr(server, "_gpu_ready", True)  # left over from an earlier worker
    monkeypatch.setattr(server, "_card_processes", lambda uuid: {})
    monkeypatch.setattr(server, "_new_process", lambda *args: 99)
    monkeypatch.setattr(server, "_process_vram_mib", lambda *args: 100)

    class Process(_LiveProcess):
        def __init__(self, **kwargs: Any) -> None:
            pass

        def start(self) -> None:
            pass

    queues = iter([_ReadyQueue({}, [], client), _ReadyQueue(message, while_loading, client)])
    monkeypatch.setattr(server, "_PROCESSES", SimpleNamespace(Process=Process, Queue=lambda: next(queues)))
    assert server._spawn_gpu_worker((0, "GPU-0"), "tiny", "float16", "whisper", "fp32") is ready_after
    assert while_loading == [False]  # alive, but not reported as loaded while it loads
    assert server._gpu_ready is ready_after
    if server._gpu_jobs is not None:
        server._gpu_jobs.end("the test is over")  # stops its reader


def test_ending_the_worker_ends_its_readiness(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded_on_gpu(monkeypatch, "whisper", "tiny")
    monkeypatch.setattr(server, "_gpu_jobs", None)
    assert server._kill_gpu_worker() == ""
    assert server._gpu_ready is False


# ---- loading rules in one place: a warm-up and a recording ask the same ---------------------------


def test_a_gpu_warm_up_follows_the_loading_rules_and_starts_the_idle_timer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "_burn_in", {"running": False})
    monkeypatch.setattr(server, "_gpu_process", None)
    monkeypatch.setattr(server, "_loading_refusal", lambda: "DeepSeek is loading")
    started: list[str] = []
    monkeypatch.setattr(server, "_start_gpu_worker", lambda *args, **kwargs: started.append("start"))
    timers: list[str] = []
    monkeypatch.setattr(server, "_reset_gpu_ttl", lambda: timers.append("ttl"))
    with pytest.raises(server.GpuUnavailable, match="DeepSeek is loading"):
        server._warm_gpu("whisper", "tiny", "fp32")
    assert started == [] and timers == []
    monkeypatch.setattr(server, "_loading_refusal", lambda: None)
    server._warm_gpu("whisper", "tiny", "fp32")
    assert started == ["start"] and timers == ["ttl"]


def test_no_warm_up_while_a_burn_in_measures(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "_burn_in", {"running": True})
    with pytest.raises(server.GpuUnavailable, match="burn-in"):
        server._warm_gpu("whisper", "tiny", "fp32")


# ---- POST /warm ---------------------------------------------------------------------------------


def warm_request(client: Any, body: Any = None, **kwargs: Any) -> Any:
    return client.post("/warm", json=body, **kwargs)


def test_warm_loads_the_model_and_answers_what_is_loaded(client: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    def load(model_name: str) -> None:
        monkeypatch.setattr(server, "_model_cpu", object())
        monkeypatch.setattr(server, "_cpu_model_name", model_name)

    monkeypatch.setattr(server, "_load_cpu_model", load)
    answer = warm_request(client, {"device": "cpu", "engine": "whisper", "model": "tiny"})
    assert answer.status_code == 200
    assert answer.json == {"loaded": {"engine": "whisper", "model": "tiny"}}


def test_warm_without_engine_and_model_takes_the_configured_ones(client: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "_config", {**server._config, "gpu_engine": "parakeet", "gpu_quality": "int8"})
    warmed_gpu: list[tuple[str, str, str]] = []

    def warm_gpu(engine: str, model: str, quality: str) -> None:
        warmed_gpu.append((engine, model, quality))
        loaded_on_gpu(monkeypatch, engine, f"parakeet-{quality}")

    monkeypatch.setattr(server, "_warm_gpu", warm_gpu)
    answer = warm_request(client, {"device": "cuda"})
    assert warmed_gpu[0][0::2] == ("parakeet", "int8")
    assert answer.json == {"loaded": {"engine": "parakeet", "model": "parakeet-int8"}}


def test_warm_is_refused_with_503_and_the_reason(client: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "_burn_in", {"running": False})
    monkeypatch.setattr(server, "_gpu_process", None)
    monkeypatch.setattr(server, "_loading_refusal", lambda: "DeepSeek is loading")
    answer = warm_request(client, {"device": "cuda", "engine": "whisper", "model": "tiny"})
    assert answer.status_code == 503
    assert answer.json["error"] == "unavailable" and "DeepSeek is loading" in answer.json["detail"]


@pytest.mark.parametrize("body", [
    None, ["cpu"], {}, {"device": "auto"}, {"device": "tpu"}, {"device": "cpu", "engine": "vosk"},
    {"device": "cpu", "model": "huge"}, {"device": "cpu", "quality": "fp8"}, {"device": "cpu", "language": "de"},
])
def test_warm_refuses_bad_input_with_400(client: Any, monkeypatch: pytest.MonkeyPatch, body: Any) -> None:
    monkeypatch.setattr(server, "_warm_local", lambda candidate: pytest.fail("must not load"))
    answer = warm_request(client, body)
    assert answer.status_code == 400 and answer.json["error"] == "bad_request"


def test_warm_is_a_json_request_not_a_form(client: Any) -> None:
    assert client.post("/warm", data={"device": "cpu"}).status_code == 400


def test_warm_needs_the_token_from_another_machine(client: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import auth

    monkeypatch.setattr(server, "_access", auth.access_for("0.0.0.0", "s3cret"))
    monkeypatch.setattr(server, "_warm_local", lambda candidate: None)
    monkeypatch.setattr(server, "_loaded", lambda: {"cpu": {"engine": "whisper", "model": "tiny"}, "gpu": None})
    elsewhere = {"REMOTE_ADDR": "10.0.0.2"}
    body = {"device": "cpu", "engine": "whisper", "model": "tiny"}
    assert warm_request(client, body, environ_base=elsewhere).status_code == 401
    assert warm_request(client, body, environ_base=elsewhere, headers={"X-STT-Suite-Token": "wrong"}).status_code == 401
    assert warm_request(client, body, environ_base=elsewhere, headers={"X-STT-Suite-Token": "s3cret"}).status_code == 200


# ---- speech_span: where the speech lies in the recording ----------------------------------


def test_the_speech_span_is_first_start_and_last_end_rounded() -> None:
    assert server._speech_span([(0.4321, 1.0, "a"), (1.2, 2.3456, "b")]) == (0.43, 2.35)
    assert server._speech_span([]) == (None, None)


def test_the_speech_span_wish_goes_to_the_host_only_when_set() -> None:
    candidate = server._chain_candidate(entry("Aragon", "cpu"))
    wished = server.Job("a.wav", "a.wav", "de", diarize=False, num_speakers=0, speech_span=True)
    plain = server.Job("a.wav", "a.wav", "de", diarize=False, num_speakers=0)
    assert server._remote_fields(candidate, wished)["speech_span"] == "1"
    assert "speech_span" not in server._remote_fields(candidate, plain)


def test_a_local_answer_carries_the_speech_span_and_no_segments(client: Any, calls: Calls) -> None:
    answer = post(client, [entry(None, "cpu")], speech_span="1")
    assert answer.json["speech_start"] == 0.0 and answer.json["speech_end"] == 1.0
    assert "segments" not in answer.json


def test_without_the_wish_the_answer_has_no_speech_span(client: Any, calls: Calls) -> None:
    answer = post(client, [entry(None, "cpu")])
    assert "speech_start" not in answer.json and "speech_end" not in answer.json and "segments" not in answer.json


def test_no_recognised_word_gives_a_null_span(client: Any, calls: Calls, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "_transcribe_parakeet_cpu", lambda *args: {"text": "", "time": 0.1, "segments": []})
    answer = post(client, [entry(None, "cpu")], speech_span="1")
    assert answer.json["speech_start"] is None and answer.json["speech_end"] is None


def test_the_speech_span_of_a_host_answer_is_taken_over(client: Any, calls: Calls, host_answers: Any) -> None:
    host_answers(answer={"text": "x", "speech_start": 1.5, "speech_end": 2.5})
    answer = post(client, [entry("Aragon", "cpu")], speech_span="1")
    assert calls.sent[0]["speech_span"] == "1"
    assert (answer.json["speech_start"], answer.json["speech_end"]) == (1.5, 2.5)


def test_segments_are_requested_for_the_speech_span_alone(client: Any, calls: Calls, monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[bool] = []

    def parakeet(path: str, language: str, quality: str, segments: bool) -> dict[str, Any]:
        asked.append(segments)
        return {"text": "x", "time": 0.1, "segments": [(0.0, 1.0, "x")]}

    monkeypatch.setattr(server, "_transcribe_parakeet_cpu", parakeet)
    post(client, [entry(None, "cpu")])
    post(client, [entry(None, "cpu")], speech_span="1")
    assert asked == [False, True]


# ---- the background load starts once this recording is transcribed ------------------------------


def test_the_background_load_starts_after_the_recording_is_transcribed(
    client: Any, calls: Calls, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Started before, it could take the place of the very model the recording goes to (two GPU entries of one machine,
    # large-v3 and then medium): the recording then waited for two loads, and a diarization for the placement lock.
    loaded_on_gpu(monkeypatch, "whisper", "medium")
    order: list[str] = []

    def transcribe_gpu(*args: Any, **kwargs: Any) -> dict[str, Any]:
        order.append("transcribed")
        return {"text": "x", "time": 0.1}

    monkeypatch.setattr(server, "_transcribe_gpu", transcribe_gpu)

    class Thread:
        def __init__(self, target: Any, args: tuple[Any, ...], daemon: bool, name: str) -> None:
            self.args = args

        def start(self) -> None:
            order.append(f"warm {[server._label(candidate) for candidate in self.args[0]]}")

    monkeypatch.setattr(server.threading, "Thread", Thread)
    answer = post(client, [entry(None, "cuda", "whisper", "large-v3"), entry(None, "cuda", "whisper", "medium")])
    assert answer.status_code == 200
    assert order == ["transcribed", "warm ['cuda whisper large-v3']"]


def test_the_background_load_also_starts_when_nothing_could_transcribe(
    client: Any, calls: Calls, warmed: list[list[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded_on_gpu(monkeypatch, "whisper", "medium")
    monkeypatch.setattr(server, "_transcribe_gpu", lambda *a, **k: (_ for _ in ()).throw(server.GpuWithdrawn("taken back")))
    answer = post(client, [entry(None, "cuda", "whisper", "large-v3"), entry(None, "cuda", "whisper", "medium")])
    warm_threads_done()
    assert answer.status_code == 503
    assert warmed == [["cuda whisper large-v3"]]


# ---- one question per machine and recording ------------------------------------------------------


@pytest.fixture
def requests_to_aragon(calls: Calls, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Every request to the other machine as it goes out (below remote.health, so the old separate probe counts too);
    the returned function sets what its /health answers: a dict, or an exception to raise."""
    asked: list[str] = []
    answer: list[dict[str, Any] | Exception] = [{**NOTHING_LOADED, "gpu_loaded": True, "gpu_engine": "whisper",
                                                  "gpu_model": "large-v3"}]

    def request_json(host: remote.Host, method: str, path: str, timeout_s: float, body: Any = None) -> tuple[int, Any]:
        asked.append(f"{method} {host.name}{path}")
        if isinstance(answer[0], Exception):
            raise answer[0]
        return 200, answer[0]

    monkeypatch.setattr(remote, "request_json", request_json)
    monkeypatch.setattr(server, "host_health", remote.health)  # what the service really calls, down to the request
    monkeypatch.setattr(server, "transcribe_on_host", lambda host, path, fields, timeout_s: {"text": "from aragon"})
    monkeypatch.setattr(server, "warm_on_host", lambda host, fields, timeout_s: {})
    monkeypatch.setattr(server, "_transcribe_gpu", lambda *a, **k: (_ for _ in ()).throw(server.GpuUnavailable("no room")))

    def health_answers(health: dict[str, Any] | Exception) -> None:
        answer[0] = health
    return asked, health_answers


@pytest.mark.parametrize("chain", [
    [entry("Aragon", "cuda", "whisper", "large-v3")],  # the walk finds the model ready there, the hand-over goes there
    [entry("Aragon", "cuda", "whisper", "large-v3"), entry("Aragon", "cpu", "whisper", "tiny"), entry(None, "cpu", "whisper", "tiny")],
    [entry(None, "cuda", "whisper", "tiny"), entry("Aragon", "cpu", "whisper", "tiny")],  # nothing ready, the local GPU has no room
])
def test_another_machine_is_asked_once_per_recording(
    client: Any, calls: Calls, requests_to_aragon: Any, chain: list[dict[str, Any]],
) -> None:
    asked, _ = requests_to_aragon
    answer = post(client, chain)
    warm_threads_done()
    assert answer.json["host"] == "Aragon"
    assert asked == ["GET Aragon/health"]


def test_a_machine_found_off_by_the_walk_is_not_asked_again_by_the_hand_over(
    client: Any, calls: Calls, requests_to_aragon: Any,
) -> None:
    asked, health_answers = requests_to_aragon
    health_answers(remote.HostUnreachable("Aragon unreachable: timed out"))
    answer = post(client, [entry("Aragon", "cuda"), entry(None, "cpu", "whisper", "tiny")])
    assert answer.json["host"] == "Mini"
    assert answer.json["fallback"] == [{"tried": "Aragon cuda parakeet fp32", "reason": "Aragon unreachable: timed out"}]
    assert asked == ["GET Aragon/health"]


def test_a_diarization_is_let_go_also_when_the_transcription_breaks(
    client: Any, calls: Calls, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Left waiting, the job would count as in flight for good: no release and no idle timer would end the worker.
    def broken(*args: Any) -> dict[str, Any]:
        raise RuntimeError("the engine broke")

    monkeypatch.setattr(server, "_transcribe_cpu", broken)
    with pytest.raises(RuntimeError, match="the engine broke"):
        post(client, [entry(None, "cpu", "whisper", "tiny")], diarize="1")
    assert len(calls.diarize_submitted) == 1 and calls.collected == [10]
