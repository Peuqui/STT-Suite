"""The replacement list is kept alike on the machines of `hosts`: a counter says which one is newer, and the other takes
it over. The other machine is a stand-in for `remote.request_json`."""
import copy
import threading
from collections.abc import Iterator
from typing import Any

import pytest

import remote
import replace
import server

TOKEN = {"X-STT-Suite-Token": "test-token"}
OWN = [{"variants": ["Komm mit"], "replacement": "commit"}]
OTHER = [{"variants": ["Falscode"], "replacement": "VS Code"}]
HOST = {"name": "Aragon", "url": "http://aragon:5080", "token_file": "/stt-token/aragon.token"}


@pytest.fixture
def suite(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "_config", copy.deepcopy(server._config))
    server._config |= {"hosts": [copy.deepcopy(HOST)], "replacements": copy.deepcopy(OWN), "replacements_version": 3}
    monkeypatch.setattr(server, "_sync_problems", {})


@pytest.fixture
def client() -> Iterator[Any]:
    server.app.config["TESTING"] = True
    with server.app.test_client() as test_client:
        yield test_client


def peer_answers(monkeypatch: pytest.MonkeyPatch, answer: Any = None, error: Exception | None = None) -> list[str]:
    """The other machine's `GET /config` is `answer` (or fails with `error`); the paths asked are recorded."""
    asked: list[str] = []

    def request_json(host: Any, method: str, path: str, timeout_s: float, body: dict | None = None) -> tuple[int, Any]:
        asked.append(f"{method} {host.name}{path}")
        if error:
            raise error
        return 200, answer

    monkeypatch.setattr(server, "request_json", request_json)
    return asked


def theirs(version: int, rules: list[dict[str, Any]]) -> dict[str, Any]:
    return {"replacements_version": version, "replacements": rules}


def sync() -> dict[str, str]:
    server._sync_replacements_once()
    return dict(server._sync_problems)


# ---- which list is the newer one ----------------------------------------------------------


def test_the_higher_version_is_the_newer_list() -> None:
    assert replace.rank(4, OTHER) > replace.rank(3, OWN)
    assert replace.rank(3, OWN) < replace.rank(4, [])


def test_the_same_version_with_another_list_still_has_one_winner() -> None:
    assert replace.rank(3, OWN) != replace.rank(3, OTHER)  # so exactly one of the two is the greater, on either machine
    assert replace.rank(3, OWN) == replace.rank(3, copy.deepcopy(OWN))


# ---- the counter --------------------------------------------------------------------------


def test_a_change_through_config_counts_the_version_up(client: Any, suite: None) -> None:
    answer = client.post("/config", json={"replacements": OTHER}, headers=TOKEN)
    assert answer.status_code == 200
    assert server._config["replacements_version"] == 4
    assert client.get("/config", headers=TOKEN).json["replacements_version"] == 4


def test_saving_the_same_list_again_does_not_count(client: Any, suite: None) -> None:
    client.post("/config", json={"replacements": OWN, "beam_size": 3}, headers=TOKEN)
    assert server._config["replacements_version"] == 3


def test_another_setting_does_not_count(client: Any, suite: None) -> None:
    client.post("/config", json={"beam_size": 7}, headers=TOKEN)
    assert server._config["replacements_version"] == 3


def test_the_version_cannot_be_set_from_outside(client: Any, suite: None) -> None:
    answer = client.post("/config", json={"replacements_version": 99}, headers=TOKEN)
    assert answer.status_code == 400
    assert server._config["replacements_version"] == 3


# ---- the round ----------------------------------------------------------------------------


def test_a_newer_list_of_the_other_machine_is_taken_over_and_saved(suite: None, monkeypatch: pytest.MonkeyPatch,
                                                                   capsys: pytest.CaptureFixture[str]) -> None:
    asked = peer_answers(monkeypatch, theirs(4, OTHER))
    assert sync() == {}
    assert asked == ["GET Aragon/config"]
    assert server._config["replacements"] == OTHER and server._config["replacements_version"] == 4
    assert '"replacements_version": 4' in server._CONFIG_FILE.read_text(encoding="utf-8")
    log = capsys.readouterr().out
    assert "taken over from Aragon (version 4)" in log
    assert "is gone" not in log


def test_an_older_list_of_the_other_machine_is_left_alone(suite: None, monkeypatch: pytest.MonkeyPatch) -> None:
    peer_answers(monkeypatch, theirs(2, OTHER))
    sync()
    assert server._config["replacements"] == OWN and server._config["replacements_version"] == 3


def test_the_same_list_changes_nothing(suite: None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    peer_answers(monkeypatch, theirs(3, copy.deepcopy(OWN)))
    sync()
    assert "taken over" not in capsys.readouterr().out


def test_two_separate_changes_end_with_one_list_and_the_log_says_so(suite: None, monkeypatch: pytest.MonkeyPatch,
                                                                    capsys: pytest.CaptureFixture[str]) -> None:
    peer_answers(monkeypatch, theirs(3, OTHER))
    sync()
    winner = max((OWN, OTHER), key=lambda rules: replace.rank(3, rules))
    assert server._config["replacements"] == winner
    assert ("the change made here is gone" in capsys.readouterr().out) == (winner is OTHER)


def test_a_machine_that_is_off_is_quiet(suite: None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    peer_answers(monkeypatch, error=remote.HostUnreachable("Aragon unreachable: refused"))
    assert sync() == {}
    assert capsys.readouterr().out == ""
    assert server._config["replacements"] == OWN


def test_a_refusal_is_logged_once_per_kind(suite: None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    peer_answers(monkeypatch, error=remote.RemoteUnavailable("Aragon answered 403", status=403))
    server._sync_replacements_once()
    server._sync_replacements_once()
    assert capsys.readouterr().out.count("not synchronised with Aragon: Aragon answered 403") == 1
    assert server._sync_problems == {"Aragon": "Aragon answered 403"}


@pytest.mark.parametrize("answer, reason", [
    ({"replacements": OTHER}, "no replacement list version"),  # a suite without this feature
    ({"replacements_version": True, "replacements": OTHER}, "no replacement list version"),
    ({"replacements_version": 9, "replacements": [{"variants": [], "replacement": "x"}]}, "no usable replacement list"),
    ("no object", "no replacement list version"),
])
def test_an_answer_that_is_no_list_is_not_taken_over(suite: None, monkeypatch: pytest.MonkeyPatch,
                                                     answer: Any, reason: str) -> None:
    peer_answers(monkeypatch, answer)
    assert reason in sync()["Aragon"]
    assert server._config["replacements"] == OWN and server._config["replacements_version"] == 3


def test_without_other_machines_nothing_is_asked(suite: None, monkeypatch: pytest.MonkeyPatch) -> None:
    server._config["hosts"] = []
    asked = peer_answers(monkeypatch, theirs(9, OTHER))
    sync()
    assert asked == []


# ---- the push after a change --------------------------------------------------------------


def test_a_change_asks_the_other_machines_to_fetch_it_at_once(client: Any, suite: None, monkeypatch: pytest.MonkeyPatch) -> None:
    asked = threading.Event()
    monkeypatch.setattr(server, "_ask_hosts_to_sync", asked.set)
    client.post("/config", json={"replacements": OTHER}, headers=TOKEN)
    assert asked.wait(timeout=5)


def test_another_setting_asks_nobody(client: Any, suite: None, monkeypatch: pytest.MonkeyPatch) -> None:
    asked = threading.Event()
    monkeypatch.setattr(server, "_ask_hosts_to_sync", asked.set)
    client.post("/config", json={"beam_size": 7}, headers=TOKEN)
    assert not asked.wait(timeout=0.3)


def test_asking_goes_to_every_host_and_a_machine_that_is_off_is_quiet(suite: None, monkeypatch: pytest.MonkeyPatch,
                                                                       capsys: pytest.CaptureFixture[str]) -> None:
    server._config["hosts"].append({**HOST, "name": "Third"})
    asked = peer_answers(monkeypatch, error=remote.HostUnreachable("off"))
    server._ask_hosts_to_sync()
    assert asked == ["POST Aragon/replacements/sync", "POST Third/replacements/sync"]
    assert capsys.readouterr().out == ""


def test_a_machine_that_refuses_is_named_in_the_log(suite: None, monkeypatch: pytest.MonkeyPatch,
                                                    capsys: pytest.CaptureFixture[str]) -> None:
    peer_answers(monkeypatch, error=remote.RemoteUnavailable("Aragon answered 404", status=404))
    server._ask_hosts_to_sync()
    assert "Aragon was not asked to fetch the replacement list: Aragon answered 404" in capsys.readouterr().out


def test_being_asked_fetches_the_newer_list_now(client: Any, suite: None, monkeypatch: pytest.MonkeyPatch) -> None:
    peer_answers(monkeypatch, theirs(4, OTHER))
    answer = client.post("/replacements/sync", json={}, headers=TOKEN)
    assert answer.status_code == 200 and answer.json == {"replacements_version": 4}
    assert server._config["replacements"] == OTHER


def test_being_asked_needs_the_token(client: Any, suite: None) -> None:
    assert client.post("/replacements/sync", json={}).status_code == 401
