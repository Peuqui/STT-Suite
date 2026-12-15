"""The replacement list: the rules (taken over from Mundwerk's tests), the answer of /transcribe, the other machine,
the prompt, /config and /replace."""
import copy
import io
from collections.abc import Iterator
from typing import Any

import pytest

import replace
import server

TOKEN = {"X-STT-Suite-Token": "test-token"}


def words(variants: list[str], replacement: str) -> dict[str, Any]:
    return {"variants": variants, "replacement": replacement}


# ---- the rules ----------------------------------------------------------------------------


def test_variants_match_whole_words_case_ignored() -> None:
    rules = [words(["Komm mit", "Kommit"], "commit")]
    assert replace.apply(rules, "Dann komm  mit und push.") == "Dann commit und push."
    assert replace.apply(rules, "KOMMIT jetzt") == "commit jetzt"
    assert replace.apply(rules, "Kommitment bleibt") == "Kommitment bleibt"


def test_umlauts_count_as_letters() -> None:
    assert replace.apply([words(["Peki"], "Peuqui")], "Hallo Peki, Pekiö bleibt.") == "Hallo Peuqui, Pekiö bleibt."


def test_a_pattern_rule() -> None:
    rules = [{"pattern": r"(?i)\bagent[ -]?org?\b", "replacement": "Agent-Orc"}]
    assert replace.apply(rules, "Frag Agent Org und agentor.") == "Frag Agent-Orc und Agent-Orc."


def test_a_dollar_and_a_backslash_in_the_replacement_are_kept() -> None:
    assert replace.apply([words(["Dollar"], "$1")], "ein Dollar") == "ein $1"
    assert replace.apply([words(["Pfad"], r"C:\neu")], "der Pfad") == r"der C:\neu"


def test_rules_apply_top_to_bottom() -> None:
    assert replace.apply([words(["a"], "b"), words(["b"], "c")], "a") == "c"


@pytest.mark.parametrize("rule", [
    {"variants": ["x"], "pattern": "y", "replacement": "z"},  # both
    {"variants": [], "replacement": "z"},  # neither
    {"variants": [" "], "replacement": "z"},  # an empty variant
    {"pattern": "", "replacement": "z"},  # an empty pattern matches everywhere
    {"variants": ["x"], "pattern": "", "replacement": "z"},
    {"pattern": "(", "replacement": "z"},  # no regular expression
    {"variants": ["x"]},  # nothing to write
    {"variants": ["x"], "replacement": "z", "extra": 1},
    {"variants": "x", "replacement": "z"},
    {"variants": ["x"], "replacement": 5},
])
def test_a_rule_needs_exactly_one_kind(rule: dict[str, Any]) -> None:
    assert replace.invalid([rule]) is not None


def test_a_list_is_valid_when_every_rule_is() -> None:
    assert replace.invalid([]) is None
    assert replace.invalid([words(["a"], "b"), {"pattern": r"\d+", "replacement": "#"}]) is None
    assert replace.invalid("nope") == "replacements must be a list"
    assert "must be an object" in str(replace.invalid(["x"]))


def test_the_written_words_come_once_in_order() -> None:
    rules = [words(["a"], "VS Code"), words(["b"], "commit"), words(["c"], "VS Code"), words(["d"], " ")]
    assert replace.written_words(rules) == ["VS Code", "commit"]


# ---- the answer of /transcribe ------------------------------------------------------------

RULES = [words(["Komm mit"], "commit")]


@pytest.fixture
def suite(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "_config", copy.deepcopy(server._config))
    server._config["replacements"] = copy.deepcopy(RULES)
    server._config["auto_chain"] = [{"host": None, "device": "cpu", "engine": "whisper", "model": "tiny", "enabled": True}]
    monkeypatch.setattr(server, "_burn_in", {"running": False})
    monkeypatch.setattr(server, "_transcribe_cpu",
                        lambda path, language, segments, model: {"text": "Dann komm mit", "time": 0.1, "segments": [(0.0, 1.0, "Dann")]})


@pytest.fixture
def client() -> Iterator[Any]:
    server.app.config["TESTING"] = True
    with server.app.test_client() as test_client:
        yield test_client


def transcribe(client: Any, **form: str) -> Any:
    return client.post("/transcribe", data={"file": (io.BytesIO(b"audio"), "a.wav"), "device": "cpu", **form})


def test_the_text_of_the_answer_goes_through_the_list(client: Any, suite: None) -> None:
    assert transcribe(client).json["text"] == "Dann commit"


def test_a_request_can_switch_the_list_off(client: Any, suite: None) -> None:
    assert transcribe(client, replace="0").json["text"] == "Dann komm mit"


def test_the_speaker_text_goes_through_the_list_too(client: Any, suite: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "_decode_to_wav16k", lambda path: path + ".16k.wav")
    monkeypatch.setattr(server, "_diarize_submit", lambda path, num_speakers=0: ("jobs", 1))
    monkeypatch.setattr(server, "_diarize_collect",
                        lambda ticket, timeout: {"turns": [(0.0, 1.0, "SPEAKER_00")], "speakers": ["SPEAKER_00"], "time": 0.5})
    monkeypatch.setattr(server, "_transcribe_cpu", lambda path, language, segments, model: {
        "text": "Dann komm mit", "time": 0.1, "segments": [(0.0, 1.0, " Dann"), (1.0, 2.0, " komm"), (2.0, 3.0, " mit")]})
    answer = transcribe(client, diarize="1").json
    assert answer["text"] == "Dann commit"
    assert answer["text_speakers"] == "[SPEAKER_00] Dann commit"


def ask_through_host(client: Any, monkeypatch: pytest.MonkeyPatch, **form: str) -> tuple[Any, list[dict[str, str]]]:
    """A request that the auto list hands to the machine Aragon, which answers with its text as the engine wrote it."""
    sent: list[dict[str, str]] = []

    def on_host(host: Any, file_path: str, fields: dict[str, str], timeout_s: float) -> dict[str, Any]:
        sent.append(fields)
        return {"text": "Dann komm mit", "device": "cuda", "host": None}

    server._config["hosts"] = [{"name": "Aragon", "url": "http://aragon:5080", "token_file": "/x/token"}]
    server._config["auto_chain"] = [{"host": "Aragon", "device": "cuda", "engine": "whisper", "model": "tiny", "enabled": True}]
    monkeypatch.setattr(server, "transcribe_on_host", on_host)
    monkeypatch.setattr(server, "host_health", lambda host, timeout_s: {"gpu_loaded": True, "gpu_engine": "whisper", "gpu_model": "tiny"})
    answer = client.post("/transcribe", data={"file": (io.BytesIO(b"audio"), "a.wav"), "device": "auto", **form})
    return answer, sent


def test_the_answer_of_another_machine_is_passed_on_as_it_came(client: Any, suite: None, monkeypatch: pytest.MonkeyPatch) -> None:
    answer, sent = ask_through_host(client, monkeypatch)
    assert answer.json["text"] == "Dann komm mit"  # that machine applies its own list; this one does not touch it
    assert sent[0]["replace"] == "1"


def test_the_wish_for_no_replacement_goes_to_the_other_machine(client: Any, suite: None, monkeypatch: pytest.MonkeyPatch) -> None:
    answer, sent = ask_through_host(client, monkeypatch, replace="0")
    assert answer.json["text"] == "Dann komm mit"
    assert sent[0]["replace"] == "0"


# ---- the prompt ---------------------------------------------------------------------------


def test_the_prompt_carries_the_written_words_when_asked(suite: None) -> None:
    server._config["replacements"] = [words(["Falscode"], "VS Code"), words(["Komm mit"], "commit")]
    server._config["initial_prompt"] = "Hallo."
    assert server._resolve_initial_prompt("de") == "Hallo."
    server._config["replacements_in_prompt"] = True
    assert server._resolve_initial_prompt("de") == "Hallo. VS Code, commit"
    server._config["initial_prompt"] = ""
    assert server._resolve_initial_prompt("de") == "VS Code, commit"
    server._config["replacements"] = []
    assert server._resolve_initial_prompt("de") is None


# ---- /config and /replace -----------------------------------------------------------------


def test_the_list_is_set_through_config(client: Any, suite: None) -> None:
    rules = [words(["a"], "b")]
    answer = client.post("/config", json={"replacements": rules, "replacements_in_prompt": True}, headers=TOKEN)
    assert answer.status_code == 200
    assert sorted(answer.json["changed"]) == ["replacements", "replacements_in_prompt", "replacements_version"]
    assert server._config["replacements"] == rules
    assert client.get("/config", headers=TOKEN).json["replacements"] == rules


def test_a_bad_list_is_refused_and_nothing_changes(client: Any, suite: None) -> None:
    answer = client.post("/config", json={"replacements": [{"variants": [], "replacement": "z"}]}, headers=TOKEN)
    assert answer.status_code == 400 and "either variants or pattern" in answer.json["detail"]
    assert server._config["replacements"] == RULES


def test_replace_tries_a_draft_without_saving_it(client: Any, suite: None) -> None:
    answer = client.post("/replace", json={"text": "ein a", "replacements": [words(["a"], "b")]}, headers=TOKEN)
    assert answer.json == {"text": "ein b"}
    assert client.post("/replace", json={"text": "Dann komm mit"}, headers=TOKEN).json == {"text": "Dann commit"}
    assert server._config["replacements"] == RULES


def test_replace_refuses_what_is_no_text_or_no_list(client: Any, suite: None) -> None:
    assert client.post("/replace", json={}, headers=TOKEN).status_code == 400
    assert client.post("/replace", json={"text": "x", "replacements": "no"}, headers=TOKEN).status_code == 400
