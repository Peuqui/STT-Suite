"""Word times from Parakeet's tokens (``workers.parakeet_transcribe``)."""

from types import SimpleNamespace
from typing import Any

import workers


class FakeModel:
    def __init__(self, *segments: Any) -> None:
        self.segments = segments

    def recognize(self, wav_path: str) -> Any:
        return iter(self.segments)


def segment(start: float, tokens: list[str], timestamps: list[float]) -> Any:
    return SimpleNamespace(start=start, text="".join(tokens), tokens=tokens, timestamps=timestamps)


def test_a_closing_full_stop_in_the_silence_does_not_move_the_word_end() -> None:
    # As fp32 gave it on 30.11.2026: the full stop at the end of the chunk, two seconds after the last word.
    model = FakeModel(segment(1.5, [" F", "lus", "s", "es", "."], [3.5, 3.6, 3.8, 3.9, 5.8]))
    text, words = workers.parakeet_transcribe(model, "a.wav", True)
    assert words == [(5.0, 5.4, " Flusses.")]
    assert text == " Flusses.".strip()


def test_punctuation_before_any_word_has_no_time_but_stays_in_the_text() -> None:
    model = FakeModel(segment(0.0, ["„", " Hallo"], [0.0, 1.0]))
    _text, words = workers.parakeet_transcribe(model, "a.wav", True)
    assert words == [(1.0, 1.0, "„ Hallo")]


def test_an_opening_quote_after_a_space_opens_the_next_word_and_does_not_glue_two() -> None:
    # The quote's own token starts the word boundary; the word after it has no space of its own.
    model = FakeModel(segment(0.0, [" sagte", " „", "Hal", "lo", "“"], [0.5, 1.0, 1.2, 1.4, 3.0]))
    _text, words = workers.parakeet_transcribe(model, "a.wav", True)
    assert words == [(0.5, 0.5, " sagte"), (1.2, 1.4, " „Hallo“")]
