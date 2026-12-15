"""The replacement list: words the speech recognition gets wrong, especially names. A rule with `variants` matches
them as whole words, case ignored, with any space between the words of a variant; a rule with a `pattern` is a regular
expression for what variants cannot say. Rules apply top to bottom, each to the result of the one before.

Taken over from Mundwerk's replace.rs (which no longer has its own list): the same rules, the same refusals."""
import json
import re
from collections.abc import Callable
from typing import Any

RULE_KEYS = {"variants", "pattern", "replacement"}


def _compile(rule: dict[str, Any]) -> tuple[re.Pattern[str], str]:
    """One rule as a pattern and what it writes instead. :class:`ValueError` names what is wrong with it."""
    unknown = set(rule) - RULE_KEYS
    if unknown or "replacement" not in rule:
        raise ValueError("a rule needs `replacement` and either `variants` or `pattern`, nothing else")
    replacement, variants, pattern = rule["replacement"], rule.get("variants") or [], rule.get("pattern")
    if not isinstance(replacement, str) or not isinstance(variants, list) or not all(isinstance(v, str) for v in variants):
        raise ValueError("`replacement` and the `variants` are texts")
    if pattern is not None and not isinstance(pattern, str):
        raise ValueError("`pattern` is a text")
    # Both, or neither: an empty pattern is none (it would match between every two characters).
    if (pattern is not None and variants) or not (variants or pattern):
        raise ValueError("either variants or pattern")
    if pattern:
        source = pattern
    else:
        if any(not variant.strip() for variant in variants):
            raise ValueError("an empty variant")
        # Each variant: its words literally, any whitespace between them.
        alternatives = [r"\s+".join(re.escape(word) for word in variant.split()) for variant in variants]
        source = rf"(?i)\b(?:{'|'.join(alternatives)})\b"
    try:
        return re.compile(source), replacement
    except re.error as error:
        raise ValueError(f"not a regular expression: {error}") from error


def invalid(rules: object) -> str | None:
    """Why this is no replacement list (None when it is one)."""
    if not isinstance(rules, list):
        return "replacements must be a list"
    for rule in rules:
        if not isinstance(rule, dict):
            return f"replacements entry {rule!r}: must be an object"
        try:
            _compile(rule)
        except ValueError as error:
            return f"replacements entry {rule!r}: {error}"
    return None


def apply(rules: list[dict[str, Any]], text: str) -> str:
    """`text` through the rules, top to bottom. The rules must be valid (:func:`invalid`)."""
    for pattern, replacement in map(_compile, rules):
        # A function, so that a `$` or a backslash in the replacement is written as it stands.
        text = pattern.sub(_literal(replacement), text)
    return text


def _literal(written: str) -> Callable[[re.Match[str]], str]:
    return lambda _match: written


def written_words(rules: list[dict[str, Any]]) -> list[str]:
    """What the rules write, once each in their order: the words the recognition should get right by itself."""
    return list(dict.fromkeys(rule["replacement"] for rule in rules if rule["replacement"].strip()))


def rank(version: int, rules: list[dict[str, Any]]) -> tuple[int, str]:
    """Which of two lists counts as the newer one: the higher version. At the same version the list whose text sorts
    later, so two machines that changed it apart from each other still end up with one and the same list."""
    return version, json.dumps(rules, sort_keys=True, ensure_ascii=False)
