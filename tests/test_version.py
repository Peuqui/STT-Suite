"""The suite's version: one file VERSION, shown in /health, /status and the start line."""
from pathlib import Path

import server

ROOT = Path(__file__).resolve().parent.parent


def test_version_is_the_content_of_the_file() -> None:
    assert server.VERSION == (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    assert server.VERSION


def test_health_and_status_carry_the_version() -> None:
    client = server.app.test_client()
    assert client.get("/health").get_json()["version"] == server.VERSION
    assert client.get("/status").get_json()["version"] == server.VERSION


def test_dockerfile_copies_the_version_file() -> None:
    assert "COPY VERSION /app/VERSION" in (ROOT / "Dockerfile").read_text(encoding="utf-8")


def test_page_header_shows_the_version_from_health() -> None:
    assert 'id="version"' in (ROOT / "ui" / "index.html").read_text(encoding="utf-8")
    assert "service.health()" in (ROOT / "ui" / "app.js").read_text(encoding="utf-8")
