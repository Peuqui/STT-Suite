"""server.py reads its settings and starts loading at import: point it at a scratch directory and keep it from loading a model."""
import os
import sys
import tempfile
from pathlib import Path

_scratch = Path(tempfile.mkdtemp(prefix="stt-suite-tests-"))
os.environ["STT_CONFIG_FILE"] = str(_scratch / "config.json")
os.environ["STT_VRAM_MEASURED_FILE"] = str(_scratch / "vram_measured.json")
os.environ["STT_EAGER_LOAD"] = "0"
# This machine only, with a token (the commands that change something need it): the tests that need other
# rules set them themselves (test_auth.py).
os.environ["STT_HOST"] = "127.0.0.1"
os.environ["STT_PORT"] = "5080"
(_scratch / "token").write_text("test-token\n", encoding="utf-8")
os.environ["STT_TOKEN_FILE"] = str(_scratch / "token")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


import threading
from collections.abc import Callable

import pytest


@pytest.fixture(autouse=True)
def _no_restart(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """No test may send SIGTERM to its parent (`_stop_master`): the call is recorded instead, and the GPU counts as not seen."""
    import server
    restarts: list[str] = []
    monkeypatch.setattr(server, "_restart_requested", False)
    monkeypatch.setattr(server, "_gpu_seen_at_start", False)
    monkeypatch.setattr(server, "_stop_master", lambda: restarts.append("stop"))
    return restarts


@pytest.fixture
def instant_timers(monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    """Every idle timer fires at once; the returned function waits for those that were started."""
    real_timer = threading.Timer
    started: list[threading.Timer] = []

    def timer(interval: float, function: Callable[[], None]) -> threading.Timer:
        made = real_timer(0, function)
        started.append(made)
        return made

    import server
    monkeypatch.setattr(server.threading, "Timer", timer)

    def fired() -> None:
        for made in started:
            made.join(5)
    return fired
