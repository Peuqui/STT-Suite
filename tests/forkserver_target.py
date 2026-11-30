"""What the tests run in a child process started through the forkserver: tiny, no GPU, no model.

A module of its own (not the test files): the child imports the target by name, and a test module imports `server`."""
import os
import sys
from typing import Any


def answer(results: Any, value: str) -> None:
    """Report who answers and what the child process has imported."""
    results.put({"pid": os.getpid(), "value": value, "workers_preloaded": "workers" in sys.modules,
                 "server_imported": "server" in sys.modules})


def wait_for_stop(ready: Any, stop: Any) -> None:
    ready.set()
    stop.wait(30)
