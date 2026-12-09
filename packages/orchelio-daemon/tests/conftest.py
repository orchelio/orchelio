"""Make the compatibility shim (tests/answer_extraction.py) importable by
`test_answer_extraction_ported.py`, and keep the tests away from a daemon that may be running on this
machine."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture(autouse=True)
def _no_live_daemon(monkeypatch):
    """`status_report` probes 127.0.0.1:<port>; with the default 8765 a developer's running daemon would
    answer and leak its counters / breaker state into the tests. Nothing listens on port 1."""
    from orchelio_daemon import settings as settings_mod

    original_init = settings_mod.Settings.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if "port" not in kwargs:
            self.port = 1

    monkeypatch.setattr(settings_mod.Settings, "__init__", init)
