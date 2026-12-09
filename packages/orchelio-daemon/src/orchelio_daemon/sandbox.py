"""Run visible tests against generated code in an isolated subprocess.

The user supplies `tests` (Python statements, typically `assert f(...) == ...`); the executor appends them
to the extracted code and runs the whole thing in a fresh interpreter with:
  - a wall-clock timeout (default 10 s) — infinite loops end as a failure, not a hang
  - an output cap — runaway prints do not fill memory
  - an empty temporary working directory — the code cannot see the user's files by relative path
  - a minimal environment and `-I` (isolated mode: no site-packages from the user's env, no PYTHON* vars)
  - no network where the platform supports it cheaply (best effort: `unshare -n` on Linux when available)
This is process isolation, not a security boundary against hostile code. Users run their own tests on
their own machine; the goal is to stop accidents (loops, file writes, giant output), and to make the
"did the tests pass" signal exactly what the measured cascade used (the visible tests only).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass

DEFAULT_TIMEOUT_S = 10.0
MAX_OUTPUT_BYTES = 64 * 1024


@dataclass
class TestResult:
    passed: bool
    n_tests: int
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool = False

    @property
    def summary(self) -> str:
        if self.timed_out:
            return f"timed out ({self.n_tests} tests)"
        return f"{'passed' if self.passed else 'failed'} ({self.n_tests} tests, rc={self.returncode})"


def _program(code: str, tests: list[str]) -> str:
    lines = [code.rstrip(), "", "# --- visible tests ---"]
    lines += [t.strip() for t in tests if t.strip()]
    lines.append("print('__ROUTER_VISIBLE_TESTS_OK__')")
    return "\n".join(lines) + "\n"


def _network_isolation_prefix() -> list[str]:
    """`unshare -n` drops network for the child on Linux when available and permitted. Best effort."""
    if sys.platform.startswith("linux") and shutil.which("unshare"):
        try:
            r = subprocess.run(["unshare", "-n", "true"], capture_output=True, timeout=2)
            if r.returncode == 0:
                return ["unshare", "-n"]
        except (OSError, subprocess.TimeoutExpired):
            pass
    return []


def run_tests(code: str, tests: list[str], *, timeout_s: float = DEFAULT_TIMEOUT_S,
              python: str | None = None) -> TestResult:
    """Execute `code` + `tests` in an isolated interpreter. `passed` is True only if every assert ran
    without raising and the sentinel line was printed."""
    if not tests:
        return TestResult(passed=False, n_tests=0, returncode=None, stdout="", stderr="no tests given")
    program = _program(code, tests)
    with tempfile.TemporaryDirectory(prefix="router-sandbox-") as d:
        path = os.path.join(d, "candidate.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(program)
        cmd = _network_isolation_prefix() + [python or sys.executable, "-I", "-B", path]
        env = {"PATH": os.environ.get("PATH", ""), "LANG": "C.UTF-8", "PYTHONIOENCODING": "utf-8"}
        try:
            r = subprocess.run(cmd, cwd=d, env=env, capture_output=True, timeout=timeout_s,
                               stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired as e:
            out = (e.stdout or b"")[:MAX_OUTPUT_BYTES].decode("utf-8", "replace")
            err = (e.stderr or b"")[:MAX_OUTPUT_BYTES].decode("utf-8", "replace")
            return TestResult(passed=False, n_tests=len(tests), returncode=None, stdout=out, stderr=err,
                              timed_out=True)
        except OSError as e:
            return TestResult(passed=False, n_tests=len(tests), returncode=None, stdout="", stderr=str(e))
    # the sentinel is the LAST line the program prints, so look for it in the full output before capping
    passed = r.returncode == 0 and b"__ROUTER_VISIBLE_TESTS_OK__" in r.stdout[-256:]
    out = r.stdout[:MAX_OUTPUT_BYTES].decode("utf-8", "replace")
    err = r.stderr[:MAX_OUTPUT_BYTES].decode("utf-8", "replace")
    return TestResult(passed=passed, n_tests=len(tests), returncode=r.returncode, stdout=out, stderr=err)
