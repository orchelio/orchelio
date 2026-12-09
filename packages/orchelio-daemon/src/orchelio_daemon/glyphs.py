"""One glyph per outcome, so a terminal says at a glance whether a command worked.

Without them the commands say what they have done in correct English and nothing stands out, so a
success and a warning look alike.

    OK    ✅  it is done
    WARN  ⚠️   it is done, but something still needs doing (restart the daemon, unset a variable)
    BAD   ❌  it did not work (the command's exit code is non-zero as well)

The glyph is plain text, not a colour escape, so it survives a pipe, a log file and a redirect;
only colour is dropped when the output is not a terminal (cli.py). Reports — `status`, `stats`,
`explain` — carry no glyph on their body, because a report is not the outcome of an action; only
their warning lines do. WARN keeps a trailing space of its own because many terminals render ⚠️
one column wide while ✅ and ❌ are two.
"""

from __future__ import annotations

OK = "✅"
WARN = "⚠️ "
BAD = "❌"
