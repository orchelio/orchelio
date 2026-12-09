"""Python 3.10 compatibility (these packages must stay importable on Python 3.10).

`enum.StrEnum` exists from 3.11. On 3.10 we provide the same behaviour: members are `str`
instances and `str(member)` returns the value.
"""

from __future__ import annotations

import sys

if sys.version_info >= (3, 11):
    from enum import StrEnum
else:  # pragma: no cover (exercised only on 3.10)
    from enum import Enum

    class StrEnum(str, Enum):
        def __str__(self) -> str:
            return str(self.value)


__all__ = ["StrEnum"]
