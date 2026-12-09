"""A local selector, for the tests that exercise the daemon with a pool that carries the statistics and
no cloud.

The daemon has no selection of its own: the cloud selects, and this repository ships without the
candidate table and the ranking. A `Service` takes a `selector` for exactly this situation. Where the
optional package that provides one is installed, these tests run; elsewhere they skip, which is what
`pytest.importorskip` does here."""

from __future__ import annotations

import pytest

NOT_INSTALLED = "the optional selection package is not installed"


def local_selector():
    """The optional package's `select`, or skip the calling test."""
    planner = pytest.importorskip("orchelio_planner", reason=NOT_INSTALLED)
    return planner.select


def local_gains():
    """The optional package's `gains_for_missing`, or skip the calling test."""
    planner = pytest.importorskip("orchelio_planner", reason=NOT_INSTALLED)
    return planner.gains_for_missing
