"""Shared pytest configuration for the skymap validation suite.

Astropy is used only as an *independent reference*. It must run fully offline:

* no IERS-A / leap-second downloads (``auto_download = False``,
  ``allow_internet = False``),
* no "table too old" checks (``auto_max_age = None``),
* Earth orientation (UT1-UTC, polar motion) is taken from the IERS-B table
  bundled with astropy, which is installed as the global
  ``earth_orientation_table`` so every astropy transform in the tests uses the
  same EOP values that the tests feed into ``skymap.frames.compute_frame``.

All test epochs are chosen inside the bundled IERS-B range (1962 .. 2026-09).
"""

from __future__ import annotations

import pytest

try:  # astropy is a dev dependency; tests that need it importorskip it.
    from astropy.utils import data as _astropy_data
    from astropy.utils import iers as _iers
except ImportError:  # pragma: no cover - only without the dev group
    _iers = None
else:
    _astropy_data.conf.allow_internet = False
    _iers.conf.auto_download = False
    _iers.conf.auto_max_age = None
    _iers.conf.iers_degraded_accuracy = "warn"
    # Install the bundled IERS-B table globally (ScienceState.set without a
    # ``with`` block keeps the value for the whole session).
    _iers.earth_orientation_table.set(_iers.IERS_B.open())


@pytest.fixture(scope="session")
def iers_b():
    """The bundled IERS-B table that astropy is using for all transforms."""
    if _iers is None:
        pytest.skip("astropy not installed")
    table = _iers.earth_orientation_table.get()
    assert isinstance(table, _iers.IERS_B), type(table)
    return table
