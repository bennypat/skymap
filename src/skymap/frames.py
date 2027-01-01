"""ICRS -> local horizon (East, North, Up) rotation for a ground observer.

The transform is the pure rotation

    M = R_enu(lat, lon) @ C2T(TT, UT1, xp, yp)

where ``C2T`` is :func:`erfa.c2t06a` (frame bias, IAU 2006 precession,
IAU 2000A nutation, Earth rotation angle, polar motion; GCRS -> ITRS) and the
rows of ``R_enu`` are the observer's East, North and Up unit vectors in ITRS
for geodetic latitude ``lat`` and east longitude ``lon``.  For an ICRS unit
vector ``v``, ``[e, n, u] = M @ v``, azimuth is ``atan2(e, n)`` (0 = North,
90 = East) and elevation is ``asin(u)``.

Aberration, light deflection and refraction are deliberately excluded: this
describes a coordinate grid, not apparent stellar positions.
"""

from __future__ import annotations

import math
import re
import threading
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import erfa
import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "Frame",
    "azel_to_icrs",
    "compute_frame",
    "icrs_to_azel",
    "parse_time",
    "radec_to_vec",
    "vec_to_radec",
]

# Angle(s) in degrees: a NumPy scalar for scalar input, else an array.
type Angle = np.float64 | NDArray[np.float64]

YEAR_MIN = 1600
YEAR_MAX = 2500

_ARCSEC_TO_RAD = math.pi / (180.0 * 3600.0)

# ``warnings.catch_warnings`` mutates process-global state, so serialise the
# ERFA calls that may warn; otherwise concurrent server threads could restore
# each other's filters and leave the suppression installed globally.
_ERFA_LOCK = threading.Lock()

# 'HH:MM:60' or basic 'HHMM60' (optionally fractional) after the date part.
_LEAP_SECOND_RE = re.compile(r"[T ]\d{2}:?\d{2}:?60(?![0-9])")


@contextmanager
def _quiet_erfa() -> Iterator[None]:
    """Locally suppress ERFA's warnings about distant dates (thread-safe).

    These are 'dubious year' (leap seconds) and '1900-2100 AD' (ephemeris).
    """
    with _ERFA_LOCK, warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=r".*(dubious year|1900-2100)", category=erfa.ErfaWarning
        )
        yield


@dataclass(frozen=True, eq=False)
class Frame:
    """Observer frame at one instant: ICRS -> ENU rotation plus time metadata.

    ``matrix`` is a read-only (3, 3) array whose rows are the observer's East,
    North and Up axes expressed in ICRS.  All angles are in degrees.
    """

    time_utc: datetime
    lat_deg: float
    lon_deg: float
    matrix: np.ndarray
    jd_utc: float
    jd_tt: float
    jd_ut1: float
    tai_utc_s: float
    dut1_s: float
    era_deg: float
    gmst_deg: float
    gast_deg: float
    lmst_deg: float
    last_deg: float

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready dict (built-in types only), as served by /api/frame."""
        return {
            "time_utc": _format_utc(self.time_utc),
            "lat_deg": self.lat_deg,
            "lon_deg": self.lon_deg,
            "matrix": self.matrix.tolist(),
            "jd_utc": self.jd_utc,
            "jd_tt": self.jd_tt,
            "jd_ut1": self.jd_ut1,
            "tai_utc_s": self.tai_utc_s,
            "dut1_s": self.dut1_s,
            "era_deg": self.era_deg,
            "gmst_deg": self.gmst_deg,
            "gast_deg": self.gast_deg,
            "lmst_deg": self.lmst_deg,
            "last_deg": self.last_deg,
        }


def compute_frame(
    time_utc: datetime,
    lat_deg: float,
    lon_deg: float,
    dut1_s: float = 0.0,
    xp_arcsec: float = 0.0,
    yp_arcsec: float = 0.0,
) -> Frame:
    """Compute the ICRS -> ENU rotation for an observer at ``time_utc``.

    Naive datetimes are taken as UTC; aware ones are converted to UTC.
    ``lat_deg`` is geodetic latitude, ``lon_deg`` east longitude (wrapped to
    [-180, 180)), ``dut1_s`` is UT1 - UTC in seconds and ``xp_arcsec``,
    ``yp_arcsec`` are the polar-motion coordinates.

    Raises:
        ValueError: latitude outside [-90, 90], a non-finite number, or a UTC
            year outside 1600..2500.
        TypeError: ``time_utc`` is not a :class:`~datetime.datetime`.
    """
    t = _as_utc(time_utc)
    lat = _finite("latitude", lat_deg)
    lon = _finite("longitude", lon_deg)
    dut1 = _finite("dut1", dut1_s)
    xp = _finite("xp", xp_arcsec) * _ARCSEC_TO_RAD
    yp = _finite("yp", yp_arcsec) * _ARCSEC_TO_RAD
    if not -90.0 <= lat <= 90.0:
        raise ValueError(f"latitude must be within [-90, 90] degrees, got {lat:g}")
    if not YEAR_MIN <= t.year <= YEAR_MAX:
        raise ValueError(
            f"year {t.year} is outside the supported range {YEAR_MIN}..{YEAR_MAX}"
        )
    lon = float(_wrap180(lon))

    sec = t.second + t.microsecond * 1e-6
    day_fraction = (t.hour * 3600 + t.minute * 60 + sec) / 86400.0
    with _quiet_erfa():
        utc1, utc2 = erfa.dtf2d("UTC", t.year, t.month, t.day, t.hour, t.minute, sec)
        tt1, tt2 = erfa.taitt(*erfa.utctai(utc1, utc2))
        ut1, ut2 = erfa.utcut1(utc1, utc2, dut1)
        tai_utc = erfa.dat(t.year, t.month, t.day, day_fraction)

    c2t = erfa.c2t06a(tt1, tt2, ut1, ut2, xp, yp)
    matrix = _enu_rotation(math.radians(lat), math.radians(lon)) @ c2t
    matrix.setflags(write=False)

    era = _rad_to_wrapped_deg(erfa.era00(ut1, ut2))
    gmst = _rad_to_wrapped_deg(erfa.gmst06(ut1, ut2, tt1, tt2))
    gast = _rad_to_wrapped_deg(erfa.gst06a(ut1, ut2, tt1, tt2))

    return Frame(
        time_utc=t,
        lat_deg=lat,
        lon_deg=lon,
        matrix=matrix,
        jd_utc=float(utc1 + utc2),
        jd_tt=float(tt1 + tt2),
        jd_ut1=float(ut1 + ut2),
        tai_utc_s=float(tai_utc),
        dut1_s=dut1,
        era_deg=era,
        gmst_deg=gmst,
        gast_deg=gast,
        lmst_deg=float(_wrap360(gmst + lon)),
        last_deg=float(_wrap360(gast + lon)),
    )


def parse_time(text: str) -> datetime:
    """Parse an ISO 8601 timestamp or ``'now'`` into an aware UTC datetime.

    Accepts e.g. ``'2026-10-20T17:07:00Z'``, UTC offsets, fractional seconds
    and naive strings (taken as UTC).  Leap-second instants (``:60``) cannot be
    represented by :class:`~datetime.datetime` and are rejected.

    Raises:
        ValueError: if ``text`` is not a valid timestamp.
    """
    if not isinstance(text, str):
        raise ValueError(f"time must be a string, got {type(text).__name__}")
    s = text.strip()
    if s.lower() == "now":
        return datetime.now(timezone.utc)
    if not s:
        raise ValueError("time must not be empty")
    s = s.upper()  # RFC 3339 permits lower-case 't' and 'z'
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        if _LEAP_SECOND_RE.search(s):
            raise ValueError(
                f"leap-second time {text!r} is not supported (second = 60); "
                "use 23:59:59.999 or 00:00:00 of the following day"
            ) from None
        raise ValueError(f"invalid ISO 8601 time: {text!r}") from None
    return _as_utc(dt)


def radec_to_vec(ra_deg: ArrayLike, dec_deg: ArrayLike) -> NDArray[np.float64]:
    """Unit vectors for RA/Dec in degrees; shape ``broadcast(ra, dec).shape + (3,)``."""
    ra, dec = np.broadcast_arrays(
        np.radians(np.asarray(ra_deg, dtype=float)),
        np.radians(np.asarray(dec_deg, dtype=float)),
    )
    cos_dec = np.cos(dec)
    return np.stack((cos_dec * np.cos(ra), cos_dec * np.sin(ra), np.sin(dec)), axis=-1)


def vec_to_radec(vec: ArrayLike) -> tuple[Angle, Angle]:
    """RA in [0, 360) and Dec in [-90, 90] (degrees) of vectors with shape (..., 3).

    The vectors need not be normalised.
    """
    v = np.asarray(vec, dtype=float)
    if v.shape[-1:] != (3,):
        raise ValueError(f"expected vectors of shape (..., 3), got {v.shape}")
    ra, dec = _spherical(v[..., 0], v[..., 1], v[..., 2])
    return _scalar(ra), _scalar(dec)


def icrs_to_azel(
    ra_deg: ArrayLike, dec_deg: ArrayLike, frame: Frame
) -> tuple[Angle, Angle]:
    """Azimuth in [0, 360) (N = 0, E = 90) and elevation (degrees) of ICRS RA/Dec."""
    enu = radec_to_vec(ra_deg, dec_deg) @ frame.matrix.T
    az, el = _spherical(enu[..., 1], enu[..., 0], enu[..., 2])
    return _scalar(az), _scalar(el)


def azel_to_icrs(
    az_deg: ArrayLike, el_deg: ArrayLike, frame: Frame
) -> tuple[Angle, Angle]:
    """ICRS RA in [0, 360) and Dec (degrees) of local azimuth/elevation."""
    az, el = np.broadcast_arrays(
        np.radians(np.asarray(az_deg, dtype=float)),
        np.radians(np.asarray(el_deg, dtype=float)),
    )
    cos_el = np.cos(el)
    enu = np.stack((cos_el * np.sin(az), cos_el * np.cos(az), np.sin(el)), axis=-1)
    return vec_to_radec(enu @ frame.matrix)  # M is orthogonal: M^-1 = M^T


# --------------------------------------------------------------------------- #
# helpers


def _enu_rotation(lat_rad: float, lon_rad: float) -> NDArray[np.float64]:
    """ITRS -> local ENU rotation; rows are the E, N, U unit vectors in ITRS."""
    sp, cp = math.sin(lat_rad), math.cos(lat_rad)
    sl, cl = math.sin(lon_rad), math.cos(lon_rad)
    return np.array(
        [
            [-sl, cl, 0.0],
            [-sp * cl, -sp * sl, cp],
            [cp * cl, cp * sl, sp],
        ]
    )


def _spherical(
    x: NDArray[np.float64], y: NDArray[np.float64], z: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Longitude in [0, 360) and latitude (degrees) of Cartesian components.

    Latitude uses ``atan2(z, hypot(x, y))``: equal to ``asin(z / r)`` but well
    conditioned near the poles and never outside its domain.
    """
    lon = _wrap360(np.degrees(np.arctan2(y, x)))
    lat = np.degrees(np.arctan2(z, np.hypot(x, y)))
    return lon, lat


def _wrap360(deg: ArrayLike) -> NDArray[np.float64]:
    """Wrap degrees to [0, 360)."""
    w = np.mod(deg, 360.0)
    # np.mod rounds tiny negative inputs up to exactly 360.0.
    return np.where(w >= 360.0, w - 360.0, w)


def _wrap180(deg: ArrayLike) -> NDArray[np.float64]:
    """Wrap degrees to [-180, 180), returning in-range values unchanged."""
    x = np.asarray(deg, dtype=float)
    in_range = (x >= -180.0) & (x < 180.0)
    return np.where(in_range, x, _wrap360(x + 180.0) - 180.0)


def _rad_to_wrapped_deg(rad: float) -> float:
    return float(_wrap360(math.degrees(float(rad))))


def _scalar(a: NDArray[np.float64]) -> Angle:
    """Return 0-d arrays as NumPy scalars, other arrays unchanged."""
    return a[()] if a.ndim == 0 else a


def _finite(name: str, value: float) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a real number, got {value!r}") from None
    if not math.isfinite(x):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return x


def _as_utc(dt: datetime) -> datetime:
    """Treat naive datetimes as UTC; convert aware ones to UTC."""
    if not isinstance(dt, datetime):
        raise TypeError(f"expected a datetime, got {type(dt).__name__}")
    if dt.utcoffset() is None:
        return dt.replace(tzinfo=timezone.utc)
    try:
        return dt.astimezone(timezone.utc)
    except OverflowError:
        raise ValueError(f"time out of range: {dt.isoformat()}") from None


def _format_utc(dt: datetime) -> str:
    """Format as ``YYYY-MM-DDTHH:MM:SS.mmmZ`` (milliseconds truncated)."""
    naive = _as_utc(dt).replace(tzinfo=None)
    return naive.isoformat(timespec="milliseconds") + "Z"
