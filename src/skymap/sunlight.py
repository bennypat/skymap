"""Which orbital altitudes above an observer are sunlit, and when.

An object counts as sunlit when it can see the centre of the Sun past the solid
Earth.  For the (effectively parallel) rays from the Sun's centre the shadow of
the WGS84 ellipsoid is a cylinder.  Stretching the polar axis by ``1 / (1 - f)``
turns the ellipsoid into a sphere of radius ``a`` and that cylinder into a
circular one, so every test below is a quadratic in the stretched space.

Earth together with its shadow is a convex body, so a line of sight that starts
in shadow leaves it exactly once.  Each direction in the sky therefore has one
*exit altitude*: everything along it above that altitude is sunlit, everything
below is not.

Ignored: the penumbra (the Sun's 0.53 deg disc blurs the edge by +/-0.27 deg of
Sun depression) and refraction or absorption by the atmosphere.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import erfa
import numpy as np
from numpy.typing import ArrayLike, NDArray

from skymap.frames import (
    Frame,
    _enu_rotation,
    _finite,
    _format_utc,
    _quiet_erfa,
    _scalar,
    _spherical,
    _wrap180,
    compute_frame,
)

__all__ = [
    "REGIMES",
    "Night",
    "Regime",
    "compute_night",
    "geo_belt",
    "shadow_exit_altitude",
    "sun_direction",
    "sun_enu",
]

WGS84_A_KM = 6378.137
WGS84_F = 1.0 / 298.257223563
GEO_RADIUS_KM = 42164.17
GEO_ALTITUDE_KM = 35786.0

ALTITUDE_MIN_KM = 100.0
ALTITUDE_MAX_KM = 400_000.0
MIN_EL_MAX_DEG = 80.0

# Sun-centre elevation at sunrise/sunset: refraction plus the solar radius.
HORIZON_DEG = -0.833
TWILIGHTS = (("sun", HORIZON_DEG), ("civil", -6.0), ("nautical", -12.0), ("astronomical", -18.0))

_AU_LIGHT_DAYS = 499.004783836 / 86400.0
_PAD = timedelta(minutes=45)  # daylight shown either side of the night
_SEARCH_STEP_S = 300.0
_TIMELINE_STEPS = 360


@dataclass(frozen=True)
class Regime:
    """An altitude to track: a full shell, or the geostationary belt."""

    key: str
    name: str
    altitude_km: float
    note: str = ""
    kind: str = "shell"  # 'shell' | 'belt'

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "name": self.name,
            "altitude_km": self.altitude_km,
            "note": self.note,
            "kind": self.kind,
        }


REGIMES: tuple[Regime, ...] = (
    Regime("leo400", "LEO", 400.0, "ISS"),
    Regime("leo550", "LEO", 550.0),
    Regime("leo800", "LEO", 800.0, "Sun-sync"),
    Regime("leo1200", "LEO", 1200.0, "OneWeb"),
    Regime("leo2000", "LEO", 2000.0, "LEO limit"),
    Regime("meo", "MEO", 20200.0, "GPS"),
    Regime("geo", "GEO", GEO_ALTITUDE_KM, "belt", kind="belt"),
)


@dataclass(frozen=True, eq=False)
class Night:
    """One night (or, near the poles, one 24 h Sun cycle) at a site.

    ``lit[i, j]`` is the sunlit fraction of the sky above ``min_el_deg`` at the
    altitude of ``regimes[i]`` and time ``start_utc + j * step_s``.  For the
    geostationary belt it is the fraction of the visible belt, NaN if no part
    of the belt is above ``min_el_deg``.
    """

    kind: str  # 'night' | 'polar_day' | 'polar_night' | 'cycle'
    start_utc: datetime
    end_utc: datetime
    valid_from_utc: datetime  # compute_night returns this same night for any
    valid_to_utc: datetime  # time in [valid_from_utc, valid_to_utc)
    midnight_utc: datetime
    events: dict[str, datetime | None]
    step_s: float
    min_el_deg: float
    sun_el_deg: np.ndarray
    zenith_exit_km: np.ndarray
    regimes: tuple[Regime, ...]
    lit: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready dict (built-in types only), as served by /api/night."""
        return {
            "kind": self.kind,
            "start_utc": _format_utc(self.start_utc),
            "end_utc": _format_utc(self.end_utc),
            "valid_from_utc": _format_utc(self.valid_from_utc),
            "valid_to_utc": _format_utc(self.valid_to_utc),
            "midnight_utc": _format_utc(self.midnight_utc),
            "events": {k: v and _format_utc(v) for k, v in self.events.items()},
            "step_s": self.step_s,
            "min_el_deg": self.min_el_deg,
            "sun_el_deg": np.round(self.sun_el_deg, 3).tolist(),
            "zenith_exit_km": _json_list(self.zenith_exit_km, 1),
            "regimes": [
                {**r.to_dict(), "lit": _json_list(row, 4)}
                for r, row in zip(self.regimes, self.lit, strict=True)
            ],
        }


# --------------------------------------------------------------------------- #
# Sun


def sun_direction(jd1: ArrayLike, jd2: ArrayLike = 0.0) -> NDArray[np.float64]:
    """Apparent geocentric direction of the Sun (GCRS unit vectors, (..., 3)).

    ``jd1 + jd2`` is the TT Julian date.  Aberration is included, because it is
    the apparent direction that the sunlight arrives from.
    """
    with _quiet_erfa():
        earth_helio, earth_bary = erfa.epv00(jd1, jd2)
    to_sun = -earth_helio["p"]
    distance = np.linalg.norm(to_sun, axis=-1)
    velocity = earth_bary["v"] * _AU_LIGHT_DAYS  # AU/day -> units of c
    lorentz = np.sqrt(1.0 - np.sum(velocity**2, axis=-1))
    return erfa.ab(to_sun / distance[..., None], velocity, distance, lorentz)


def sun_enu(frame: Frame) -> NDArray[np.float64]:
    """Unit vector to the Sun in the observer's East/North/Up axes."""
    return frame.matrix @ sun_direction(frame.jd_tt)


# --------------------------------------------------------------------------- #
# Earth's shadow


def shadow_exit_altitude(
    direction_enu: ArrayLike, sun: ArrayLike, lat_deg: float
) -> np.float64 | NDArray[np.float64]:
    """Altitude (km) above which objects along each line of sight are sunlit.

    ``direction_enu`` (D, 3) and ``sun`` (T, 3) are ENU unit vectors at a
    sea-level observer; the result has shape (T, D), with the axis dropped for
    an input of shape (3,).  It is 0 where the whole line of sight is sunlit
    and infinite straight down the shadow's axis.
    """
    d_in, s_in = np.asarray(direction_enu, dtype=float), np.asarray(sun, dtype=float)
    basis = _enu_rotation(math.radians(lat_deg), 0.0)
    d = np.atleast_2d(d_in) @ basis
    o = _observer(lat_deg)
    s_str = _stretch_sun(np.atleast_2d(s_in) @ basis)
    o_str, d_str = _stretch(o), _stretch(d)

    # |perpendicular part of (o + t d)|^2 = a^2, with |o| = a in stretched space.
    os = (s_str @ o_str)[:, None]
    ds = s_str @ d_str.T
    qa = np.maximum(np.sum(d_str**2, axis=-1) - ds**2, 0.0)
    qb = d_str @ o_str - os * ds
    root = np.sqrt(qb**2 + qa * os**2)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(qb > 0.0, os**2 / (qb + root), (root - qb) / qa)
        t = np.where(np.isnan(t), np.inf, t)
        in_shadow_before = os + t * ds < 0.0
        exit_km = np.where(
            np.isinf(t), np.inf, _altitude_along_ray(o, d, np.where(np.isinf(t), 0.0, t))
        )
    out = np.where(in_shadow_before, np.maximum(exit_km, 0.0), 0.0)
    if d_in.ndim == 1:
        out = out[:, 0]
    return _scalar(out[0] if s_in.ndim == 1 else out)


def geo_belt(
    lat_deg: float, delta_lon_deg: ArrayLike, sun: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Geostationary satellites seen from ``lat_deg``.

    ``delta_lon_deg`` (N,) is satellite minus observer longitude, east
    positive; ``sun`` is (T, 3) or (3,) in ENU.  Returns ENU unit vectors to
    the satellites (N, 3) and whether each is sunlit, (T, N) or (N,).
    """
    basis = _enu_rotation(math.radians(lat_deg), 0.0)
    dlon = np.radians(np.asarray(delta_lon_deg, dtype=float))
    p = GEO_RADIUS_KM * np.stack((np.cos(dlon), np.sin(dlon), 0.0 * dlon), axis=-1)
    los = (p - _observer(lat_deg)) @ basis.T
    los /= np.linalg.norm(los, axis=-1, keepdims=True)

    s_str = _stretch_sun(np.asarray(sun, dtype=float) @ basis)
    p_str = _stretch(p)
    along = s_str @ p_str.T
    lit = (along >= 0.0) | (np.sum(p_str**2, axis=-1) - along**2 >= WGS84_A_KM**2)
    return los, lit


# --------------------------------------------------------------------------- #
# a night at a site


def compute_night(
    time_utc: datetime,
    lat_deg: float,
    lon_deg: float,
    min_el_deg: float = 10.0,
    extra_altitude_km: float | None = None,
) -> Night:
    """Sunlit fraction of the sky per orbital regime through one night.

    The night is the one in progress at ``time_utc`` (including a margin of
    daylight either side) or else the next one.  Where the Sun does not both set
    and rise, the 24 h centred on the nearest solar midnight are used instead.

    Raises:
        ValueError: for the reasons :func:`compute_frame` does, ``min_el_deg``
            outside [0, 80], or ``extra_altitude_km`` outside [100, 400000].
    """
    frame = compute_frame(time_utc, lat_deg, lon_deg)
    t0, lat = frame.time_utc, frame.lat_deg
    min_el = _finite("min_el", min_el_deg)
    if not 0.0 <= min_el <= MIN_EL_MAX_DEG:
        raise ValueError(
            f"min_el must be within [0, {MIN_EL_MAX_DEG:g}] degrees, got {min_el:g}"
        )
    regimes = _with_extra(extra_altitude_km)

    # Two days ahead always reaches the end of the next night, if there is one.
    search = np.arange(-25 * 3600.0, 49 * 3600.0 + 1.0, _SEARCH_STEP_S)
    el = _elevation(_sun_series(frame, search))

    sets, rises = _crossings(search, el, HORIZON_DEG)
    pad = _PAD.total_seconds()
    nights = [(s, r) for s in sets for r in rises[rises > s][:1] if r - s < 86400.0]
    current = next(((s, r) for s, r in nights if r + pad > 0.0), None)
    # A gap of more than a day before the next sunset is polar day or night.
    if current is not None and current[0] <= 86400.0:
        kind = "night"
        start, end = current[0] - pad, current[1] + pad
        earlier = rises[rises < current[0]]
        valid = (
            max(float(earlier[-1]) + pad, current[0] - 86400.0) if earlier.size else start,
            end,
        )
        midnight = _solar_midnight(frame, near_s=(current[0] + current[1]) / 2.0)
    else:
        midnight = _solar_midnight(frame, near_s=0.0)
        start, end = midnight - 43200.0, midnight + 43200.0
        valid = (start, end)
        shown = el[(search >= start) & (search <= end)]
        kind = (
            "polar_day"
            if shown.min() > HORIZON_DEG
            else "polar_night"
            if shown.max() < HORIZON_DEG
            else "cycle"
        )

    offsets = np.linspace(start, end, _TIMELINE_STEPS + 1)
    sun = _sun_series(frame, offsets)
    exit_km = shadow_exit_altitude(_sky_directions(min_el), sun, lat)
    lit = np.empty((len(regimes), offsets.size))
    for i, regime in enumerate(regimes):
        if regime.kind == "belt":
            los, belt_lit = geo_belt(lat, np.arange(-82.0, 82.01, 0.25), sun)
            seen = _elevation(los) >= min_el
            lit[i] = belt_lit[:, seen].mean(axis=1) if seen.any() else np.nan
        else:
            lit[i] = (exit_km < regime.altitude_km).mean(axis=1)

    def at(seconds: float) -> datetime:
        return t0 + timedelta(seconds=float(seconds))

    events: dict[str, datetime | None] = {}
    for name, threshold in TWILIGHTS:
        down, up = _crossings(search, el, threshold)
        down = down[(down >= start) & (down <= midnight)]
        up = up[(up > midnight) & (up <= end)]
        dusk, dawn = ("sunset", "sunrise") if name == "sun" else (f"{name}_dusk", f"{name}_dawn")
        events[dusk] = at(down[-1]) if down.size else None
        events[dawn] = at(up[0]) if up.size else None

    return Night(
        kind=kind,
        start_utc=at(start),
        end_utc=at(end),
        valid_from_utc=at(valid[0]),
        valid_to_utc=at(valid[1]),
        midnight_utc=at(midnight),
        events=events,
        step_s=(end - start) / _TIMELINE_STEPS,
        min_el_deg=min_el,
        sun_el_deg=_elevation(sun),
        zenith_exit_km=np.asarray(shadow_exit_altitude([0.0, 0.0, 1.0], sun, lat)),
        regimes=regimes,
        lit=lit,
    )


# --------------------------------------------------------------------------- #
# helpers


def _observer(lat_deg: float) -> NDArray[np.float64]:
    """Sea-level observer (km) in Earth-fixed axes turned to longitude 0."""
    phi = math.radians(lat_deg)
    e2 = WGS84_F * (2.0 - WGS84_F)
    nu = WGS84_A_KM / math.sqrt(1.0 - e2 * math.sin(phi) ** 2)
    return np.array([nu * math.cos(phi), 0.0, nu * (1.0 - e2) * math.sin(phi)])


def _stretch(v: NDArray[np.float64]) -> NDArray[np.float64]:
    """Stretch the polar axis so that the ellipsoid becomes a sphere."""
    return v * np.array([1.0, 1.0, 1.0 / (1.0 - WGS84_F)])


def _stretch_sun(s: NDArray[np.float64]) -> NDArray[np.float64]:
    s = _stretch(s)
    return s / np.linalg.norm(s, axis=-1, keepdims=True)


def _altitude_along_ray(
    o: NDArray[np.float64], d: NDArray[np.float64], t: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Height above the ellipsoid of ``o + t d``, for ``d`` (D, 3) and ``t`` (T, D).

    Measured along the geocentric radius, which is within 40 m of the geodetic
    height at any altitude.
    """
    r2 = o @ o + 2.0 * t * (d @ o) + t**2 * np.sum(d**2, axis=-1)
    sin2 = (o[2] + t * d[:, 2]) ** 2 / r2
    b = WGS84_A_KM * (1.0 - WGS84_F)
    surface = b / np.sqrt(1.0 - (1.0 - (b / WGS84_A_KM) ** 2) * (1.0 - sin2))
    return np.sqrt(r2) - surface


def _elevation(enu: NDArray[np.float64]) -> NDArray[np.float64]:
    return _spherical(enu[..., 1], enu[..., 0], enu[..., 2])[1]


def _sun_series(frame: Frame, offsets_s: NDArray[np.float64]) -> NDArray[np.float64]:
    """ENU Sun vectors (T, 3) at ``frame`` time plus each offset in seconds."""
    days = offsets_s / 86400.0
    c2t = erfa.c2t06a(frame.jd_tt, days, frame.jd_ut1, days, 0.0, 0.0)
    rotation = _enu_rotation(math.radians(frame.lat_deg), math.radians(frame.lon_deg))
    return np.einsum("ij,tjk,tk->ti", rotation, c2t, sun_direction(frame.jd_tt, days))


def _sky_directions(min_el_deg: float) -> NDArray[np.float64]:
    """ENU directions covering the sky above ``min_el_deg``, equal solid angles."""
    n_az, n_el = 72, 24
    az = (np.arange(n_az) + 0.5) * 2.0 * np.pi / n_az
    low = math.sin(math.radians(min_el_deg))
    up = low + (np.arange(n_el) + 0.5) / n_el * (1.0 - low)
    az, up = (g.ravel() for g in np.meshgrid(az, up))
    flat = np.sqrt(1.0 - up**2)
    return np.stack((flat * np.sin(az), flat * np.cos(az), up), axis=-1)


def _crossings(
    t: NDArray[np.float64], y: NDArray[np.float64], level: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Times at which ``y`` falls below and rises above ``level``."""
    above = y >= level
    i = np.flatnonzero(above[1:] != above[:-1])
    when = t[i] + (level - y[i]) / (y[i + 1] - y[i]) * (t[i + 1] - t[i])
    return when[above[i]], when[~above[i]]


def _solar_midnight(frame: Frame, near_s: float) -> float:
    """Offset (s) from ``frame`` time of the solar midnight nearest ``near_s``.

    Found from the Sun's hour angle, which is defined even at the poles, where
    its elevation has no daily minimum.
    """
    phi = math.radians(frame.lat_deg)
    t = near_s
    for _ in range(3):
        e, n, u = _sun_series(frame, np.array([t]))[0]
        hour_angle = math.degrees(math.atan2(-e, u * math.cos(phi) - n * math.sin(phi)))
        t -= float(_wrap180(hour_angle - 180.0)) * 240.0  # 240 s per degree
    return t


def _with_extra(altitude_km: float | None) -> tuple[Regime, ...]:
    if altitude_km is None:
        return REGIMES
    altitude = _finite("alt", altitude_km)
    if not ALTITUDE_MIN_KM <= altitude <= ALTITUDE_MAX_KM:
        raise ValueError(
            f"alt must be within [{ALTITUDE_MIN_KM:g}, {ALTITUDE_MAX_KM:g}] km, "
            f"got {altitude:g}"
        )
    extra = Regime("custom", "Custom", altitude)
    return tuple(sorted((*REGIMES, extra), key=lambda r: r.altitude_km))


def _json_list(values: NDArray[np.float64], decimals: int) -> list[float | None]:
    """Rounded floats, with ``None`` for non-finite values."""
    return [round(v, decimals) if math.isfinite(v) else None for v in values.tolist()]
