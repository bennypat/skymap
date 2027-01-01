"""Validation of the Sun and Earth-shadow model (``skymap.sunlight``, ``shadow.js``).

References are independent of the implementation:

* the Sun comes from astropy;
* "is this point sunlit?" is decided by intersecting the point -> Sun line with
  the WGS84 ellipsoid in ordinary Earth-fixed coordinates (``occluded``), where
  the implementation solves for a shadow cylinder in a stretched space;
* geodetic positions and heights come from erfa/astropy.

The browser's copy of the geometry (``static/shadow.js``) is executed in V8 and
compared with the Python one.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pytest

erfa = pytest.importorskip("erfa")
pytest.importorskip("astropy")

import astropy.units as u  # noqa: E402
from astropy.coordinates import AltAz, EarthLocation, get_sun  # noqa: E402
from astropy.time import Time  # noqa: E402

from skymap import sunlight as sl  # noqa: E402
from skymap.frames import compute_frame  # noqa: E402

pytestmark = pytest.mark.usefixtures("iers_b")

UTC = dt.timezone.utc
ARCSEC = 1.0 / 3600.0
SHADOW_JS = Path(sl.__file__).parent / "static" / "shadow.js"

EPOCHS = [
    "2003-08-27T09:51:13",
    "2017-01-01T00:00:00",
    "2023-03-20T21:24:00",
    "2023-07-15T12:34:56",
    "2026-06-21T04:00:00",
]
SITES = [
    pytest.param(51.4769, -0.0005, id="greenwich"),
    pytest.param(40.015, -105.2705, id="boulder"),
    pytest.param(-33.8688, 151.2093, id="sydney"),
    pytest.param(0.0, 0.0, id="equator"),
    pytest.param(78.23, 15.65, id="svalbard"),
    pytest.param(-90.0, 0.0, id="south-pole"),
]


def utc(iso: str) -> dt.datetime:
    return dt.datetime.fromisoformat(iso).replace(tzinfo=UTC)


def altaz_vec(az_deg, el_deg) -> np.ndarray:
    az, el = np.broadcast_arrays(np.radians(az_deg), np.radians(el_deg))
    return np.stack((np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)), axis=-1)


def separation_deg(a, b) -> np.ndarray:
    return np.degrees(2 * np.arcsin(np.linalg.norm(np.asarray(a) - np.asarray(b), axis=-1) / 2))


def random_sky(rng, n: int, min_el: float = 0.0) -> np.ndarray:
    """Directions uniform in solid angle above ``min_el``."""
    up = rng.uniform(np.sin(np.radians(min_el)), 1.0, n)
    return altaz_vec(rng.uniform(0, 360, n), np.degrees(np.arcsin(up)))


# --------------------------------------------------------------------------
# independent reference geometry, Earth-fixed axes, km
# --------------------------------------------------------------------------
def site(lat: float, lon: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Observer position and ENU -> ECEF matrix (columns E, N, U)."""
    loc = EarthLocation.from_geodetic(lon * u.deg, lat * u.deg, 0 * u.m)
    o = u.Quantity(loc.to_geocentric()).to_value(u.km)
    phi, lam = np.radians([lat, lon])
    up = np.array([np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)])
    east = np.array([-np.sin(lam), np.cos(lam), 0.0])
    return o, np.column_stack((east, np.cross(up, east), up))


def height_km(p: np.ndarray) -> np.ndarray:
    """Geodetic height."""
    return erfa.gc2gd(erfa.WGS84, p * 1e3)[2] / 1e3


def occluded(p: np.ndarray, sun: np.ndarray) -> np.ndarray:
    """Does the half-line from ``p`` toward ``sun`` hit the WGS84 ellipsoid?"""
    a, b = 6378.137, 6378.137 * (1 - 1 / 298.257223563)
    w = 1 / np.array([a, a, b]) ** 2
    qa = np.sum(w * sun * sun, axis=-1)
    qb = np.sum(w * p * sun, axis=-1)
    qc = np.sum(w * p * p, axis=-1) - 1
    disc = qb**2 - qa * qc
    return (disc > 0) & (-qb + np.sqrt(np.maximum(disc, 0)) > 0)


def point_at_height(o: np.ndarray, d: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Point of geodetic height ``h`` on each upward line of sight ``o + t d``."""
    lo, hi = np.zeros(len(d)), h + 40000.0 + 6 * np.sqrt(6400.0 * h)
    for _ in range(70):
        mid = (lo + hi) / 2
        below = height_km(o + mid[:, None] * d) < h
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return o + lo[:, None] * d


# --------------------------------------------------------------------------
# Sun
# --------------------------------------------------------------------------
def test_sun_direction_matches_astropy():
    t = Time(EPOCHS, scale="utc")
    ref = get_sun(t).cartesian.xyz.to_value(u.AU).T
    ref /= np.linalg.norm(ref, axis=-1, keepdims=True)
    got = sl.sun_direction(t.tt.jd1, t.tt.jd2)
    # 5 mas; leaving out aberration would show up as 20 arcsec.
    assert separation_deg(got, ref).max() < 0.005 * ARCSEC


@pytest.mark.parametrize("lat,lon", SITES)
@pytest.mark.parametrize("iso", EPOCHS)
def test_sun_enu_matches_astropy_altaz(iso, lat, lon):
    t = Time(iso, scale="utc")
    loc = EarthLocation.from_geodetic(lon * u.deg, lat * u.deg, 0 * u.m)
    ref = get_sun(t).transform_to(AltAz(obstime=t, location=loc, pressure=0 * u.hPa))
    frame = compute_frame(utc(iso), lat, lon, dut1_s=float(t.delta_ut1_utc))
    got = sl.sun_enu(frame)
    # The Sun's 8.8 arcsec parallax is left out: every ray is taken as parallel.
    assert separation_deg(got, altaz_vec(ref.az.deg, ref.alt.deg)) < 10 * ARCSEC


# --------------------------------------------------------------------------
# shadow
# --------------------------------------------------------------------------
@pytest.mark.parametrize("lat", [-90.0, -33.9, 0.0, 28.0, 51.5, 78.0, 90.0])
@pytest.mark.parametrize("sun_el", [-1.0, -8.0, -18.0, -35.0, -60.0, -85.0])
def test_exit_altitude_is_where_the_shadow_ends(lat, sun_el):
    rng = np.random.default_rng(int(1000 + 10 * lat - sun_el))
    sun = altaz_vec(rng.uniform(0, 360), sun_el)
    dirs = random_sky(rng, 200, min_el=0.5)
    # Straight down the shadow the exit is absurdly far away; skip that spot.
    dirs = dirs[separation_deg(dirs, -sun) > 2.0]
    exit_km = sl.shadow_exit_altitude(dirs, sun, lat)
    assert np.all(exit_km > 0)

    o, basis = site(lat)
    d, s = dirs @ basis.T, basis @ sun
    # The edge is found to 100 m (0.01 % far out); the altitude formula itself
    # is allowed to be 40 m off.
    slack = np.maximum(0.1, 1e-4 * exit_km)
    assert occluded(point_at_height(o, d, np.maximum(exit_km - slack, 1e-3)), s).all()
    assert not occluded(point_at_height(o, d, exit_km + slack), s).any()


def test_exit_altitude_overhead_first_principles():
    """On a sphere the shadow above an observer ends at R (1 / cos(depression) - 1)."""
    depression = np.array([2.0, 6.0, 12.0, 18.0, 30.0, 50.0])
    got = sl.shadow_exit_altitude([0, 0, 1], altaz_vec(90.0, -depression), 0.0)
    # At the equator with the Sun due west/east the section is a true circle.
    np.testing.assert_allclose(got, 6378.137 * (1 / np.cos(np.radians(depression)) - 1), rtol=1e-6)


def test_everything_is_sunlit_by_day():
    rng = np.random.default_rng(7)
    sun = altaz_vec(rng.uniform(0, 360, 50), rng.uniform(0.01, 90, 50))
    for lat in (-60.0, 0.0, 51.5, 90.0):
        assert not sl.shadow_exit_altitude(random_sky(rng, 300), sun, lat).any()


def test_exit_altitude_shapes_and_shadow_axis():
    sun = altaz_vec([90.0, 100.0], [-30.0, -40.0])
    dirs = random_sky(np.random.default_rng(1), 5)
    grid = sl.shadow_exit_altitude(dirs, sun, 10.0)
    assert grid.shape == (2, 5)
    np.testing.assert_allclose(sl.shadow_exit_altitude(dirs, sun[1], 10.0), grid[1])
    np.testing.assert_allclose(sl.shadow_exit_altitude(dirs[3], sun, 10.0), grid[:, 3])
    assert np.ndim(sl.shadow_exit_altitude(dirs[3], sun[0], 10.0)) == 0
    # Sun at the nadir of an equatorial site: the shadow overhead never ends.
    assert sl.shadow_exit_altitude([0, 0, 1], [0, 0, -1], 0.0) == np.inf


@pytest.mark.parametrize("lat", [-60.0, 0.0, 40.0])
def test_geo_belt(lat):
    rng = np.random.default_rng(3)
    dlon = np.arange(-60.0, 61.0, 1.0)
    sun = altaz_vec(rng.uniform(0, 360, 60), rng.uniform(-89, 89, 60))
    # A satellite right in front of the Sun is lit, one right behind Earth is not.
    toward = sl.geo_belt(lat, [0.0], sun[0])[0][0]
    sun = np.vstack((sun, toward, -toward))
    los, lit = sl.geo_belt(lat, dlon, sun)
    lon = 20.0
    o, basis = site(lat, lon)
    lam = np.radians(lon + dlon)
    p = 42164.17 * np.column_stack((np.cos(lam), np.sin(lam), 0 * lam))
    d = (p - o) / np.linalg.norm(p - o, axis=-1, keepdims=True)
    assert separation_deg(los @ basis.T, d).max() < 1e-6
    ref = np.array([~occluded(p, basis @ s) for s in sun])
    assert ref[-2].all() and not ref[-1].all()
    np.testing.assert_array_equal(lit, ref)


# --------------------------------------------------------------------------
# a night
# --------------------------------------------------------------------------
@pytest.mark.parametrize("lat,lon", SITES)
@pytest.mark.parametrize("iso", EPOCHS)
def test_night_events_are_at_the_right_sun_elevation(iso, lat, lon):
    night = sl.compute_night(utc(iso), lat, lon)
    loc = EarthLocation.from_geodetic(lon * u.deg, lat * u.deg, 0 * u.m)
    levels = {"sunset": -0.833, "sunrise": -0.833}
    for name, level in (("civil", -6), ("nautical", -12), ("astronomical", -18)):
        levels[f"{name}_dusk"] = levels[f"{name}_dawn"] = level
    assert set(night.events) == set(levels)
    for name, when in night.events.items():
        if when is None:
            continue
        t = Time(when)
        el = get_sun(t).transform_to(AltAz(obstime=t, location=loc, pressure=0 * u.hPa)).alt.deg
        # 0.01 deg is under 3 s of time at these latitudes.
        assert el == pytest.approx(levels[name], abs=0.01), name


def test_known_sunset_and_sunrise():
    """Published almanac times (to the minute) for London, 21-22 December 2026."""
    events = sl.compute_night(utc("2026-12-21T20:00:00"), 51.5, -0.12).events
    minute = dt.timedelta(seconds=75)
    assert abs(events["sunset"] - utc("2026-12-21T15:53:30")) < minute
    assert abs(events["sunrise"] - utc("2026-12-22T08:04:00")) < minute


@pytest.mark.parametrize("lat,lon", SITES)
@pytest.mark.parametrize("iso", EPOCHS)
def test_night_window(iso, lat, lon):
    when = utc(iso)
    night = sl.compute_night(when, lat, lon)
    assert night.valid_from_utc <= when < night.valid_to_utc
    assert night.start_utc < night.midnight_utc < night.end_utc
    assert night.end_utc - night.start_utc <= dt.timedelta(hours=25.5)
    n = night.sun_el_deg.size
    assert night.lit.shape == (len(sl.REGIMES), n)
    assert night.step_s * (n - 1) == pytest.approx(
        (night.end_utc - night.start_utc).total_seconds(), abs=1e-3
    )
    if night.kind == "night":
        assert night.events["sunset"] < night.midnight_utc < night.events["sunrise"]
    # Asking again from anywhere in the validity range gives the same night.
    span = night.valid_to_utc - night.valid_from_utc
    for fraction in (0.02, 0.35, 0.7, 0.98):
        again = sl.compute_night(night.valid_from_utc + fraction * span, lat, lon)
        assert again.kind == night.kind
        assert abs(again.start_utc - night.start_utc) < dt.timedelta(seconds=5)
        assert abs(again.end_utc - night.end_utc) < dt.timedelta(seconds=5)


def test_polar_day_and_night():
    summer = sl.compute_night(utc("2026-06-21T12:00:00"), 78.0, 15.0)
    winter = sl.compute_night(utc("2026-12-21T12:00:00"), 78.0, 15.0)
    assert summer.kind == "polar_day" and winter.kind == "polar_night"
    assert summer.events["sunset"] is None and winter.events["sunrise"] is None
    assert np.all(summer.lit[:6] == 1.0)
    assert np.isnan(summer.lit[-1]).all()  # the belt is below 10 deg up there
    # The Sun has no daily minimum at the pole itself.
    assert sl.compute_night(utc("2026-09-23T00:00:00"), 90.0, 0.0).kind == "polar_day"


@pytest.mark.parametrize("lat,lon,iso", [
    (51.4769, 0.0, "2025-12-21T22:00:00"),
    (-33.8688, 151.2093, "2026-03-20T12:00:00"),
    (5.0, 100.0, "2025-09-22T17:00:00"),
])
def test_lit_fractions_match_brute_force(lat, lon, iso):
    night = sl.compute_night(utc(iso), lat, lon, min_el_deg=10.0, extra_altitude_km=8000.0)
    assert [r.key for r in night.regimes].index("custom") == 5  # sorted by altitude
    o, basis = site(lat, lon)
    dirs = random_sky(np.random.default_rng(5), 4000, min_el=10.0)
    for j in range(30, 361, 60):
        t = Time(night.start_utc) + j * night.step_s * u.s
        loc = EarthLocation.from_geodetic(lon * u.deg, lat * u.deg, 0 * u.m)
        sun = get_sun(t).transform_to(AltAz(obstime=t, location=loc, pressure=0 * u.hPa))
        s = basis @ altaz_vec(sun.az.deg, sun.alt.deg)
        for regime, row in zip(night.regimes, night.lit, strict=True):
            if regime.kind == "belt":
                continue
            p = point_at_height(o, dirs @ basis.T, np.full(len(dirs), regime.altitude_km))
            # Monte Carlo noise is at most 0.8 % (1 sigma).
            assert row[j] == pytest.approx(1 - occluded(p, s).mean(), abs=0.03), regime.key


def test_higher_orbits_stay_lit_longer():
    lit = sl.compute_night(utc("2026-10-20T03:00:00"), 40.0, -105.0).lit[:6]
    assert np.all(np.diff(lit, axis=0) >= 0)
    assert np.all(lit[:, [0, -1]] == 1.0)


def test_geo_eclipse_season():
    """GEO satellites are eclipsed for up to ~70 min a night near the equinoxes only."""
    solstice = sl.compute_night(utc("2026-12-21T06:00:00"), 0.0, -90.0)
    assert np.all(solstice.lit[-1] == 1.0)
    # Overhead satellite at the equinox: 2 asin(R / r_geo) of a 23 h 56 m orbit.
    offsets = np.arange(-3600.0, 3600.1, 10.0)
    frame = compute_frame(utc("2026-03-20T18:07:00"), 0.0, 90.0)
    sun = sl._sun_series(frame, offsets)
    dark = ~sl.geo_belt(0.0, [0.0], sun)[1][:, 0]
    assert dark.sum() * 10 / 60 == pytest.approx(2 * 8.70 / 360 * 1440, abs=0.5)


@pytest.mark.parametrize("kwargs", [
    {"min_el_deg": -1}, {"min_el_deg": 81}, {"min_el_deg": float("nan")},
    {"extra_altitude_km": 50}, {"extra_altitude_km": 1e6}, {"extra_altitude_km": float("inf")},
])
def test_night_rejects_bad_input(kwargs):
    with pytest.raises(ValueError):
        sl.compute_night(utc("2026-01-01T00:00:00"), 40.0, 0.0, **kwargs)


@pytest.mark.parametrize("year", [1600, 1850, 2499])
def test_distant_years_work_without_warnings(year, recwarn):
    night = sl.compute_night(dt.datetime(year, 6, 1, tzinfo=UTC), 40.0, 0.0)
    assert night.kind == "night"
    assert not recwarn.list


def test_night_to_dict_is_strict_json():
    night = sl.compute_night(utc("2026-06-21T12:00:00"), 85.0, 0.0)
    data = json.loads(json.dumps(night.to_dict(), allow_nan=False))
    assert data["kind"] == "polar_day" and data["events"]["sunset"] is None
    assert data["regimes"][-1]["lit"][0] is None  # belt not visible
    assert data["start_utc"].endswith("Z")


# --------------------------------------------------------------------------
# the browser's copy of the geometry
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def js():
    racer = pytest.importorskip("py_mini_racer")
    engine = racer.MiniRacer()
    engine.eval(SHADOW_JS.read_text())

    def run(expression: str, **values):
        names = ", ".join(values)
        args = ", ".join(json.dumps(np.asarray(v).tolist()) for v in values.values())
        return json.loads(engine.eval(
            f"JSON.stringify((({names}) => {{ const S = SkymapShadow; return {expression}; }})({args}),"
            " (k, v) => (v === Infinity ? 'inf' : v))"
        ))

    yield run
    engine.close()  # otherwise a failed test keeps V8, and so pytest, alive


@pytest.mark.parametrize("lat", [-90.0, -33.9, 0.0, 51.5, 90.0])
def test_js_exit_altitude_matches_python(js, lat):
    rng = np.random.default_rng(11)
    dirs = random_sky(rng, 100, min_el=-60.0)
    for sun_el in (20.0, -3.0, -25.0, -70.0):
        sun = altaz_vec(rng.uniform(0, 360), sun_el)
        got = js("dirs.map((d) => S.exitAltitude(S.geometry(lat, sun), d))", lat=lat, sun=sun, dirs=dirs)
        ref = sl.shadow_exit_altitude(dirs, sun, lat)
        np.testing.assert_allclose(np.array(got, dtype=float), ref, rtol=1e-9, atol=1e-6)


@pytest.mark.parametrize("alt", [400.0, 2000.0, 20200.0])
@pytest.mark.parametrize("lat,sun_el", [(51.5, -12.0), (-33.9, -30.0), (0.0, -88.0), (90.0, -23.0)])
def test_js_shell_boundary_is_the_edge_of_the_shadow(js, lat, sun_el, alt):
    sun = altaz_vec(250.0, sun_el)
    curve = np.array(js(
        "Array.from(S.shellBoundary(S.geometry(lat, sun), alt))", lat=lat, sun=sun, alt=alt
    )).reshape(-1, 3)
    np.testing.assert_allclose(np.linalg.norm(curve, axis=1), 1.0)
    assert separation_deg(curve[0], curve[-1]) < 1e-6  # closed

    visible = curve[curve[:, 2] > 0.01]
    assert len(visible) > 20 or sl.shadow_exit_altitude([0, 0, 1], sun, lat) > alt
    if len(visible):
        np.testing.assert_allclose(
            sl.shadow_exit_altitude(visible, sun, lat), alt, rtol=1e-4, atol=0.05
        )
        # Fine enough to look smooth on the chart.
        both_up = (curve[:-1, 2] > 0) & (curve[1:, 2] > 0)
        assert separation_deg(curve[:-1], curve[1:])[both_up].max() < 2.0


def test_js_geo_belt_matches_python(js):
    dlon = np.arange(-82.0, 82.01, 0.25)
    seen = []
    for lat, sun in ((0.0, altaz_vec(270.0, -85.0)), (40.0, altaz_vec(180.0, 44.0))):
        belt = js("S.geoBelt(S.geometry(lat, sun))", lat=lat, sun=sun)
        los, lit = sl.geo_belt(lat, dlon, sun)
        np.testing.assert_allclose(np.array(belt["dirs"]).reshape(-1, 3), los, atol=1e-12)
        np.testing.assert_array_equal(belt["lit"], lit)
        seen.append(bool(lit.all()))
    assert seen == [False, True]  # an eclipse at midnight, none at noon
