"""Independent validation of ``skymap.frames`` (see ARCHITECTURE.md).

Expected values come from astropy's own coordinate/time machinery or from first
principles -- never from re-composing the erfa routines the implementation
uses (c2t06a, pnm06a, ...). The point is to catch mistakes in *how* the
backend composes them (UT1 handling, polar-motion signs, ENU conventions,
azimuth origin/handedness, angle wrapping, time-scale bookkeeping).

Model under test (ARCHITECTURE.md): ICRS -> ENU is a pure rotation
``M = R_enu(lat, lon) . C2T(TT, UT1, xp, yp)``; annual aberration, diurnal
aberration, light deflection and refraction are deliberately excluded.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import re

import numpy as np
import pytest

frames = pytest.importorskip("skymap.frames")
pytest.importorskip("astropy")

import astropy.units as u  # noqa: E402
from astropy.coordinates import (  # noqa: E402
    CIRS,
    GCRS,
    ICRS,
    ITRS,
    TETE,
    AltAz,
    EarthLocation,
    SkyCoord,
)
from astropy.time import Time  # noqa: E402

UTC = dt.timezone.utc
MAS = 1.0 / 3.6e6  # one milliarcsecond in degrees
ARCSEC = 1.0 / 3600.0
# Tolerance for the pure-rotation comparisons (ITRS path, CIP position).
# A correct ARCHITECTURE.md model agrees with astropy to <= 1.1 uas (checked
# in a scratch script). Plausible composition mistakes are larger:
# IAU 2000B instead of 2006/2000A 0.03-0.43 mas, IAU 2000A precession
# 0.02-0.16 mas, TT replaced by UTC 0.05-0.09 mas, polar motion 300-600 mas.
# 20 uas = ~20x the observed noise. (Would need loosening only if a future
# astropy started applying IERS dX/dY celestial-pole offsets, ~0.1-0.3 mas.)
TIGHT_ARCSEC = 2e-5

# Epochs inside the bundled IERS-B table. Includes both sides of the
# 2016-12-31 leap second.
EPOCHS = [
    "1995-03-21T04:00:00",
    "2003-08-27T09:51:13.250",
    "2016-12-31T23:59:59",
    "2017-01-01T00:00:00",
    "2023-07-15T12:34:56.789",
]

# (geodetic lat, east lon) in degrees. |lat| <= 89.9 so that the finite
# difference ENU basis below stays well defined.
SITES = [
    pytest.param(40.0, -105.0, id="boulder"),
    pytest.param(-33.93, 18.42, id="capetown-S"),
    pytest.param(78.23, 15.65, id="svalbard-78N"),
    pytest.param(-77.85, 166.67, id="mcmurdo-78S"),
    pytest.param(0.0, 0.0, id="equator-lon0"),
    pytest.param(0.0, 179.99, id="equator-lon+180"),
    pytest.param(-45.0, -179.99, id="S45-lon-180"),
    pytest.param(89.9, 45.0, id="near-NP"),
]
POLE_SITES = [
    pytest.param(90.0, 0.0, id="NP"),
    pytest.param(-90.0, 30.0, id="SP"),
]


def _random_sky(n: int = 300, seed: int = 20261020):
    """Uniform random directions on the sphere + a few exact special points."""
    rng = np.random.default_rng(seed)
    ra = rng.uniform(0.0, 360.0, n)
    dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n)))
    ra = np.concatenate([ra, [0.0, 0.0, 0.0, 90.0, 180.0, 270.0]])
    dec = np.concatenate([dec, [90.0, -90.0, 0.0, 0.0, 0.0, 0.0]])
    return ra, dec


RA, DEC = _random_sky()


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _dt(iso: str) -> dt.datetime:
    return dt.datetime.fromisoformat(iso).replace(tzinfo=UTC)


def _t(iso: str) -> Time:
    return Time(iso, scale="utc", format="isot")


def _eop(t: Time, table) -> tuple[float, float, float]:
    """astropy's UT1-UTC [s] and polar motion xp, yp [arcsec] at t."""
    dut1 = float(u.Quantity(t.get_delta_ut1_utc(table), u.s).to_value(u.s))
    xp, yp = table.pm_xy(t)
    return dut1, float(xp.to_value(u.arcsec)), float(yp.to_value(u.arcsec))


def _frame_with_eop(iso: str, lat: float, lon: float, table, pm: bool = True):
    dut1, xp, yp = _eop(_t(iso), table)
    if not pm:
        xp = yp = 0.0
    return frames.compute_frame(
        _dt(iso), lat, lon, dut1_s=dut1, xp_arcsec=xp, yp_arcsec=yp
    )


def _unit(lon_deg, lat_deg) -> np.ndarray:
    lo, la = np.radians(lon_deg), np.radians(lat_deg)
    return np.stack(
        [np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1
    )


def sep_arcsec(lon1, lat1, lon2, lat2) -> np.ndarray:
    """Great-circle separation (arcsec); robust at all distances and poles."""
    v1, v2 = _unit(lon1, lat1), _unit(lon2, lat2)
    cross = np.linalg.norm(np.cross(v1, v2), axis=-1)
    dot = np.sum(v1 * v2, axis=-1)
    return np.degrees(np.arctan2(cross, dot)) * 3600.0


def angdiff_deg(a, b):
    """Signed difference a-b wrapped to [-180, 180)."""
    return (np.asarray(a) - np.asarray(b) + 180.0) % 360.0 - 180.0


def diurnal_aberration_tol_arcsec(lat_deg: float) -> float:
    """Upper bound of diurnal aberration + numerical slack.

    Diurnal aberration = v_rot / c = omega * rho * cos(phi') / c, which is
    7.292115e-5 rad/s * 6378137 m / 299792458 m/s = 1.5514e-6 rad = 0.3200"
    at the equator and scales ~cos(lat) (geocentric distance factor adds
    <0.2%). 0.322" * cos(lat) covers that; +5 mas absorbs astropy's
    light-deflection round-trip and interpolation noise (observed < 1 mas).
    A polar-motion sign error (~0.5-1.1") or a 1 s UT1 error (15") exceeds it.
    """
    return 0.322 * math.cos(math.radians(lat_deg)) + 0.005


def ref_altaz_from_gcrs(ra, dec, t: Time, lat: float, lon: float):
    """astropy: (ICRS direction treated as GCRS) -> AltAz, no refraction."""
    loc = EarthLocation.from_geodetic(lon * u.deg, lat * u.deg, 0 * u.m)
    c = SkyCoord(GCRS(ra=np.asarray(ra) * u.deg, dec=np.asarray(dec) * u.deg, obstime=t))
    aa = c.transform_to(AltAz(obstime=t, location=loc, pressure=0 * u.hPa))
    return aa.az.deg, aa.alt.deg


def away_from_sun(ra, dec, t: Time, min_deg: float = 5.0) -> np.ndarray:
    """Mask of directions more than ``min_deg`` from the Sun.

    astropy's GCRS/ICRS -> AltAz paths apply gravitational light deflection by
    the Sun (0.004" cot(elongation/2); ~9" at 0.1 deg, i.e. inside the solar
    disk). Its round trip GCRS -> ICRS -> topocentric CIRS leaves a residual of
    tens of mas right next to the Sun (observed 0.06" at 0.14 deg on
    1995-03-21, where the test point RA=Dec=0 sits on the Sun). The model has no
    deflection by design, so AltAz-based comparisons skip a 5 deg cap around the
    Sun (deflection there < 0.1"); the ITRS-based 20 uas test covers it.
    """
    from astropy.coordinates import get_sun

    sun = get_sun(t)
    return sep_arcsec(ra, dec, sun.ra.deg, sun.dec.deg) > min_deg * 3600.0


def ref_itrs_unit(ra, dec, t: Time) -> np.ndarray:
    """astropy: geocentric GCRS direction -> geocentric ITRS unit vector.

    For a direction (no distance) with a geocentric GCRS frame this is a pure
    rotation (bias-precession-nutation, ERA, polar motion) -- no aberration.
    """
    c = SkyCoord(GCRS(ra=np.asarray(ra) * u.deg, dec=np.asarray(dec) * u.deg, obstime=t))
    w = c.transform_to(ITRS(obstime=t)).cartesian.xyz.value.T
    return w / np.linalg.norm(w, axis=-1, keepdims=True)


def ref_enu_basis(lat: float, lon: float) -> np.ndarray:
    """Rows E, N, U in ITRS, derived from astropy's WGS84 geodetic->geocentric
    conversion by finite differences (independent of the closed-form R_enu).

    Up: the ellipsoid normal is the straight line traced by varying height.
    North: central difference along the meridian (step 1e-3 deg -> truncation
    error ~(1.7e-5 rad)^2 ~ 3e-10 rad ~ 0.06 mas; round-off ~1e-11 rad).
    East = North x Up.
    """

    def xyz(lon_, lat_, h):
        loc = EarthLocation.from_geodetic(lon_ * u.deg, lat_ * u.deg, h * u.m)
        return np.array([loc.x.to_value(u.m), loc.y.to_value(u.m), loc.z.to_value(u.m)])

    up = xyz(lon, lat, 1000.0) - xyz(lon, lat, 0.0)
    up /= np.linalg.norm(up)
    d = 1e-3
    north = xyz(lon, lat + d, 0.0) - xyz(lon, lat - d, 0.0)
    north /= np.linalg.norm(north)
    east = np.cross(north, up)
    return np.array([east, north, up])


J2000 = dt.datetime(2000, 1, 1, 12, 0, tzinfo=UTC)


def precession_bound_deg(when: dt.datetime) -> float:
    """First-principles bound on how far the equator/equinox of date can be from
    ICRS: general precession moves RA by m = 46.1"/yr and Dec by n = 20.0"/yr,
    nutation adds < ~20", frame bias 0.02". Combined (RA + Dec) per year:
    66.2"/yr, plus a constant 40" (nutation + GMST-formula/UT1 slack)."""
    years = abs((when - J2000).total_seconds()) / (365.25 * 86400.0)
    return (66.2 * years + 40.0) / 3600.0


def meeus_gmst_deg(when: dt.datetime) -> float:
    """GMST from the classical polynomial (Meeus, Astronomical Algorithms 12.4),
    with UT1 ~ UTC. Agrees with IAU 2006 GMST to < 0.1" over 1995-2026."""
    jd = when.timestamp() / 86400.0 + 2440587.5  # POSIX time: UTC, no leap s
    d = jd - 2451545.0
    T = d / 36525.0
    return (
        280.46061837 + 360.98564736629 * d + 0.000387933 * T * T - T**3 / 38710000.0
    ) % 360.0


# --------------------------------------------------------------------------
# 1. Tight rotation checks against astropy
# --------------------------------------------------------------------------
@pytest.mark.parametrize("lat,lon", SITES + POLE_SITES)
@pytest.mark.parametrize("iso", EPOCHS)
def test_rotation_matches_astropy_gcrs_to_altaz(iso, lat, lon, iers_b):
    """ICRS direction treated as GCRS -> AltAz (pressure=0) in astropy is the
    model rotation + diurnal aberration (+ the same polar motion / UT1, which we
    feed into compute_frame). Max separation must stay within the diurnal
    aberration envelope (0.32" cos lat), well under 1"."""
    t = _t(iso)
    frame = _frame_with_eop(iso, lat, lon, iers_b)
    az, el = frames.icrs_to_azel(RA, DEC, frame)
    ref_az, ref_el = ref_altaz_from_gcrs(RA, DEC, t, lat, lon)

    # the sample really covers both hemispheres of the local sky
    assert np.any(ref_el > 10) and np.any(ref_el < -10)
    keep = away_from_sun(RA, DEC, t)
    assert keep.sum() > 250
    sep = np.where(keep, sep_arcsec(az, el, ref_az, ref_el), 0.0)
    tol = diurnal_aberration_tol_arcsec(lat)
    assert sep.max() < tol, (
        f"max sep {sep.max():.4f}\" > {tol:.4f}\" at "
        f"ra={RA[sep.argmax()]:.3f} dec={DEC[sep.argmax()]:.3f}"
    )


@pytest.mark.parametrize("lat,lon", SITES)
@pytest.mark.parametrize("iso", EPOCHS)
def test_rotation_matches_astropy_itrs_tight(iso, lat, lon, iers_b):
    """Pure-rotation reference with no aberration at all: astropy GCRS -> ITRS
    (geocentric, includes UT1 and polar motion), then projected on an ENU basis
    built from astropy's WGS84 geodetic conversion. Validated in a scratch
    script to agree with the ARCHITECTURE.md model at the ~1 uas level.
    Tolerance TIGHT_ARCSEC (20 uas, see its definition): leaves room for
    equivalent erfa compositions (CIO- vs equinox-based) but detects a wrong
    precession-nutation model, TT/UTC mix-ups, and any UT1/polar-motion slip."""
    t = _t(iso)
    frame = _frame_with_eop(iso, lat, lon, iers_b)
    enu_ref = ref_itrs_unit(RA, DEC, t) @ ref_enu_basis(lat, lon).T

    # (a) via the public angle API
    az, el = frames.icrs_to_azel(RA, DEC, frame)
    ref_az = np.degrees(np.arctan2(enu_ref[:, 0], enu_ref[:, 1]))
    ref_el = np.degrees(np.arcsin(np.clip(enu_ref[:, 2], -1, 1)))
    sep = sep_arcsec(az, el, ref_az, ref_el)
    assert sep.max() < TIGHT_ARCSEC, f"max sep {sep.max() * 1e6:.2f} uas"

    # (b) the matrix itself (what the browser receives)
    M = np.asarray(frame.matrix, dtype=float)
    enu_imp = frames.radec_to_vec(RA, DEC) @ M.T
    assert np.abs(enu_imp - enu_ref).max() < math.radians(TIGHT_ARCSEC * ARCSEC)


@pytest.mark.parametrize("iso", ["1995-03-21T04:00:00", "2023-07-15T12:34:56.789"])
def test_polar_motion_and_dut1_arguments_are_used(iso, iers_b):
    """Sanity of the test inputs and of the API: passing EOP must move the grid
    by roughly |pm| (+ 15"/s * dut1 * cos dec); ignoring them would be caught."""
    lat, lon = 40.0, -105.0
    with_eop = _frame_with_eop(iso, lat, lon, iers_b)
    without = frames.compute_frame(_dt(iso), lat, lon)
    a1, e1 = frames.icrs_to_azel(RA, DEC, with_eop)
    a0, e0 = frames.icrs_to_azel(RA, DEC, without)
    dut1, xp, yp = _eop(_t(iso), iers_b)
    assert with_eop.dut1_s == pytest.approx(dut1, abs=1e-12)
    assert without.dut1_s == 0.0
    expected_max = math.hypot(xp, yp) + abs(dut1) * 15.041
    assert 0.1 < sep_arcsec(a1, e1, a0, e0).max() < expected_max + 0.05


# --------------------------------------------------------------------------
# 2. Realistic check: apparent ICRS -> AltAz differs only by aberration
# --------------------------------------------------------------------------
@pytest.mark.parametrize("lat,lon", SITES + POLE_SITES)
@pytest.mark.parametrize("iso", EPOCHS)
def test_realistic_icrs_to_altaz_within_aberration(iso, lat, lon, iers_b):
    """astropy ICRS -> AltAz (pressure=0) includes annual aberration (<= 20.5",
    up to ~20.85" near perihelion), diurnal aberration (<= 0.32") and solar
    light deflection; the model excludes them on purpose. Observed max
    separations are 20.2"-21.2"; upper bound 25"."""
    t = _t(iso)
    frame = _frame_with_eop(iso, lat, lon, iers_b)
    az, el = frames.icrs_to_azel(RA, DEC, frame)
    loc = EarthLocation.from_geodetic(lon * u.deg, lat * u.deg, 0 * u.m)
    aa = SkyCoord(ICRS(ra=RA * u.deg, dec=DEC * u.deg)).transform_to(
        AltAz(obstime=t, location=loc, pressure=0 * u.hPa)
    )
    keep = away_from_sun(RA, DEC, t)  # deflection is unbounded at the Sun
    sep = sep_arcsec(az, el, aa.az.deg, aa.alt.deg)[keep]
    # Upper bound only (by design). Expected magnitude: the max over the sky is
    # ~20.2"-21.2", dominated by annual aberration.
    assert sep.max() < 25.0, f"max sep {sep.max():.3f}\""


# --------------------------------------------------------------------------
# 3. Sidereal times and Earth rotation angle
# --------------------------------------------------------------------------
@pytest.mark.parametrize("lon", [0.0, -105.0, 18.42, 166.67, 179.99, -179.99])
@pytest.mark.parametrize("iso", EPOCHS + ["2026-08-01T06:00:00"])
def test_sidereal_times_match_astropy(iso, lon, iers_b):
    """1 mas tolerance. astropy's *local* sidereal time includes s' and a
    rigorous polar-motion correction, but those enter at second order (~uas),
    so astropy local ST == GMST/GAST + lon to << 1 mas."""
    t = _t(iso)
    dut1, _, _ = _eop(t, iers_b)
    frame = frames.compute_frame(_dt(iso), -20.0, lon, dut1_s=dut1)

    expected = {
        "era_deg": t.earth_rotation_angle("tio").deg,
        "gmst_deg": t.sidereal_time("mean", "greenwich", model="IAU2006").deg,
        "gast_deg": t.sidereal_time("apparent", "greenwich", model="IAU2006A").deg,
        "lmst_deg": t.sidereal_time("mean", lon * u.deg, model="IAU2006").deg,
        "last_deg": t.sidereal_time("apparent", lon * u.deg, model="IAU2006A").deg,
    }
    for name, exp in expected.items():
        got = getattr(frame, name)
        assert 0.0 <= got < 360.0, (name, got)
        diff = abs(float(angdiff_deg(got, exp)))
        assert diff < MAS, f"{name}: got {got!r}, astropy {exp!r}, diff {diff / MAS:.4f} mas"

    # internal consistency per spec: lmst = gmst + lon, last = gast + lon
    assert abs(angdiff_deg(frame.lmst_deg, frame.gmst_deg + lon)) < 1e-9
    assert abs(angdiff_deg(frame.last_deg, frame.gast_deg + lon)) < 1e-9


@pytest.mark.parametrize(
    "iso", ["1995-03-21T04:00:00", "2016-12-31T23:59:59", "2023-07-15T12:34:56.789", "2026-10-20T17:07:00"]
)
def test_gmst_first_principles(iso):
    """Classical GMST polynomial (UT1 = UTC default) vs frame.gmst_deg: the two
    formulations agree to < 0.1" over this period; tolerance 0.5"."""
    frame = frames.compute_frame(_dt(iso), 10.0, 20.0)
    diff = abs(float(angdiff_deg(frame.gmst_deg, meeus_gmst_deg(_dt(iso)))))
    assert diff < 0.5 * ARCSEC, f"{diff * 3600:.3f}\""


@pytest.mark.parametrize("lon", [-179.999, -90.0, 0.0, 45.0, 179.999])
def test_sidereal_times_in_range_near_wrap(lon):
    """Find an instant where GMST is ~0 and check all angles stay in [0, 360)."""
    frame = frames.compute_frame(_dt("2023-07-15T12:34:56.789"), 0.0, lon)
    # step to an instant where gmst + lon is ~ 0/360
    sidereal_rate = 360.98564736629 / 86400.0  # deg per UT second
    shift_s = angdiff_deg(0.0, frame.lmst_deg) / sidereal_rate
    when = _dt("2023-07-15T12:34:56.789") + dt.timedelta(seconds=float(shift_s) + 1e-3)
    for delta in (-0.002, -0.001, 0.0, 0.001, 0.002):
        f = frames.compute_frame(when + dt.timedelta(seconds=delta), 0.0, lon)
        for name in ("era_deg", "gmst_deg", "gast_deg", "lmst_deg", "last_deg"):
            val = getattr(f, name)
            assert 0.0 <= val < 360.0, (name, val)


# --------------------------------------------------------------------------
# 4. Time scales
# --------------------------------------------------------------------------
# TAI-UTC from IERS Bulletin C (first principles, hard-coded).
LEAP_CASES = [
    ("1995-03-21T04:00:00", 29.0),
    ("2003-08-27T09:51:13.250", 32.0),
    ("2012-06-30T23:59:59", 34.0),
    ("2012-07-01T00:00:00", 35.0),
    ("2016-12-31T23:59:59", 36.0),
    ("2017-01-01T00:00:00", 37.0),
    ("2023-07-15T12:34:56.789", 37.0),
]
LEAP_DAYS = {"2012-06-30", "2016-12-31"}  # UTC days with 86401 s


@pytest.mark.parametrize("iso,tai_utc", LEAP_CASES)
def test_time_scales_match_astropy(iso, tai_utc, iers_b):
    """JD tolerance 1e-9 d (86 us): a float64 JD near 2.46e6 has a resolution of
    ~4.7e-10 d, so ~1 us agreement is not representable in a single float."""
    t = _t(iso)
    dut1, _, _ = _eop(t, iers_b)
    frame = frames.compute_frame(_dt(iso), 10.0, 20.0, dut1_s=dut1)

    # reference sanity: astropy's own TAI-UTC (via calendar representations)
    ast_tai_utc = (
        dt.datetime.fromisoformat(t.tai.isot) - dt.datetime.fromisoformat(t.utc.isot)
    ).total_seconds()
    assert ast_tai_utc == tai_utc

    assert frame.tai_utc_s == pytest.approx(tai_utc, abs=1e-9)
    assert frame.dut1_s == pytest.approx(dut1, abs=1e-12)
    assert frame.jd_utc == pytest.approx(t.utc.jd1 + t.utc.jd2, abs=1e-9)
    assert frame.jd_tt == pytest.approx(t.tt.jd1 + t.tt.jd2, abs=1e-9)
    assert frame.jd_ut1 == pytest.approx(t.ut1.jd1 + t.ut1.jd2, abs=1e-9)

    if iso[:10] not in LEAP_DAYS:  # quasi-JD UTC is stretched on leap days
        # first principles: TT = UTC + (TAI-UTC) + 32.184 s; UT1 = UTC + dut1
        assert (frame.jd_tt - frame.jd_utc) * 86400 == pytest.approx(tai_utc + 32.184, abs=1e-4)
        assert (frame.jd_ut1 - frame.jd_utc) * 86400 == pytest.approx(dut1, abs=1e-4)


def test_tt_is_continuous_across_leap_second():
    """23:59:59 -> 00:00:00 across the 2016 leap second spans 2 SI seconds."""
    a = frames.compute_frame(_dt("2016-12-31T23:59:59"), 0.0, 0.0)
    b = frames.compute_frame(_dt("2017-01-01T00:00:00"), 0.0, 0.0)
    assert (a.tai_utc_s, b.tai_utc_s) == (36.0, 37.0)
    assert (b.jd_tt - a.jd_tt) * 86400 == pytest.approx(2.0, abs=2e-4)


def test_default_dut1_is_zero():
    f = frames.compute_frame(_dt("2020-06-01T00:00:00"), 0.0, 0.0)
    assert f.dut1_s == 0.0
    assert f.jd_ut1 == pytest.approx(f.jd_utc, abs=1e-9)
    assert f.jd_utc == pytest.approx(2459001.5, abs=1e-9)
    g = frames.compute_frame(_dt("2020-06-01T00:00:00"), 0.0, 0.0, dut1_s=0.3)
    assert (g.jd_ut1 - g.jd_utc) * 86400 == pytest.approx(0.3, abs=1e-4)
    # 0.3 s of UT1 rotates the sky by 0.3 * 15.04" about the CIP
    assert (g.era_deg - f.era_deg) * 3600 == pytest.approx(0.3 * 15.0411, abs=0.01)


# --------------------------------------------------------------------------
# 5. Geometry
# --------------------------------------------------------------------------
@pytest.mark.parametrize("lat,lon", SITES + POLE_SITES)
@pytest.mark.parametrize("iso", EPOCHS)
def test_matrix_is_proper_rotation(iso, lat, lon):
    f = frames.compute_frame(_dt(iso), lat, lon)
    M = np.asarray(f.matrix, dtype=float)
    assert M.shape == (3, 3)
    assert np.all(np.isfinite(M))
    np.testing.assert_allclose(M @ M.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(M) == pytest.approx(1.0, abs=1e-12)
    # icrs_to_azel follows the documented recipe from the matrix
    e, n, up = (frames.radec_to_vec(RA, DEC) @ M.T).T
    az, el = frames.icrs_to_azel(RA, DEC, f)
    np.testing.assert_allclose(np.sin(np.radians(el)), up, atol=1e-12)
    np.testing.assert_allclose(
        sep_arcsec(az, el, np.degrees(np.arctan2(e, n)), np.degrees(np.arcsin(np.clip(up, -1, 1)))),
        0.0,
        atol=1e-6,
    )


@pytest.mark.parametrize("lat,lon", SITES + POLE_SITES)
@pytest.mark.parametrize("iso", ["1995-03-21T04:00:00", "2016-12-31T23:59:59", "2023-07-15T12:34:56.789"])
def test_zenith_matches_astropy(iso, lat, lon, iers_b):
    """azel_to_icrs(0, 90) and the matrix 'up' row are the local zenith.
    vs astropy AltAz zenith -> GCRS: diurnal aberration envelope;
    vs astropy AltAz zenith -> ICRS: + annual aberration (< 25")."""
    t = _t(iso)
    f = _frame_with_eop(iso, lat, lon, iers_b)
    ra, dec = frames.azel_to_icrs(0.0, 90.0, f)
    loc = EarthLocation.from_geodetic(lon * u.deg, lat * u.deg, 0 * u.m)
    zen = SkyCoord(AltAz(az=0 * u.deg, alt=90 * u.deg, obstime=t, location=loc, pressure=0 * u.hPa))
    g = zen.transform_to(GCRS(obstime=t))
    i = zen.transform_to(ICRS())
    tol = diurnal_aberration_tol_arcsec(lat)
    assert sep_arcsec(ra, dec, g.ra.deg, g.dec.deg) < tol
    assert sep_arcsec(ra, dec, i.ra.deg, i.dec.deg) < 25.0
    up_row = np.asarray(f.matrix, dtype=float)[2]
    g_vec = _unit(g.ra.deg, g.dec.deg)
    assert np.degrees(np.arccos(np.clip(up_row @ g_vec, -1, 1))) * 3600 < tol


@pytest.mark.parametrize("pole_frame", [CIRS, TETE], ids=["CIRS", "TETE"])
@pytest.mark.parametrize("lat,lon", SITES + POLE_SITES)
@pytest.mark.parametrize("iso", ["1995-03-21T04:00:00", "2016-12-31T23:59:59", "2023-07-15T12:34:56.789"])
def test_celestial_pole_of_date(iso, lat, lon, pole_frame, iers_b):
    """The CIP (pole of CIRS / TETE) taken to GCRS by astropy (pure rotation,
    geocentric) must land at (az, el) = (0, lat) and the south CIP at
    (180, -lat). With xp = yp = 0 the CIP is the ITRS z-axis, so this is exact
    up to the precession-nutation model: tolerance TIGHT_ARCSEC = 20 uas
    (observed ~0.1 uas)."""
    t = _t(iso)
    f = _frame_with_eop(iso, lat, lon, iers_b, pm=False)
    for pole_dec, exp_az, exp_el in ((90.0, 0.0, lat), (-90.0, 180.0, -lat)):
        g = SkyCoord(pole_frame(ra=0 * u.deg, dec=pole_dec * u.deg, obstime=t)).transform_to(
            GCRS(obstime=t)
        )
        az, el = frames.icrs_to_azel(g.ra.deg, g.dec.deg, f)
        sep = float(sep_arcsec(az, el, exp_az, exp_el))
        assert sep < TIGHT_ARCSEC, (
            f"pole {pole_dec:+.0f}: got az={float(az):.9f} el={float(el):.9f}, sep {sep * 1e6:.2f} uas"
        )
        assert 0.0 <= float(az) < 360.0
        if abs(lat) < 89.0:
            # explicit azimuth statement (|d az| * cos(el) <= sep)
            assert abs(float(angdiff_deg(az, exp_az))) * math.cos(math.radians(exp_el)) < TIGHT_ARCSEC * ARCSEC


@pytest.mark.parametrize("lat,lon", SITES)
@pytest.mark.parametrize("iso", ["1995-03-21T04:00:00", "2016-12-31T23:59:59", "2023-07-15T12:34:56.789"])
def test_celestial_pole_with_polar_motion(iso, lat, lon, iers_b):
    """IERS convention: the CIP has ITRS coordinates (xp, -yp, 1). Projected on
    the astropy-derived ENU basis this fixes the polar-motion *signs*: a yp sign
    error moves the pole by 2*yp (~0.5-1.1")."""
    t = _t(iso)
    _, xp, yp = _eop(t, iers_b)
    f = _frame_with_eop(iso, lat, lon, iers_b, pm=True)
    g = SkyCoord(CIRS(ra=0 * u.deg, dec=90 * u.deg, obstime=t)).transform_to(GCRS(obstime=t))
    az, el = frames.icrs_to_azel(g.ra.deg, g.dec.deg, f)
    as2r = math.radians(ARCSEC)
    cip_itrs = np.array([xp * as2r, -yp * as2r, 1.0])
    cip_itrs /= np.linalg.norm(cip_itrs)
    e, n, up = ref_enu_basis(lat, lon) @ cip_itrs
    exp_az, exp_el = math.degrees(math.atan2(e, n)), math.degrees(math.asin(up))
    assert float(sep_arcsec(az, el, exp_az, exp_el)) < TIGHT_ARCSEC
    # and the shift from the no-polar-motion position is |pm|
    assert float(sep_arcsec(az, el, 0.0, lat)) == pytest.approx(math.hypot(xp, yp), abs=2e-3)


# --------------------------------------------------------------------------
# 6. Round trips, vectorisation, ranges
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def frame_2020():
    return frames.compute_frame(_dt("2020-03-01T05:43:21.5"), -33.93, 18.42, dut1_s=-0.2, xp_arcsec=0.1, yp_arcsec=0.4)


def test_radec_to_vec_basics():
    v = frames.radec_to_vec(np.array([0.0, 90.0, 0.0, 180.0]), np.array([0.0, 0.0, 90.0, -45.0]))
    assert v.shape == (4, 3)
    s = math.sqrt(0.5)
    np.testing.assert_allclose(v, [[1, 0, 0], [0, 1, 0], [0, 0, 1], [-s, 0, -s]], atol=1e-15)
    v1 = frames.radec_to_vec(12.0, 34.0)
    assert np.shape(v1) == (3,)
    vb = frames.radec_to_vec(np.zeros((2, 1)), np.zeros((1, 5)))
    assert vb.shape == (2, 5, 3)
    np.testing.assert_allclose(np.linalg.norm(frames.radec_to_vec(RA, DEC), axis=-1), 1.0, atol=1e-15)


def test_vec_to_radec_roundtrip_and_ranges():
    ra, dec = frames.vec_to_radec(frames.radec_to_vec(RA, DEC))
    assert np.all((ra >= 0) & (ra < 360))
    m = np.abs(DEC) < 89.9
    assert np.abs(angdiff_deg(ra[m], RA[m])).max() < 1e-9
    assert np.abs(dec - DEC).max() < 1e-9
    # negative-y and tiny-negative-y vectors must wrap into [0, 360), never 360.0
    ra2, dec2 = frames.vec_to_radec(np.array([[1.0, -1e-17, 0.0], [0.0, -1.0, 0.0], [-1.0, -1e-300, 0.0]]))
    assert np.all((ra2 >= 0) & (ra2 < 360)), ra2
    assert ra2[1] == pytest.approx(270.0)


def test_icrs_azel_round_trip(frame_2020):
    az, el = frames.icrs_to_azel(RA, DEC, frame_2020)
    assert az.shape == RA.shape and el.shape == RA.shape
    assert np.all((az >= 0) & (az < 360))
    assert np.all((el >= -90) & (el <= 90))
    ra, dec = frames.azel_to_icrs(az, el, frame_2020)
    assert np.all((ra >= 0) & (ra < 360))
    assert float(sep_arcsec(ra, dec, RA, DEC).max()) < 1e-9 * 3600
    m = np.abs(DEC) < 89.9  # RA is ill-conditioned at the poles
    assert np.abs(angdiff_deg(ra[m], RA[m])).max() < 1e-9
    assert np.abs(dec - DEC).max() < 1e-9


def test_azel_icrs_round_trip(frame_2020):
    rng = np.random.default_rng(7)
    az0 = rng.uniform(0, 360, 500)
    el0 = np.degrees(np.arcsin(rng.uniform(-1, 1, 500)))
    ra, dec = frames.azel_to_icrs(az0, el0, frame_2020)
    az, el = frames.icrs_to_azel(ra, dec, frame_2020)
    m = np.abs(el0) < 89.9
    assert np.abs(angdiff_deg(az[m], az0[m])).max() < 1e-9
    assert np.abs(el - el0).max() < 1e-9


def test_azimuth_half_open_range_at_north(frame_2020):
    """Points exactly on the north meridian round-trip with e ~ +-1e-17; the
    azimuth must come back in [0, 360), never as 360.0 (np.mod(-tiny, 360))."""
    el0 = np.linspace(-89.0, 89.0, 179)
    ra, dec = frames.azel_to_icrs(np.zeros_like(el0), el0, frame_2020)
    az, el = frames.icrs_to_azel(ra, dec, frame_2020)
    assert np.all((az >= 0) & (az < 360)), az[(az < 0) | (az >= 360)]
    assert np.abs(angdiff_deg(az, 0.0)).max() < 1e-9


def test_input_angles_outside_canonical_range(frame_2020):
    a1 = frames.icrs_to_azel(np.array([-10.0, 370.0, 725.0]), np.array([5.0, 5.0, 5.0]), frame_2020)
    a2 = frames.icrs_to_azel(np.array([350.0, 10.0, 5.0]), np.array([5.0, 5.0, 5.0]), frame_2020)
    np.testing.assert_allclose(a1, a2, atol=1e-9)
    r1 = frames.azel_to_icrs(np.array([-90.0, 450.0]), np.array([10.0, 10.0]), frame_2020)
    r2 = frames.azel_to_icrs(np.array([270.0, 90.0]), np.array([10.0, 10.0]), frame_2020)
    np.testing.assert_allclose(r1, r2, atol=1e-9)


def test_broadcasting_and_scalars(frame_2020):
    ra = np.linspace(0, 330, 12).reshape(12, 1)
    dec = np.linspace(-80, 80, 5).reshape(1, 5)
    az, el = frames.icrs_to_azel(ra, dec, frame_2020)
    assert az.shape == (12, 5) and el.shape == (12, 5)
    for i in (0, 5, 11):
        for j in (0, 2, 4):
            a, e = frames.icrs_to_azel(float(ra[i, 0]), float(dec[0, j]), frame_2020)
            assert np.shape(a) == () and np.shape(e) == ()
            assert float(a) == pytest.approx(az[i, j], abs=1e-12)
            assert float(e) == pytest.approx(el[i, j], abs=1e-12)
    # scalar + array broadcast, python ints accepted
    az2, el2 = frames.icrs_to_azel(10, np.array([0, 10, 20]), frame_2020)
    assert az2.shape == (3,)
    ra2, dec2 = frames.azel_to_icrs(np.array([[0.0], [90.0]]), np.array([0.0, 30.0, 60.0]), frame_2020)
    assert ra2.shape == (2, 3) and dec2.shape == (2, 3)
    s_ra, s_dec = frames.azel_to_icrs(45, 30, frame_2020)
    assert np.shape(s_ra) == () and np.shape(s_dec) == ()


# --------------------------------------------------------------------------
# 7. Input handling
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "text,expected",
    [
        ("2026-10-20T17:07:00Z", dt.datetime(2026, 10, 20, 17, 7, tzinfo=UTC)),
        ("2026-10-20T19:07:00+02:00", dt.datetime(2026, 10, 20, 17, 7, tzinfo=UTC)),
        ("2026-10-20T12:07:00-05:00", dt.datetime(2026, 10, 20, 17, 7, tzinfo=UTC)),
        ("2026-10-20T17:07:00.250Z", dt.datetime(2026, 10, 20, 17, 7, 0, 250000, tzinfo=UTC)),
        ("2026-10-20T17:07:00.123456+00:00", dt.datetime(2026, 10, 20, 17, 7, 0, 123456, tzinfo=UTC)),
        ("2026-10-20T17:07:00", dt.datetime(2026, 10, 20, 17, 7, tzinfo=UTC)),  # naive = UTC
        ("2026-10-21T00:30:00+09:30", dt.datetime(2026, 10, 20, 15, 0, tzinfo=UTC)),
    ],
)
def test_parse_time_valid(text, expected):
    got = frames.parse_time(text)
    assert got.tzinfo is not None and got.utcoffset() == dt.timedelta(0)
    assert got == expected


def test_parse_time_now():
    before = dt.datetime.now(UTC)
    got = frames.parse_time("now")
    after = dt.datetime.now(UTC)
    assert got.tzinfo is not None and got.utcoffset() == dt.timedelta(0)
    assert before - dt.timedelta(seconds=2) <= got <= after + dt.timedelta(seconds=2)


@pytest.mark.parametrize(
    "text",
    ["garbage", "", "   ", "yesterday", "2026-13-01T00:00:00Z", "2026-10-20T25:00:00Z",
     "2026-02-30T00:00:00Z", "2026-10-20T17:07:00Zjunk", "nowish"],
)
def test_parse_time_rejects_garbage(text):
    with pytest.raises(ValueError):
        frames.parse_time(text)


WHEN = dt.datetime(2020, 6, 1, 0, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(lat_deg=91.0, lon_deg=0.0),
        dict(lat_deg=-90.0001, lon_deg=0.0),
        dict(lat_deg=float("nan"), lon_deg=0.0),
        dict(lat_deg=10.0, lon_deg=float("nan")),
        dict(lat_deg=10.0, lon_deg=float("inf")),
        dict(lat_deg=float("-inf"), lon_deg=0.0),
        dict(lat_deg=10.0, lon_deg=0.0, dut1_s=float("nan")),
        dict(lat_deg=10.0, lon_deg=0.0, xp_arcsec=float("inf")),
        dict(lat_deg=10.0, lon_deg=0.0, yp_arcsec=float("nan")),
    ],
    ids=["lat91", "lat-90.0001", "lat-nan", "lon-nan", "lon-inf", "lat-ninf", "dut1-nan", "xp-inf", "yp-nan"],
)
def test_compute_frame_rejects_bad_numbers(kwargs):
    with pytest.raises(ValueError):
        frames.compute_frame(WHEN, **kwargs)


@pytest.mark.parametrize("year", [1500, 1599, 2501, 3000])
def test_compute_frame_rejects_years_out_of_range(year):
    with pytest.raises(ValueError):
        frames.compute_frame(dt.datetime(year, 6, 1, tzinfo=UTC), 10.0, 20.0)


@pytest.mark.filterwarnings("ignore::erfa.ErfaWarning")  # erfa: "dubious year"
@pytest.mark.parametrize("year", [1600, 1700, 2400, 2500])
def test_compute_frame_accepts_supported_years(year):
    f = frames.compute_frame(dt.datetime(year, 6, 1, tzinfo=UTC), 10.0, 20.0)
    M = np.asarray(f.matrix, dtype=float)
    assert np.all(np.isfinite(M))
    np.testing.assert_allclose(M @ M.T, np.eye(3), atol=1e-12)


@pytest.mark.parametrize("lat", [-90.0, 90.0])
def test_compute_frame_accepts_exact_poles(lat):
    f = frames.compute_frame(WHEN, lat, 0.0)
    assert f.lat_deg == lat


@pytest.mark.parametrize(
    "lon,wrapped",
    [(190.0, -170.0), (180.0, -180.0), (-180.0, -180.0), (540.0, -180.0), (-190.0, 170.0),
     (359.5, -0.5), (720.25, 0.25), (-105.0, -105.0), (179.99, 179.99)],
)
def test_longitude_wrapping(lon, wrapped):
    f = frames.compute_frame(WHEN, 40.0, lon)
    assert f.lon_deg == pytest.approx(wrapped, abs=1e-9)
    assert -180.0 <= f.lon_deg < 180.0
    ref = frames.compute_frame(WHEN, 40.0, wrapped)
    np.testing.assert_allclose(np.asarray(f.matrix), np.asarray(ref.matrix), atol=1e-12)
    assert f.lmst_deg == pytest.approx(ref.lmst_deg, abs=1e-9)


def test_naive_and_offset_datetimes_are_utc():
    aware = frames.compute_frame(WHEN, 40.0, -105.0)
    naive = frames.compute_frame(WHEN.replace(tzinfo=None), 40.0, -105.0)
    plus2 = frames.compute_frame(
        dt.datetime(2020, 6, 1, 2, 0, tzinfo=dt.timezone(dt.timedelta(hours=2))), 40.0, -105.0
    )
    for f in (aware, naive, plus2):
        assert f.time_utc.tzinfo is not None and f.time_utc.utcoffset() == dt.timedelta(0)
        assert f.time_utc == WHEN
        assert f.jd_utc == pytest.approx(2459001.5, abs=1e-9)
        np.testing.assert_array_equal(np.asarray(f.matrix), np.asarray(aware.matrix))


EXPECTED_KEYS = {
    "time_utc", "lat_deg", "lon_deg", "matrix", "jd_utc", "jd_tt", "jd_ut1",
    "tai_utc_s", "dut1_s", "era_deg", "gmst_deg", "gast_deg", "lmst_deg", "last_deg",
}


@pytest.mark.parametrize(
    "when",
    [WHEN, dt.datetime(2026, 10, 20, 17, 7, 0, 123456, tzinfo=UTC), dt.datetime(2016, 12, 31, 23, 59, 59, tzinfo=UTC)],
)
def test_to_dict(when):
    f = frames.compute_frame(when, 40.0, 190.0, dut1_s=0.25)
    d = f.to_dict()
    assert set(d) == EXPECTED_KEYS
    text = json.dumps(d, allow_nan=False)  # JSON-ready: no numpy arrays, no NaN
    back = json.loads(text)

    assert isinstance(back["time_utc"], str)
    assert back["time_utc"].endswith("Z")
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?Z", back["time_utc"]), back["time_utc"]
    assert abs(frames.parse_time(back["time_utc"]) - when) <= dt.timedelta(milliseconds=1)

    M = back["matrix"]
    assert isinstance(M, list) and len(M) == 3 and all(isinstance(r, list) and len(r) == 3 for r in M)
    np.testing.assert_allclose(np.array(M, dtype=float), np.asarray(f.matrix), atol=1e-15)

    assert back["lon_deg"] == pytest.approx(-170.0)
    assert back["dut1_s"] == pytest.approx(0.25)
    for key in EXPECTED_KEYS - {"time_utc", "matrix"}:
        assert isinstance(back[key], (int, float)) and not isinstance(back[key], bool), key
        assert back[key] == pytest.approx(float(getattr(f, key)), rel=1e-15, abs=1e-12), key


# --------------------------------------------------------------------------
# 8. Orientation from first principles (no astropy)
# --------------------------------------------------------------------------
FP_TIMES = ["1995-03-21T04:00:00", "2010-01-01T00:00:00", "2023-07-15T12:34:56.789", "2026-10-20T17:07:00"]


@pytest.mark.parametrize("lon", [0.0, 123.0])
@pytest.mark.parametrize("iso", FP_TIMES)
def test_geographic_poles_dec_circles_are_almucantars(iso, lon):
    """At the North Pole the celestial pole of date is at the zenith, so every
    Dec circle is (nearly) a circle of constant elevation el = dec; the ICRS
    pole differs from the pole of date by the precession/nutation offset."""
    bound = precession_bound_deg(_dt(iso))
    ra = np.linspace(0, 360, 721)
    for lat, sign in ((90.0, 1.0), (-90.0, -1.0)):
        f = frames.compute_frame(_dt(iso), lat, lon)
        for dec in (-60.0, -30.0, 0.0, 30.0, 60.0, 85.0):
            _, el = frames.icrs_to_azel(ra, np.full_like(ra, dec), f)
            assert np.abs(el - sign * dec).max() <= bound, (lat, dec, np.abs(el - sign * dec).max())
            assert el.max() - el.min() <= 2 * bound


@pytest.mark.parametrize("lon", [0.0, -179.99, 100.0])
@pytest.mark.parametrize("iso", FP_TIMES)
def test_equator_site_cardinal_points(iso, lon):
    """At lat=0: E/W horizon points and the zenith are on the celestial
    equator; the N/S horizon points are the celestial poles."""
    when = _dt(iso)
    bound = precession_bound_deg(when)
    f = frames.compute_frame(when, 0.0, lon)
    _, dec = frames.azel_to_icrs(np.array([90.0, 270.0, 0.0, 0.0, 180.0]), np.array([0.0, 0.0, 90.0, 0.0, 0.0]), f)
    assert abs(dec[0]) <= bound and abs(dec[1]) <= bound and abs(dec[2]) <= bound
    assert dec[3] >= 90.0 - bound
    assert dec[4] <= -90.0 + bound

    # The ICRS equator crosses the horizon only near az = 90 and az = 270.
    ra = np.arange(0.0, 360.0, 0.01)
    az, el = frames.icrs_to_azel(ra, np.zeros_like(ra), f)
    crossings = np.nonzero(np.sign(el) != np.sign(np.roll(el, -1)))[0]
    assert len(crossings) == 2
    for k in crossings:
        to_east = abs(angdiff_deg(az[k], 90.0))
        to_west = abs(angdiff_deg(az[k], 270.0))
        assert min(to_east, to_west) <= bound + 0.02


@pytest.mark.parametrize("lat", [-77.85, -33.93, 0.0, 40.0, 78.23])
@pytest.mark.parametrize("lon", [-105.0, 0.0, 179.99])
@pytest.mark.parametrize("iso", FP_TIMES)
def test_hour_angle_orientation(iso, lat, lon):
    """Hour angle from a first-principles GMST: HA = GMST + lon - RA.
    * HA = -6h, dec 0 (rising)  -> az = 90  (East), el = 0
    * HA = +6h, dec 0 (setting) -> az = 270 (West), el = 0
    * HA = 0,   dec = lat       -> zenith
    * HA = 0,   dec = lat -+ 30 -> on the meridian at el 60, az 180 (N site) / 0 (S site)
    """
    when = _dt(iso)
    bound = precession_bound_deg(when)
    lst = meeus_gmst_deg(when) + lon
    f = frames.compute_frame(when, lat, lon)

    def azel(ha, dec):
        a, e = frames.icrs_to_azel((lst - ha) % 360.0, dec, f)
        return float(a), float(e)

    tol_arcsec = bound * 3600
    a, e = azel(-90.0, 0.0)
    assert float(sep_arcsec(a, e, 90.0, 0.0)) <= tol_arcsec, (a, e)
    assert abs(angdiff_deg(a, 90.0)) <= 2 * bound
    a, e = azel(90.0, 0.0)
    assert float(sep_arcsec(a, e, 270.0, 0.0)) <= tol_arcsec, (a, e)
    a, e = azel(0.0, lat)
    assert e >= 90.0 - bound
    if lat >= 0:
        a, e = azel(0.0, lat - 30.0)
        assert float(sep_arcsec(a, e, 180.0, 60.0)) <= tol_arcsec, (a, e)
    else:
        a, e = azel(0.0, lat + 30.0)
        assert float(sep_arcsec(a, e, 0.0, 60.0)) <= tol_arcsec, (a, e)
