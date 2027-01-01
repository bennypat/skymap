"""Validation of the 3D view's geometry (``static/scene.js``), run in V8.

References are independent of the implementation: heights and look angles come
from erfa/astropy, and "is this sunlit / hidden?" is decided by intersecting
lines with the WGS84 ellipsoid (``occluded`` in test_sunlight).
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from test_sunlight import SHADOW_JS, altaz_vec, height_km, occluded, separation_deg, site

pytestmark = pytest.mark.usefixtures("iers_b")

W, H = 900, 600
CAMERAS = [
    pytest.param({"center": "earth", "az": 90, "el": 12, "dist": 32000}, id="side"),
    pytest.param({"center": "earth", "az": 180, "el": -20, "dist": 160000}, id="behind"),
    pytest.param({"center": "earth", "az": 40, "el": 89.9, "dist": 32000}, id="pole"),
    pytest.param({"center": "site", "az": 200, "el": 14, "dist": 17500}, id="site"),
    pytest.param({"center": "site", "az": 10, "el": 0, "dist": 2500}, id="site-low"),
]
PLACES = [
    pytest.param(40.0, altaz_vec(250.0, -18.0), id="boulder-dusk"),
    pytest.param(-33.9, altaz_vec(170.0, -60.0), id="sydney-midnight"),
    pytest.param(90.0, altaz_vec(30.0, 12.0), id="pole-day"),
]


@pytest.fixture(scope="module")
def js():
    racer = pytest.importorskip("py_mini_racer")
    engine = racer.MiniRacer()
    for name in ("shadow.js", "scene.js"):
        engine.eval(SHADOW_JS.with_name(name).read_text())

    def run(body: str, **values):
        def plain(v):
            return v.tolist() if isinstance(v, np.ndarray) else v

        names = ", ".join(values)
        args = ", ".join(json.dumps(plain(v)) for v in values.values())
        return json.loads(engine.eval(
            "JSON.stringify((({names}) => {{ const S = SkymapScene, H = SkymapShadow; {body} }})({args}))"
            .format(names=names, body=body, args=args)
        ))

    yield run
    engine.close()


VIEW = f"const geo = H.geometry(lat, sun), view = S.camera(geo, cam, {W}, {H});"


def fixed(lat, enu):
    """ENU vectors in Earth-fixed axes."""
    return np.asarray(enu) @ site(lat)[1].T


@pytest.mark.parametrize("cam", CAMERAS)
@pytest.mark.parametrize("lat,sun", PLACES)
def test_camera_is_consistent(js, lat, sun, cam):
    points = np.random.default_rng(3).uniform(-9000, 9000, (200, 3))
    got = js(VIEW + """return { view, at: points.map((p) => S.project(view, p)),
        rays: points.map((p) => { const at = S.project(view, p); return at && S.ray(view, ...at); }) };""",
             lat=lat, sun=sun, cam=cam, points=points)
    axes = np.array([got["view"][k] for k in ("right", "up", "forward")])
    np.testing.assert_allclose(axes @ axes.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(axes) == pytest.approx(-1)  # right x up = toward the viewer: not mirrored

    pos = np.array(got["view"]["pos"])
    assert height_km(pos) > 100
    seen = 0
    for p, ray in zip(points, got["rays"], strict=True):
        if ray is None:
            assert (p - pos) @ axes[2] < 1
            continue
        assert separation_deg(ray, (p - pos) / np.linalg.norm(p - pos)) < 1e-6
        seen += 1
    assert seen > 20


@pytest.mark.parametrize("lat,sun", PLACES)
def test_view_directions(js, lat, sun):
    """The Sun is on the left in the side view, and up is where it should be."""
    cams = [{"center": "earth", "az": 90, "el": 0, "dist": 1e5}, {"center": "site", "az": 0, "el": 0, "dist": 1e4}]
    side, near = (js(VIEW + "return view;", lat=lat, sun=sun, cam=c) for c in cams)
    sun_fixed = fixed(lat, sun)
    assert np.dot(side["right"], sun_fixed) == pytest.approx(-np.hypot(*sun_fixed[:2]))
    np.testing.assert_allclose(side["up"], [0, 0, 1], atol=1e-12)
    np.testing.assert_allclose(near["up"], site(lat)[1][:, 2], atol=1e-12)
    np.testing.assert_allclose(near["forward"], -fixed(lat, [0, 1, 0]), atol=1e-12)  # from the north


@pytest.mark.parametrize("lat,sun", PLACES)
def test_sky_edge_and_look_angles(js, lat, sun):
    o, enu = site(lat)
    for alt in (400.0, 2000.0, 20200.0):
        for min_el in (0, 10, 30):
            edge, look = js("""const geo = H.geometry(lat, sun), edge = S.skyEdge(geo, alt, minEl, 40);
                return [edge, edge.map((p) => S.lookAngles(geo, p))];""", lat=lat, sun=sun, alt=alt, minEl=min_el)
            edge = np.array(edge)
            np.testing.assert_allclose(height_km(edge), alt, atol=0.1)
            los = (edge - o) @ enu
            los /= np.linalg.norm(los, axis=1, keepdims=True)
            np.testing.assert_allclose(los, altaz_vec(np.arange(41) * 9.0, min_el), atol=1e-9)
            assert [a["el"] for a in look] == pytest.approx([min_el] * 41, abs=1e-6)
            assert [a["az"] for a in look[1:40]] == pytest.approx(np.arange(1, 40) * 9.0)


@pytest.mark.parametrize("lat,sun", PLACES)
def test_shell_edge_separates_light_from_shadow(js, lat, sun):
    s = fixed(lat, sun)
    for alt in (400.0, 20200.0):
        edge = np.array(js("return Array.from(H.shellEdge(H.geometry(lat, sun), alt));", lat=lat, sun=sun, alt=alt)).reshape(-1, 3)
        np.testing.assert_allclose(height_km(edge), alt, atol=0.1)
        outward = edge - np.outer(edge @ s, s)
        outward /= np.linalg.norm(outward, axis=1, keepdims=True)
        for step, dark in ((-0.5, True), (0.5, False)):
            p = edge + step * outward
            np.testing.assert_array_equal(occluded(p, s), dark)
            lit = js("const geo = H.geometry(lat, sun); return p.map((q) => H.isLit(geo, q));", lat=lat, sun=sun, p=p)
            np.testing.assert_array_equal(lit, not dark)


@pytest.mark.parametrize("cam", CAMERAS)
@pytest.mark.parametrize("lat,sun", PLACES)
def test_hidden_by_the_earth(js, lat, sun, cam):
    rng = np.random.default_rng(8)
    points = rng.normal(size=(500, 3))
    points *= (rng.uniform(6500, 30000, 500) / np.linalg.norm(points, axis=1))[:, None]
    got = js(VIEW + "return [view.pos, points.map((p) => S.hidden(view, p))];", lat=lat, sun=sun, cam=cam, points=points)
    pos = np.array(got[0])
    # Walk each line of sight; a brush with the surface may go either way.
    steps = np.linspace(0, 1, 3000)[:, None, None]
    lowest = height_km((pos + steps * (points - pos)).reshape(-1, 3)).reshape(3000, -1).min(axis=0)
    clear = np.abs(lowest) > 30
    np.testing.assert_array_equal(np.array(got[1])[clear], lowest[clear] < 0)
    assert 0 < np.sum(lowest[clear] < 0) < clear.sum()


@pytest.mark.parametrize("cam", CAMERAS)
@pytest.mark.parametrize("lat,sun", PLACES)
def test_pick_finds_the_nearest_shell(js, lat, sun, cam):
    alts = [400.0, 2000.0, 20200.0]
    xy = np.random.default_rng(5).uniform((0, 0), (W, H), (150, 2))
    for min_el in (None, 10):
        found = js(VIEW + """return xy.map(([x, y]) => { const f = S.pick(geo, view, x, y, alts, minEl);
            return f && { ...f, at: S.project(view, f.p), el: S.lookAngles(geo, f.p).el, hidden: S.hidden(view, f.p) }; });""",
                   lat=lat, sun=sun, cam=cam, xy=xy, alts=alts, minEl=min_el)
        hits = [(p, f) for p, f in zip(xy, found, strict=True) if f]
        for at, f in hits:
            assert f["at"] == pytest.approx(at, abs=1e-6)
            assert height_km(np.array(f["p"])) == pytest.approx(f["alt"], abs=0.1)
            assert not f["hidden"]
            assert min_el is None or f["el"] >= min_el
        if min_el is None:
            assert len(hits) > 20
            pos = np.array(js(VIEW + "return view.pos;", lat=lat, sun=sun, cam=cam))
            for _, f in hits:  # no other shell is crossed on the way there
                path = pos + np.linspace(0, 0.999, 400)[:, None] * (np.array(f["p"]) - pos)
                assert len(set(np.searchsorted(alts, height_km(path)))) == 1


@pytest.mark.parametrize("cam", CAMERAS)
@pytest.mark.parametrize("lat,sun", PLACES)
def test_shadow_outline_grazes_the_shadow(js, lat, sun, cam):
    pos, lines = js(VIEW + "return [view.pos, S.shadowOutline(geo, view, 50000)];", lat=lat, sun=sun, cam=cam)
    pos, s = np.array(pos), fixed(lat, sun)
    outside = not (occluded(pos, s) or occluded(pos, -s))
    assert len(lines) == (2 if outside else 0)
    for start, end in np.array(lines):
        assert height_km(start) == pytest.approx(0, abs=0.01)  # on the terminator
        along = (end - start) / np.linalg.norm(end - start)
        assert separation_deg(along, -s) < 1e-6
        # Seen from the camera, the shadow is on one side of the line only.
        p = start + 0.4 * (end - start)
        across = np.cross(p - pos, along)
        across *= 20 / np.linalg.norm(across)
        reach = np.linspace(0.6, 1.4, 4001)[:, None]
        dark = [occluded(pos + reach * (p + side - pos), s).any() for side in (across, -across)]
        assert sorted(dark) == [False, True]


def test_outside_shadow_fades_the_haze(js):
    lat, sun = 0.0, altaz_vec(270.0, -30.0)
    got = [js(VIEW + "return S.outsideShadow(geo, view);", lat=lat, sun=sun, cam={"center": "earth", "az": az, "el": 0, "dist": 4e4})
           for az in (0, 90, 180)]
    assert got == [1, 1, 0]
