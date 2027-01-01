"""Black-box HTTP tests for ``skymap.server`` (see ARCHITECTURE.md).

A real server is bound to an OS-assigned port on 127.0.0.1 and driven with
``http.client`` so that request paths are sent byte-for-byte (no client-side
normalisation of ``..`` or percent escapes).
"""

from __future__ import annotations

import datetime as dt
import http.client
import json
import threading
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pytest

server_mod = pytest.importorskip("skymap.server")
frames = pytest.importorskip("skymap.frames")
sunlight = pytest.importorskip("skymap.sunlight")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = PROJECT_ROOT / "src" / "skymap" / "static"

EXPECTED_KEYS = {
    "time_utc", "lat_deg", "lon_deg", "matrix", "jd_utc", "jd_tt", "jd_ut1",
    "tai_utc_s", "dut1_s", "era_deg", "gmst_deg", "gast_deg", "lmst_deg", "last_deg",
    "sun_enu",
}


@pytest.fixture(scope="module")
def server():
    httpd = server_mod.make_server("127.0.0.1", 0)
    thread = threading.Thread(
        target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    try:
        host, port = httpd.server_address[:2]
        assert port != 0
        yield host, port
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()


def get(server, path: str, method: str = "GET"):
    """Send ``path`` verbatim; return (status, lower-cased headers, body)."""
    host, port = server
    conn = http.client.HTTPConnection(host, port, timeout=10)
    try:
        conn.request(method, path)
        resp = conn.getresponse()
        body = resp.read()
        headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, headers, body
    finally:
        conn.close()


def assert_no_store(headers):
    assert "no-store" in headers.get("cache-control", ""), headers


# --------------------------------------------------------------------------
# /api/frame
# --------------------------------------------------------------------------
def test_api_frame_ok_matches_compute_frame(server):
    status, headers, body = get(server, "/api/frame?time=2020-06-01T00:00:00Z&lat=40&lon=-105")
    assert status == 200
    assert headers["content-type"].startswith("application/json")
    assert_no_store(headers)
    data = json.loads(body)
    assert set(data) == EXPECTED_KEYS

    M = data["matrix"]
    assert isinstance(M, list) and len(M) == 3 and all(len(r) == 3 for r in M)
    Ma = np.array(M, dtype=float)
    np.testing.assert_allclose(Ma @ Ma.T, np.eye(3), atol=1e-12)

    ref = frames.compute_frame(frames.parse_time("2020-06-01T00:00:00Z"), 40.0, -105.0).to_dict()
    assert data["time_utc"] == ref["time_utc"]
    assert data["time_utc"].endswith("Z")
    np.testing.assert_allclose(Ma, np.array(ref["matrix"], dtype=float), rtol=0, atol=1e-15)
    for key in EXPECTED_KEYS - {"time_utc", "matrix", "sun_enu"}:
        assert data[key] == pytest.approx(ref[key], rel=1e-15, abs=1e-12), key
    # 00:00 UTC is 17:00 at 105 W on 31 May: Sun well up in the west.
    e, n, u = data["sun_enu"]
    assert e**2 + n**2 + u**2 == pytest.approx(1.0)
    assert e < -0.8 and 0.3 < u < 0.6
    assert data["lat_deg"] == 40.0 and data["lon_deg"] == -105.0
    assert data["dut1_s"] == 0.0
    assert data["tai_utc_s"] == 37.0


def test_api_frame_optional_dut1_and_lon_wrap(server):
    status, _, body = get(server, "/api/frame?time=2020-06-01T00:00:00Z&lat=-33.5&lon=190&dut1=0.25")
    assert status == 200
    data = json.loads(body)
    assert data["dut1_s"] == pytest.approx(0.25)
    assert data["lon_deg"] == pytest.approx(-170.0)
    ref = frames.compute_frame(
        dt.datetime(2020, 6, 1, tzinfo=dt.timezone.utc), -33.5, -170.0, dut1_s=0.25
    ).to_dict()
    np.testing.assert_allclose(np.array(data["matrix"]), np.array(ref["matrix"]), atol=1e-15)
    assert (data["jd_ut1"] - data["jd_utc"]) * 86400 == pytest.approx(0.25, abs=1e-4)


def test_api_frame_offset_time_is_converted(server):
    t = quote("2020-06-01T02:00:00+02:00", safe="")
    status, _, body = get(server, f"/api/frame?time={t}&lat=0&lon=0")
    assert status == 200
    data = json.loads(body)
    assert frames.parse_time(data["time_utc"]) == dt.datetime(2020, 6, 1, tzinfo=dt.timezone.utc)


def test_api_frame_now(server):
    before = dt.datetime.now(dt.timezone.utc)
    status, _, body = get(server, "/api/frame?time=now&lat=10&lon=20")
    assert status == 200
    got = frames.parse_time(json.loads(body)["time_utc"])
    assert abs(got - before) < dt.timedelta(seconds=10)


@pytest.mark.parametrize(
    "query",
    [
        "time=2020-06-01T00:00:00Z&lat=abc&lon=-105",
        "time=2020-06-01T00:00:00Z&lat=95&lon=-105",
        "time=2020-06-01T00:00:00Z&lon=-105",            # missing lat
        "time=garbage&lat=40&lon=-105",
        "time=2020-06-01T00:00:00Z&lat=40&lon=abc",
        "time=2020-06-01T00:00:00Z&lat=nan&lon=-105",     # float() accepts 'nan'
        "time=2020-06-01T00:00:00Z&lat=40&lon=inf",
        "time=2020-06-01T00:00:00Z&lat=40&lon=-105&dut1=abc",
        "time=1500-06-01T00:00:00Z&lat=40&lon=-105",      # year out of range
        "time=2020-06-01T00:00:00Z&lat=&lon=-105",        # empty value
    ],
    ids=["lat-abc", "lat-95", "lat-missing", "time-garbage", "lon-abc", "lat-nan",
         "lon-inf", "dut1-abc", "year-1500", "lat-empty"],
)
def test_api_frame_bad_params_give_400_json(server, query):
    status, headers, body = get(server, "/api/frame?" + query)
    assert status == 400, body
    assert headers["content-type"].startswith("application/json")
    assert_no_store(headers)
    data = json.loads(body)
    assert isinstance(data.get("error"), str) and data["error"].strip()


# --------------------------------------------------------------------------
# /api/night
# --------------------------------------------------------------------------
NIGHT_KEYS = {
    "kind", "start_utc", "end_utc", "valid_from_utc", "valid_to_utc", "midnight_utc",
    "events", "step_s", "min_el_deg", "sun_el_deg", "zenith_exit_km", "regimes",
}


def test_api_night_ok_matches_compute_night(server):
    status, headers, body = get(
        server, "/api/night?time=2026-12-21T20:00:00Z&lat=51.5&lon=0&min_el=20&alt=700"
    )
    assert status == 200
    assert_no_store(headers)
    data = json.loads(body)
    assert set(data) == NIGHT_KEYS
    ref = sunlight.compute_night(
        frames.parse_time("2026-12-21T20:00:00Z"), 51.5, 0.0, 20.0, extra_altitude_km=700.0
    )
    assert data == ref.to_dict()
    assert [r["altitude_km"] for r in data["regimes"]] == sorted(
        [r.altitude_km for r in sunlight.REGIMES] + [700.0]
    )
    n = len(data["sun_el_deg"])
    assert all(len(r["lit"]) == n for r in data["regimes"])


def test_api_night_defaults(server):
    status, _, body = get(server, "/api/night?lat=51.5&lon=0")
    data = json.loads(body)
    assert status == 200 and data["min_el_deg"] == 10.0
    assert len(data["regimes"]) == len(sunlight.REGIMES)
    now = dt.datetime.now(dt.timezone.utc)
    assert frames.parse_time(data["valid_from_utc"]) <= now < frames.parse_time(data["valid_to_utc"])


@pytest.mark.parametrize(
    "query",
    ["lon=0", "lat=95&lon=0", "lat=0&lon=0&time=garbage", "lat=0&lon=0&min_el=85",
     "lat=0&lon=0&min_el=abc", "lat=0&lon=0&alt=10", "lat=0&lon=0&alt=nan"],
)
def test_api_night_bad_params_give_400_json(server, query):
    status, headers, body = get(server, "/api/night?" + query)
    assert status == 400, body
    assert headers["content-type"].startswith("application/json")
    assert json.loads(body)["error"].strip()


# --------------------------------------------------------------------------
# static files
# --------------------------------------------------------------------------
def test_index_html(server):
    index = STATIC_DIR / "index.html"
    if not index.is_file():
        pytest.skip("static/index.html not present yet")
    for path in ("/", "/index.html"):
        status, headers, body = get(server, path)
        assert status == 200, path
        assert headers["content-type"].startswith("text/html"), headers
        assert_no_store(headers)
        assert body == index.read_bytes()


@pytest.mark.parametrize(
    "name,ctype",
    [
        ("style.css", "text/css"),
        ("app.js", ("application/javascript", "text/javascript")),
        ("shadow.js", ("application/javascript", "text/javascript")),
        ("scene.js", ("application/javascript", "text/javascript")),
        ("view3d.js", ("application/javascript", "text/javascript")),
        ("land.png", "image/png"),
    ],
)
def test_static_assets_content_type(server, name, ctype):
    path = STATIC_DIR / name
    if not path.is_file():
        pytest.skip(f"static/{name} not present yet")
    status, headers, body = get(server, "/" + name)
    assert status == 200
    assert headers["content-type"].startswith(ctype), headers
    assert_no_store(headers)
    assert body == path.read_bytes()


@pytest.mark.parametrize("path", ["/does-not-exist.txt", "/nope/", "/api/nope", "/static/missing.js"])
def test_unknown_paths_404(server, path):
    status, _, _ = get(server, path)
    assert status == 404


FORBIDDEN_MARKERS = (b"[project]", b"claude-skymap", b"def compute_frame", b"ThreadingHTTPServer", b"root:")


@pytest.mark.parametrize(
    "path",
    [
        "/../pyproject.toml",
        "/%2e%2e/pyproject.toml",
        "/..%2fpyproject.toml",
        "/../../../pyproject.toml",
        "/%2e%2e/%2e%2e/%2e%2e/pyproject.toml",
        "/..%2f..%2f..%2fpyproject.toml",
        "/%2E%2E%2F%2E%2E%2F%2E%2E%2Fpyproject.toml",
        "/static/../../../pyproject.toml",
        "/./../../../pyproject.toml",
        "/../frames.py",
        "/%2e%2e/server.py",
        "/..%5c..%5c..%5cpyproject.toml",
        "//etc/passwd",
        "/%2fetc/passwd",
        "/%2Fetc%2Fpasswd",
        PROJECT_ROOT.as_posix() + "/pyproject.toml",  # absolute filesystem path
        "/" + quote(str(PROJECT_ROOT / "pyproject.toml"), safe=""),
        "/../../../pyproject.toml%00.html",
    ],
)
def test_no_directory_traversal(server, path):
    status, _, body = get(server, path)
    assert status in (400, 403, 404), (status, body[:200])
    for marker in FORBIDDEN_MARKERS:
        assert marker not in body, (path, marker)


def test_concurrent_requests(server):
    """ThreadingHTTPServer: a burst of parallel requests all succeed."""
    results = []

    def worker(i):
        results.append(get(server, f"/api/frame?time=2020-06-01T00:00:{i:02d}Z&lat=40&lon=-105")[0])

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(40)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=10)
    assert results == [200] * 40
