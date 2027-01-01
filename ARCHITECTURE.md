# Skymap architecture

Interactive all-sky map: the ICRF (ICRS) RA/Dec grid drawn in the observer's
local horizon (Az/El) frame for a chosen latitude, longitude and UTC time, and
which orbital altitudes are sunlit across that sky through the night.

```
browser (src/skymap/static/)            python (src/skymap/)
┌─────────────────────────────┐  GET   ┌──────────────────────────────┐
│ index.html / app.js         │ ─────► │ server.py  /api/frame, /night│
│  - controls, state, URL hash│        │  - stdlib ThreadingHTTPServer│
│  - applies 3x3 matrix to    │ ◄───── │ frames.py                    │
│    RA/Dec grid, projects,   │  JSON  │  - ICRS -> ENU rotation via  │
│    draws canvas + labels    │        │    pyerfa (IAU 2006/2000A)   │
│ shadow.js                   │        │ sunlight.py                  │
│  - Earth-shadow contours    │        │  - Sun, shadow, whole nights │
└─────────────────────────────┘        └──────────────────────────────┘
```

All astronomy lives in Python (`frames.py`, `sunlight.py`). The browser receives
one 3x3 rotation matrix and the Sun's direction per (time, lat, lon) and does
only linear algebra, projection and drawing, so the chart can be re-rendered at
60 fps. The shadow geometry exists twice, in `sunlight.py` for whole nights and
in `shadow.js` for contours at frame rate; the tests hold the two together.

## Model

For grid lines the transform is a pure rotation, ICRS -> local East/North/Up:

    M = R_enu(lat, lon) · C2T(TT, UT1, xp, yp)

* `C2T` = `erfa.c2t06a`: frame bias + IAU 2006 precession + IAU 2000A nutation
  (CIO based), Earth rotation angle, polar motion. Maps GCRS -> ITRS.
* `R_enu` rows are the local unit vectors in ITRS (geodetic latitude):
  * E = (-sin λ, cos λ, 0)
  * N = (-sin φ cos λ, -sin φ sin λ, cos φ)
  * U = ( cos φ cos λ,  cos φ sin λ, sin φ)
* For an ICRS unit vector v: `[e, n, u] = M v`,
  `az = atan2(e, n)` (0° = North, 90° = East), `el = asin(u)`.

Deliberately excluded (it is a coordinate grid, not apparent star positions):
annual aberration (≤ 20.5″), light deflection, diurnal aberration (≤ 0.32″),
atmospheric refraction. Defaults: UT1 = UTC (`dut1 = 0`), no polar motion.

Time scales: UTC -> TAI -> TT with `erfa.dtf2d`, `erfa.utctai`, `erfa.taitt`;
UT1 with `erfa.utcut1(utc1, utc2, dut1)`. Leap seconds come from `erfa.dat`.

## Python API: `skymap/frames.py`

```python
@dataclass(frozen=True)
class Frame:
    time_utc: datetime        # tz-aware UTC
    lat_deg: float            # geodetic, [-90, 90]
    lon_deg: float            # east positive, wrapped to [-180, 180)
    matrix: np.ndarray        # (3, 3) ICRS -> ENU (rows E, N, U)
    jd_utc: float             # utc1 + utc2
    jd_tt: float
    jd_ut1: float
    tai_utc_s: float          # leap seconds (TAI - UTC)
    dut1_s: float
    era_deg: float            # Earth rotation angle, [0, 360)
    gmst_deg: float           # erfa.gmst06, [0, 360)
    gast_deg: float           # erfa.gst06a, [0, 360)
    lmst_deg: float           # gmst + lon, [0, 360)
    last_deg: float           # gast + lon, [0, 360)
    def to_dict(self) -> dict  # JSON-ready; see /api/frame below

def compute_frame(time_utc: datetime, lat_deg: float, lon_deg: float,
                  dut1_s: float = 0.0, xp_arcsec: float = 0.0,
                  yp_arcsec: float = 0.0) -> Frame
    # naive datetimes are treated as UTC; aware ones converted to UTC.
    # Raises ValueError for lat outside [-90, 90], non-finite inputs, or
    # years outside 1600..2500.

def parse_time(text: str) -> datetime
    # ISO 8601 ('2026-10-20T17:07:00Z', offsets, fractional seconds, naive=UTC)
    # or 'now'. Returns tz-aware UTC. Raises ValueError on bad input.

def radec_to_vec(ra_deg, dec_deg) -> np.ndarray        # (..., 3) unit vectors
def vec_to_radec(vec) -> tuple[ra_deg, dec_deg]       # ra in [0, 360)
def icrs_to_azel(ra_deg, dec_deg, frame) -> tuple[az_deg, el_deg]  # az [0, 360)
def azel_to_icrs(az_deg, el_deg, frame) -> tuple[ra_deg, dec_deg]
```

All array helpers accept scalars or numpy arrays (broadcast).

## Shadow model

The Sun's rays are parallel, so Earth's shadow is a cylinder behind the WGS84
ellipsoid. Stretching z by 1/(1−f) turns the ellipsoid into a sphere of radius a
and keeps the cylinder a (circular) cylinder. Earth plus shadow is convex, so a
line of sight from the ground leaves it exactly once. That gives one number per
direction, the *exit altitude*: everything above it is sunlit.

Altitudes are measured along the geocentric radius, within 40 m of geodetic
height. Penumbra and refraction are left out. GEO is not a shell but the
geostationary belt, seen with the observer's parallax.

## Python API: `skymap/sunlight.py`

```python
REGIMES: tuple[Regime, ...]     # key, name, altitude_km, note, kind 'shell'|'belt'

def sun_direction(jd1, jd2=0.0) -> np.ndarray   # GCRS, apparent; (..., 3)
def sun_enu(frame: Frame) -> np.ndarray         # (3,)
def shadow_exit_altitude(direction_enu, sun, lat_deg) -> np.ndarray
    # (D, 3) directions, (T, 3) Suns -> (T, D) km; 0 = all lit, inf = never lit
def geo_belt(lat_deg, delta_lon_deg, sun) -> tuple[directions, lit]
def compute_night(time_utc, lat, lon, min_el_deg=10.0,
                  extra_altitude_km=None) -> Night
    # The night in progress, else the next one: sunset − 45 min to sunrise +
    # 45 min. Where the Sun does not set or rise: 24 h about solar midnight.
    # Raises ValueError for min_el_deg outside [0, 80] or a bad altitude.
```

## HTTP API: `skymap/server.py`

* `GET /` -> `static/index.html`; `GET /<file>` -> file from `static/`
  (no directory traversal; 404 otherwise). Correct Content-Type for
  .html/.js/.css/.svg/.png/.ico/.json. `Cache-Control: no-store`.
* `GET /api/frame?time=<ISO|now>&lat=<deg>&lon=<deg>[&dut1=<s>]` ->
  `200 application/json`:

```json
{
  "time_utc": "2026-10-20T17:07:00.000Z",
  "lat_deg": 40.0, "lon_deg": -105.0,
  "matrix": [[e_x, e_y, e_z], [n_x, n_y, n_z], [u_x, u_y, u_z]],
  "jd_utc": 2461334.21319, "jd_tt": 2461334.21399, "jd_ut1": 2461334.21319,
  "tai_utc_s": 37.0, "dut1_s": 0.0,
  "era_deg": 0.0, "gmst_deg": 0.0, "gast_deg": 0.0,
  "lmst_deg": 0.0, "last_deg": 0.0,
  "sun_enu": [e, n, u]
}
```

* `GET /api/night?time=<ISO|now>&lat=<deg>&lon=<deg>[&min_el=<deg>][&alt=<km>]`
  -> the night as evenly spaced samples (`null` where the GEO belt is not
  visible, and for events that do not happen). The answer holds for every time
  in `[valid_from_utc, valid_to_utc)`, so the browser asks once per night.

```json
{
  "kind": "night | polar_day | polar_night | cycle",
  "start_utc": "...", "end_utc": "...", "midnight_utc": "...",
  "valid_from_utc": "...", "valid_to_utc": "...",
  "events": {"sunset": "...", "civil_dusk": "...", "sunrise": "..."},
  "step_s": 157.2, "min_el_deg": 10.0,
  "sun_el_deg": [], "zenith_exit_km": [],
  "regimes": [{"key": "leo400", "name": "LEO", "altitude_km": 400.0,
               "note": "ISS", "kind": "shell", "lit": []}]
}
```

  Bad/missing parameters -> `400 {"error": "<message>"}`.
* `main(argv=None)`: CLI `skymap [--host 127.0.0.1] [--port 8765] [--no-browser]`.
  If the port is busy, fall back to an OS-assigned port. Prints the URL and
  opens it in the default browser unless `--no-browser`.
* `make_server(host, port) -> ThreadingHTTPServer` for tests.

## Front end: `src/skymap/static/`

`index.html`, `style.css`, `app.js`, `shadow.js`, `scene.js`, `view3d.js`,
`land.png` (no build step, no external CDN). `shadow.js` and `scene.js` have no
DOM access, so the tests can run them.
Projections are radial functions of zenith distance z (Lambert equal-area,
stereographic, azimuthal equidistant, orthographic). Default orientation is
"looking up": North at top, East on the left.

### 3D view

* `scene.js`: pure geometry. Positions are km in Earth-fixed axes with the
  observer at longitude 0, as in `shadow.js`. A camera is
  `{center: 'earth' | 'site', az, el, dist}`. About the Earth, `az` is measured
  from the Sun, so the shadow stays put; about the site, from north.
* `view3d.js`: two stacked canvases sharing one camera. The lower is a WebGL 2
  fragment shader that intersects each pixel's ray with the Earth, the shells
  (ellipsoids) and the shadow cylinder, and blends them front to back; no meshes
  and no sorting. The upper is a 2D canvas for lines and labels, with Earth's
  occlusion worked out in `scene.js`. Without WebGL 2 only the upper one is drawn.
* The shadow test exists a third time, in the shader (`sunlit`, `shadowSpan`).
  Change it together with `sunlight.py` and `shadow.js`; the tests cannot run it.
* Shells that enclose the camera are skipped, unless only one is shown.
* URL hash: `show` (sky, 3d, both), `shells` (sky, all), `cam` (center,az,el,dist).
