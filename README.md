# Skymap

An interactive all-sky chart that draws the **ICRF (ICRS) RA/Dec grid in your
local Az/El sky** for any latitude, longitude and time. Zenith is at the centre,
the horizon is the outer ring. By default North is at the top and East on the
left, as when you look up at the sky.

It also shows **which orbital altitudes are sunlit in each part of your sky**,
and how that changes from sunset to sunrise, on the chart and in a **3D view** of
the Earth, its shadow and the orbits.

![Skymap with the sky map and the 3D view side by side, above the night timeline](docs/overview.webp)

*San Francisco, about 1 h 45 min after sunset. Low orbits are still sunlit in the west
(gold) and already in Earth's shadow in the east.*

**What you can do with it**

* See where any RA/Dec falls in your sky, now or at any time from 1600 to 2500.
* See which altitudes, from 400 km up to GEO, are in sunlight in each direction.
* Follow a whole night on the timeline, or press *Play* and watch it.
* Look at Earth's shadow from outside, to scale, from any angle.
* Run it on your computer, or on a Raspberry Pi for every device on your network.

## Run it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), which also
installs Python 3.13 if you don't have it. In this folder:

```bash
uv run skymap
```

This starts a local server on <http://127.0.0.1:8765> and opens your browser.
Options: `--port N` (0 = any free port), `--host`, `--no-browser`, `--verbose`.

If `uv run skymap` says `No module named 'skymap'`, use:

```bash
uv run main.py
```

Same app, same options. The error happens when the project sits in an
iCloud-synced folder (like `~/Documents`): iCloud marks the files in `.venv`
hidden, and Python 3.13+ skips hidden `.pth` files, so it never sees the
editable install. `main.py` adds `src/` to the import path itself. Another fix
is to move the project out of iCloud-synced folders.

## Run it on a Raspberry Pi

This runs Skymap in a Docker container on the Pi, for any device on your network.
You need a Pi with a **64-bit** OS (`uname -m` prints `aarch64`); NumPy has no
ready-made package for 32-bit ARM.

1. **On the Pi**, install Docker if it is not there yet
   ([official instructions](https://docs.docker.com/engine/install/debian/)), and
   allow your user to run it. Then log out and in again.

   ```bash
   curl -fsSL https://get.docker.com | sh
   ```

   ```bash
   sudo usermod -aG docker $USER
   ```

2. **On your computer**, in this folder, copy the project over. Replace
   `pi@raspberrypi.local` with your Pi's user and name.

   ```bash
   rsync -av --exclude .venv --exclude __pycache__ --exclude .pytest_cache ./ pi@raspberrypi.local:skymap/
   ```

3. **On the Pi**, build and start it. It starts again by itself after a reboot.

   ```bash
   cd ~/skymap && docker compose up -d --build
   ```

4. Open `http://raspberrypi.local:8765/` on any device on your network.

To update, repeat steps 2 and 3. To see the log use `docker compose logs`; to stop,
`docker compose down`. To use another port, edit `compose.yaml`.

Good to know:

* Anyone on your network can open it; there is no password. The container cannot
  write files and has no privileges, but do not forward its port to the internet.
* *Use my location* does not work from other devices, because browsers share a
  location only over HTTPS or on `localhost`. Enter your latitude and longitude
  once and bookmark the page: the address keeps them.
* The time comes from the device you view it on, not from the Pi's clock.

## What you see

![The sky map: RA/Dec and Az/El grids, shaded by which orbits are sunlit](docs/sky-map.webp)

| Element | Style | Labels |
|---|---|---|
| Elevation circles | solid green | along the upper-right diagonal: `0°`, `15°`, … |
| Azimuth lines | dashed green | around the rim: `0°`, `30°`, … (from N, through E) |
| Cardinal points | gold letters | N, NE, E, SE, S, SW, W, NW |
| Hour circles (RA) | blue dots | `0h`, `2h`, …, placed between Dec circles, nearest the equator where visible |
| Dec circles | blue dots | `+30°`, `0°`, `−30°`, …, placed near the meridian between hour circles |
| Celestial equator | brighter blue dots | `0°` |
| NCP / SCP | small ring | ICRS poles, where the hour circles converge |
| Zenith | red bullseye | |
| Ecliptic (optional) | dashed amber | J2000 ecliptic |

Move the cursor over the chart to read the Az/El and RA/Dec under it, and the
altitude above which that line of sight is sunlit. The
**Frame** panel shows UTC, local apparent/mean sidereal time (LAST/LMST),
GAST, GMST, Earth rotation angle, JD(UTC), JD(TT), TAI−UTC and UT1−UTC.

## Sunlight and Earth's shadow

After sunset the ground is dark, but satellites overhead can still be in
sunlight. A line of sight leaves Earth's shadow at one altitude, and everything
beyond that point is sunlit.

**On the chart**

* The sky is shaded by the lowest orbit that is sunlit there. Bright gold means
  sunlit from below 400 km up; black means dark even at 20,200 km.
* The gold contours are the edges of Earth's shadow at 400, 550, 800, 1,200,
  2,000 and 20,200 km. A satellite at that altitude is lit on the Sun's side of
  its contour and eclipsed on the Anti-Sun side.
* The GEO belt is solid where satellites are sunlit and dashed where they are
  eclipsed. That happens only within about three weeks of the equinoxes, for up
  to 70 minutes a night.
* The Sun is drawn where it is. While it is below the horizon, a dot on the rim
  shows its bearing and the label its elevation.

**In 3D**

![The 3D view from the side: LEO shells gold in sunlight and blue in Earth's shadow](docs/shells-3d.webp)

Choose *3D* or *Both* above the chart. Everything is to scale and uses the same
time, place and altitudes as the chart.

* Gold is an orbit in sunlight, blue is the same orbit in Earth's shadow. The
  bright line between them is the shadow's edge, the same contour as on the chart.
* The dark blue column is the shadow itself, stretching away from the Sun.
* *My sky's shells* shows only the part of each altitude that is in your sky,
  as domes over your site. *Whole shells* shows each altitude all around the Earth.
* The line rising from your site goes straight up: blue where it is in shadow,
  gold from the altitude at which it reaches sunlight. In *Both*, move the cursor
  over the chart to point the line there instead. Move it over a shell in 3D and
  a ring marks the same direction on the chart.
* The GEO belt is thick where it is in your sky, and dashed blue where eclipsed.
* Drag to turn, scroll or pinch to zoom, or use the buttons. *My sky* circles
  your site: the ground stays still and the shadow sweeps over it. The other
  views circle the Earth: the shadow stays still and the Earth turns under it.
  *LEO*, *MEO* and *GEO* zoom out until those orbits fit.
* Press *Play* to watch the night go by, or click a regime in the timeline to
  see that altitude alone. A shell that surrounds the camera is left out.

The 3D view needs WebGL 2, which current browsers have. The drawing happens on
the device you view it on, not on the server.

**GEO eclipses**

![Near the March equinox, part of the GEO belt passes through Earth's shadow](docs/geo-eclipse.webp)

Around the equinoxes the GEO belt runs through Earth's shadow. Here GEO is
selected in the timeline, and the eclipsed part is dashed on the chart and in 3D.
The GEO bar dims only slightly, because about a tenth of the belt is dark at a
time; the percentage at the right of the row shows it.

**In the night timeline**

* Each row is an orbital regime, from GEO down to LEO 400 km. Brightness is the
  share of your sky, by solid angle, in which that altitude is sunlit (for GEO,
  the share of the visible belt). The bare background means exactly none.
* The bottom row is the state of your own sky, from day through civil, nautical
  and astronomical twilight to night.
* Drag along the timeline to change the time, or hover for exact values. Click a
  regime's name to show only that altitude on the chart; click again for all.

Sunlit is not the same as visible: you also need a dark enough sky and a bright
enough satellite.

**Model.** "Sunlit" means that the centre of the Sun is in view past a solid
WGS84 Earth. The penumbra is left out: the Sun's radius of 0.27° moves the edge
overhead by about ±10 km at the end of astronomical twilight, and a LEO
satellite takes roughly 10 s to cross it. So is the bending and dimming of
sunlight in the atmosphere. Sunset and sunrise use the standard −0.833° and a
sea-level horizon.

## Controls

* **Observer**: preset sites, latitude/longitude sliders or exact numbers
  (east-positive longitude), or *Use my location* (browser geolocation).
* **Time**: enter it in UTC or your browser's local time zone, scrub with the
  time-of-day slider, step ±10 min / ±1 h / ±1 d, or press *Play* (real time up
  to 6 h per second). *Now* jumps to the current time.
* **Sunlight**: turn the shading, GEO belt and timeline on or off; track one more
  altitude of your choice (100–400,000 km); choose the lowest elevation that
  counts as your sky in the timeline and in 3D (default 10°).
* **View**: Lambert equal-area (default), stereographic, azimuthal
  equidistant or orthographic projection; which direction is at the top; looking
  up (E left of N) or looking down (E right of N); grid spacing for RA, Dec, Az
  and El; layer toggles, including a view that extends 20° below the horizon.
* The full state is kept in the URL hash, so you can bookmark or share a view.
* Keyboard: <kbd>Space</kbd> play/pause, <kbd>←</kbd>/<kbd>→</kbd> ±10 min
  (with <kbd>Shift</kbd>: ±1 h), <kbd>N</kbd> now.

## How it works

All the astronomy runs in Python (`src/skymap/frames.py`), using pyerfa (the
IAU SOFA routines):

```
M = R_enu(lat, lon) · C2T(TT, UT1)        # ICRS → local East/North/Up
C2T = erfa.c2t06a                          # bias + IAU 2006 precession + IAU 2000A nutation + Earth rotation
az = atan2(E, N), el = atan2(U, hypot(E, N))
```

For each time and location the browser fetches this one 3×3 matrix from
`/api/frame`. It then rotates the precomputed ICRS grid, projects it and draws
it on a canvas, so the chart re-renders at frame rate during animation.

`src/skymap/sunlight.py` finds the Sun and samples a whole night for the timeline
(`/api/night`). The shadow contours are drawn from the Sun's direction by
`static/shadow.js`, the browser's copy of the same geometry. The 3D view
(`static/view3d.js`) ray-traces the Earth, shells and shadow in a WebGL shader
and draws lines and labels over it with the camera in `static/scene.js`. The land
outlines are from Natural Earth (public domain); `tools/make_land.py` rebuilds them.

The grid is a coordinate frame, not a list of star positions, so the transform
is a pure rotation. Left out on purpose: annual aberration (≤ 20.5″), diurnal
aberration (≤ 0.3″), light deflection and refraction. UT1 = UTC and polar
motion are taken as zero by default (`dut1` can be passed to the API). UTC →
TT uses erfa's leap-second table. Valid years are 1600–2500.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the module and HTTP interfaces.

## Tests

```bash
uv run pytest
```

The suite checks the backend against astropy, used as an independent
reference that runs offline on its bundled IERS-B table. It covers:

* rotation accuracy, by sending the same direction through astropy's
  GCRS → AltAz path;
* sidereal times and time scales, including leap seconds;
* pole and equator geometry, and input validation;
* the Sun's position, and sunset, sunrise and twilight times;
* the shadow, against a separate test of whether the line from a satellite to
  the Sun hits the WGS84 ellipsoid;
* `shadow.js`, run in V8 (`mini-racer`) and compared with the Python version;
* `scene.js`, the 3D view's camera, shells and occlusion, against erfa and the
  same WGS84 line-of-sight test (the shader itself is not covered);
* the HTTP server, including path-traversal protection.

## Layout

```
Dockerfile, compose.yaml container for a Raspberry Pi
main.py                  launcher that does not need the editable install
src/skymap/frames.py     time scales, ICRS → ENU rotation, coordinate helpers
src/skymap/sunlight.py   Sun direction, Earth's shadow, summary of a night
src/skymap/server.py     stdlib HTTP server + /api/frame, /api/night, CLI entry point
src/skymap/static/       index.html, style.css, app.js, shadow.js, scene.js, view3d.js, land.png
                         (no build step, no CDN)
tools/make_land.py       rebuilds land.png
docs/                    screenshots for this README
tests/                   astropy-referenced validation suite
```

## License

[MIT](LICENSE). The land outlines are from Natural Earth, which is in the public
domain.
