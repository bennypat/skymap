/*
 * Skymap front end.
 *
 * The server supplies one 3x3 rotation matrix per (time, lat, lon) that maps
 * ICRS unit vectors to local East/North/Up, with the direction of the Sun, and
 * a summary of which orbital altitudes are sunlit through the night. Everything
 * here is linear algebra (Earth's shadow is in shadow.js), an azimuthal
 * projection of zenith distance, and canvas drawing. The 3D view is in view3d.js.
 */
'use strict';

(() => {
  const DEG = Math.PI / 180;
  const RAD = 180 / Math.PI;
  const OBLIQUITY_J2000 = 84381.406 / 3600; // IAU 2006, degrees
  const LABEL_MIN_EL = 4; // degrees; grid labels are not placed lower than this

  const COLORS = {
    bg: '#000',
    azel: '#2f6f4e',
    azelBelow: '#22513a',
    horizon: '#4a9a70',
    radec: '#7088b4',
    equator: '#9db3e0',
    ecliptic: '#c99a45',
    zenith: '#d23b3b',
    compass: '#cfca7c',
    azelLabel: '#8fbf9f',
    radecLabel: '#aec2ea',
    pole: '#d8e2ff',
    halo: 'rgba(0, 0, 0, 0.92)',
    ground: 'rgba(14, 10, 4, 0.62)',
    shadowEdge: 'rgba(230, 190, 90, 0.75)',
    shadowLabel: '#f0d795',
    geo: '#f3e8c4',
    geoDark: '#857b5f',
    sun: '#ffd75e',
    night: '#0a0e0c',
  };

  // Sky fill where every tracked shell is sunlit; it darkens to black in equal
  // steps as more of them fall into shadow.
  const BAND_RGB = [92, 68, 18];

  // Sunlit fraction in the timeline. Exactly zero is the bare background, so the
  // moment an altitude goes completely dark is visible.
  const LIT_RAMP = [[0, [42, 33, 14]], [0.5, [128, 96, 28]], [1, [232, 187, 72]]];

  // Sky phases by Sun-centre elevation, brightest first.
  const PHASES = [
    { min: -0.833, name: 'Day', short: 'Day', color: '#9fb2c6', ink: '#0a0e12' },
    { min: -6, name: 'Civil twilight', short: 'Civil', color: '#657a93', ink: '#fff' },
    { min: -12, name: 'Nautical twilight', short: 'Nautical', color: '#435468', ink: '#fff' },
    { min: -18, name: 'Astronomical twilight', short: 'Astro.', color: '#293543', ink: '#dfe6ee' },
    { min: -91, name: 'Night', short: 'Night', color: '#141b23', ink: '#b9c4d0' },
  ];

  const NIGHT_ROW = 16; // px; the row heights in style.css match
  const NIGHT_GAP = 2;
  const NIGHT_AXIS = 18;

  const FONT_FAMILY = 'ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';

  // Radial functions of zenith distance z (radians); `inv` maps back.
  const PROJECTIONS = {
    lambert: { f: (z) => 2 * Math.sin(z / 2), inv: (r) => 2 * Math.asin(Math.min(1, r / 2)), zMax: 180 },
    stereographic: { f: (z) => 2 * Math.tan(z / 2), inv: (r) => 2 * Math.atan(r / 2), zMax: 160 },
    equidistant: { f: (z) => z, inv: (r) => r, zMax: 180 },
    orthographic: { f: (z) => Math.sin(z), inv: (r) => Math.asin(Math.min(1, r)), zMax: 90 },
  };

  const PRESETS = [
    { name: 'Royal Observatory, Greenwich', lat: 51.4769, lon: -0.0005 },
    { name: 'Boulder, Colorado', lat: 40.015, lon: -105.2705 },
    { name: 'Mauna Kea, Hawaii', lat: 19.8207, lon: -155.4681 },
    { name: 'Cerro Paranal, Chile', lat: -24.6272, lon: -70.4042 },
    { name: 'Sydney, Australia', lat: -33.8688, lon: 151.2093 },
    { name: 'Tokyo, Japan', lat: 35.6762, lon: 139.6503 },
    { name: 'Equator, prime meridian', lat: 0, lon: 0 },
    { name: 'North Pole', lat: 90, lon: 0 },
    { name: 'South Pole', lat: -90, lon: 0 },
  ];

  const LAYERS = ['showAzEl', 'showRaDec', 'showLabels', 'showEcliptic', 'showBelow'];
  const SUN_LAYERS = ['showShadow', 'showGeo', 'showNight'];

  const VIEWS = ['sky', '3d', 'both'];
  const SHELLS_3D = ['sky', 'all'];

  const state = {
    lat: PRESETS[0].lat,
    lon: PRESETS[0].lon,
    timeMs: Date.now(),
    tz: 'utc',
    projection: 'lambert',
    upAz: 0,
    mirror: 'sky',
    raStep: 2,
    decStep: 15,
    azStep: 30,
    elStep: 15,
    showAzEl: true,
    showRaDec: true,
    showLabels: true,
    showEcliptic: false,
    showBelow: false,
    showShadow: true,
    showGeo: true,
    showNight: true,
    minEl: 10,
    customAlt: null, // km, an extra altitude to track
    focus: null, // key of the only regime to show on the chart
    show: 'sky', // which view: see VIEWS
    shells3d: 'sky', // shells over the observer's sky, or all around the Earth
    cam: null, // 3D camera, see scene.js; null = the default for the site and time
    playing: false,
    speed: 600,
  };

  let frame = null; // last /api/frame response
  let M = null; // Float64Array(9), row-major ICRS -> ENU
  let grid = null;
  let sun = null; // { enu, az, el } in degrees
  let geo = null; // SkymapShadow geometry for this site and Sun
  let night = null; // last /api/night response, with times as epoch ms
  let regimes = []; // tracked altitudes, lowest first

  const $ = (id) => document.getElementById(id);
  const canvas = $('sky');
  const ctx = canvas.getContext('2d');
  const view = { w: 0, h: 0, dpr: 1 };

  // ---------------------------------------------------------------- math

  const wrap360 = (d) => ((d % 360) + 360) % 360;
  const wrap180 = (d) => wrap360(d + 180) - 180;
  const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));

  function radecVec(raDeg, decDeg, out, i) {
    const ra = raDeg * DEG;
    const dec = decDeg * DEG;
    const c = Math.cos(dec);
    out[i] = c * Math.cos(ra);
    out[i + 1] = c * Math.sin(ra);
    out[i + 2] = Math.sin(dec);
  }

  /** ICRS unit vector -> [e, n, u]. */
  function toENU(x, y, z) {
    return [
      M[0] * x + M[1] * y + M[2] * z,
      M[3] * x + M[4] * y + M[5] * z,
      M[6] * x + M[7] * y + M[8] * z,
    ];
  }

  /** [e, n, u] -> ICRS unit vector (transpose of the rotation). */
  function fromENU(e, n, u) {
    return [
      M[0] * e + M[3] * n + M[6] * u,
      M[1] * e + M[4] * n + M[7] * u,
      M[2] * e + M[5] * n + M[8] * u,
    ];
  }

  function radecToENU(raDeg, decDeg) {
    const v = [0, 0, 0];
    radecVec(raDeg, decDeg, v, 0);
    return toENU(v[0], v[1], v[2]);
  }

  // ---------------------------------------------------------------- view

  function updateView() {
    const proj = PROJECTIONS[state.projection];
    const zMaxDeg = Math.min(proj.zMax, state.showBelow ? 110 : 90);
    const narrow = Math.min(view.w, view.h) < 520;
    // Compass letters sit outside the azimuth numbers when those are shown.
    view.compassGap = state.showLabels && state.showAzEl ? (narrow ? 22 : 30) : 8;
    const margin = view.compassGap + (narrow ? 16 : 24);
    view.proj = proj;
    view.zMaxDeg = zMaxDeg;
    view.sinElMin = Math.cos(zMaxDeg * DEG);
    view.cosElMin = Math.sin(zMaxDeg * DEG);
    view.cx = view.w / 2;
    view.cy = view.h / 2;
    view.rOuter = Math.max(40, Math.min(view.w, view.h) / 2 - margin);
    view.k = view.rOuter / proj.f(zMaxDeg * DEG);
    view.rHorizon = view.k * proj.f(Math.PI / 2);
    view.m = state.mirror === 'sky' ? -1 : 1;
    view.cu = Math.cos(state.upAz * DEG);
    view.su = Math.sin(state.upAz * DEG);
  }

  const radiusAtEl = (elDeg) => view.k * view.proj.f((90 - elDeg) * DEG);

  /** Screen position of an ENU direction (need not be unit length). */
  function projectENU(e, n, u, out) {
    return placeAt(e, n, view.k * view.proj.f(Math.atan2(Math.hypot(e, n), u)), out);
  }

  /**
   * Like projectENU above the horizon, but with radii that keep growing below
   * it in every projection, so that a closed curve on the sky stays one here.
   */
  function projectOutline(e, n, u, out) {
    const z = Math.atan2(Math.hypot(e, n), u);
    const beyond = Math.max(0, z - Math.PI / 2);
    return placeAt(e, n, view.k * (view.proj.f(z - beyond) + beyond), out);
  }

  /** Point `r` px from the chart centre, toward horizontal direction (e, n). */
  function placeAt(e, n, r, out) {
    const h = Math.hypot(e, n);
    let sa = 0;
    let ca = 1;
    if (h > 1e-12) {
      // a = az - upAz, with az = atan2(e, n)
      sa = (e * view.cu - n * view.su) / h;
      ca = (n * view.cu + e * view.su) / h;
    }
    out.x = view.cx + view.m * r * sa;
    out.y = view.cy - r * ca;
    return out;
  }

  function projectAzEl(azDeg, elDeg, out = {}) {
    const az = azDeg * DEG;
    const el = elDeg * DEG;
    return projectENU(Math.cos(el) * Math.sin(az), Math.cos(el) * Math.cos(az), Math.sin(el), out);
  }

  /** Screen -> {az, el} in degrees, or null outside the chart. */
  function unproject(x, y) {
    if (!view.proj) return null; // the chart has not been drawn yet
    const dx = (x - view.cx) * view.m;
    const dy = view.cy - y;
    const r = Math.hypot(dx, dy);
    if (r > view.rOuter + 0.5) return null;
    const z = view.proj.inv(r / view.k);
    return { az: wrap360(Math.atan2(dx, dy) * RAD + state.upAz), el: 90 - z * RAD };
  }

  // ---------------------------------------------------------------- grid geometry

  function buildGrid() {
    const raLines = [];
    const nRa = Math.round(24 / state.raStep);
    for (let i = 0; i < nRa; i++) {
      const raH = i * state.raStep;
      const n = 181;
      const vecs = new Float64Array(n * 3);
      for (let j = 0; j < n; j++) radecVec(raH * 15, -90 + j, vecs, 3 * j);
      raLines.push({ raH, vecs, n });
    }

    const decLines = [];
    const kMax = Math.ceil(90 / state.decStep) - 1;
    for (let k = -kMax; k <= kMax; k++) {
      const dec = k * state.decStep;
      const n = 361;
      const vecs = new Float64Array(n * 3);
      for (let j = 0; j < n; j++) radecVec(j, dec, vecs, 3 * j);
      decLines.push({ dec, vecs, n });
    }

    const n = 361;
    const ecl = new Float64Array(n * 3);
    const ce = Math.cos(OBLIQUITY_J2000 * DEG);
    const se = Math.sin(OBLIQUITY_J2000 * DEG);
    for (let j = 0; j < n; j++) {
      const l = j * DEG;
      ecl[3 * j] = Math.cos(l);
      ecl[3 * j + 1] = Math.sin(l) * ce;
      ecl[3 * j + 2] = Math.sin(l) * se;
    }

    grid = { raLines, decLines, ecliptic: { vecs: ecl, n } };
  }

  const _p = { x: 0, y: 0 };
  const _q = { x: 0, y: 0 };

  /**
   * Add a sampled ICRS curve to the current path, keeping only the part above
   * the lower chart limit. Crossing points are placed exactly on the limit.
   */
  function traceCurve(vecs, n) {
    const sMin = view.sinElMin;
    let pe = 0;
    let pn = 0;
    let pu = 0;
    let pin = false;
    for (let i = 0; i < n; i++) {
      const x = vecs[3 * i];
      const y = vecs[3 * i + 1];
      const z = vecs[3 * i + 2];
      const e = M[0] * x + M[1] * y + M[2] * z;
      const nn = M[3] * x + M[4] * y + M[5] * z;
      const u = M[6] * x + M[7] * y + M[8] * z;
      const inside = u >= sMin;
      if (i > 0 && inside !== pin) {
        const t = (sMin - pu) / (u - pu);
        const qe = pe + t * (e - pe);
        const qn = pn + t * (nn - pn);
        const h = Math.hypot(qe, qn) || 1;
        projectENU((qe / h) * view.cosElMin, (qn / h) * view.cosElMin, sMin, _q);
        if (pin) {
          ctx.lineTo(_q.x, _q.y);
        } else {
          ctx.moveTo(_q.x, _q.y);
        }
      }
      if (inside) {
        projectENU(e, nn, u, _p);
        if (i === 0) ctx.moveTo(_p.x, _p.y);
        else ctx.lineTo(_p.x, _p.y);
      }
      pe = e;
      pn = nn;
      pu = u;
      pin = inside;
    }
  }

  // ---------------------------------------------------------------- labels

  /** Greedy label placement: lower-priority labels that would overlap are skipped. */
  class LabelLayer {
    constructor(ctx, view) {
      this.ctx = ctx;
      this.view = view; // w, h and the centre cx, cy
      this.items = [];
    }

    /**
     * Place `text` centred on (x, y). With `radial`, the box is pushed outward
     * from the chart centre so its nearest edge sits `radial` px past (x, y);
     * a negative value pushes it inward.
     */
    add(text, x, y, { size = 11, weight = 500, color, force = false, radial = 0, pad = 2 } = {}) {
      const { ctx, view } = this;
      const font = `${weight} ${size}px ${FONT_FAMILY}`;
      ctx.font = font;
      const w = ctx.measureText(text).width;
      const h = size;
      if (radial) {
        const dx = x - view.cx;
        const dy = y - view.cy;
        const d = Math.hypot(dx, dy) || 1;
        const ux = dx / d;
        const uy = dy / d;
        const half = Math.abs(ux) * (w / 2) + Math.abs(uy) * (h / 2);
        const shift = radial + Math.sign(radial) * half;
        x += ux * shift;
        y += uy * shift;
      }
      const box = { x0: x - w / 2 - pad, y0: y - h / 2 - pad, x1: x + w / 2 + pad, y1: y + h / 2 + pad };
      if (box.x0 < 0 || box.y0 < 0 || box.x1 > view.w || box.y1 > view.h) {
        if (!force) return false;
      }
      if (!force) {
        for (const it of this.items) {
          const b = it.box;
          if (box.x0 < b.x1 && box.x1 > b.x0 && box.y0 < b.y1 && box.y1 > b.y0) return false;
        }
      }
      this.items.push({ text, x, y, font, color, box });
      return true;
    }

    draw() {
      const { ctx } = this;
      ctx.save();
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.lineJoin = 'round';
      ctx.lineWidth = 3.5;
      ctx.strokeStyle = COLORS.halo;
      for (const it of this.items) {
        ctx.font = it.font;
        ctx.strokeText(it.text, it.x, it.y + 0.5);
        ctx.fillStyle = it.color;
        ctx.fillText(it.text, it.x, it.y + 0.5);
      }
      ctx.restore();
    }
  }

  const fmtSigned = (d) => (d > 0 ? `+${d}°` : d < 0 ? `−${Math.abs(d)}°` : '0°');

  function compassLabels(labels) {
    const names = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'];
    for (let i = 0; i < 8; i++) {
      const cardinal = i % 2 === 0;
      const p = projectAzEl(i * 45, 90 - view.zMaxDeg);
      labels.add(names[i], p.x, p.y, {
        size: cardinal ? 17 : 12,
        weight: cardinal ? 650 : 550,
        color: COLORS.compass,
        radial: view.compassGap,
        force: true,
      });
    }
  }

  function azElLabels(labels) {
    for (let az = 0; az < 360; az += state.azStep) {
      const p = projectAzEl(az, 90 - view.zMaxDeg);
      labels.add(`${az}°`, p.x, p.y, { size: 10, color: COLORS.azelLabel, radial: 4 });
    }
    // Elevation labels run along a screen diagonal midway between two spokes.
    const theta = (Math.round(45 / state.azStep - 0.5) + 0.5) * state.azStep;
    const azLab = wrap360(state.upAz + view.m * theta);
    const elFirst = Math.ceil((90 - view.zMaxDeg) / state.elStep) * state.elStep;
    for (let el = elFirst; el < 90 - 1e-9; el += state.elStep) {
      const p = projectAzEl(azLab, el);
      const text = el < 0 ? fmtSigned(Math.round(el)) : `${Math.round(el)}°`;
      labels.add(text, p.x, p.y, { size: 10.5, color: COLORS.azelLabel });
    }
  }

  function raDecLabels(labels) {
    const sinMin = Math.sin(LABEL_MIN_EL * DEG);
    const raStepDeg = state.raStep * 15;

    // Dec circles: label near culmination, midway between two hour circles.
    for (const L of grid.decLines) {
      let best = -2;
      let bestRa = 0;
      for (let j = 0; j < L.n - 1; j += 2) {
        const u = M[6] * L.vecs[3 * j] + M[7] * L.vecs[3 * j + 1] + M[8] * L.vecs[3 * j + 2];
        if (u > best) {
          best = u;
          bestRa = j;
        }
      }
      const ra = (Math.floor(bestRa / raStepDeg) + 0.5) * raStepDeg;
      for (const raTry of [ra, ra - raStepDeg, ra + raStepDeg]) {
        const [e, n, u] = radecToENU(raTry, L.dec);
        if (u < sinMin) continue;
        projectENU(e, n, u, _p);
        if (labels.add(fmtSigned(L.dec), _p.x, _p.y, { size: 10.5, color: COLORS.radecLabel })) break;
      }
    }

    // Hour circles: label midway between two Dec circles, starting at the
    // equator and moving toward the visible pole until a free spot is found.
    const s = state.lat < 0 ? -1 : 1;
    const bands = [];
    for (let k = 0; (k + 0.5) * state.decStep < 90; k++) bands.push(s * (k + 0.5) * state.decStep);
    for (let k = 0; (k + 0.5) * state.decStep < 90; k++) bands.push(-s * (k + 0.5) * state.decStep);
    for (const L of grid.raLines) {
      for (const dec of bands) {
        const [e, n, u] = radecToENU(L.raH * 15, dec);
        if (u < sinMin) continue;
        projectENU(e, n, u, _p);
        if (labels.add(`${L.raH}h`, _p.x, _p.y, { size: 10.5, weight: 600, color: COLORS.radecLabel })) break;
      }
    }
  }

  // ---------------------------------------------------------------- drawing

  function strokeCircle(r) {
    ctx.beginPath();
    ctx.arc(view.cx, view.cy, r, 0, 2 * Math.PI);
    ctx.stroke();
  }

  function drawAzElGrid() {
    ctx.save();
    ctx.strokeStyle = COLORS.azel;
    ctx.lineWidth = 1.6;
    for (let el = state.elStep; el < 90 - 1e-9; el += state.elStep) strokeCircle(radiusAtEl(el));
    ctx.strokeStyle = COLORS.azelBelow;
    ctx.lineWidth = 1.1;
    for (let el = -state.elStep; el > 90 - view.zMaxDeg + 1e-9; el -= state.elStep) strokeCircle(radiusAtEl(el));

    ctx.strokeStyle = COLORS.azel;
    ctx.lineWidth = 1.3;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    for (let az = 0; az < 360; az += state.azStep) {
      const p = projectAzEl(az, 90 - view.zMaxDeg);
      ctx.moveTo(view.cx, view.cy);
      ctx.lineTo(p.x, p.y);
    }
    ctx.stroke();
    ctx.restore();
  }

  function drawRaDecGrid() {
    ctx.save();
    ctx.lineCap = 'round';
    ctx.setLineDash([0.1, 3.4]);
    ctx.strokeStyle = COLORS.radec;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (const L of grid.raLines) traceCurve(L.vecs, L.n);
    for (const L of grid.decLines) if (L.dec !== 0) traceCurve(L.vecs, L.n);
    ctx.stroke();

    const eq = grid.decLines.find((L) => L.dec === 0);
    if (eq) {
      ctx.strokeStyle = COLORS.equator;
      ctx.lineWidth = 2.2;
      ctx.setLineDash([0.1, 3.0]);
      ctx.beginPath();
      traceCurve(eq.vecs, eq.n);
      ctx.stroke();
    }
    ctx.restore();
  }

  function drawEcliptic(labels) {
    ctx.save();
    ctx.strokeStyle = COLORS.ecliptic;
    ctx.lineWidth = 1.4;
    ctx.setLineDash([7, 5]);
    ctx.beginPath();
    traceCurve(grid.ecliptic.vecs, grid.ecliptic.n);
    ctx.stroke();
    ctx.restore();

    // Label at the highest point of the ecliptic.
    const { vecs, n } = grid.ecliptic;
    let best = -2;
    let bi = 0;
    for (let j = 0; j < n; j++) {
      const u = M[6] * vecs[3 * j] + M[7] * vecs[3 * j + 1] + M[8] * vecs[3 * j + 2];
      if (u > best) {
        best = u;
        bi = j;
      }
    }
    if (best > Math.sin(LABEL_MIN_EL * DEG) && state.showLabels) {
      const [e, nn, u] = toENU(vecs[3 * bi], vecs[3 * bi + 1], vecs[3 * bi + 2]);
      projectENU(e, nn, u, _p);
      labels.add('Ecliptic', _p.x, _p.y - 11, { size: 10.5, color: COLORS.ecliptic });
    }
  }

  function drawPoles(labels) {
    for (const [z, name] of [[1, 'NCP'], [-1, 'SCP']]) {
      const [e, n, u] = toENU(0, 0, z);
      if (u < view.sinElMin) continue;
      projectENU(e, n, u, _p);
      ctx.save();
      ctx.strokeStyle = COLORS.pole;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.arc(_p.x, _p.y, 3.5, 0, 2 * Math.PI);
      ctx.stroke();
      ctx.restore();
      labels.add(name, _p.x + 18, _p.y - 10, { size: 10.5, weight: 650, color: COLORS.pole, force: true });
    }
  }

  /** Shells drawn on the chart: all of them, or just the one in focus. */
  function shownShells() {
    if (!state.showShadow || !geo) return [];
    return regimes.filter((r) => r.kind === 'shell' && (!state.focus || r.key === state.focus));
  }

  /** Sky fill where `dark` of the `n` shells shown are in shadow. */
  function bandColor(dark, n) {
    return `rgb(${BAND_RGB.map((c) => Math.round(c * (1 - dark / n))).join(', ')})`;
  }

  /** Edge of the Earth's shadow on each shell: the sky curve and its outline here. */
  function shadowEdges(shells) {
    if (!sun || sun.enu[2] >= 0) return []; // by day the whole sky is sunlit
    return shells.map((regime) => {
      const curve = SkymapShadow.shellBoundary(geo, regime.altitude_km);
      const path = new Path2D();
      for (let i = 0; i < curve.length; i += 3) {
        projectOutline(curve[i], curve[i + 1], curve[i + 2], _p);
        path.lineTo(_p.x, _p.y);
      }
      path.closePath();
      return { regime, curve, path };
    });
  }

  function drawShadowBands(shells, edges) {
    if (!shells.length) return;
    ctx.save();
    ctx.beginPath();
    ctx.arc(view.cx, view.cy, view.rHorizon, 0, 2 * Math.PI);
    ctx.fillStyle = bandColor(0, shells.length);
    ctx.fill();
    ctx.clip();
    // A higher shell's shadow always lies inside a lower one's.
    edges.forEach(({ path }, i) => {
      ctx.fillStyle = bandColor(i + 1, shells.length);
      ctx.fill(path);
    });
    ctx.restore();
  }

  function drawShadowEdges(edges) {
    ctx.save();
    ctx.beginPath();
    ctx.arc(view.cx, view.cy, view.rHorizon, 0, 2 * Math.PI);
    ctx.clip();
    ctx.strokeStyle = COLORS.shadowEdge;
    ctx.lineWidth = 1.2;
    for (const { path } of edges) ctx.stroke(path);
    ctx.restore();
  }

  const fmtKm = (km) => `${Math.round(km).toLocaleString('en-US')} km`;

  /** Try to label a sampled curve, working outward from sample `at` (a fraction). */
  function labelCurve(labels, dirs, text, color, at = 0.5) {
    const sinMin = Math.sin(LABEL_MIN_EL * DEG);
    const n = dirs.length / 3;
    const start = Math.floor(n * at);
    for (let k = 0; k < n; k += 8) {
      for (const i of k ? [start - k, start + k] : [start]) {
        if (!(dirs[3 * i + 2] >= sinMin)) continue; // too low, or off the end
        projectENU(dirs[3 * i], dirs[3 * i + 1], dirs[3 * i + 2], _p);
        if (labels.add(text, _p.x, _p.y, { size: 11, weight: 650, color })) return;
      }
    }
  }

  function drawGeoBelt() {
    const { dirs, lit } = SkymapShadow.geoBelt(geo);
    const paths = { true: new Path2D(), false: new Path2D() };
    for (let i = 1; i < lit.length; i++) {
      if (dirs[3 * i - 1] < 0 || dirs[3 * i + 2] < 0) continue;
      projectENU(dirs[3 * i - 3], dirs[3 * i - 2], dirs[3 * i - 1], _p);
      projectENU(dirs[3 * i], dirs[3 * i + 1], dirs[3 * i + 2], _q);
      const path = paths[lit[i]];
      if (i === 1 || lit[i - 1] !== lit[i] || dirs[3 * i - 4] < 0) path.moveTo(_p.x, _p.y);
      path.lineTo(_q.x, _q.y);
    }
    ctx.save();
    ctx.lineWidth = 2;
    ctx.strokeStyle = COLORS.geo;
    ctx.stroke(paths.true);
    ctx.strokeStyle = COLORS.geoDark;
    ctx.setLineDash([4, 3]);
    ctx.stroke(paths.false);
    ctx.restore();
    return dirs;
  }

  /** The Sun, or while it is down its bearing on the horizon and the anti-solar point. */
  function drawSun(labels) {
    const [e, n, u] = sun.enu;
    ctx.save();
    ctx.fillStyle = COLORS.sun;
    ctx.strokeStyle = COLORS.bg;
    ctx.lineWidth = 2;
    const up = u >= view.sinElMin;
    if (up) projectENU(e, n, u, _p);
    else placeAt(e, n, view.rHorizon, _p);
    ctx.beginPath();
    ctx.arc(_p.x, _p.y, up ? 7 : 5, 0, 2 * Math.PI);
    ctx.stroke();
    ctx.fill();
    const text = `Sun ${sun.el < 0 ? '−' : ''}${Math.abs(sun.el).toFixed(0)}°`;
    labels.add(text, _p.x, _p.y, { size: 11, weight: 650, color: COLORS.sun, radial: -9 });
    if (u < 0 && state.showShadow) {
      projectENU(-e, -n, -u, _p);
      ctx.strokeStyle = COLORS.shadowLabel;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(_p.x - 4, _p.y - 4);
      ctx.lineTo(_p.x + 4, _p.y + 4);
      ctx.moveTo(_p.x + 4, _p.y - 4);
      ctx.lineTo(_p.x - 4, _p.y + 4);
      ctx.stroke();
      // On the zenith side: parallax puts an eclipsed GEO satellite on the other.
      labels.add('Anti-Sun', _p.x, _p.y, { size: 10.5, color: COLORS.shadowLabel, radial: -8 });
    }
    ctx.restore();
  }

  function drawZenith() {
    ctx.save();
    ctx.strokeStyle = COLORS.zenith;
    ctx.lineWidth = 1.4;
    strokeCircle(9);
    strokeCircle(4.5);
    ctx.fillStyle = COLORS.zenith;
    ctx.beginPath();
    ctx.arc(view.cx, view.cy, 1.3, 0, 2 * Math.PI);
    ctx.fill();
    ctx.restore();
  }

  /** Where the cursor in the 3D view is on this chart. */
  function drawMark({ az, el }) {
    if (el < 90 - view.zMaxDeg) return;
    projectAzEl(az, el, _p);
    ctx.save();
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(_p.x, _p.y, 7, 0, 2 * Math.PI);
    ctx.stroke();
    ctx.restore();
  }

  function render() {
    renderQueued = false;
    if (state.show !== 'sky') view3d.invalidate();
    if (state.show === '3d') return;
    ctx.setTransform(view.dpr, 0, 0, view.dpr, 0, 0);
    ctx.fillStyle = COLORS.bg;
    ctx.fillRect(0, 0, view.w, view.h);
    if (view.w < 10 || view.h < 10) return;
    updateView();
    const labels = new LabelLayer(ctx, view);
    const shells = shownShells();
    const edges = shadowEdges(shells);

    ctx.save();
    ctx.beginPath();
    ctx.arc(view.cx, view.cy, view.rOuter + 0.5, 0, 2 * Math.PI);
    ctx.clip();

    drawShadowBands(shells, edges);
    if (state.showAzEl) drawAzElGrid();
    if (M && state.showRaDec) drawRaDecGrid();
    if (M && state.showEcliptic) drawEcliptic(labels);
    drawShadowEdges(edges);
    const showBelt = geo && state.showGeo && (!state.focus || state.focus === 'geo');
    const belt = showBelt ? drawGeoBelt() : null;

    if (view.zMaxDeg > 90) {
      // Dim everything below the horizon.
      ctx.fillStyle = COLORS.ground;
      ctx.beginPath();
      ctx.arc(view.cx, view.cy, view.rOuter + 1, 0, 2 * Math.PI);
      ctx.arc(view.cx, view.cy, view.rHorizon, 0, 2 * Math.PI, true);
      ctx.fill('evenodd');
    }
    ctx.restore();

    // Horizon and chart edge.
    ctx.save();
    ctx.strokeStyle = COLORS.horizon;
    ctx.lineWidth = 2;
    strokeCircle(view.rHorizon);
    if (view.zMaxDeg > 90) {
      ctx.strokeStyle = COLORS.azelBelow;
      ctx.lineWidth = 1;
      strokeCircle(view.rOuter);
    }
    ctx.restore();

    drawZenith();
    if (hover3d) drawMark(hover3d);
    if (M) drawPoles(labels);
    compassLabels(labels);
    if (sun && (state.showShadow || state.showGeo)) drawSun(labels);
    for (const { regime, curve } of edges) {
      // Label a shadow seen whole on its far side, clear of the eclipsed GEO belt.
      labelCurve(labels, curve, fmtKm(regime.altitude_km), COLORS.shadowLabel, curve[2] > 0 ? 0 : 0.5);
    }
    if (belt) labelCurve(labels, belt, 'GEO belt', COLORS.geo, 0.3);
    if (state.showLabels) {
      if (state.showAzEl) azElLabels(labels);
      if (M && state.showRaDec) raDecLabels(labels);
    }
    labels.draw();
  }

  let renderQueued = false;
  function scheduleRender() {
    if (renderQueued) return;
    renderQueued = true;
    requestAnimationFrame(render);
  }

  function resize() {
    const rect = canvas.getBoundingClientRect();
    view.dpr = window.devicePixelRatio || 1;
    view.w = rect.width;
    view.h = rect.height;
    canvas.width = Math.round(rect.width * view.dpr);
    canvas.height = Math.round(rect.height * view.dpr);
    render();
  }

  // ---------------------------------------------------------------- 3D view

  let hover = null; // last cursor position on the chart, in CSS px
  let hover3d = null; // what the cursor is on in the 3D view

  /** Direction traced in the 3D view: under the cursor on the chart, else straight up. */
  function sightLine() {
    const pos = hover3d ?? (hover && state.show === 'both' && unproject(hover.x, hover.y));
    if (!pos || pos.el < 0) return [0, 0, 1];
    const [az, el] = [pos.az * DEG, pos.el * DEG];
    return [Math.cos(el) * Math.sin(az), Math.cos(el) * Math.cos(az), Math.sin(el)];
  }

  // Cameras for the view buttons. The Sun is on the left where that makes sense.
  const LOW_ORBITS = 1.12 * (SkymapShadow.A + 2000);
  const CAMERAS = {
    site: () => ({ center: 'site', az: wrap360(90 - sun.az), el: 14, dist: 17500 }),
    side: (dist) => ({ center: 'earth', az: 90, el: 12, dist }),
    pole: (dist) => ({ center: 'earth', az: 90, el: state.lat < 0 ? -89.9 : 89.9, dist }),
    sun: (dist) => ({ center: 'earth', az: 0, el: sunDeclination(), dist }),
    night: (dist) => ({ center: 'earth', az: 180, el: -sunDeclination(), dist }),
  };
  const sunDeclination = () => Math.asin(clamp(geo.sun[2], -1, 1)) * RAD;

  function setCamera(name) {
    if (!geo) return;
    // Keep the zoom when going from one view of the Earth to another.
    const dist = state.cam?.center === 'earth' ? state.cam.dist : SkymapScene.fitDistance(LOW_ORBITS);
    state.cam = CAMERAS[name](dist);
    view3d.invalidate();
    scheduleHash();
  }

  /** Zoom out from the Earth's centre until everything up to `altKm` fits. */
  function fitAltitude(altKm) {
    if (!geo) return;
    const dist = SkymapScene.fitDistance(1.12 * (SkymapShadow.A + altKm));
    state.cam = state.cam?.center === 'earth' ? { ...state.cam, dist } : CAMERAS.side(dist);
    view3d.invalidate();
    scheduleHash();
  }

  const view3d = SkymapView3D.create({
    surface: $('globe'),
    overlay: $('globeLines'),
    LabelLayer,
    fmtKm,
    getScene() {
      if (!geo || state.show === 'sky') return null;
      state.cam ??= CAMERAS.site();
      return {
        geo,
        lon: frame.lon_deg,
        shells: shownShells(),
        skyOnly: state.shells3d === 'sky',
        showGeo: state.showGeo && (!state.focus || state.focus === 'geo'),
        minEl: state.minEl,
        sight: sightLine(),
        cam: state.cam,
      };
    },
    onCamera(cam) {
      state.cam = cam;
      scheduleHash();
    },
    onHover(found) {
      if (!found && !hover3d) return;
      hover3d = found;
      updateReadout3d();
      scheduleRender();
    },
  });
  $('noWebgl').hidden = view3d.renderer.ok;

  function updateReadout3d() {
    if (!geo) return;
    const lines = hover3d
      ? [
        ['Orbit', `${hover3d.regime.name} ${fmtKm(hover3d.regime.altitude_km)}`],
        ['Here', hover3d.lit ? 'sunlit' : "in Earth's shadow"],
        ...(hover3d.el >= 0
          ? [['Az', `${hover3d.az.toFixed(1)}°`], ['El', fmtEl(hover3d.el, 1)]]
          : [['Sky', 'below your horizon']]),
      ]
      : [['Overhead', `sunlit ${fmtSunlit(SkymapShadow.exitAltitude(geo, [0, 0, 1]))}`]];
    $('readout3d').replaceChildren(...lines.map(([k, v]) => readoutLine(k, v)));
  }

  function readoutLine(k, v) {
    const div = document.createElement('div');
    const key = document.createElement('span');
    key.className = 'k';
    key.textContent = k;
    div.append(key, v);
    return div;
  }

  // ---------------------------------------------------------------- formatting

  function fmtHMS(deg, dp = 1) {
    const scale = 10 ** dp;
    let t = Math.round(((wrap360(deg) / 15) * 3600) * scale) / scale;
    t %= 86400;
    const h = Math.floor(t / 3600);
    const m = Math.floor((t % 3600) / 60);
    const s = (t % 60).toFixed(dp).padStart(dp ? 3 + dp : 2, '0');
    return `${String(h).padStart(2, '0')}h ${String(m).padStart(2, '0')}m ${s}s`;
  }

  function fmtDMS(deg) {
    const sign = deg < 0 ? '−' : '+';
    const t = Math.round(Math.abs(deg) * 3600);
    const d = Math.floor(t / 3600);
    const m = Math.floor((t % 3600) / 60);
    const s = t % 60;
    return `${sign}${String(d).padStart(2, '0')}° ${String(m).padStart(2, '0')}′ ${String(s).padStart(2, '0')}″`;
  }

  const pad2 = (x) => String(x).padStart(2, '0');

  function fmtUTC(ms) {
    return new Date(ms).toISOString().replace('T', ' ').slice(0, 19) + ' UTC';
  }

  function fmtLocal(ms) {
    const d = new Date(ms);
    const tz = d.toLocaleTimeString(undefined, { timeZoneName: 'short' }).split(' ').pop();
    return `${d.getFullYear()}-${pad2(d.getMonth() + 1)}-${pad2(d.getDate())} ${pad2(d.getHours())}:${pad2(d.getMinutes())}:${pad2(d.getSeconds())} ${tz}`;
  }

  const fmtEl = (d, dp, width = 0) => `${d < 0 ? '−' : '+'}${Math.abs(d).toFixed(dp).padStart(width, '0')}°`;

  /** Where a line of sight is sunlit, given the altitude at which it leaves Earth's shadow. */
  function fmtSunlit(exitKm) {
    if (exitKm === 0) return 'at any altitude';
    return exitKm > 400000 ? 'only past 400,000 km' : `above ${fmtKm(exitKm)}`;
  }

  const phaseAt = (sunEl) => PHASES.find((p) => sunEl >= p.min);

  const fmtLat = (v) => `${Math.abs(v).toFixed(4)}° ${v >= 0 ? 'N' : 'S'}`;
  const fmtLon = (v) => `${Math.abs(v).toFixed(4)}° ${v >= 0 ? 'E' : 'W'}`;

  // ---------------------------------------------------------------- time <-> inputs

  /** Calendar fields of `ms` in the selected input time zone. */
  function fields(ms) {
    const d = new Date(ms);
    return state.tz === 'utc'
      ? { y: d.getUTCFullYear(), mo: d.getUTCMonth(), d: d.getUTCDate(), h: d.getUTCHours(), mi: d.getUTCMinutes(), s: d.getUTCSeconds() }
      : { y: d.getFullYear(), mo: d.getMonth(), d: d.getDate(), h: d.getHours(), mi: d.getMinutes(), s: d.getSeconds() };
  }

  function fromFields(f) {
    if (state.tz === 'utc') {
      const d = new Date(0);
      d.setUTCFullYear(f.y, f.mo, f.d);
      d.setUTCHours(f.h, f.mi, f.s, 0);
      return d.getTime();
    }
    const d = new Date(2000, 0, 1);
    d.setFullYear(f.y, f.mo, f.d);
    d.setHours(f.h, f.mi, f.s, 0);
    return d.getTime();
  }

  function toInputValue(ms) {
    const f = fields(ms);
    return `${String(f.y).padStart(4, '0')}-${pad2(f.mo + 1)}-${pad2(f.d)}T${pad2(f.h)}:${pad2(f.mi)}:${pad2(f.s)}`;
  }

  function parseInputValue(v) {
    const m = /^(\d{4,})-(\d{2})-(\d{2})T(\d{2}):(\d{2})(?::(\d{2})(?:\.\d+)?)?$/.exec(v);
    if (!m) return null;
    return fromFields({ y: +m[1], mo: +m[2] - 1, d: +m[3], h: +m[4], mi: +m[5], s: +(m[6] || 0) });
  }

  // ---------------------------------------------------------------- server

  /** Run `task` one at a time; calls made meanwhile collapse into one rerun. */
  function latestOnly(task) {
    let busy = false;
    let again = false;
    return async function run() {
      if (busy) {
        again = true;
        return;
      }
      busy = true;
      try {
        await task();
        showError(null);
      } catch (err) {
        showError(
          err instanceof TypeError
            ? 'Cannot reach the skymap server. Start it with `uv run main.py` and reload.'
            : `Server error: ${err.message}`,
        );
      } finally {
        busy = false;
        if (again) {
          again = false;
          run();
        }
      }
    };
  }

  async function getJSON(path, params) {
    const res = await fetch(`${path}?${new URLSearchParams(params)}`);
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.error || `HTTP ${res.status}`);
    return body;
  }

  const whereAndWhen = () => ({
    time: new Date(state.timeMs).toISOString(),
    lat: String(state.lat),
    lon: String(state.lon),
  });

  const requestFrame = latestOnly(async () => {
    const body = await getJSON('api/frame', whereAndWhen());
    frame = body;
    M = Float64Array.from(body.matrix.flat());
    const [e, n, u] = body.sun_enu;
    sun = { enu: body.sun_enu, az: wrap360(Math.atan2(e, n) * RAD), el: Math.asin(clamp(u, -1, 1)) * RAD };
    geo = SkymapShadow.geometry(body.lat_deg, body.sun_enu);
    updateInfo();
    updateReadout();
    updateReadout3d();
    scheduleRender();
  });

  /** Everything besides the time that a night depends on. */
  const nightKey = () => [state.lat, state.lon, state.minEl, state.customAlt].join();

  const requestNight = latestOnly(async () => {
    const key = nightKey();
    const params = { ...whereAndWhen(), min_el: String(state.minEl) };
    if (state.customAlt) params.alt = String(state.customAlt);
    const body = await getJSON('api/night', params);
    for (const k of ['start', 'end', 'valid_from', 'valid_to']) body[k] = Date.parse(body[`${k}_utc`]);
    for (const [k, v] of Object.entries(body.events)) body.events[k] = v && Date.parse(v);
    night = { ...body, key };
    regimes = body.regimes;
    if (!regimes.some((r) => r.key === state.focus)) state.focus = null;
    buildNightRows();
    drawNight();
    updateBandKey();
    scheduleRender();
  });

  /** Fetch the site's frame, and its night unless the one held still applies. */
  function requestAll() {
    requestFrame();
    const t = state.timeMs;
    if (!night || night.key !== nightKey() || t < night.valid_from || t >= night.valid_to) requestNight();
  }

  function showError(msg) {
    const el = $('error');
    el.hidden = !msg;
    el.textContent = msg || '';
  }

  // ---------------------------------------------------------------- info + readout

  function updateInfo() {
    if (!frame) return;
    const rows = [
      ['Observer', `${fmtLat(frame.lat_deg)}, ${fmtLon(frame.lon_deg)}`],
      ['UTC', fmtUTC(Date.parse(frame.time_utc))],
      ['Local', fmtLocal(Date.parse(frame.time_utc))],
      ['LAST', fmtHMS(frame.last_deg), 'big'],
      ['Sun az, el', `${sun.az.toFixed(2)}°, ${fmtEl(sun.el, 2)}`],
      ['Lit overhead', fmtSunlit(SkymapShadow.exitAltitude(geo, [0, 0, 1]))],
      ['LMST', fmtHMS(frame.lmst_deg)],
      ['GAST', fmtHMS(frame.gast_deg)],
      ['GMST', fmtHMS(frame.gmst_deg)],
      ['ERA', `${frame.era_deg.toFixed(5)}°`],
      ['JD (UTC)', frame.jd_utc.toFixed(6)],
      ['JD (TT)', frame.jd_tt.toFixed(6)],
      ['TAI − UTC', `${frame.tai_utc_s.toFixed(0)} s`],
      ['UT1 − UTC', `${frame.dut1_s.toFixed(3)} s`],
    ];
    const caption = $('caption');
    const place = PRESETS.find((p) => Math.abs(p.lat - frame.lat_deg) < 1e-6 && Math.abs(p.lon - frame.lon_deg) < 1e-6);
    const strong = document.createElement('strong');
    strong.textContent = place ? place.name : `${fmtLat(frame.lat_deg)}, ${fmtLon(frame.lon_deg)}`;
    caption.replaceChildren(
      strong,
      document.createElement('br'),
      fmtUTC(Date.parse(frame.time_utc)),
      document.createElement('br'),
      `LAST ${fmtHMS(frame.last_deg, 0)}`,
      document.createElement('br'),
      `Sun ${fmtEl(sun.el, 1)} · ${phaseAt(sun.el).name}`,
    );

    const dl = $('info');
    dl.replaceChildren();
    for (const [k, v, cls] of rows) {
      const dt = document.createElement('dt');
      dt.textContent = k;
      const dd = document.createElement('dd');
      dd.textContent = v;
      if (cls) dd.className = cls;
      dl.append(dt, dd);
    }
  }

  function updateReadout() {
    const body = $('readoutBody');
    const pos = hover && unproject(hover.x, hover.y);
    $('readout').classList.toggle('idle', !pos);
    if (!pos) {
      body.textContent = 'Move over the sky';
      return;
    }
    const lines = [
      ['Az', `${pos.az.toFixed(2).padStart(7)}°`],
      ['El', fmtEl(pos.el, 2, 5)],
    ];
    if (M) {
      const az = pos.az * DEG;
      const el = pos.el * DEG;
      const [x, y, z] = fromENU(Math.cos(el) * Math.sin(az), Math.cos(el) * Math.cos(az), Math.sin(el));
      const ra = wrap360(Math.atan2(y, x) * RAD);
      const dec = Math.asin(clamp(z, -1, 1)) * RAD;
      lines.push(['RA', fmtHMS(ra)], ['Dec', fmtDMS(dec)]);
      if (pos.el >= 0) {
        const dir = [Math.cos(el) * Math.sin(az), Math.cos(el) * Math.cos(az), Math.sin(el)];
        lines.push(['Lit', fmtSunlit(SkymapShadow.exitAltitude(geo, dir))]);
      }
    }
    body.replaceChildren(...lines.map(([k, v]) => readoutLine(k, v)));
  }

  // ---------------------------------------------------------------- night timeline

  /** Timeline rows from top to bottom: highest orbit first. */
  const nightRegimes = () => night.regimes.toReversed();

  const nightFraction = (ms) => (ms - night.start) / (night.end - night.start);

  /** Value of a timeline series at `ms`, or null outside it. */
  function nightValue(series, ms) {
    const x = nightFraction(ms) * (series.length - 1);
    if (!(x >= 0 && x <= series.length - 1)) return null;
    const i = Math.min(Math.floor(x), series.length - 2);
    if (series[i] === null || series[i + 1] === null) return null;
    return series[i] + (x - i) * (series[i + 1] - series[i]);
  }

  function litColor(fraction) {
    if (fraction === 0) return COLORS.night;
    const k = LIT_RAMP.findIndex(([f]) => fraction <= f) || 1;
    const [f0, c0] = LIT_RAMP[k - 1];
    const [f1, c1] = LIT_RAMP[k];
    const t = (fraction - f0) / (f1 - f0);
    return `rgb(${c0.map((c, j) => Math.round(c + t * (c1[j] - c))).join(', ')})`;
  }

  const fmtPercent = (f) => {
    if (f === null) return '–';
    // Never round "almost" to all or nothing.
    return f > 0 && f < 0.01 ? '<1%' : f > 0.99 && f < 1 ? '>99%' : `${Math.round(f * 100)}%`;
  };

  function fmtClock(ms) {
    const f = fields(Math.round(ms / 60000) * 60000);
    return `${pad2(f.h)}:${pad2(f.mi)}`;
  }

  function fmtNightTitle() {
    const zone = state.tz === 'utc' ? { timeZone: 'UTC' } : {};
    const date = new Intl.DateTimeFormat('en-GB', { day: 'numeric', month: 'short', year: 'numeric', ...zone });
    const range = date.formatRange(night.start, night.end);
    return { night: `Night of ${range}`, polar_day: `Midnight sun, ${range}`, polar_night: `Polar night, ${range}` }[night.kind] ?? range;
  }

  function fmtNightSummary() {
    const ev = night.events;
    const parts = [];
    if (night.kind === 'polar_day') parts.push('the Sun does not set');
    if (night.kind === 'polar_night') parts.push('the Sun does not rise');
    if (ev.sunset) parts.push(`Sunset ${fmtClock(ev.sunset)}`);
    if (ev.astronomical_dusk && ev.astronomical_dawn) {
      parts.push(`fully dark ${fmtClock(ev.astronomical_dusk)}–${fmtClock(ev.astronomical_dawn)}`);
    } else if (night.kind === 'night') {
      parts.push('never fully dark');
    }
    if (ev.sunrise) parts.push(`sunrise ${fmtClock(ev.sunrise)}`);
    return parts.join(' · ');
  }

  function buildNightRows() {
    const axis = document.createElement('span');
    axis.className = 'axis-name';
    const sky = document.createElement('span');
    sky.textContent = 'Sky from here';
    $('nightRows').replaceChildren(
      ...nightRegimes().map((r) => {
        const button = document.createElement('button');
        button.type = 'button';
        button.dataset.key = r.key;
        button.title = 'Show only this altitude on the chart';
        const name = document.createElement('span');
        name.textContent = `${r.name} ${fmtKm(r.altitude_km)}`;
        const note = document.createElement('small');
        note.textContent = r.note;
        button.append(name, note);
        return button;
      }),
      sky,
      axis,
    );
    $('nightValues').replaceChildren(...night.regimes.map(() => document.createElement('span')));
  }

  function drawNight() {
    $('night').hidden = !state.showNight || !night;
    if ($('night').hidden) return;
    $('nightTitle').textContent = fmtNightTitle();
    $('nightSummary').textContent = fmtNightSummary();
    $('nightKeyText').textContent = `Sunlit share of the sky above ${night.min_el_deg}°:`;
    $('nightKeyRamp').style.background = `linear-gradient(90deg, ${LIT_RAMP.map(([f, c]) => `rgb(${c.join(',')}) ${f * 100}%`)})`;
    document.querySelector('.axis-name').textContent = state.tz === 'utc' ? 'UTC' : 'Browser local';

    const rows = nightRegimes();
    const plot = $('nightCanvas');
    const pitch = NIGHT_ROW + NIGHT_GAP;
    const h = (rows.length + 1) * pitch + NIGHT_AXIS;
    plot.style.height = `${h}px`;
    const w = plot.clientWidth;
    if (!w) return;
    const dpr = window.devicePixelRatio || 1;
    plot.width = Math.round(w * dpr);
    plot.height = Math.round(h * dpr);
    const c = plot.getContext('2d');
    c.scale(dpr, dpr);
    c.font = `10.5px ${FONT_FAMILY}`;
    c.textBaseline = 'middle';

    rows.forEach((r, row) => {
      const y = row * pitch;
      if (r.lit[0] === null) {
        c.fillStyle = COLORS.night;
        c.fillRect(0, y, w, NIGHT_ROW);
        c.fillStyle = '#7f8e85';
        c.textAlign = 'center';
        c.fillText(`never above ${night.min_el_deg}° from this latitude`, w / 2, y + NIGHT_ROW / 2 + 0.5);
        return;
      }
      const gradient = c.createLinearGradient(0, 0, w, 0);
      r.lit.forEach((f, i) => gradient.addColorStop(i / (r.lit.length - 1), litColor(f)));
      c.fillStyle = gradient;
      c.fillRect(0, y, w, NIGHT_ROW);
    });

    // Sky phases, as runs of samples.
    const el = night.sun_el_deg;
    const y = rows.length * pitch;
    c.textAlign = 'center';
    for (let i = 0, j = 0; i < el.length; i = j) {
      const phase = phaseAt(el[i]);
      while (j < el.length && phaseAt(el[j]) === phase) j++;
      const x0 = (Math.max(0, i - 0.5) / (el.length - 1)) * w;
      const x1 = (Math.min(el.length - 1, j - 0.5) / (el.length - 1)) * w;
      c.fillStyle = phase.color;
      c.fillRect(x0, y, x1 - x0, NIGHT_ROW);
      const text = [phase.name, phase.short].find((t) => c.measureText(t).width + 8 < x1 - x0);
      c.fillStyle = phase.ink;
      if (text) c.fillText(text, (x0 + x1) / 2, y + NIGHT_ROW / 2 + 0.5);
    }

    // Hour ticks on whole hours of the selected time zone.
    const hours = [1, 2, 3, 4, 6].find((k) => (k * 3600e3 * w) / (night.end - night.start) > 46) ?? 6;
    c.fillStyle = '#7f8e85';
    for (let t = Math.ceil(night.start / 900e3) * 900e3; t <= night.end; t += 900e3) {
      const f = fields(t);
      if (f.mi || f.h % hours) continue;
      const x = nightFraction(t) * w;
      c.fillRect(x, (rows.length + 1) * pitch - 1, 1, 4);
      if (x > 14 && x < w - 14) c.fillText(fmtClock(t), x, h - 6);
    }
    updateNightCursor();
  }

  /** Move the time cursor and refresh the per-regime values. */
  function updateNightCursor() {
    if (!night || $('night').hidden) return;
    const f = nightFraction(state.timeMs);
    const inside = f >= 0 && f <= 1;
    const cursor = $('nightCursor');
    cursor.hidden = !inside;
    cursor.style.left = `${f * 100}%`;
    cursor.style.height = `${(night.regimes.length + 1) * (NIGHT_ROW + NIGHT_GAP)}px`;

    const buttons = $('nightRows').querySelectorAll('button');
    nightRegimes().forEach((r, i) => {
      // Outside the night shown it is day, when everything is sunlit.
      const text = fmtPercent(inside ? nightValue(r.lit, state.timeMs) : r.lit[0]);
      $('nightValues').children[i].textContent = text;
      buttons[i].setAttribute('aria-pressed', String(r.key === state.focus));
      buttons[i].setAttribute('aria-label', `${r.name} ${fmtKm(r.altitude_km)}, ${text} sunlit now`);
    });

    const slider = $('nightCanvas');
    slider.setAttribute('aria-valuemin', '0');
    slider.setAttribute('aria-valuemax', '100');
    slider.setAttribute('aria-valuenow', String(Math.round(clamp(f, 0, 1) * 100)));
    slider.setAttribute('aria-valuetext', inside ? fmtClock(state.timeMs) : 'daytime');
  }

  function showNightTip(x, y, width) {
    const ms = night.start + (x / width) * (night.end - night.start);
    const el = nightValue(night.sun_el_deg, ms);
    const over = nightValue(night.zenith_exit_km, ms);
    const strong = document.createElement('strong');
    strong.textContent = fmtClock(ms);
    const phase = document.createElement('span');
    phase.textContent = ` ${phaseAt(el).name}, Sun ${fmtEl(el, 1)}`;
    const lines = [strong, phase];
    const r = nightRegimes()[Math.floor(y / (NIGHT_ROW + NIGHT_GAP))];
    if (r && r.lit[0] !== null) {
      const what = r.kind === 'belt' ? 'visible belt' : 'sky';
      lines.push(document.createElement('br'), `${r.name} ${fmtKm(r.altitude_km)}: ${fmtPercent(nightValue(r.lit, ms))} of the ${what} sunlit`);
    }
    if (over !== null) lines.push(document.createElement('br'), `Overhead: sunlit ${fmtSunlit(over)}`);
    const tip = $('nightTip');
    tip.replaceChildren(...lines);
    tip.hidden = false;
    const half = tip.offsetWidth / 2;
    tip.style.left = `${clamp(x, half, Math.max(half, width - half))}px`;
    const line = $('nightHover');
    line.hidden = false;
    line.style.left = `${x}px`;
    line.style.height = $('nightCanvas').style.height;
  }

  function wireNight() {
    const plot = $('nightCanvas');
    const at = (e) => {
      const r = plot.getBoundingClientRect();
      return { x: clamp(e.clientX - r.left, 0, r.width), y: e.clientY - r.top, width: r.width };
    };
    const scrub = ({ x, width }) => setTime(night.start + (x / width) * (night.end - night.start - 1));
    plot.addEventListener('pointerdown', (e) => {
      plot.setPointerCapture(e.pointerId);
      setPlaying(false);
      scrub(at(e));
    });
    plot.addEventListener('pointermove', (e) => {
      const p = at(e);
      showNightTip(p.x, p.y, p.width);
      if (e.buttons & 1) scrub(p);
    });
    plot.addEventListener('pointerleave', () => {
      $('nightTip').hidden = true;
      $('nightHover').hidden = true;
    });
    $('nightRows').addEventListener('click', (e) => {
      const button = e.target.closest('button');
      if (!button) return;
      state.focus = state.focus === button.dataset.key ? null : button.dataset.key;
      onViewChange();
      updateNightCursor();
    });
  }

  /** Chart key for the shading: brighter sky means lower orbits are sunlit. */
  function updateBandKey() {
    const shells = regimes.filter((r) => r.kind === 'shell' && (!state.focus || r.key === state.focus));
    $('bandKey').hidden = !state.showShadow || !shells.length;
    if ($('bandKey').hidden) return;
    $('bandSwatches').replaceChildren(
      ...Array.from({ length: shells.length + 1 }, (_, i) => {
        const swatch = document.createElement('i');
        swatch.style.background = bandColor(i, shells.length);
        return swatch;
      }),
    );
    const single = shells.length === 1;
    $('bandTitle').textContent = single ? `At ${fmtKm(shells[0].altitude_km)}` : 'Sunlit from';
    $('bandLow').textContent = single ? 'sunlit' : `below ${fmtKm(shells[0].altitude_km)}`;
    $('bandHigh').textContent = single ? 'in shadow' : `above ${fmtKm(shells.at(-1).altitude_km)}`;
  }

  // ---------------------------------------------------------------- URL hash

  let hashTimer = null;
  function scheduleHash() {
    clearTimeout(hashTimer);
    hashTimer = setTimeout(() => {
      const p = new URLSearchParams({
        lat: state.lat.toFixed(4),
        lon: state.lon.toFixed(4),
        t: new Date(state.timeMs).toISOString().replace('.000Z', 'Z'),
        proj: state.projection,
        up: String(state.upAz),
        view: state.mirror,
        ra: String(state.raStep),
        dec: String(state.decStep),
        az: String(state.azStep),
        el: String(state.elStep),
        layers: LAYERS.filter((k) => state[k]).join(','),
        sun: SUN_LAYERS.filter((k) => state[k]).join(','),
        minel: String(state.minEl),
      });
      if (state.customAlt) p.set('alt', String(state.customAlt));
      if (state.focus) p.set('focus', state.focus);
      if (state.show !== 'sky') {
        p.set('show', state.show);
        p.set('shells', state.shells3d);
        const c = state.cam;
        if (c) p.set('cam', [c.center, c.az.toFixed(1), c.el.toFixed(1), c.dist.toFixed(0)].join(','));
      }
      const hash = p.toString().replace(/%3A/gi, ':').replace(/%2C/gi, ',');
      history.replaceState(null, '', `#${hash}`);
    }, 300);
  }

  function loadHash() {
    const p = new URLSearchParams(location.hash.slice(1));
    const num = (k, lo, hi) => {
      const v = Number.parseFloat(p.get(k));
      return Number.isFinite(v) && v >= lo && v <= hi ? v : null;
    };
    const pick = (k, allowed) => (allowed.includes(p.get(k)) ? p.get(k) : null);
    const lat = num('lat', -90, 90);
    const lon = num('lon', -180, 180);
    if (lat !== null) state.lat = lat;
    if (lon !== null) state.lon = lon;
    const t = Date.parse(p.get('t') || '');
    if (Number.isFinite(t)) state.timeMs = t;
    state.projection = pick('proj', Object.keys(PROJECTIONS)) ?? state.projection;
    state.upAz = Number(pick('up', ['0', '90', '180', '270']) ?? state.upAz);
    state.mirror = pick('view', ['sky', 'map']) ?? state.mirror;
    state.raStep = Number(pick('ra', ['1', '2', '3', '4', '6']) ?? state.raStep);
    state.decStep = Number(pick('dec', ['10', '15', '20', '30']) ?? state.decStep);
    state.azStep = Number(pick('az', ['10', '15', '30', '45']) ?? state.azStep);
    state.elStep = Number(pick('el', ['10', '15', '20', '30']) ?? state.elStep);
    state.minEl = Number(pick('minel', ['0', '10', '20', '30']) ?? state.minEl);
    state.customAlt = num('alt', 100, 400000);
    state.focus = p.get('focus');
    state.show = pick('show', VIEWS) ?? 'sky';
    state.shells3d = pick('shells', SHELLS_3D) ?? 'sky';
    const [center, ...rest] = (p.get('cam') ?? '').split(',');
    const [camAz, camEl, dist] = rest.map(Number.parseFloat);
    const valid = ['site', 'earth'].includes(center) && [camAz, camEl, dist].every(Number.isFinite);
    state.cam = valid
      ? { center, az: wrap360(camAz), el: clamp(camEl, center === 'site' ? 0 : -89.9, 89.9), dist: clamp(dist, center === 'site' ? 2500 : 7700, 2.5e6) }
      : null;
    for (const [param, keys] of [['layers', LAYERS], ['sun', SUN_LAYERS]]) {
      if (!p.has(param)) continue;
      const on = new Set(p.get(param).split(','));
      for (const k of keys) state[k] = on.has(k);
    }
  }

  // ---------------------------------------------------------------- controls

  function syncLocationControls() {
    const active = document.activeElement;
    if (active !== $('latNum')) $('latNum').value = String(+state.lat.toFixed(4));
    if (active !== $('lonNum')) $('lonNum').value = String(+state.lon.toFixed(4));
    $('lat').value = String(state.lat);
    $('lon').value = String(state.lon);
    const idx = PRESETS.findIndex((p) => Math.abs(p.lat - state.lat) < 1e-6 && Math.abs(p.lon - state.lon) < 1e-6);
    $('preset').value = idx >= 0 ? String(idx) : '';
  }

  function syncTimeControls() {
    if (document.activeElement !== $('datetime')) $('datetime').value = toInputValue(state.timeMs);
    const f = fields(state.timeMs);
    $('tod').value = String(f.h * 60 + f.mi);
    $('todOut').textContent = `${pad2(f.h)}:${pad2(f.mi)}:${pad2(f.s)} ${state.tz === 'utc' ? 'UTC' : 'local'}`;
    $('dtLabel').textContent = state.tz === 'utc' ? 'Date/time (UTC)' : 'Date/time (local)';
    updateNightCursor();
  }

  function syncViewControls() {
    $('projection').value = state.projection;
    $('upAz').value = String(state.upAz);
    $('mirror').value = state.mirror;
    for (const k of ['raStep', 'decStep', 'azStep', 'elStep']) $(k).value = String(state[k]);
    for (const k of [...LAYERS, ...SUN_LAYERS]) $(k).checked = state[k];
    $('minEl').value = String(state.minEl);
    $('customAlt').value = state.customAlt ?? '';
    document.querySelector(`input[name="tz"][value="${state.tz}"]`).checked = true;
    $('showBelow').disabled = state.projection === 'orthographic';
    document.querySelector('.lg-ecl-row').hidden = !state.showEcliptic;
    document.querySelector('.lg-geo-row').hidden = !state.showGeo;
    updateBandKey();
    $('night').hidden = !state.showNight || !night;
    $('views').dataset.show = state.show;
    document.querySelector(`input[name="show"][value="${state.show}"]`).checked = true;
    document.querySelector(`input[name="shells3d"][value="${state.shells3d}"]`).checked = true;
  }

  function setLocation(lat, lon) {
    if (!Number.isFinite(lat) || !Number.isFinite(lon)) return;
    state.lat = clamp(lat, -90, 90);
    state.lon = wrap180(lon);
    syncLocationControls();
    requestAll();
    scheduleHash();
  }

  function setTime(ms) {
    if (!Number.isFinite(ms)) return;
    const y = new Date(ms).getUTCFullYear();
    if (y < 1600 || y > 2500) {
      showError('Time must be between the years 1600 and 2500.');
      return;
    }
    state.timeMs = ms;
    syncTimeControls();
    requestAll();
    scheduleHash();
  }

  function setPlaying(on) {
    state.playing = on;
    const btn = $('play');
    btn.setAttribute('aria-pressed', String(on));
    btn.textContent = on ? '❚❚ Pause' : '▶ Play';
    if (on) {
      lastTick = null;
      requestAnimationFrame(tick);
    }
  }

  let lastTick = null;
  function tick(ts) {
    if (!state.playing) return;
    if (lastTick !== null) {
      const ms = state.timeMs + (ts - lastTick) * state.speed;
      if (new Date(ms).getUTCFullYear() > 2500) setPlaying(false);
      else setTime(ms);
    }
    lastTick = ts;
    requestAnimationFrame(tick);
  }

  function onViewChange() {
    syncViewControls();
    scheduleRender();
    scheduleHash();
  }

  function wireControls() {
    const preset = $('preset');
    PRESETS.forEach((p, i) => preset.add(new Option(p.name, String(i))));
    preset.addEventListener('change', () => {
      const p = PRESETS[Number(preset.value)];
      if (p) setLocation(p.lat, p.lon);
    });

    $('lat').addEventListener('input', (e) => setLocation(Number(e.target.value), state.lon));
    $('lon').addEventListener('input', (e) => setLocation(state.lat, Number(e.target.value)));
    $('latNum').addEventListener('change', (e) => setLocation(Number.parseFloat(e.target.value), state.lon));
    $('lonNum').addEventListener('change', (e) => setLocation(state.lat, Number.parseFloat(e.target.value)));
    for (const id of ['latNum', 'lonNum']) $(id).addEventListener('blur', syncLocationControls);

    $('geolocate').addEventListener('click', () => {
      if (!navigator.geolocation) {
        showError('Geolocation is not available in this browser.');
        return;
      }
      if (!window.isSecureContext) {
        // For example a Raspberry Pi opened by name from another computer.
        showError('Browsers share your location only over HTTPS or on localhost. Enter latitude and longitude instead.');
        return;
      }
      navigator.geolocation.getCurrentPosition(
        (pos) => setLocation(pos.coords.latitude, pos.coords.longitude),
        (err) => showError(`Could not get location: ${err.message}`),
        { enableHighAccuracy: false, timeout: 10000 },
      );
    });

    for (const r of document.querySelectorAll('input[name="tz"]')) {
      r.addEventListener('change', () => {
        state.tz = r.value;
        syncTimeControls();
        drawNight();
      });
    }

    $('datetime').addEventListener('change', (e) => {
      const ms = parseInputValue(e.target.value);
      if (ms !== null) setTime(ms);
    });
    $('datetime').addEventListener('blur', syncTimeControls);

    $('tod').addEventListener('input', (e) => {
      const f = fields(state.timeMs);
      const minutes = Number(e.target.value);
      setTime(fromFields({ ...f, h: Math.floor(minutes / 60), mi: minutes % 60, s: 0 }));
    });

    for (const b of document.querySelectorAll('[data-step]')) {
      b.addEventListener('click', () => setTime(state.timeMs + Number(b.dataset.step) * 1000));
    }
    $('now').addEventListener('click', () => setTime(Date.now()));
    $('play').addEventListener('click', () => setPlaying(!state.playing));
    $('speed').addEventListener('change', (e) => {
      state.speed = Number(e.target.value);
    });

    $('projection').addEventListener('change', (e) => {
      state.projection = e.target.value;
      onViewChange();
    });
    $('upAz').addEventListener('change', (e) => {
      state.upAz = Number(e.target.value);
      onViewChange();
    });
    $('mirror').addEventListener('change', (e) => {
      state.mirror = e.target.value;
      onViewChange();
    });
    for (const k of ['raStep', 'decStep', 'azStep', 'elStep']) {
      $(k).addEventListener('change', (e) => {
        state[k] = Number(e.target.value);
        buildGrid();
        onViewChange();
      });
    }
    for (const k of [...LAYERS, ...SUN_LAYERS]) {
      $(k).addEventListener('change', (e) => {
        state[k] = e.target.checked;
        onViewChange();
      });
    }

    for (const name of ['show', 'shells3d']) {
      for (const radio of document.querySelectorAll(`input[name="${name}"]`)) {
        radio.addEventListener('change', () => {
          state[name] = radio.value;
          hover = hover3d = null;
          updateReadout3d();
          onViewChange();
        });
      }
    }
    for (const b of document.querySelectorAll('[data-camera]')) b.addEventListener('click', () => setCamera(b.dataset.camera));
    for (const b of document.querySelectorAll('[data-fit]')) b.addEventListener('click', () => fitAltitude(Number(b.dataset.fit)));
    for (const b of document.querySelectorAll('[data-zoom]')) {
      b.addEventListener('click', () => view3d.move((c) => ({ dist: c.dist * Number(b.dataset.zoom) })));
    }

    $('minEl').addEventListener('change', (e) => {
      state.minEl = Number(e.target.value);
      scheduleRender();
      requestAll();
      scheduleHash();
    });
    $('customAlt').addEventListener('change', (e) => {
      const km = Number.parseFloat(e.target.value);
      state.customAlt = Number.isFinite(km) ? clamp(km, 100, 400000) : null;
      e.target.value = state.customAlt ?? '';
      requestAll();
      scheduleHash();
    });
    wireNight();

    $('panelToggle').addEventListener('click', () => {
      const panel = $('panel');
      const collapsed = panel.classList.toggle('collapsed');
      $('panelToggle').setAttribute('aria-expanded', String(!collapsed));
      requestAnimationFrame(resize);
    });

    canvas.addEventListener('pointermove', (e) => {
      const r = canvas.getBoundingClientRect();
      hover = { x: e.clientX - r.left, y: e.clientY - r.top };
      updateReadout();
      if (state.show === 'both') view3d.invalidate();
    });
    canvas.addEventListener('pointerleave', () => {
      hover = null;
      updateReadout();
      if (state.show === 'both') view3d.invalidate();
    });

    document.addEventListener('keydown', (e) => {
      const tag = (e.target && e.target.tagName) || '';
      if (['INPUT', 'SELECT', 'TEXTAREA', 'BUTTON'].includes(tag) || e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === ' ') {
        e.preventDefault();
        setPlaying(!state.playing);
      } else if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
        e.preventDefault();
        const step = (e.shiftKey ? 3600 : 600) * (e.key === 'ArrowLeft' ? -1 : 1);
        setTime(state.timeMs + step * 1000);
      } else if (e.key === 'n') {
        setTime(Date.now());
      }
    });

    new ResizeObserver(resize).observe($('chart'));
    new ResizeObserver(drawNight).observe($('nightPlot'));
    window.addEventListener('hashchange', () => {
      loadHash();
      buildGrid();
      syncLocationControls();
      syncTimeControls();
      syncViewControls();
      requestAll();
    });
  }

  // ---------------------------------------------------------------- boot

  loadHash();
  buildGrid();
  wireControls();
  syncLocationControls();
  syncTimeControls();
  syncViewControls();
  resize();
  requestAll();

  // Read-only handle for debugging from the console.
  window.skymap = { state, getFrame: () => frame, getNight: () => night, projectAzEl, unproject, radecToENU };
})();
