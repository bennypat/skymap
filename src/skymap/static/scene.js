/*
 * Geometry of the 3D view: camera, orbital shells and what Earth hides. No DOM
 * access, so the test suite can run this file directly.
 *
 * Positions are km in the axes of shadow.js: Earth-fixed, turned so that the
 * observer is at longitude 0, with z along the pole.
 */
'use strict';

globalThis.SkymapScene = (() => {
  const { A, B, F } = SkymapShadow;
  const DEG = Math.PI / 180;
  const FOV = 34; // degrees across the smaller side of the view

  const dot = (p, q) => p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
  const cross = (p, q) => [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]];
  const add = (p, q, t = 1) => [p[0] + t * q[0], p[1] + t * q[1], p[2] + t * q[2]];
  const unit = (p) => add([0, 0, 0], p, 1 / Math.hypot(...p));

  /**
   * Axes that a camera's angles refer to. Centred on Earth, they turn with the
   * Sun, so the shadow stays put and the Earth rotates. Centred on the site,
   * they are north, west and up, so the ground stays put and the shadow moves.
   */
  function cameraAxes(geo, center) {
    if (center === 'site') {
      const north = geo.toFixed([0, 1, 0]);
      return { x: north, y: cross(geo.up, north), up: geo.up };
    }
    const r = Math.hypot(geo.sun[0], geo.sun[1]);
    const x = [geo.sun[0] / r, geo.sun[1] / r, 0];
    return { x, y: [-x[1], x[0], 0], up: [0, 0, 1] };
  }

  /** `cam` is { center: 'earth' | 'site', az, el (degrees), dist (km) }; the view is w x h px. */
  function camera(geo, cam, w, h) {
    const axes = cameraAxes(geo, cam.center);
    const [az, el] = [cam.az * DEG, cam.el * DEG];
    // Looking at the site means looking at the middle of the sky above it.
    const target = cam.center === 'site' ? add(geo.o, geo.up, 0.06 * cam.dist) : [0, 0, 0];
    let back = add([0, 0, 0], axes.x, Math.cos(el) * Math.cos(az));
    back = add(back, axes.y, Math.cos(el) * Math.sin(az));
    back = add(back, axes.up, Math.sin(el));
    const right = add([0, 0, 0], axes.x, -Math.sin(az));
    const forward = add([0, 0, 0], back, -1);
    const across = add(right, axes.y, Math.cos(az));
    return {
      pos: add(target, back, cam.dist),
      forward,
      right: across,
      up: cross(back, across),
      focal: Math.min(w, h) / 2 / Math.tan((FOV / 2) * DEG), // px
      w,
      h,
    };
  }

  /** Distance at which a sphere of radius `r` km about the target fills the view. */
  const fitDistance = (r) => r / Math.sin((FOV / 2) * DEG);

  /** Screen position [x, y] in px, or null behind the camera. */
  function project(view, p) {
    const d = add(p, view.pos, -1);
    const z = dot(d, view.forward);
    if (z < 1) return null;
    const k = view.focal / z;
    return [view.w / 2 + k * dot(d, view.right), view.h / 2 - k * dot(d, view.up)];
  }

  /** Direction of the line of sight through a screen position. */
  function ray(view, x, y) {
    const d = add(view.forward, view.right, (x - view.w / 2) / view.focal);
    return unit(add(d, view.up, (view.h / 2 - y) / view.focal));
  }

  /** Distances at which a line enters and leaves the shell `alt` km up, or null. */
  function hitShell(p, d, alt) {
    const k = [1 / (A + alt), 1 / (A + alt), 1 / (B + alt)];
    const q = p.map((v, i) => v * k[i]);
    const e = d.map((v, i) => v * k[i]);
    const a = dot(e, e);
    const mid = -dot(q, e) / a;
    const near = add(q, e, mid);
    const rest = 1 - dot(near, near);
    if (rest < 0) return null;
    const half = Math.sqrt(rest / a);
    return [mid - half, mid + half];
  }

  /** Whether the Earth is between the camera and `p`. */
  function hidden(view, p) {
    const s = 1 / (1 - F);
    const c = [view.pos[0], view.pos[1], view.pos[2] * s];
    const d = [p[0] - c[0], p[1] - c[1], p[2] * s - c[2]];
    const t = -dot(c, d) / dot(d, d);
    if (t <= 0 || t >= 1) return false; // nothing nearer to Earth on the way
    const near = add(c, d, t);
    return dot(near, near) < (0.9999 * A) ** 2;
  }

  /** Where the observer sees a position: azimuth and elevation in degrees. */
  function lookAngles(geo, p) {
    const [e, n, u] = geo.toENU(add(p, geo.o, -1));
    return { az: (Math.atan2(e, n) / DEG + 360) % 360, el: Math.atan2(u, Math.hypot(e, n)) / DEG };
  }

  /** The point `alt` km up that the observer sees in an ENU direction. */
  function pointInSky(geo, dirENU, alt) {
    const d = geo.toFixed(dirENU);
    return add(geo.o, d, hitShell(geo.o, d, alt)[1]);
  }

  /** Edge of the observer's sky at one altitude: a closed curve of positions, from north through east. */
  function skyEdge(geo, alt, minEl, n = 240) {
    const out = [];
    const [c, s] = [Math.cos(minEl * DEG), Math.sin(minEl * DEG)];
    for (let i = 0; i <= n; i++) {
      const az = (2 * Math.PI * i) / n;
      out.push(pointInSky(geo, [c * Math.sin(az), c * Math.cos(az), s], alt));
    }
    return out;
  }

  /**
   * What the cursor is on: the nearest shell in `alts` with its position, or
   * null. With `minEl`, only the part of a shell in the observer's sky counts.
   */
  function pick(geo, view, x, y, alts, minEl = null) {
    const d = ray(view, x, y);
    const ground = hitShell(view.pos, d, 0);
    const limit = ground && ground[0] > 0 ? ground[0] : Infinity;
    let best = null;
    for (const alt of alts) {
      for (const t of hitShell(view.pos, d, alt) ?? []) {
        if (!(t > 0 && t < limit && t < (best?.t ?? Infinity))) continue;
        const p = add(view.pos, d, t);
        if (minEl === null || lookAngles(geo, p).el >= minEl) best = { t, alt, p };
      }
    }
    return best;
  }

  /**
   * Outline of the shadow cylinder: the two lines where the view grazes it,
   * each as [start, end], from the terminator to `length` km behind it.
   */
  function shadowOutline(geo, view, length) {
    const s = geo.sunS;
    const c = [view.pos[0], view.pos[1], view.pos[2] / (1 - F)];
    const side = add(c, s, -dot(c, s));
    const r = Math.hypot(...side);
    if (r <= A) return []; // the camera is in line with the shadow
    const e1 = unit(side);
    const e2 = cross(s, e1);
    const angle = Math.acos(A / r);
    return [-angle, angle].map((a) => {
      const start = add(add([0, 0, 0], e1, A * Math.cos(a)), e2, A * Math.sin(a));
      return [start, add(start, s, -length)].map((p) => [p[0], p[1], p[2] * (1 - F)]);
    });
  }

  /** 0 for a camera inside the shadow, rising to 1 for one well clear of it. */
  function outsideShadow(geo, view) {
    const c = [view.pos[0], view.pos[1], view.pos[2] / (1 - F)];
    const along = dot(c, geo.sunS);
    if (along >= 0) return 1;
    const off = Math.hypot(...add(c, geo.sunS, -along)) / A;
    return Math.min(1, Math.max(0, (off - 1) / 0.5));
  }

  return {
    FOV, camera, cameraAxes, fitDistance, project, ray, hitShell, hidden, lookAngles, pointInSky, skyEdge, pick, shadowOutline, outsideShadow,
  };
})();
