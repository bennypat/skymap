/*
 * Earth-shadow geometry for the chart. No DOM access, so the test suite can run
 * this file directly and compare it with sunlight.py, which documents the model.
 *
 * Directions are East/North/Up arrays at a sea-level observer. Positions are km
 * in Earth-fixed axes turned so that the observer is at longitude 0. A trailing
 * "S" marks the stretched space in which the WGS84 ellipsoid is a sphere.
 */
'use strict';

globalThis.SkymapShadow = (() => {
  const A = 6378.137;
  const F = 1 / 298.257223563;
  const B = A * (1 - F);
  const GEO_RADIUS = 42164.17;
  const DEG = Math.PI / 180;

  const dot = (p, q) => p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
  const cross = (p, q) => [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]];
  const unit = (p) => {
    const r = Math.hypot(p[0], p[1], p[2]);
    return [p[0] / r, p[1] / r, p[2] / r];
  };
  const stretch = (p) => [p[0], p[1], p[2] / (1 - F)];

  /** Height above the ellipsoid, measured along the geocentric radius. */
  function altitude(p) {
    const r2 = dot(p, p);
    const cos2 = 1 - (p[2] * p[2]) / r2;
    return Math.sqrt(r2) - B / Math.sqrt(1 - (1 - (B / A) ** 2) * cos2);
  }

  /** Site and Sun, precomputed for the functions below. */
  function geometry(latDeg, sunENU) {
    const sp = Math.sin(latDeg * DEG);
    const cp = Math.cos(latDeg * DEG);
    const nu = A / Math.sqrt(1 - F * (2 - F) * sp * sp);
    const axes = [[0, 1, 0], [-sp, 0, cp], [cp, 0, sp]]; // east, north, up
    const toFixed = (v) => [0, 1, 2].map((i) => v[0] * axes[0][i] + v[1] * axes[1][i] + v[2] * axes[2][i]);
    const o = [nu * cp, 0, nu * (1 - F) ** 2 * sp];
    const sun = toFixed(sunENU);
    return {
      o,
      oS: stretch(o),
      up: axes[2],
      sun,
      sunS: unit(stretch(sun)),
      toFixed,
      toENU: (v) => axes.map((axis) => dot(axis, v)),
    };
  }

  /**
   * Altitude (km) above which everything along a line of sight is sunlit:
   * 0 if all of it is, Infinity straight down the shadow's axis.
   */
  function exitAltitude(geo, dirENU) {
    const d = geo.toFixed(dirENU);
    const dS = stretch(d);
    const os = dot(geo.oS, geo.sunS);
    const ds = dot(dS, geo.sunS);
    const qa = Math.max(dot(dS, dS) - ds * ds, 0);
    const qb = dot(geo.oS, dS) - os * ds;
    const root = Math.sqrt(qb * qb + qa * os * os);
    let t = qb > 0 ? (os * os) / (qb + root) : (root - qb) / qa;
    if (Number.isNaN(t)) t = Infinity;
    if (!(os + t * ds < 0)) return 0;
    if (t === Infinity) return Infinity;
    return Math.max(0, altitude([geo.o[0] + t * d[0], geo.o[1] + t * d[1], geo.o[2] + t * d[2]]));
  }

  /** Whether a position above the ground is sunlit. */
  function isLit(geo, p) {
    const pS = stretch(p);
    const along = dot(pS, geo.sunS);
    return along >= 0 || dot(pS, pS) - along * along >= A * A;
  }

  /** Edge of the Earth's shadow at one altitude: a closed curve of positions (flat array). */
  function shellEdge(geo, altKm, n = 480) {
    const { oS, sunS } = geo;
    const e1 = unit(cross(sunS, Math.abs(sunS[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0]));
    const e2 = cross(sunS, e1);
    // Sample densely where the edge passes closest to the observer.
    const theta0 = Math.atan2(dot(oS, e2), dot(oS, e1));
    const sinh6 = Math.sinh(6);
    const w0 = Math.sqrt((A + altKm) ** 2 - A * A);
    const out = new Float64Array(3 * (n + 1));
    for (let i = 0; i <= n; i++) {
      const theta = theta0 + (Math.PI * Math.sinh(6 * ((2 * i) / n - 1))) / sinh6;
      const c = A * Math.cos(theta);
      const s = A * Math.sin(theta);
      // Point on the shadow's surface, a distance w behind the terminator plane.
      const at = (w) => [0, 1, 2].map((k) => (c * e1[k] + s * e2[k] - w * sunS[k]) * (k === 2 ? 1 - F : 1));
      let w = w0;
      let p = at(w);
      for (let iter = 0; iter < 4; iter++) {
        // d(altitude)/dw is close to w / r.
        w += ((altKm - altitude(p)) * Math.hypot(p[0], p[1], p[2])) / w;
        p = at(w);
      }
      out.set(p, 3 * i);
    }
    return out;
  }

  /**
   * The same edge as seen by the observer: a closed curve of ENU unit vectors
   * (flat array). Objects at that altitude are in shadow on the side of the
   * curve that contains the anti-solar point.
   */
  function shellBoundary(geo, altKm, n = 480) {
    const { o } = geo;
    const out = shellEdge(geo, altKm, n);
    for (let i = 0; i < out.length; i += 3) {
      out.set(unit(geo.toENU([out[i] - o[0], out[i + 1] - o[1], out[i + 2] - o[2]])), i);
    }
    return out;
  }

  /**
   * Geostationary satellites from horizon to horizon: ENU unit vectors (flat
   * array), and whether each one is sunlit.
   */
  function geoBelt(geo, stepDeg = 0.25) {
    const dirs = [];
    const lit = [];
    for (let dlon = -82; dlon <= 82; dlon += stepDeg) {
      const p = [GEO_RADIUS * Math.cos(dlon * DEG), GEO_RADIUS * Math.sin(dlon * DEG), 0];
      dirs.push(...unit(geo.toENU([p[0] - geo.o[0], p[1] - geo.o[1], p[2] - geo.o[2]])));
      lit.push(isLit(geo, p));
    }
    return { dirs, lit };
  }

  return { A, B, F, GEO_RADIUS, geometry, isLit, exitAltitude, shellEdge, shellBoundary, geoBelt };
})();
