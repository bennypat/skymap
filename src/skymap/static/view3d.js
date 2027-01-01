/*
 * 3D view: the Earth, its shadow and the orbital shells, to scale.
 *
 * A fragment shader ray-traces the surfaces and the shadow's volume exactly, so
 * nothing is tessellated and the translucent layers blend in the right order. A
 * 2D canvas on top holds lines and labels, placed with the same camera
 * (scene.js). If WebGL 2 is missing, the lines and labels still work.
 */
'use strict';

globalThis.SkymapView3D = (() => {
  const { A, B, F, GEO_RADIUS } = SkymapShadow;
  const S = SkymapScene;
  const DEG = Math.PI / 180;
  const MAX_SHELLS = 8;
  const MAX_PIXELS = 4e6;
  const DIST = { min: 2500, max: 2.5e6 }; // km

  const COLORS = {
    lit: '#f0c65a',
    dark: '#8494e6',
    shadowLabel: '#aab6f5',
    sun: '#ffd75e',
    site: '#ff6b6b',
    text: '#cdd6cf',
    compass: '#cfca7c',
    geo: '#f3e8c4',
    pole: '#7f8e85',
  };

  const VERTEX = `#version 300 es
    const vec2 corners[3] = vec2[](vec2(-1, -1), vec2(3, -1), vec2(-1, 3));
    void main() { gl_Position = vec4(corners[gl_VertexID], 0, 1); }`;

  // Lengths are in units of the Earth's equatorial radius.
  const FRAGMENT = `#version 300 es
    precision highp float;
    precision highp int;
    uniform vec3 uPos, uForward, uRight, uUp; // camera
    uniform vec2 uCenter;   // px
    uniform float uFocal;   // px
    uniform vec3 uSunS;     // toward the Sun, in the space where Earth is a sphere
    uniform float uPolar;   // polar radius
    uniform float uLength;  // of the shadow drawn
    uniform int uCount;
    uniform float uAlt[${MAX_SHELLS}]; // ascending
    uniform float uAlpha, uRim; // opacity face-on, and how much more at the limb
    uniform float uHaze;
    uniform vec3 uSite, uZenith;
    uniform float uSinMinEl; // below -1: draw the shells all around the Earth
    uniform float uLon;      // of the observer, radians
    uniform sampler2D uLand;
    out vec4 outColor;

    const vec3 LIT = vec3(0.94, 0.75, 0.28);
    const vec3 DARK = vec3(0.36, 0.43, 0.90);
    const vec3 HAZE = vec3(0.17, 0.21, 0.52);
    const float PI = 3.14159265;

    // Entry and exit distance of a ray and an ellipsoid of revolution. Solved
    // about the point of closest approach, which keeps 32-bit floats accurate.
    bool hit(vec3 d, float equator, float pole, out vec2 t) {
      vec3 k = 1.0 / vec3(equator, equator, pole);
      vec3 q = uPos * k, e = d * k;
      float a = dot(e, e), mid = -dot(q, e) / a;
      vec3 near = q + e * mid;
      float rest = 1.0 - dot(near, near);
      if (rest < 0.0) return false;
      t = mid + vec2(-1, 1) * sqrt(rest / a);
      return true;
    }

    vec3 toSphere(vec3 p) { return vec3(p.xy, p.z / uPolar); }

    // Part of the ray that is inside the shadow cylinder.
    vec2 shadowSpan(vec3 d) {
      vec3 q = toSphere(uPos), e = toSphere(d);
      float qs = dot(q, uSunS), es = dot(e, uSunS);
      vec3 qp = q - qs * uSunS, ep = e - es * uSunS;
      float a = max(dot(ep, ep), 1e-12), mid = -dot(qp, ep) / a;
      vec3 near = qp + ep * mid;
      float rest = 1.0 - dot(near, near);
      if (rest < 0.0) return vec2(0);
      vec2 t = mid + vec2(-1, 1) * sqrt(rest / a);
      // Between the terminator plane and the end of what is drawn.
      float inv = 1.0 / (abs(es) < 1e-7 ? 1e-7 : es);
      vec2 ends = (vec2(0, -uLength) - qs) * inv;
      t = vec2(max(t.x, min(ends.x, ends.y)), min(t.y, max(ends.x, ends.y)));
      t.x = max(t.x, 0.0);
      return t.y > t.x ? t : vec2(0);
    }

    bool sunlit(vec3 p) {
      vec3 q = toSphere(p);
      float s = dot(q, uSunS);
      vec3 off = q - s * uSunS;
      return s >= 0.0 || dot(off, off) >= 1.0;
    }

    vec3 seen = vec3(0); // colour so far, front to back
    float through = 1.0; // light still coming from behind it
    void layer(vec3 color, float alpha) {
      seen += through * alpha * color;
      through *= 1.0 - alpha;
    }

    vec2 span;
    float clearness; // share of light that passes the whole shadow
    float reached = 0.0;
    void haze(float t) {
      float inside = max(min(t, span.y) - max(reached, span.x), 0.0);
      if (inside > 0.0) layer(HAZE, 1.0 - pow(clearness, inside / (span.y - span.x)));
      reached = t;
    }

    void shell(float t, float alt, vec3 d) {
      if (t <= 0.0) return;
      haze(t);
      vec3 p = uPos + d * t;
      vec3 fromSite = p - uSite;
      if (uSinMinEl >= -1.0 && dot(fromSite, uZenith) < uSinMinEl * length(fromSite)) return;
      vec3 n = normalize(p / vec3(vec2(1.0 + alt), uPolar + alt));
      float edge = pow(1.0 - abs(dot(n, d)), 3.0);
      layer(sunlit(p) ? LIT : DARK, min(uAlpha * (1.0 + uRim * edge), 0.6));
    }

    void main() {
      vec2 px = (gl_FragCoord.xy - uCenter) / uFocal;
      vec3 d = normalize(uForward + px.x * uRight + px.y * uUp);

      vec2 g;
      bool ground = hit(d, 1.0, uPolar, g) && g.x > 0.0;
      vec3 p = uPos + d * (ground ? g.x : 1.0);
      vec3 q = normalize(toSphere(p));
      // Longitude, and geodetic latitude for the map.
      float lat = atan(p.z / (uPolar * uPolar), length(p.xy));
      vec2 uv = vec2((atan(p.y, p.x) + uLon) / (2.0 * PI) + 0.5, 0.5 - lat / PI);
      vec2 dx = dFdx(uv), dy = dFdy(uv);
      dx.x -= round(dx.x);
      dy.x -= round(dy.x);
      float land = textureGrad(uLand, uv, dx, dy).r;
      vec2 grid = vec2(uv.x * 12.0, uv.y * 6.0);
      vec2 width = vec2(12, 6) * (abs(dx) + abs(dy));
      vec2 line = 1.0 - smoothstep(vec2(0.3), vec2(1.1), abs(grid - round(grid)) / max(width, vec2(1e-6)));

      span = shadowSpan(d);
      if (ground) span.y = min(span.y, g.x);
      if (span.y <= span.x) span = vec2(0);
      clearness = 1.0 - uHaze * (1.0 - exp(-0.75 * (span.y - span.x)));

      vec2 hits[${MAX_SHELLS}];
      for (int i = uCount - 1; i >= 0; i--) {
        if (!hit(d, 1.0 + uAlt[i], uPolar + uAlt[i], hits[i])) hits[i] = vec2(-1);
        shell(hits[i].x, uAlt[i], d);
      }
      if (ground) {
        haze(g.x);
        vec3 color = mix(vec3(0.07, 0.17, 0.27), vec3(0.28, 0.39, 0.29), land);
        color += 0.05 * max(line.x * step(abs(lat), 1.4), line.y);
        // Full daylight fades through twilight, which ends 18 degrees past the terminator.
        float sun = dot(q, uSunS);
        layer(color * mix(0.34, 1.25, smoothstep(-0.31, 0.12, sun)), 1.0);
      } else {
        for (int i = 0; i < uCount; i++) shell(hits[i].y, uAlt[i], d);
        haze(1e9);
      }
      outColor = vec4(seen, 1);
    }`;

  /** The ray-traced layer. `draw` does nothing until the GPU is ready. */
  function createRenderer(canvas, onReady) {
    let gl = null;
    let program = null;
    let uniforms = {};
    const land = new Image();

    function compile(type, source) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      gl.attachShader(program, shader);
      return shader;
    }

    function uploadLand() {
      gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
      const ready = land.complete && land.naturalWidth;
      if (ready) gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, gl.RED, gl.UNSIGNED_BYTE, land);
      else gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, 1, 1, 0, gl.RED, gl.UNSIGNED_BYTE, new Uint8Array(1));
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    }

    function init() {
      gl = canvas.getContext('webgl2', { alpha: false, antialias: false, depth: false });
      if (!gl) return;
      program = gl.createProgram();
      const shaders = [compile(gl.VERTEX_SHADER, VERTEX), compile(gl.FRAGMENT_SHADER, FRAGMENT)];
      gl.linkProgram(program);
      if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
        if (!gl.isContextLost()) console.error('3D view:', ...shaders.map((s) => gl.getShaderInfoLog(s)), gl.getProgramInfoLog(program));
        gl = null;
        return;
      }
      gl.useProgram(program);
      uniforms = {};
      for (let i = 0; i < gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS); i++) {
        const { name } = gl.getActiveUniform(program, i);
        uniforms[name] = gl.getUniformLocation(program, name);
      }
      uploadLand();
    }

    canvas.addEventListener('webglcontextlost', (e) => {
      e.preventDefault();
      gl = null;
    });
    canvas.addEventListener('webglcontextrestored', () => {
      init();
      onReady();
    });
    land.addEventListener('load', () => {
      if (gl) uploadLand();
      onReady();
    });
    init();
    land.src = 'land.png';

    return {
      get ok() {
        return Boolean(gl);
      },
      draw(view, scene, scale, shadowLength) {
        if (!gl) return;
        const scaled = (v) => v.map((x) => x / A);
        const alts = scene.shells.map((r) => r.altitude_km / A);
        const set = {
          uPos: scaled(view.pos),
          uForward: view.forward,
          uRight: view.right,
          uUp: view.up,
          uCenter: [canvas.width / 2, canvas.height / 2],
          uSunS: scene.geo.sunS,
          uSite: scaled(scene.geo.o),
          uZenith: scene.geo.up,
        };
        for (const [name, v] of Object.entries(set)) gl[`uniform${v.length}fv`](uniforms[name], v);
        const one = {
          uFocal: view.focal * scale,
          uPolar: B / A,
          uLength: shadowLength / A,
          uAlpha: alts.length === 1 ? 0.3 : scene.skyOnly ? 0.17 : 0.03,
          uRim: scene.skyOnly || alts.length === 1 ? 1.6 : 7,
          uHaze: 0.62 * S.outsideShadow(scene.geo, view),
          uSinMinEl: scene.skyOnly ? Math.sin(scene.minEl * DEG) : -2,
          uLon: scene.lon * DEG,
        };
        for (const [name, v] of Object.entries(one)) gl.uniform1f(uniforms[name], v);
        gl.uniform1i(uniforms.uCount, alts.length);
        if (alts.length) gl.uniform1fv(uniforms['uAlt[0]'], alts);
        gl.viewport(0, 0, canvas.width, canvas.height);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      },
    };
  }

  /**
   * Set up the view on two stacked canvases. `getScene()` supplies what to draw:
   * { geo, lon, shells, skyOnly, showGeo, showShadow, minEl, sight, cam }, or
   * null while nothing is known yet. `sight` is an ENU direction to trace from
   * the site.
   */
  function create({ surface, overlay, getScene, LabelLayer, fmtKm, onCamera, onHover }) {
    const ctx = overlay.getContext('2d');
    const size = { w: 0, h: 0, dpr: 1, scale: 1 };
    let queued = false;
    let view = null;
    const invalidate = () => {
      if (queued) return;
      queued = true;
      requestAnimationFrame(draw);
    };
    const renderer = createRenderer(surface, invalidate);

    // -------------------------------------------------------------- lines

    /** Stroke a curve in runs of equal style, leaving out what Earth hides. */
    function curve(points, styleOf) {
      let run = null;
      let last = null;
      const flush = () => {
        if (run && run.style) {
          Object.assign(ctx, { strokeStyle: run.style.color, lineWidth: run.style.width ?? 1.2, globalAlpha: run.style.alpha ?? 1 });
          ctx.setLineDash(run.style.dash ?? []);
          ctx.stroke(run.path);
        }
        run = null;
      };
      points.forEach((p, i) => {
        const at = S.hidden(view, p) ? null : S.project(view, p);
        const style = at && last ? styleOf(p, i) : null;
        if (!style) flush();
        else {
          if (run?.style !== style) {
            flush();
            run = { style, path: new Path2D() };
            run.path.moveTo(...last);
          }
          run.path.lineTo(...at);
        }
        last = at;
      });
      flush();
      ctx.globalAlpha = 1;
      ctx.setLineDash([]);
    }

    /** Points from p to q; a `power` above 1 puts more of them near p. */
    const between = (p, q, n = 64, power = 1) =>
      Array.from({ length: n + 1 }, (_, i) => p.map((v, k) => v + (i / n) ** power * (q[k] - v)));

    function dot(p, color, r = 4) {
      const at = S.project(view, p);
      if (!at) return null;
      const hidden = S.hidden(view, p);
      ctx.globalAlpha = hidden ? 0.45 : 1;
      ctx.beginPath();
      ctx.arc(at[0], at[1], r, 0, 2 * Math.PI);
      ctx.lineWidth = hidden ? 1.4 : 2;
      ctx.strokeStyle = hidden ? color : '#000';
      ctx.stroke();
      ctx.fillStyle = color;
      if (!hidden) ctx.fill();
      ctx.globalAlpha = 1;
      return at;
    }

    function drawShadow(scene, labels, length) {
      const lit = { color: COLORS.lit, width: 1, alpha: 0.55 };
      const dark = { color: COLORS.dark, width: 1.2, alpha: 0.9 };
      const { sun } = scene.geo;
      const reach = Math.max(3 * A, 0.6 * scene.cam.dist);
      const outline = S.shadowOutline(scene.geo, view, length);
      for (const [start, end] of outline) {
        curve(between(start, end, 400, 4), () => dark);
        const from = start.map((v, k) => v + reach * sun[k]);
        curve(between(from, start), () => lit);
        // Arrowhead on the incoming ray.
        const a = S.project(view, start.map((v, k) => v + 0.45 * A * sun[k]));
        const b = S.project(view, start.map((v, k) => v + 0.3 * A * sun[k]));
        if (!a || !b) continue;
        const angle = Math.atan2(b[1] - a[1], b[0] - a[0]);
        ctx.fillStyle = COLORS.lit;
        ctx.beginPath();
        ctx.moveTo(b[0], b[1]);
        for (const turn of [2.7, -2.7]) ctx.lineTo(b[0] + 10 * Math.cos(angle + turn), b[1] + 10 * Math.sin(angle + turn));
        ctx.fill();
      }
      const [upper] = outline.map(([start]) => S.project(view, start.map((v, k) => v + 0.9 * A * sun[k])))
        .filter(Boolean).sort((p, q) => p[1] - q[1]);
      if (upper) labels.add('Sunlight', upper[0], upper[1] - 12, { size: 11.5, weight: 650, color: COLORS.sun });
      // The terminator, where day meets night on the ground.
      curve(Array.from({ length: 121 }, (_, i) => terminator(scene.geo, i / 120)), () => dark);
      for (const k of [2.2, 1.7, 1.35, 3.2, 5]) {
        const p = sun.map((v) => -v * k * A);
        const at = S.hidden(view, p) ? null : S.project(view, p);
        if (at && labels.add("Earth's shadow", at[0], at[1], { size: 11.5, weight: 650, color: COLORS.shadowLabel })) break;
      }
    }

    function terminator(geo, turn) {
      const s = geo.sunS;
      const r = Math.hypot(s[0], s[1]);
      const e1 = [-s[1] / r, s[0] / r, 0];
      const e2 = [-s[2] * e1[1], s[2] * e1[0], s[0] * e1[1] - s[1] * e1[0]];
      const [c, n] = [A * Math.cos(2 * Math.PI * turn), A * Math.sin(2 * Math.PI * turn)];
      return [0, 1, 2].map((k) => (c * e1[k] + n * e2[k]) * (k === 2 ? 1 - F : 1));
    }

    function drawShells(scene, labels) {
      const { geo, shells, skyOnly, minEl } = scene;
      const lit = { color: COLORS.lit, width: 1.4 };
      const dark = { color: COLORS.dark, width: 1.4 };
      const edge = { color: '#ffe39a', width: 1.8 };
      const inSky = (p) => !skyOnly || S.lookAngles(geo, p).el >= minEl;
      for (const { altitude_km: alt } of shells) {
        const flat = SkymapShadow.shellEdge(geo, alt);
        const points = Array.from({ length: flat.length / 3 }, (_, i) => [...flat.subarray(3 * i, 3 * i + 3)]);
        curve(points, (p) => (inSky(p) ? edge : null));
        if (skyOnly) curve(S.skyEdge(geo, alt, minEl), (p) => (SkymapShadow.isLit(geo, p) ? lit : dark));
      }
      // Names on the side of the view where they spread out most, highest first.
      const pxPerKm = view.focal / scene.cam.dist;
      for (const [i, r] of [...shells.entries()].reverse()) {
        // Skip a shell too close to the next one down to be told apart.
        if ((r.altitude_km - (shells[i - 1]?.altitude_km ?? 0)) * pxPerKm < 3) continue;
        const name = `${r.name} ${fmtKm(r.altitude_km)}`;
        const spots = skyOnly ? skyLabelSpots(geo, r.altitude_km, minEl) : limbLabelSpots(r.altitude_km);
        for (const [p, dx] of spots) {
          const at = S.hidden(view, p) ? null : S.project(view, p);
          ctx.font = '600 11px sans-serif';
          const half = ctx.measureText(name).width / 2 + 7;
          if (at && labels.add(name, at[0] + dx * half, at[1], { size: 11, weight: 600, color: COLORS.text })) break;
        }
      }
    }

    /** Rightmost, leftmost, top and bottom point of the observer's sky at one altitude. */
    function skyLabelSpots(geo, alt, minEl) {
      const seen = S.skyEdge(geo, alt, minEl, 72).map((p) => [p, S.project(view, p)]).filter(([, at]) => at);
      if (!seen.length) return [];
      seen.sort((a, b) => a[1][0] - b[1][0]);
      const byHeight = seen.toSorted((a, b) => a[1][1] - b[1][1]);
      return [[seen.at(-1)[0], 1], [seen[0][0], -1], [byHeight[0][0], 0], [byHeight.at(-1)[0], 0]];
    }

    /** Points on a shell's outline, around the upper half of the view. */
    function limbLabelSpots(alt) {
      const r = A + alt;
      const d = Math.hypot(...view.pos);
      if (d <= r) return [];
      const out = view.pos.map((v) => v / d);
      const [near, wide] = [(r * r) / d, r * Math.sqrt(1 - (r / d) ** 2)];
      return [60, 35, 120, 145, 90, 10, 170, -35, -60].map((deg) => {
        const [c, s] = [Math.cos(deg * DEG), Math.sin(deg * DEG)];
        return [out.map((v, k) => near * v + wide * (c * view.right[k] + s * view.up[k])), Math.sign(c)];
      });
    }

    function drawGeo(scene, labels) {
      const { geo, minEl } = scene;
      const styles = {
        litSeen: { color: COLORS.geo, width: 3 },
        lit: { color: COLORS.geo, width: 1.2, alpha: 0.7 },
        darkSeen: { color: COLORS.dark, width: 3, dash: [5, 4] },
        dark: { color: COLORS.dark, width: 1.4, dash: [5, 4] },
      };
      const at = (deg) => [GEO_RADIUS * Math.cos(deg * DEG), GEO_RADIUS * Math.sin(deg * DEG), 0];
      const points = Array.from({ length: 1441 }, (_, i) => at(i / 4));
      curve(points, (p) => styles[`${SkymapShadow.isLit(geo, p) ? 'lit' : 'dark'}${S.lookAngles(geo, p).el >= minEl ? 'Seen' : ''}`]);
      for (const deg of [40, -40, 0, 90, -90, 140, -140, 180]) {
        const p = at(deg);
        const xy = S.hidden(view, p) ? null : S.project(view, p);
        if (xy && labels.add('GEO belt', xy[0], xy[1] - 12, { size: 11, weight: 650, color: COLORS.geo })) break;
      }
    }

    /** One line of sight from the site: in shadow up to the exit altitude, sunlit beyond. */
    function drawSight(scene, labels) {
      const { geo, sight } = scene;
      if (sight[2] < 0) return;
      const exit = SkymapShadow.exitAltitude(geo, sight);
      // Long enough to show the crossing, unless that is beyond any orbit of interest.
      const crossing = exit < GEO_RADIUS ? 1.25 * exit : 0;
      const top = Math.max(2000, crossing, ...scene.shells.map((r) => r.altitude_km), scene.showGeo ? GEO_RADIUS - A : 0);
      const to = (alt) => S.pointInSky(geo, sight, alt);
      const turn = to(Math.min(exit, top));
      if (exit > 0) curve(between(geo.o, turn), () => ({ color: COLORS.dark, width: 2.2 }));
      if (exit >= top) return;
      curve(between(exit > 0 ? turn : geo.o, to(top)), () => ({ color: COLORS.lit, width: 2.2 }));
      if (exit > 0) {
        const at = dot(turn, COLORS.lit, 3.5);
        if (at && !S.hidden(view, turn)) labels.add(`sunlit above ${fmtKm(exit)}`, at[0], at[1] - 13, { size: 11, weight: 650, color: COLORS.sun });
      }
    }

    function drawSite(scene, labels) {
      const { geo, shells, minEl } = scene;
      const at = dot(geo.o, COLORS.site, 4.5);
      if (at) labels.add('You', at[0], at[1] + 15, { size: 12, weight: 700, color: COLORS.site, force: true });
      if (scene.skyOnly && shells.length && view.focal / scene.cam.dist > 0.015) {
        const [c, s] = [Math.cos(minEl * DEG), Math.sin(minEl * DEG)];
        for (const [name, e, n] of [['N', 0, 1], ['E', 1, 0], ['S', 0, -1], ['W', -1, 0]]) {
          const p = S.pointInSky(geo, [c * e, c * n, s], shells.at(shells.length > 1 ? -2 : 0).altitude_km * 1.08);
          const xy = S.hidden(view, p) ? null : S.project(view, p);
          if (xy) labels.add(name, xy[0], xy[1], { size: 14, weight: 700, color: COLORS.compass });
        }
      }
      for (const [sign, name] of [[1, 'N pole'], [-1, 'S pole']]) {
        const [p, q] = [[0, 0, sign * B], [0, 0, sign * (B + 500)]];
        curve([p, q], () => ({ color: COLORS.pole, width: 1.5 }));
        const xy = S.hidden(view, q) ? null : S.project(view, q);
        if (xy) labels.add(name, xy[0], xy[1] - 8, { size: 10, color: COLORS.pole });
      }
    }

    /** From inside a shell there is nothing useful to see of it, unless it is the only one. */
    function visibleShells({ shells }) {
      const r = Math.hypot(...view.pos);
      return shells.length === 1 ? shells : shells.filter((s) => A + s.altitude_km < r);
    }

    function draw() {
      queued = false;
      let scene = getScene();
      ctx.setTransform(size.dpr, 0, 0, size.dpr, 0, 0);
      ctx.clearRect(0, 0, size.w, size.h);
      if (!scene || size.w < 10 || size.h < 10) return;
      view = S.camera(scene.geo, scene.cam, size.w, size.h);
      scene = { ...scene, shells: visibleShells(scene) };
      const top = Math.max(GEO_RADIUS, ...scene.shells.map((r) => A + r.altitude_km));
      // Far enough for the end to be out of sight (the real umbra is 1.4 million km long).
      const length = Math.max(1e6, 25 * top, 2 * scene.cam.dist);
      renderer.draw(view, scene, size.scale, length);
      const labels = new LabelLayer(ctx, { w: size.w, h: size.h, cx: size.w / 2, cy: size.h / 2 });
      ctx.lineJoin = 'round';
      if (scene.sight) drawSight(scene, labels); // first, so that its label wins
      drawSite(scene, labels);
      drawShells(scene, labels);
      if (scene.showGeo) drawGeo(scene, labels);
      drawShadow(scene, labels, length);
      labels.draw();
    }

    // -------------------------------------------------------------- input

    function resize() {
      const rect = overlay.getBoundingClientRect();
      size.w = rect.width;
      size.h = rect.height;
      size.dpr = window.devicePixelRatio || 1;
      size.scale = Math.min(size.dpr, Math.sqrt(MAX_PIXELS / Math.max(1, size.w * size.h)));
      overlay.width = Math.round(size.w * size.dpr);
      overlay.height = Math.round(size.h * size.dpr);
      surface.width = Math.round(size.w * size.scale);
      surface.height = Math.round(size.h * size.scale);
      draw(); // resizing clears a canvas, so do not wait for the next frame
    }

    function move(change) {
      const { cam } = getScene() ?? {};
      if (!cam) return;
      const next = { ...cam, ...change(cam) };
      next.az = ((next.az % 360) + 360) % 360;
      // Stay above ground when circling the site.
      next.el = Math.min(89.9, Math.max(next.center === 'site' ? 0 : -89.9, next.el));
      const nearest = next.center === 'site' ? DIST.min : 1.2 * A;
      next.dist = Math.min(DIST.max, Math.max(nearest, next.dist));
      onCamera(next);
      invalidate();
    }

    const pointers = new Map();
    const spread = () => {
      const [a, b] = [...pointers.values()];
      return Math.hypot(a.x - b.x, a.y - b.y);
    };
    const local = (e) => {
      const r = overlay.getBoundingClientRect();
      return { x: e.clientX - r.left, y: e.clientY - r.top };
    };
    overlay.addEventListener('pointerdown', (e) => {
      overlay.setPointerCapture(e.pointerId);
      pointers.set(e.pointerId, local(e));
      onHover(null);
    });
    overlay.addEventListener('pointermove', (e) => {
      const p = local(e);
      const old = pointers.get(e.pointerId);
      if (!old) {
        if (e.pointerType !== 'touch') hover(p);
        return;
      }
      const before = pointers.size === 2 ? spread() : 0;
      pointers.set(e.pointerId, p);
      if (pointers.size === 2) move((c) => ({ dist: (c.dist * before) / Math.max(1, spread()) }));
      else if (pointers.size === 1) move((c) => ({ az: c.az - 0.35 * (p.x - old.x), el: c.el + 0.35 * (p.y - old.y) }));
    });
    for (const type of ['pointerup', 'pointercancel']) {
      overlay.addEventListener(type, (e) => pointers.delete(e.pointerId));
    }
    overlay.addEventListener('pointerleave', () => onHover(null));
    overlay.addEventListener('wheel', (e) => {
      e.preventDefault();
      const px = e.deltaY * (e.deltaMode === 1 ? 16 : 1);
      move((c) => ({ dist: c.dist * Math.exp(Math.min(120, Math.max(-120, px)) * (e.ctrlKey ? 0.01 : 0.002)) }));
    }, { passive: false });

    function hover({ x, y }) {
      const scene = getScene();
      if (!scene || !view) return;
      const alts = visibleShells(scene).map((r) => r.altitude_km);
      const found = S.pick(scene.geo, view, x, y, alts, scene.skyOnly ? scene.minEl : null);
      if (!found) return onHover(null);
      onHover({
        regime: scene.shells.find((r) => r.altitude_km === found.alt),
        lit: SkymapShadow.isLit(scene.geo, found.p),
        ...S.lookAngles(scene.geo, found.p),
      });
    }

    new ResizeObserver(resize).observe(overlay);
    return { invalidate, move, renderer };
  }

  return { create };
})();
