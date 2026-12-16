const $ = id => document.getElementById(id);
const U = { Hz: 1, kHz: 1e3, MHz: 1e6, GHz: 1e9 };
const S = {
  mode: "scanner", scRun: false, obRun: false, viewInitialized: false,
  ch: [], shown: [], sel: null, cur: null, act: new Set(), rec: new Set(), dem: new Set(), dec: new Set(),
  filter: "", beacons: [], center: null, sc: null, scXBase: null, scXView: null, wf: null, wfImg: null, wide: null, geo: null,
  feat: null, disk: null, touched: false, geoT: false, dirty: true, audio: null, aq: [], ao: 0, reg: null, scCfg: {}
};

// ---------- helpers ----------
async function api(path, o = {}) {
  const headers = o.body ? { "Content-Type": "application/json" } : {};
  if (o.body) o = { ...o, body: JSON.stringify(o.body) };
  const r = await fetch(path, { ...o, headers });
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error((Array.isArray(d.detail) ? d.detail.map(x => x.msg).join("; ") : d.detail) || r.statusText);
  return d;
}
const say = m => { $("msg").textContent = m; };
const guard = fn => (...a) => Promise.resolve(fn(...a)).catch(e => say(e.message));
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const fmt = h => { const a = Math.abs(h); return a >= 1e9 ? (h / 1e9).toFixed(6) + " GHz" : a >= 1e6 ? (h / 1e6).toFixed(6) + " MHz" : a >= 1e3 ? (h / 1e3).toFixed(3) + " kHz" : h.toFixed(1) + " Hz"; };
const rate = r => r >= 1e6 ? (r / 1e6).toFixed(3) + " MS/s" : (r / 1e3).toFixed(2) + " kS/s";
function setHz(id, h) { const a = Math.abs(h), u = a >= 1e9 ? "GHz" : a >= 1e6 ? "MHz" : a >= 1e3 ? "kHz" : "Hz"; $(id + "-u").value = u; $(id).value = +(h / U[u]).toFixed(6); }
const getHz = id => Number($(id).value) * U[$(id + "-u").value];
document.querySelectorAll("[data-hz]").forEach(e => {
  const id = e.dataset.hz, cls = id.startsWith("e-") ? "oedit" : "cfg";
  e.className = "hz";
  e.innerHTML = `<input id="${id}" class="${cls}" type="number" step="any"><select id="${id}-u" class="${cls}">${Object.keys(U).map(u => `<option>${u}</option>`).join("")}</select>`;
});
function parse(buf, magic, n) {
  if (String.fromCharCode(...new Uint8Array(buf, 0, 4)) !== magic) return null;
  const v = new DataView(buf), counts = [];
  for (let i = 0; i < n; i++) counts.push(v.getUint32(4 + 4 * i, true));
  let o = 4 + 4 * n;
  return counts.map(k => { const a = new Float32Array(buf.slice(o, o + 4 * k)); o += 4 * k; return a; });
}
function sock(path, fn, bin) {
  const s = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + path);
  if (bin) s.binaryType = "arraybuffer";
  s.onmessage = e => fn(bin ? e.data : JSON.parse(e.data));
  s.onclose = () => setTimeout(() => sock(path, fn, bin), 1500);
}

// ---------- plotting ----------
const STOPS = [[0, 0, 0, 0], [.3, 0, 0, 10], [.5, 0, 0, 255], [.65, 0, 255, 255], [.8, 255, 255, 0], [.9, 255, 0, 0], [1, 255, 255, 255]];
const LUT = Array.from({ length: 256 }, (_, i) => {
  const t = i / 255; let k = 1; while (k < 6 && STOPS[k][0] < t) k++;
  const a = STOPS[k - 1], b = STOPS[k], f = (t - a[0]) / (b[0] - a[0]);
  return [1, 2, 3].map(j => a[j] + (b[j] - a[j]) * f);
});
function image(data, w, h, lo, hi, flip) {
  const c = document.createElement("canvas"); c.width = w; c.height = h;
  const x = c.getContext("2d"), im = x.createImageData(w, h), sp = hi - lo || 1;
  for (let r = 0; r < h; r++) {
    const sr = flip ? h - 1 - r : r;
    for (let i = 0; i < w; i++) {
      const t = Math.max(0, Math.min(255, Math.round((data[sr * w + i] - lo) / sp * 255))), p = LUT[t], o = (r * w + i) * 4;
      im.data[o] = p[0]; im.data[o + 1] = p[1]; im.data[o + 2] = p[2]; im.data[o + 3] = 255;
    }
  }
  x.putImageData(im, 0, 0);
  return c;
}
function nice(a, b, n) {
  const s = (b - a) / n, p = 10 ** Math.floor(Math.log10(s)), f = s / p, st = (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p, t = [];
  for (let v = Math.ceil(a / st - 1e-9) * st; v <= b + st * 1e-9; v += st) t.push(v);
  return [t, st];
}
const yrange = arrs => {
  let lo = Infinity, hi = -Infinity;
  for (const a of arrs) for (const v of a) { if (v < lo) lo = v; if (v > hi) hi = v; }
  return [Math.floor((lo - 3) / 5) * 5, Math.ceil((hi + 3) / 5) * 5];
};
// o: x[2], y[2], xl, yl, plain, noy, img, frac, s[{x,y,c,d}], v[{x,c,d}], hl[{y,c,d}], b[{a,z,c}]
function plot(c, o) {
  const d = devicePixelRatio || 1, r = c.getBoundingClientRect();
  if (r.width < 2 || r.height < 2) return;
  const W = Math.round(r.width * d), H = Math.round(r.height * d);
  if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
  const g = c.getContext("2d"); g.setTransform(d, 0, 0, d, 0, 0);
  const w0 = r.width, h0 = r.height, L = 8, R = 4, T = 4, B = 4, w = w0 - L - R, h = h0 - T - B;
  c._zoomXOnly = Boolean(o.zoomXOnly);
  if (c._zoomXOnly) {
    c._view = {
      x: S.scXView ? [...S.scXView] : [...o.x],
      y: [...o.y],
      zoomed: Boolean(S.scXView),
    };
  } else {
    c._view = { x: [...o.x], y: [...o.y], zoomed: false };
  }
  const [x0, x1] = c._view.x, [y0, y1] = c._view.y;
  const X = v => L + (v - x0) / (x1 - x0) * w, Y = v => T + (y1 - v) / (y1 - y0) * h;
  c._g = { L, T, w, h, x0, x1, y0, y1 };
  bindPlotInteractions(c);
  g.fillStyle = "#05080a"; g.fillRect(0, 0, w0, h0);
  g.font = "11px ui-monospace,Consolas,monospace";
  const span = x1 - x0, u = o.plain ? 1 : span >= 1e6 ? 1e6 : span >= 1e3 ? 1e3 : 1, ul = u === 1e6 ? "MHz" : u === 1e3 ? "kHz" : "Hz";
  const [xt, xs] = nice(x0, x1, Math.max(3, Math.floor(w / 80))), dec = Math.max(0, Math.ceil(-Math.log10(xs / u) - 1e-9));
  const yTicks = o.noy ? [] : nice(y0, y1, 5)[0];
  g.save(); g.beginPath(); g.rect(L, T, w, h); g.clip();
  if (o.img) {
    g.imageSmoothingEnabled = false;
    const imageYBottom = o.y[0] + (o.y[1] - o.y[0]) * (o.frac || 1);
    g.drawImage(
      o.img,
      X(o.x[0]),
      Y(o.y[0]),
      X(o.x[1]) - X(o.x[0]),
      Y(imageYBottom) - Y(o.y[0]),
    );
  }
  g.strokeStyle = "rgba(45,58,68,.72)"; g.fillStyle = "#c9d4dc"; g.setLineDash([]);
  for (const v of xt) { g.beginPath(); g.moveTo(X(v), T); g.lineTo(X(v), T + h); g.stroke(); }
  for (const v of yTicks) { g.beginPath(); g.moveTo(L, Y(v)); g.lineTo(L + w, Y(v)); g.stroke(); }
  for (const b of o.b || []) { g.fillStyle = b.c; g.fillRect(X(b.a), T, X(b.z) - X(b.a), h); }
  const line = (c2, d2) => { g.strokeStyle = c2; g.lineWidth = 1; g.setLineDash(d2 ? [5, 4] : []); };
  for (const v of o.v || []) { line(v.c, v.d); g.beginPath(); g.moveTo(X(v.x), T); g.lineTo(X(v.x), T + h); g.stroke(); }
  for (const v of o.hl || []) { line(v.c, v.d); g.beginPath(); g.moveTo(L, Y(v.y)); g.lineTo(L + w, Y(v.y)); g.stroke(); }
  for (const s of o.s || []) { line(s.c, s.d); g.beginPath(); for (let i = 0; i < s.y.length; i++) { const px = X(s.x[i]), py = Y(s.y[i]); i ? g.lineTo(px, py) : g.moveTo(px, py); } g.stroke(); }
  g.restore(); g.strokeStyle = "#3a4a56"; g.setLineDash([]); g.strokeRect(L, T, w, h);

  const tag = (text, x, y, align = "left") => {
    if (!text) return null;
    const pad = 4, width = g.measureText(text).width + pad * 2, height = 15;
    const left = align === "right" ? x - width : align === "center" ? x - width / 2 : x;
    g.fillStyle = "rgba(5,8,10,.82)";
    g.fillRect(left, y - 11, width, height);
    g.fillStyle = "#c9d4dc";
    g.textAlign = align;
    g.fillText(text, align === "left" ? left + pad : align === "right" ? left + width - pad : x, y);
    return { x: left, y: y - 11, width, height };
  };
  tag(`${o.xl || ""}${o.xl && !o.plain ? ` (${ul})` : ""}${o.yl ? ` · ${o.yl}` : ""}`, L + 4, T + 13);
  c._resetRect = null;
  if (c._view.zoomed) {
    c._resetRect = tag("Reset zoom", L + w - 4, T + 13, "right");
  } else {
    tag(o.title || "", L + w - 4, T + 13, "right");
  }
  g.textAlign = "center";
  for (const v of xt) {
    if (X(v) > L + 72) tag((v / u).toFixed(dec), X(v), T + 29, "center");
  }
  for (const v of yTicks) {
    const y = Y(v) + 4;
    if (y > T + 36) tag(String(Math.round(v * 10) / 10), L + 3, y);
  }
  c._centerRect = c._zoomXOnly ? tag("Center", L + 4, T + h - 4) : null;
}

function zoomPlot(c, fx, factor, view = c._view) {
  if (!c._zoomXOnly) return;
  factor = Math.max(0.05, Math.min(20, factor));
  const [x0, x1] = view.x;
  const xSpan = (x1 - x0) * factor;
  const anchorX = x0 + fx * (x1 - x0);
  c._view = {
    x: [anchorX - fx * xSpan, anchorX + (1 - fx) * xSpan],
    y: [...view.y],
    zoomed: true,
  };
  S.scXView = [...c._view.x];
  S.dirty = true;
}

function centerScannerPlot() {
  if (!S.scXBase || !S.scXView) return;
  const center = (S.scXBase[0] + S.scXBase[1]) / 2;
  const span = S.scXView[1] - S.scXView[0];
  S.scXView = [center - span / 2, center + span / 2];
  if (span >= (S.scXBase[1] - S.scXBase[0]) * (1 - 1e-9)) {
    S.scXView = null;
  }
  S.dirty = true;
}

function pointerPosition(c, event) {
  const rect = c.getBoundingClientRect(), g = c._g;
  return {
    x: event.clientX - rect.left,
    y: event.clientY - rect.top,
    fx: Math.max(0, Math.min(1, (event.clientX - rect.left - g.L) / g.w)),
  };
}

function bindPlotInteractions(c) {
  if (c._plotInteractionsBound) return;
  c._plotInteractionsBound = true;
  c._pointers = new Map();
  c.title = "Mouse wheel or horizontal pinch: zoom frequency; drag horizontally: pan; Center recenters; Reset zoom restores the full range.";
  c.addEventListener("wheel", event => {
    if (!c._g || !c._zoomXOnly) return;
    event.preventDefault();
    const p = pointerPosition(c, event);
    zoomPlot(c, p.fx, Math.exp(Math.max(-1, Math.min(1, event.deltaY * 0.0015))));
  }, { passive: false });
  c.addEventListener("pointerdown", event => {
    if (!c._g || !c._zoomXOnly || (event.pointerType === "mouse" && event.button !== 0)) return;
    event.preventDefault();
    const position = pointerPosition(c, event);
    const centerButton = c._centerRect;
    if (centerButton && position.x >= centerButton.x && position.x <= centerButton.x + centerButton.width
      && position.y >= centerButton.y && position.y <= centerButton.y + centerButton.height) {
      centerScannerPlot();
      return;
    }
    const reset = c._resetRect;
    if (reset && position.x >= reset.x && position.x <= reset.x + reset.width
      && position.y >= reset.y && position.y <= reset.y + reset.height) {
      S.scXView = null;
      c._view.zoomed = false;
      c._gesture = null;
      S.dirty = true;
      return;
    }
    c.setPointerCapture(event.pointerId);
    c._pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
    const points = [...c._pointers.values()];
    if (points.length === 1) {
      c._gesture = { type: "pan", start: points[0], view: { x: [...c._view.x], y: [...c._view.y] } };
    } else if (points.length === 2) {
      const [a, b] = points;
      const rect = c.getBoundingClientRect();
      const g = c._g;
      c._gesture = {
        type: "pinch",
        view: { x: [...c._view.x], y: [...c._view.y] },
        distance: Math.max(1, Math.abs(a.x - b.x)),
        centerX: (a.x + b.x) / 2,
        fx: Math.max(0, Math.min(1, ((a.x + b.x) / 2 - rect.left - g.L) / g.w)),
      };
    }
  });
  c.addEventListener("pointermove", event => {
    if (!c._pointers.has(event.pointerId) || !c._gesture || !c._g) return;
    event.preventDefault();
    c._pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
    const points = [...c._pointers.values()], gesture = c._gesture, g = c._g;
    if (gesture.type === "pan" && points.length === 1) {
      const pixelDx = points[0].x - gesture.start.x;
      if (Math.abs(pixelDx) < 2) return;
      const dx = pixelDx / g.w * (gesture.view.x[1] - gesture.view.x[0]);
      c._view = {
        x: [gesture.view.x[0] - dx, gesture.view.x[1] - dx],
        y: [...gesture.view.y],
        zoomed: true,
      };
      S.scXView = [...c._view.x];
    } else if (gesture.type === "pinch" && points.length === 2) {
      const [a, b] = points, centerX = (a.x + b.x) / 2;
      const distance = Math.max(1, Math.abs(a.x - b.x));
      const factor = gesture.distance / distance;
      zoomPlot(c, gesture.fx, factor, gesture.view);
      const dx = (centerX - gesture.centerX) / g.w * (c._view.x[1] - c._view.x[0]);
      c._view.x = [c._view.x[0] - dx, c._view.x[1] - dx];
      S.scXView = [...c._view.x];
    }
    S.dirty = true;
  });
  const finish = event => {
    c._pointers.delete(event.pointerId);
    const remaining = [...c._pointers.values()];
    if (remaining.length === 1) {
      c._gesture = { type: "pan", start: remaining[0], view: { x: [...c._view.x], y: [...c._view.y] } };
    } else if (!remaining.length) c._gesture = null;
  };
  c.addEventListener("pointerup", finish);
  c.addEventListener("pointercancel", finish);
  c.addEventListener("dblclick", () => {
    if (!c._zoomXOnly) return;
    S.scXView = null;
    if (c._view) c._view.zoomed = false;
    c._gesture = null;
    S.dirty = true;
  });
}

// ---------- render ----------
function renderScanner() {
  if (!S.sc) return;
  const [f, p, m, t] = S.sc, x = [f[0], f[f.length - 1]];
  const inr = v => v >= x[0] && v <= x[1];
  const bands = S.beacons.filter(b => b.bandwidth > 0 && inr(b.frequency)).map(b => ({ a: b.frequency - b.bandwidth / 2, z: b.frequency + b.bandwidth / 2, c: "rgba(61,220,132,.16)" }));
  const vl = S.beacons.filter(b => inr(b.frequency)).map(b => ({ x: b.frequency, c: "#3ddc84", d: 1 }));
  if (S.center != null) vl.push({ x: S.center, c: "#ffffff", d: 1 });
  if (!S.scXBase || S.scXBase[0] !== x[0] || S.scXBase[1] !== x[1]) {
    S.scXBase = [...x];
    S.scXView = null;
  }
  plot($("sc-spec"), { x, y: yrange([p, m, t]), title: "Scanner spectrum", xl: "Frequency", yl: "Power (dB)", zoomXOnly: true, b: bands, v: vl,
    s: [{ x: f, y: p, c: "#19d3e6" }, { x: f, y: m, c: "#ffd400" }, { x: f, y: t, c: "#ff4d4d", d: 1 }] });
  plot($("sc-wf"), { x, y: [300, 0], title: "Scanner waterfall", xl: "Frequency", yl: "Time", zoomXOnly: true, img: S.wfImg });
}
function renderObserver() {
  if (S.wide) {
    const [f, p] = S.wide, y = yrange([p]), x = [f[0], f[f.length - 1]];
    const o = { x, y, title: "Wideband spectrum", xl: "Frequency", yl: "Power (dB)", s: [{ x: f, y: p, c: "#19d3e6" }] };
    if (S.geo && !S.disk) { o.b = [{ a: S.geo.a, z: S.geo.z, c: "rgba(255,176,0,.22)" }]; o.v = [{ x: (S.geo.a + S.geo.z) / 2, c: "#ffb000", d: 1 }]; }
    plot($("ob-wide"), o);
  } else plot($("ob-wide"), { x: [0, 1], y: [0, 1], xl: "Frequency", yl: "Power (dB)" });
  const F = S.feat;
  if (!F) {
    $("feature-overlay").hidden = true;
    plot($("ob-spec"), { x: [-1, 1], y: [0, 1], title: "Channel spectrum", yl: "Power (dB)", noy: true });
    plot($("ob-wf"), { x: [-1, 1], y: [256, 0], title: "Channel waterfall", xl: "Frequency offset", yl: "Time" });
    return;
  }
  $("feature-overlay").hidden = false;
  const m = F.m, x = [F.off[0], F.off[F.off.length - 1]], o = { x, y: yrange([F.sp]), title: "Channel spectrum", xl: "Frequency offset", yl: "Power (dB)", s: [{ x: F.off, y: F.sp, c: "#19d3e6" }] };
  if (!Number.isNaN(m[7])) o.hl = [{ y: m[7], c: "#ff4d4d", d: 1 }];
  plot($("ob-spec"), o);
  plot($("ob-wf"), { x, y: [256, 0], title: "Channel waterfall", xl: "Frequency offset", yl: "Time", img: F.wfImg, frac: m[4] / 256 });
}
function frame() { if (S.dirty) { S.dirty = false; S.mode === "scanner" ? renderScanner() : renderObserver(); } requestAnimationFrame(frame); }
const dirty = () => { S.dirty = true; };
addEventListener("resize", dirty);

// ---------- feature frames (live + disk) ----------
function setFeat(buf) {
  const a = parse(buf, "SSFT", 4); if (!a) return;
  const m = a[0], bins = a[1].length, rows = m[4];
  S.feat = { m, off: a[1], sp: a[2], wf: a[3], wfImg: image(a[3], bins, rows, m[1], m[2]) };
  const nan = v => Number.isNaN(v);
  $("f-gain").textContent = nan(m[5]) ? "--" : m[5].toFixed(1) + " dB";
  $("f-snr").textContent = nan(m[0]) ? "--" : m[0].toFixed(1) + " dB";
  const bw = !nan(m[6]) ? m[6] : S.geo ? S.geo.z - S.geo.a : NaN;
  $("f-bw").textContent = nan(bw) ? "--" : fmt(bw);
  $("f-rate").textContent = nan(m[3]) ? "--" : rate(m[3]);
  dirty(); return m;
}

// ---------- scanner ----------
function scCollect() {
  const all = { start_frequency: getHz("sc-f0"), stop_frequency: getHz("sc-f1"), gain: Number($("sc-gain").value), sample_rate: getHz("sc-sr"),
    smoothing: Number($("sc-sm").value), threshold_offset: Number($("sc-th").value), dynamic_threshold: $("sc-dyn").checked, beacon_bandwidth: getHz("sc-bb") };
  return Object.fromEntries(Object.entries(all).filter(([k]) => k in S.scCfg));
}
const scRun = once => guard(async () => { await api("/api/scanner/config", { method: "PUT", body: scCollect() }); await api(once ? "/api/scanner/single-shot" : "/api/scanner/start", { method: "POST" }); await refreshState(); });
function scFill(c) {
  S.scCfg = c; setHz("sc-f0", c.start_frequency); setHz("sc-f1", c.stop_frequency); setHz("sc-sr", c.sample_rate);
  $("sc-gain").value = c.gain; $("sc-gain-v").textContent = c.gain + "%"; $("sc-sm").value = c.smoothing; $("sc-th").value = c.threshold_offset;
  $("sc-dyn").checked = c.dynamic_threshold; if ("beacon_bandwidth" in c) setHz("sc-bb", c.beacon_bandwidth);
}
function onSpectrum(buf) {
  const a = parse(buf, "SSSP", 4); if (!a) return; S.sc = a;
  const bins = a[1].length, t = a[3], range = [a[0][0], a[0][a[0].length - 1]];
  let mean = 0; for (const v of t) mean += v; mean /= t.length || 1;
  if (!S.wf || S.wf.n !== bins || S.wf.range[0] !== range[0] || S.wf.range[1] !== range[1]) {
    S.wf = { n: bins, range, b: new Float32Array(300 * bins).fill(-1000) };
  }
  S.wf.b.copyWithin(bins, 0, S.wf.b.length - bins); S.wf.b.set(a[1], 0);
  S.wfImg = image(S.wf.b, bins, 300, mean - 30, mean + 30); dirty();
}
$("sc-spec").onmousemove = e => {
  const c = e.target, g = c._g; if (!g || !S.sc) return;
  const f = S.sc[0], x = e.clientX - c.getBoundingClientRect().left, fr = g.x0 + (x - g.L) / g.w * (g.x1 - g.x0);
  const i = Math.round((fr - f[0]) / (f[f.length - 1] - f[0]) * (f.length - 1));
  if (i >= 0 && i < f.length) $("hover").textContent = `Frequency: ${fmt(f[i])}  Power: ${S.sc[1][i].toFixed(1)} dB`;
};

// ---------- channels ----------
function channelMatches(c) {
  const words = $("ch-filter").value.toLowerCase().split(/\s+/).filter(Boolean);
  const text = `${c.name} ${c.info} ${c.modulation} ${c.protocol}`.toLowerCase();
  if (!words.every(word => text.includes(word))) return false;
  if ($("ch-filter-mod").value && c.modulation !== $("ch-filter-mod").value) return false;
  if ($("ch-filter-pro").value && c.protocol !== $("ch-filter-pro").value) return false;

  const center = (c.start_frequency + c.stop_frequency) / 2;
  const bandwidth = c.stop_frequency - c.start_frequency;
  const centerUnit = U[$("ch-center-unit").value];
  const bandwidthUnit = U[$("ch-bw-unit").value];
  const toOptionalHz = (id, unit) => {
    const value = Number($(id).value);
    return value > 0 ? value * unit : null;
  };
  const centerMin = toOptionalHz("ch-center-min", centerUnit);
  const centerMax = toOptionalHz("ch-center-max", centerUnit);
  const bandwidthMin = toOptionalHz("ch-bw-min", bandwidthUnit);
  const bandwidthMax = toOptionalHz("ch-bw-max", bandwidthUnit);
  if (centerMin !== null && center < centerMin) return false;
  if (centerMax !== null && center > centerMax) return false;
  if (bandwidthMin !== null && bandwidth < bandwidthMin) return false;
  if (bandwidthMax !== null && bandwidth > bandwidthMax) return false;
  return true;
}
function setFilterChoices(id, values) {
  const select = $(id), previous = select.value;
  const options = [...new Set(values.filter(Boolean))].sort((a, b) => a.localeCompare(b, undefined, { sensitivity: "base" }));
  select.innerHTML = `<option value="">Any</option>${options.map(value => `<option value="${esc(value)}">${esc(value)}</option>`).join("")}`;
  if (options.includes(previous)) select.value = previous;
}
function editChoice(selectId, customId, options, value) {
  const select = $(selectId), custom = $(customId);
  const known = [...new Set(options.filter(Boolean))];
  select.innerHTML = `<option value="">Select…</option>${known.map(option => `<option value="${esc(option)}">${esc(option)}</option>`).join("")}<option value="__custom__">Custom…</option>`;
  if (!value) {
    select.value = "";
    custom.hidden = true;
    custom.value = "";
  } else if (known.includes(value)) {
    select.value = value;
    custom.hidden = true;
    custom.value = "";
  } else {
    select.value = "__custom__";
    custom.hidden = false;
    custom.value = value || "";
  }
}
function editValue(selectId, customId) {
  return $(selectId).value === "__custom__" ? $(customId).value.trim() : $(selectId).value;
}
function drawRows() {
  S.filter = $("ch-filter").value;
  S.shown = S.ch.filter(channelMatches);
  $("ch-count").textContent = `${S.shown.length} of ${S.ch.length}`;
  $("channels").innerHTML = S.shown.map(c => {
    const mid = (c.start_frequency + c.stop_frequency) / 2, bw = c.stop_frequency - c.start_frequency;
    return `<div class="row" data-id="${c.id}"><div class="nm"><b>${esc(c.name)}  ${c.capture_count}:[${c.sample_count.toLocaleString()}]</b>` +
      `<span>${fmt(mid)}  BW ${fmt(bw)}  ${esc(c.modulation)}${c.protocol && c.protocol !== "unknown" ? " / " + esc(c.protocol) : ""}</span></div>` +
      `<button data-k="dem" ${S.dec.has(c.id) ? "" : "disabled"} class="${S.dem.has(c.id) ? "on" : ""}">Demod</button>` +
      `<button data-k="rec" class="${S.rec.has(c.id) ? "on" : ""}">Record</button></div>`;
  }).join("");
  marks(); lock();
}
function marks() {
  document.querySelectorAll("#channels .row").forEach(r => {
    const id = +r.dataset.id; r.classList.toggle("sel", id === S.sel); r.classList.toggle("cur", id === S.cur); r.classList.toggle("act", S.act.has(id));
  });
  const vis = S.shown.map(c => c.id), dem = vis.filter(i => S.dec.has(i));
  $("all-dem").setAttribute("aria-pressed", String(dem.length > 0 && dem.every(i => S.dem.has(i))));
  $("all-rec").setAttribute("aria-pressed", String(vis.length > 0 && vis.every(i => S.rec.has(i))));
  $("all-dem").disabled = dem.length === 0;
  $("all-rec").disabled = vis.length === 0;
}
const refreshChannels = guard(async () => {
  const [ch, reg] = await Promise.all([api("/api/channels"), api("/api/registry")]);
  S.ch = ch; S.reg = reg; S.dec = new Set(reg.decodable); S.act = new Set(ch.filter(c => c.active).map(c => c.id));
  const ids = new Set(ch.map(c => c.id));
  if (!ids.has(S.sel)) S.sel = null;
  for (const set of [S.rec, S.dem]) for (const i of [...set]) if (!ids.has(i)) set.delete(i);
  for (const id of [...S.dem]) if (!S.dec.has(id)) S.dem.delete(id);
  setFilterChoices("ch-filter-mod", S.ch.map(channel => channel.modulation));
  setFilterChoices("ch-filter-pro", S.ch.map(channel => channel.protocol));
  drawRows();
  if (S.sel != null && !S.touched) fillEdit(S.sel);
  if (S.sel != null) loadCaps();
});
function fillEdit(id) {
  const c = S.ch.find(x => x.id === id); if (!c) return;
  $("e-name").value = c.name; setHz("e-c", (c.start_frequency + c.stop_frequency) / 2); setHz("e-b", c.stop_frequency - c.start_frequency);
  editChoice("e-mod", "e-mod-custom", S.reg?.modulations || [], c.modulation);
  protoList(c.protocol); $("e-info").value = c.info;
  S.touched = S.geoT = false;
}
function protoList(value = "") {
  const modulation = editValue("e-mod", "e-mod-custom");
  const protocols = (S.reg && S.reg.protocols[modulation]) || [];
  editChoice("e-pro", "e-pro-custom", protocols, value || editValue("e-pro", "e-pro-custom"));
}
async function pick(id) {
  S.sel = id; S.disk = null; $("disk-bar").hidden = true; fillEdit(id); marks(); loadCaps();
  if (S.obRun && $("ob-mode").value === "manual") { if (!S.audio) audioOn(); await api("/api/observer/tune", { method: "POST", body: { channel_id: id } }); }
}
const pushTargets = guard(async () => { if (S.obRun) await api("/api/observer/targets", { method: "POST", body: { record_ids: [...S.rec], demod_ids: [...S.dem] } }); });
$("channels").onclick = e => {
  const row = e.target.closest(".row"); if (!row) return; const id = +row.dataset.id, k = e.target.dataset.k;
  if (k) { const set = k === "rec" ? S.rec : S.dem; set.has(id) ? set.delete(id) : set.add(id); e.target.classList.toggle("on"); marks(); pushTargets(); }
  else guard(pick)(id);
};
function toggleAll(set, ids) {
  const clear = ids.length > 0 && ids.every(id => set.has(id));
  for (const id of ids) clear ? set.delete(id) : set.add(id);
  drawRows(); pushTargets();
}
$("all-dem").onclick = () => toggleAll(S.dem, S.shown.filter(c => S.dec.has(c.id)).map(c => c.id));
$("all-rec").onclick = () => toggleAll(S.rec, S.shown.map(c => c.id));
$("ch-filter").oninput = () => drawRows();
for (const id of ["ch-filter-mod", "ch-filter-pro", "ch-center-min", "ch-center-max", "ch-bw-min", "ch-bw-max", "ch-center-unit", "ch-bw-unit"]) {
  $(id).addEventListener("input", drawRows);
  $(id).addEventListener("change", drawRows);
}
$("ch-filter-more").onclick = () => {
  const range = $("ch-filter-range"), expanded = range.hidden;
  range.hidden = !expanded;
  $("ch-filter-more").setAttribute("aria-expanded", String(expanded));
  $("ch-filter-more").textContent = expanded ? "Hide parameters" : "Parameters";
};
$("ch-filter-clear").onclick = () => {
  $("ch-filter").value = "";
  $("ch-filter-mod").value = "";
  $("ch-filter-pro").value = "";
  for (const id of ["ch-center-min", "ch-center-max", "ch-bw-min", "ch-bw-max"]) $(id).value = "";
  $("ch-center-unit").value = "MHz";
  $("ch-bw-unit").value = "kHz";
  drawRows();
};
$("ob-sort").onclick = guard(async () => { say("Sorting…"); const r = await api("/api/classifier/sort", { method: "POST" }); say(`Updated ${r.updated}, skipped ${r.skipped}`); await refreshChannels(); });

// ---------- channel editor / recordings ----------
for (const id of ["e-name", "e-mod-custom", "e-pro-custom", "e-info"]) $(id).addEventListener("input", () => { S.touched = true; });
$("e-mod").addEventListener("change", () => {
  S.touched = true;
  $("e-mod-custom").hidden = $("e-mod").value !== "__custom__";
  protoList();
});
$("e-pro").addEventListener("change", () => {
  S.touched = true;
  $("e-pro-custom").hidden = $("e-pro").value !== "__custom__";
});
for (const id of ["e-c", "e-b", "e-c-u", "e-b-u"]) $(id).addEventListener("input", () => { S.touched = S.geoT = true; });
$("e-save").onclick = guard(async () => {
  if (S.sel == null) return; const c = getHz("e-c"), b = getHz("e-b");
  if (S.geoT && b <= 0) throw new Error("bandwidth must be above 0");
  const r = await api("/api/channels/" + S.sel, { method: "PUT", body: { name: $("e-name").value, start: S.geoT ? c - b / 2 : null, end: S.geoT ? c + b / 2 : null, modulation: editValue("e-mod", "e-mod-custom"), protocol: editValue("e-pro", "e-pro-custom"), info: $("e-info").value } });
  S.sel = r.id; S.touched = S.geoT = false; await refreshChannels(); say("Channel saved");
});
$("e-del").onclick = guard(async () => {
  if (S.sel == null || !confirm("Delete this channel? Its recordings stay on disk.")) return;
  await api("/api/channels/delete", { method: "POST", body: { ids: [S.sel] } }); S.sel = null; await refreshChannels();
});
const loadCaps = guard(async () => {
  if (S.sel == null) { $("caps").replaceChildren(); return; }
  const rows = await api(`/api/channels/${S.sel}/captures`);
  $("caps").innerHTML = rows.map(r => `<li data-f="${esc(r.capture_file)}" class="${S.disk && S.disk.file === r.capture_file ? "sel" : ""}">${esc(r.capture_file)}  ${esc(String(r.time).slice(11, 19))}  ${r.num_samples.toLocaleString()} smp @ ${rate(r.bandwidth)}</li>`).join("");
});
$("caps").onclick = guard(async e => {
  const li = e.target.closest("li"); if (!li || S.sel == null) return;
  if (S.obRun) { await api("/api/observer/stop", { method: "POST" }); say("Observer stopped to open the recording"); }
  S.disk = { id: S.sel, file: li.dataset.f, start: 0, busy: false, again: false };
  $("disk-bar").hidden = false; $("disk").value = 0; await diskFetch(true); loadCaps();
});
async function diskFetch(first) {
  const d = S.disk; if (!d) return; if (d.busy) { d.again = true; return; } d.busy = true;
  try {
    const r = await fetch(`/api/channels/${d.id}/captures/${encodeURIComponent(d.file)}/features?start=${d.start}`);
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
    const m = setFeat(await r.arrayBuffer());
    if (first) { $("disk").max = Math.max(0, m[9] - 65536); $("disk").disabled = m[9] <= 65536; }
    $("disk-pos").textContent = `${d.start.toLocaleString()} / ${m[9].toLocaleString()}`;
  } catch (e) { say(e.message); S.feat = null; dirty(); }
  d.busy = false; if (d.again) { d.again = false; diskFetch(); }
}
$("disk").oninput = e => { if (S.disk) { S.disk.start = +e.target.value; diskFetch(); } };
$("cap-del").onclick = guard(async () => {
  const li = document.querySelector("#caps li.sel"); if (!li || !confirm("Delete this recording? This cannot be undone.")) return;
  await api(`/api/channels/${S.sel}/captures/${encodeURIComponent(li.dataset.f)}`, { method: "DELETE" });
  S.disk = null; S.feat = null; $("disk-bar").hidden = true; await refreshChannels(); dirty();
});

// ---------- observer ----------
function obFill(c) { $("ob-mode").value = c.mode; $("ob-target").value = c.target_samples; $("ob-gain").value = c.gain; $("ob-gain-v").textContent = c.gain + "%"; $("ob-th").value = c.threshold_db; S.rec = new Set(c.record_ids); S.dem = new Set(c.demod_ids); }
$("ob-start").onclick = guard(async () => {
  S.disk = null; S.feat = null; $("disk-bar").hidden = true;
  if (S.sel == null && S.ch.length) S.sel = S.ch[0].id;
  await api("/api/observer/config", { method: "PUT", body: { mode: $("ob-mode").value, gain: +$("ob-gain").value, threshold_db: +$("ob-th").value, target_samples: +$("ob-target").value, channel_id: S.sel, record_ids: [...S.rec], demod_ids: [...S.dem] } });
  await api("/api/observer/start", { method: "POST" }); say(""); await refreshState(); marks();
});
$("ob-stop").onclick = guard(async () => { await api("/api/observer/stop", { method: "POST" }); setTimeout(refreshState, 500); });
let gt; const live = body => { clearTimeout(gt); gt = setTimeout(guard(() => S.obRun ? api("/api/observer/live", { method: "POST", body }) : 0), 80); };
$("ob-gain").oninput = e => { $("ob-gain-v").textContent = e.target.value + "%"; live({ gain: +e.target.value }); };
$("ob-th").onchange = e => live({ threshold_db: +e.target.value });
$("sc-gain").oninput = e => { $("sc-gain-v").textContent = e.target.value + "%"; };
function audioOn() {
  if (S.audio) return; S.audio = new AudioContext({ sampleRate: 48000 });
  const n = S.audio.createScriptProcessor(4096, 0, 1);
  n.onaudioprocess = e => {
    const o = e.outputBuffer.getChannelData(0); o.fill(0); let w = 0;
    while (w < o.length && S.aq.length) { const c = S.aq[0], k = Math.min(o.length - w, c.length - S.ao); o.set(c.subarray(S.ao, S.ao + k), w); w += k; S.ao += k; if (S.ao >= c.length) { S.aq.shift(); S.ao = 0; } }
  };
  n.connect(S.audio.destination); $("ob-audio").textContent = "Audio on";
}
$("ob-audio").onclick = audioOn;

// ---------- state / locking ----------
function lock() {
  const busy = !S.viewInitialized || S.scRun || S.obRun, auto = $("ob-mode").value === "auto";
  $("tab-scanner").disabled = $("tab-observer").disabled = false;
  document.querySelectorAll(".cfg").forEach(e => { e.disabled = !S.viewInitialized || S.scRun; });
  $("sc-start").disabled = $("sc-once").disabled = busy; $("sc-stop").disabled = !S.scRun;
  document.querySelectorAll(".ocfg").forEach(e => { e.disabled = !S.viewInitialized || S.obRun; });
  document.querySelectorAll(".gcfg").forEach(e => { e.disabled = !S.viewInitialized || (S.obRun && auto); });
  document.querySelectorAll(".oedit").forEach(e => { e.disabled = !S.viewInitialized || S.obRun; });
  $("ob-start").disabled = busy; $("ob-stop").disabled = !S.obRun; $("ob-sort").disabled = !S.viewInitialized || S.obRun;
  $("all-dem").disabled = !S.viewInitialized || !S.shown.some(c => S.dec.has(c.id)) || (S.obRun && auto);
  $("all-rec").disabled = !S.viewInitialized || S.shown.length === 0 || (S.obRun && auto);
  document.querySelectorAll("#channels button[data-k]").forEach(b => {
    const id = +b.closest(".row").dataset.id;
    b.disabled = !S.viewInitialized || (b.dataset.k === "dem" && !S.dec.has(id)) || (S.obRun && auto);
  });
}
const refreshState = guard(async () => {
  const s = await api("/api/state"), was = S.obRun;
  S.scRun = !["idle", "finished", "stopped"].includes(s.scanner); S.obRun = s.observer === "running";
  if (s.scanner === "idle") $("cf").textContent = $("cf").textContent;
  if (S.obRun) S.cur = (await api("/api/observer/current")).channel_id; else S.cur = null, S.act.clear();
  if (!S.viewInitialized) {
    if (S.obRun) show("observer");
    else if (S.scRun) show("scanner");
    S.viewInitialized = true;
  }
  if (was && !S.obRun) refreshChannels();
  lock(); marks();
});
function show(m) {
  S.mode = m; $("view-scanner").hidden = m !== "scanner"; $("view-observer").hidden = m !== "observer";
  $("tab-scanner").setAttribute("aria-pressed", m === "scanner"); $("tab-observer").setAttribute("aria-pressed", m === "observer");
  if (m === "observer") refreshChannels(); dirty();
}
$("tab-scanner").onclick = () => show("scanner"); $("tab-observer").onclick = () => show("observer");
$("sc-start").onclick = scRun(false); $("sc-once").onclick = scRun(true);
$("sc-stop").onclick = guard(async () => { await api("/api/scanner/stop", { method: "POST" }); setTimeout(refreshState, 500); });
$("sc-preset").onchange = e => { if (!e.target.value) return; const p = JSON.parse(e.target.value); setHz("sc-f0", p.start_frequency); setHz("sc-f1", p.stop_frequency); };

// ---------- sockets ----------
sock("/ws/spectrum", onSpectrum, true);
sock("/ws/observer", b => { const a = parse(b, "SSWB", 2); if (a) { S.wide = a; dirty(); } }, true);
sock("/ws/features", b => { if (!S.disk) setFeat(b); }, true);
sock("/ws/audio", b => { const a = parse(b, "SSAU", 1); if (a && S.audio) { S.aq.push(a[0]); if (S.aq.length > 40) S.aq.splice(0, S.aq.length - 40); } }, true);
sock("/ws/scanner-events", ev => {
  if (ev.event === "scanner.frequency_changed") { S.center = ev.frequency; $("cf").textContent = fmt(ev.frequency); dirty(); }
  else if (ev.event === "scanner.scan_completed") {
    S.beacons = (ev.data || []).filter(b => b.frequency != null).sort((a, b) => a.frequency - b.frequency);
    $("beacon-count").textContent = `Beacons: ${S.beacons.length}`; dirty();
  } else if (ev.event === "scanner.state_changed") refreshState();
});
let pt;
sock("/ws/observer-events", ev => {
  switch (ev.event) {
    case "observer.channel_changed": S.cur = ev.channel_id; marks(); break;
    case "observer.channel_geometry": S.geo = { a: ev.start_frequency, z: ev.stop_frequency }; dirty(); break;
    case "observer.activity_changed": ev.active ? S.act.add(ev.channel_id) : S.act.delete(ev.channel_id); marks(); break;
    case "observer.channel_merged":
      for (const set of [S.rec, S.dem, S.act]) if (set.delete(ev.removed_id)) set.add(ev.surviving_id);
      if (S.sel === ev.removed_id) S.sel = ev.surviving_id; refreshChannels(); break;
    case "observer.channels_changed": case "observer.progress": clearTimeout(pt); pt = setTimeout(refreshChannels, 1000); break;
    case "observer.state_changed": refreshState(); break;
    case "observer.error": say(ev.message); break;
  }
});

// ---------- init ----------
(async () => {
  lock(); requestAnimationFrame(frame);
  try {
    await refreshState();
    scFill(await api("/api/scanner/config")); obFill(await api("/api/observer/config"));
    const p = await api("/api/presets");
    for (const [n, r] of Object.entries(p)) { const o = document.createElement("option"); o.value = JSON.stringify(r); o.textContent = n; $("sc-preset").append(o); }
    await refreshChannels(); lock(); marks();
  } catch (e) { say(e.message); }
  setInterval(refreshState, 2000);
})();
