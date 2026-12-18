// RFI demo front-end: websocket waterfall + RFI mask rendering, controls, live stats.
// Plain JS, no build step. Internals are documented in docs/dev/frontend.md;
// the binary message format in docs/dev/protocol.md.
"use strict";

const H = 512;                      // history rows kept (= model context)
// rows displayed: a sweep row takes seconds, so show a shorter history there
const displayRows = () => (S.mode === "sweep" ? 128 : H);
const DB_MIN = 43, DB_MAX = 90;     // model input window (rfi/preprocess.py)
const SURFACE = "#191919";
const CSS = getComputedStyle(document.documentElement);
const COLORS = {
  text: CSS.getPropertyValue("--text-primary").trim() || "#efefef",
  text2: CSS.getPropertyValue("--text-secondary").trim() || "#9c9c9c",
  grid: CSS.getPropertyValue("--grid").trim() || "#303030",
  axis: CSS.getPropertyValue("--axis").trim() || "#474747",
  rfi: [0xe7, 0x66, 0x24],
  gt: [0xd9, 0x5b, 0xbf],   // pink: stands out on the blue spectrogram in the overlay
  // Errors of the CNN against the ground truth (true positives are not drawn: they would hide
  // the errors). Checked with the dataviz palette validator on the dark surface.
  fp: [0xd9, 0xc8, 0x43],   // yellow: flagged by the CNN only (blue vanished on the spectrogram)
  fn: [0xc8, 0x38, 0x2c],   // red: missed by the CNN
};

// Single-hue (blue) sequential ramp, dark (low power) -> light (high power).
const RAMP_STOPS = [
  [0.00, "#191919"], [0.18, "#0e3d7e"], [0.38, "#1b64be"], [0.58, "#338ced"],
  [0.78, "#84b9f3"], [0.92, "#cce3fd"], [1.00, "#ffffff"],
];
const LUT = buildLut(RAMP_STOPS);

// Frequency bands annotated in sweep mode (Hz).
const BANDS = [
  { lo: 87.5e6, hi: 108e6, name: "FM broadcast" },
  { lo: 118e6, hi: 137e6, name: "Airband" },
  { lo: 144e6, hi: 146e6, name: "2 m" },
  { lo: 174e6, hi: 240e6, name: "DAB" },
];
const LOFAR_HBA = { lo: 110e6, hi: 240e6, name: "LOFAR HBA 110–240 MHz" };
const LOFAR_LBA = { lo: 10e6, hi: 90e6, name: "LOFAR LBA 10–90 MHz" };

// ---------------------------------------------------------------- state
const S = {
  W: 512, epoch: -1, mode: null, fStart: 0, fStep: 0, hasGt: false,
  pow: new Uint8Array(H * 512), mask: new Uint8Array(H * 512), gt: new Uint8Array(H * 512),
  rowTime: new Float64Array(H).fill(NaN), filled: 0,
  view: "overlay", alpha: 0.6, hover: null, dirty: true,
  flagHist: [], lastStats: {}, serverState: null, lastUserInput: 0,
  score: null,   // CNN vs ground truth over the visible history: {tp, fp, fn, f1}
  cleanFill: 0,   // background level (0..255) of the last row, for the Errors overlay
  flags: "mask",   // overlay view draws: "mask" (model), "gt" (ground truth), "diff" (errors) or "off"
  paused: false, connected: false,   // paused: incoming batches are dropped, the picture stays
};
const layers = {};
// tp: true positives, only used by the overlay's Errors option (see render)
for (const k of ["pow", "mask", "gt", "diff", "tp"]) {
  const c = document.createElement("canvas");
  c.width = S.W; c.height = H;
  layers[k] = c;
}

const $ = (id) => document.getElementById(id);
const plot = $("plot"), pctx = plot.getContext("2d");

// ---------------------------------------------------------------- helpers
function hexToRgb(h) { const v = parseInt(h.slice(1), 16); return [v >> 16, (v >> 8) & 255, v & 255]; }
function buildLut(stops) {
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let j = 0;
    while (j < stops.length - 2 && t > stops[j + 1][0]) j++;
    const [t0, c0] = stops[j], [t1, c1] = stops[j + 1];
    const a = (t - t0) / (t1 - t0), A = hexToRgb(c0), B = hexToRgb(c1);
    for (let k = 0; k < 3; k++) lut[i * 3 + k] = Math.round(A[k] + a * (B[k] - A[k]));
  }
  return lut;
}
function unpackBits(bytes, n) {             // inverse of np.packbits (big-endian bit order)
  const out = new Uint8Array(n);
  for (let i = 0; i < n; i++) out[i] = (bytes[i >> 3] >> (7 - (i & 7))) & 1;
  return out;
}
function niceStep(span, target) {
  const raw = span / target, p = Math.pow(10, Math.floor(Math.log10(raw)));
  for (const m of [1, 2, 2.5, 5, 10]) if (raw <= m * p) return m * p;
  return 10 * p;
}
function freqOf(col) { return S.fStart + (col + 0.5) * S.fStep; }
function fmtFreq(f) {
  if (S.fStep === 0) return `channel ${f}`;
  return S.mode === "sweep" ? `${(f / 1e6).toFixed(2)} MHz` : `${(f / 1e6).toFixed(4)} MHz`;
}
function fmtAgo(s) {
  if (!isFinite(s)) return "–";
  if (s < 0.05) return "now";
  return s < 120 ? `−${s.toFixed(s < 10 ? 1 : 0)} s` : `−${(s / 60).toFixed(1)} min`;
}
function toast(msg) {
  const t = $("toast"); t.textContent = msg; t.hidden = false;
  clearTimeout(toast.timer); toast.timer = setTimeout(() => (t.hidden = true), 4000);
}

// ---------------------------------------------------------------- data in
function resetHistory(h) {
  S.epoch = h.epoch; S.mode = h.mode; S.W = h.width; S.fStart = h.f_start; S.fStep = h.f_step;
  S.pow = new Uint8Array(H * S.W); S.mask = new Uint8Array(H * S.W); S.gt = new Uint8Array(H * S.W);
  S.rowTime.fill(NaN); S.filled = 0; S.score = null;
  for (const c of Object.values(layers)) {
    c.width = S.W; c.height = H;
    const x = c.getContext("2d"); x.fillStyle = SURFACE; x.fillRect(0, 0, S.W, H);
    if (c !== layers.pow) x.clearRect(0, 0, S.W, H);
  }
  updateTitles();
}

function onBatch(buf) {
  const dv = new DataView(buf);
  const hl = dv.getUint32(0, true);
  const h = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hl)));
  const [sp, sm, sg] = h.sizes;
  let off = 4 + hl;
  const power = new Uint8Array(buf, off, sp); off += sp;
  const mask = unpackBits(new Uint8Array(buf, off, sm), h.n_rows * h.width); off += sm;
  const gt = h.has_gt ? unpackBits(new Uint8Array(buf, off, sg), h.n_rows * h.width) : null;

  if (h.epoch !== S.epoch || h.mode !== S.mode || h.width !== S.W ||
      h.f_start !== S.fStart || h.f_step !== S.fStep) resetHistory(h);
  if (S.hasGt !== !!gt) { S.hasGt = !!gt; updateFlags(); }

  const W = S.W, nIn = h.n_rows, n = Math.min(nIn, H);
  // shift history down by n rows (row 0 = newest, at the top)
  S.pow.copyWithin(n * W, 0, (H - n) * W);
  S.mask.copyWithin(n * W, 0, (H - n) * W);
  S.gt.copyWithin(n * W, 0, (H - n) * W);
  S.rowTime.copyWithin(n, 0, H - n);
  const rate = h.stats.rows_per_s || 1;

  const imgs = {}; for (const k in layers) imgs[k] = new ImageData(W, n);
  for (let y = 0; y < n; y++) {
    const src = (nIn - 1 - y) * W;          // newest input row -> y = 0
    S.rowTime[y] = h.ts - y / rate;
    if (gt) {   // background level of this row: mean of the pixels neither mask nor truth flags
      let sum = 0, cnt = 0;
      for (let x = 0; x < W; x++) if (!mask[src + x] && !gt[src + x]) { sum += power[src + x]; cnt++; }
      if (cnt) S.cleanFill = Math.round(sum / cnt);   // else: keep the neighbouring row's value
    }
    const fill = S.cleanFill * 3;
    for (let x = 0; x < W; x++) {
      const v = power[src + x], m = mask[src + x], g = gt ? gt[src + x] : 0, d = y * W + x, p = d * 4;
      S.pow[d] = v; S.mask[d] = m; S.gt[d] = g;
      const r = LUT[v * 3], gg = LUT[v * 3 + 1], b = LUT[v * 3 + 2];
      const P = imgs.pow.data; P[p] = r; P[p + 1] = gg; P[p + 2] = b; P[p + 3] = 255;
      const M = imgs.mask.data;
      if (m) { M[p] = COLORS.rfi[0]; M[p + 1] = COLORS.rfi[1]; M[p + 2] = COLORS.rfi[2]; M[p + 3] = 255; }
      if (g) { const G = imgs.gt.data; G[p] = COLORS.gt[0]; G[p + 1] = COLORS.gt[1]; G[p + 2] = COLORS.gt[2]; G[p + 3] = 255; }
      if (m !== g) {                          // errors only: agreement stays transparent
        const col = m ? COLORS.fp : COLORS.fn, D = imgs.diff.data;
        D[p] = col[0]; D[p + 1] = col[1]; D[p + 2] = col[2]; D[p + 3] = 255;
      } else if (m) {
        // true positive: painted with the row's background level, as if the RFI were removed
        const T = imgs.tp.data; T[p] = LUT[fill]; T[p + 1] = LUT[fill + 1]; T[p + 2] = LUT[fill + 2]; T[p + 3] = 255;
      }
    }
  }
  for (const k in layers) {
    const x = layers[k].getContext("2d");
    // scroll down by n rows. "copy" replaces instead of compositing: without it the
    // transparent pixels of the mask layers would leave the old flags in place.
    x.globalCompositeOperation = "copy";
    x.drawImage(layers[k], 0, n);
    x.globalCompositeOperation = "source-over";
    x.putImageData(imgs[k], 0, 0);
  }
  S.filled = Math.min(H, S.filled + n);
  if (gt) S.score = scoreVisible();

  S.flagHist.push(h.stats.flagged_pct);
  if (S.flagHist.length > 300) S.flagHist.shift();
  S.lastStats = h.stats;
  updateStats(h.stats);
  S.dirty = true;
}

// Pixel counts and F1 of the CNN against the ground truth, over the rows on screen.
function scoreVisible() {
  let tp = 0, fp = 0, fn = 0;
  const end = displayRows() * S.W;
  for (let i = 0; i < end; i++) {
    const m = S.mask[i], g = S.gt[i];
    if (m) { if (g) tp++; else fp++; } else if (g) fn++;
  }
  const f1 = tp + fp + fn ? (2 * tp) / (2 * tp + fp + fn) : NaN;
  return { tp, fp, fn, f1 };
}

// ---------------------------------------------------------------- rendering
const M = { left: 64, right: 12, top: 40, bottom: 30, gap: 14 };

function panels() {
  const W = plot.clientWidth, Hh = plot.clientHeight;
  const list = S.view === "overlay"
    ? [{ kind: "overlay", title: null }]
    : [{ kind: "pow", title: "Spectrogram (model input)" },
       ...(S.hasGt ? [{ kind: "gt", title: "Ground truth" }] : []),
       { kind: "mask", title: `RFI mask (${backendLabel()})` },
       ...(S.hasGt ? [{ kind: "diff", title: diffTitle() }] : [])];
  const n = list.length;
  const pw = (W - M.left - M.right - M.gap * (n - 1)) / n, ph = Hh - M.top - M.bottom;
  list.forEach((p, i) => Object.assign(p, { x: M.left + i * (pw + M.gap), y: M.top, w: pw, h: ph }));
  return list;
}

function diffTitle() {
  const sc = S.score;
  return sc && !Number.isNaN(sc.f1) ? `Errors vs ground truth · F1 ${sc.f1.toFixed(2)}` : "Errors vs ground truth";
}

function render() {
  requestAnimationFrame(render);
  if (!S.dirty) return;
  S.dirty = false;
  const dpr = window.devicePixelRatio || 1;
  const cw = plot.clientWidth, ch = plot.clientHeight;
  if (plot.width !== Math.round(cw * dpr) || plot.height !== Math.round(ch * dpr)) {
    plot.width = Math.round(cw * dpr); plot.height = Math.round(ch * dpr);
  }
  const c = pctx;
  c.setTransform(dpr, 0, 0, dpr, 0, 0);
  c.clearRect(0, 0, cw, ch);
  c.imageSmoothingEnabled = false;
  c.font = "12px system-ui, -apple-system, 'Segoe UI', sans-serif";

  const ps = panels();
  ps.forEach((p, i) => {
    c.fillStyle = SURFACE; c.fillRect(p.x, p.y, p.w, p.h);
    const hd = displayRows();
    if (p.kind === "overlay") {
      c.drawImage(layers.pow, 0, 0, S.W, hd, p.x, p.y, p.w, p.h);
      // Errors: correctly flagged pixels are painted with their row's background level (always
      // opaque), so bright RFI the model found is not mistaken for the yellow false positives
      if (S.flags === "diff") c.drawImage(layers.tp, 0, 0, S.W, hd, p.x, p.y, p.w, p.h);
      // errors are thin and few: drawn fully opaque, else red mixes with the blue into purple
      if (S.flags !== "off") {
        c.globalAlpha = S.flags === "diff" ? 1 : S.alpha;
        c.drawImage(layers[S.flags], 0, 0, S.W, hd, p.x, p.y, p.w, p.h); c.globalAlpha = 1;
      }
    } else {
      c.drawImage(layers[p.kind], 0, 0, S.W, hd, p.x, p.y, p.w, p.h);
    }
    if (p.title) { c.fillStyle = COLORS.text; c.textAlign = "left"; c.fillText(p.title, p.x, p.y - 8); }
    drawFreqAxis(p);
    if (i === 0) drawTimeAxis(p);
  });
  if (S.mode === "sweep" && S.view === "overlay") drawBands(ps[0]);
  if (S.filled === 0) {
    c.fillStyle = COLORS.text2; c.textAlign = "center";
    c.fillText("waiting for data…", cw / 2, ch / 2);
  }
  if (S.hover) drawCrosshair(ps);
}

function drawFreqAxis(p) {
  const c = pctx, W = S.W;
  c.strokeStyle = COLORS.axis; c.lineWidth = 1;
  c.beginPath(); c.moveTo(p.x, p.y + p.h + 0.5); c.lineTo(p.x + p.w, p.y + p.h + 0.5); c.stroke();
  c.fillStyle = COLORS.text2; c.textAlign = "center";
  if (S.fStep === 0) {                       // replay: channel numbers
    for (let ch = 0; ch <= W; ch += 128) {
      const x = p.x + (ch / W) * p.w;
      // the end labels sit inside the panel, so they don't run into the next panel's labels
      c.textAlign = ch === 0 ? "left" : ch === W ? "right" : "center";
      c.fillText(String(ch), x, p.y + p.h + 16);
    }
    c.textAlign = "right"; c.fillText("channel", p.x + p.w, p.y + p.h + 28);
    return;
  }
  const f0 = S.fStart, f1 = S.fStart + S.fStep * W;
  const step = niceStep(f1 - f0, Math.max(3, Math.floor(p.w / 90)));
  for (let f = Math.ceil(f0 / step) * step; f <= f1; f += step) {
    const x = p.x + ((f - f0) / (f1 - f0)) * p.w;
    c.beginPath(); c.moveTo(x + 0.5, p.y + p.h); c.lineTo(x + 0.5, p.y + p.h + 4); c.stroke();
    const dec = ((step / 1e6).toString().split(".")[1] || "").length;  // 0.25 MHz -> 2 decimals
    c.fillText((f / 1e6).toFixed(dec), x, p.y + p.h + 16);
  }
  c.textAlign = "right"; c.fillText("MHz", p.x + p.w, p.y + p.h + 28);
}

function drawTimeAxis(p) {
  const c = pctx;
  c.fillStyle = COLORS.text2; c.textAlign = "right"; c.strokeStyle = COLORS.axis;
  const t0 = S.rowTime[0], hd = displayRows();
  for (let k = 0; k <= 4; k++) {
    const row = Math.min(hd - 1, Math.round((k / 4) * (hd - 1)));
    const y = p.y + (row / (hd - 1)) * p.h;
    const t = S.rowTime[row];
    if (!isFinite(t) && k > 0) continue;
    c.beginPath(); c.moveTo(p.x - 4, y + 0.5); c.lineTo(p.x, y + 0.5); c.stroke();
    c.fillText(k === 0 ? "now" : fmtAgo(t0 - t), p.x - 6, y + 4);
  }
  c.save(); c.translate(12, p.y + p.h / 2); c.rotate(-Math.PI / 2); c.textAlign = "center";
  c.fillText("time ↓ (newest on top)", 0, 0); c.restore();
}

function drawBands(p) {
  const c = pctx, f0 = S.fStart, f1 = S.fStart + S.fStep * S.W;
  const X = (f) => p.x + ((Math.min(Math.max(f, f0), f1) - f0) / (f1 - f0)) * p.w;
  // LOFAR band: hairline bracket at the very top
  for (const b of [LOFAR_HBA, LOFAR_LBA]) {
    if (b.hi < f0 || b.lo > f1) continue;
    const a = X(b.lo), z = X(b.hi);
    c.strokeStyle = COLORS.text2; c.lineWidth = 1;
    c.beginPath(); c.moveTo(a + 0.5, 12); c.lineTo(a + 0.5, 8); c.lineTo(z - 0.5, 8); c.lineTo(z - 0.5, 12); c.stroke();
    c.fillStyle = COLORS.text2; c.textAlign = "left";
    c.fillText(b.name, a + 4, 22 - 2);
  }
  for (const b of BANDS) {
    if (b.hi < f0 || b.lo > f1) continue;
    const a = X(b.lo), z = X(b.hi);
    c.strokeStyle = COLORS.axis;
    c.beginPath(); c.moveTo(a + 0.5, p.y - 2); c.lineTo(a + 0.5, p.y - 6); c.lineTo(z - 0.5, p.y - 6); c.lineTo(z - 0.5, p.y - 2); c.stroke();
    c.fillStyle = COLORS.text2; c.textAlign = "center";
    if (z - a > 30) c.fillText(b.name, (a + z) / 2, p.y - 9);
  }
}

function hitTest(ev) {
  const r = plot.getBoundingClientRect(), mx = ev.clientX - r.left, my = ev.clientY - r.top;
  for (const p of panels()) {
    if (mx >= p.x && mx < p.x + p.w && my >= p.y && my < p.y + p.h) {
      const col = Math.min(S.W - 1, Math.floor(((mx - p.x) / p.w) * S.W));
      const hd = displayRows();
      const row = Math.min(hd - 1, Math.floor(((my - p.y) / p.h) * hd));
      return { p, col, row, mx, my };
    }
  }
  return null;
}

function drawCrosshair(ps) {
  const c = pctx, { col, row } = S.hover;
  c.strokeStyle = "rgba(255,255,255,0.35)"; c.lineWidth = 1;
  for (const p of ps) {
    const x = p.x + ((col + 0.5) / S.W) * p.w, y = p.y + ((row + 0.5) / displayRows()) * p.h;
    c.beginPath(); c.moveTo(x, p.y); c.lineTo(x, p.y + p.h); c.moveTo(p.x, y); c.lineTo(p.x + p.w, y); c.stroke();
  }
}

plot.addEventListener("mousemove", (ev) => {
  const hit = hitTest(ev), tip = $("tooltip");
  if (!hit || S.filled === 0) { S.hover = null; tip.hidden = true; S.dirty = true; return; }
  S.hover = hit; S.dirty = true;
  const i = hit.row * S.W + hit.col, v = S.pow[i];
  const db = DB_MIN + (v / 255) * (DB_MAX - DB_MIN);
  const f = S.fStep === 0 ? hit.col : freqOf(hit.col);
  const ago = S.rowTime[0] - S.rowTime[hit.row];
  tip.innerHTML =
    `<div><span class="k">Frequency </span>${fmtFreq(f)}</div>` +
    `<div><span class="k">Time </span>${fmtAgo(ago)}</div>` +
    `<div><span class="k">Level </span>${v === 0 ? "≤ 43" : v === 255 ? "≥ 90" : db.toFixed(1)} dB</div>` +
    `<div><span class="k">CNN </span>${S.mask[i] ? "RFI" : "clean"}` +
    (S.hasGt ? ` · <span class="k">truth </span>${S.gt[i] ? "RFI" : "clean"}` : "") + `</div>` +
    (S.hasGt && S.view === "split" ? `<div><span class="k">Result </span>${outcome(S.mask[i], S.gt[i])}</div>` : "") +
    (S.fStep && S.mode ? `<div class="k">click to zoom here</div>` : "");
  tip.hidden = false;
  const wrap = $("plot-wrap").getBoundingClientRect();
  const left = Math.min(hit.mx + 14, wrap.width - tip.offsetWidth - 4);
  const top = Math.min(hit.my + 14, wrap.height - tip.offsetHeight - 4);
  tip.style.left = `${left}px`; tip.style.top = `${top}px`;
});
plot.addEventListener("mouseleave", () => { S.hover = null; $("tooltip").hidden = true; S.dirty = true; });
plot.addEventListener("click", (ev) => {
  const hit = hitTest(ev);
  if (!hit || S.fStep === 0 || !canTune()) return;
  const f = freqOf(hit.col);
  $("center").value = (f / 1e6).toFixed(3);
  api("/api/tune", { center_hz: f });
});
window.addEventListener("resize", () => (S.dirty = true));

function updateTitles() {
  const t = S.mode === "sweep" ? "Sweep 24–240 MHz · ~0.42 MHz channels"
    : S.mode === "zoom" ? `Zoom ${((S.fStart + S.fStep * S.W / 2) / 1e6).toFixed(3)} MHz ± 1.2 MHz · ${(S.fStep / 1e3).toFixed(1)} kHz channels`
    : S.mode === "replay" ? "Replay of LOFAR test data (with expert ground truth)" : "–";
  $("view-title").textContent = t;
  $("hint").hidden = !canTune();
  for (const b of document.querySelectorAll("[data-mode]")) b.classList.toggle("on", b.dataset.mode === S.mode);
}
function outcome(m, g) {
  return m && g ? "true positive" : m ? "false positive" : g ? "false negative" : "true negative";
}
function updateLegend() {   // only the colours that are on screen
  const split = S.view === "split", gt = S.hasGt && split;
  $("legend-gt").hidden = !(gt || (!split && S.flags === "gt"));
  const errs = !split && S.hasGt && S.flags === "diff";
  for (const id of ["legend-fp", "legend-fn"]) $(id).hidden = !(gt || errs);
  $("legend-tp").hidden = !errs;
  $("legend-rfi").parentElement.hidden = !split && S.flags !== "mask";
}
function backendLabel() {
  const b = S.serverState?.backend;
  return b === "metis" ? "CNN on Metis" : b === "cpu" ? "CNN on CPU" : b === "baseline" ? "classical baseline" : b || "model";
}
function canTune() {
  return !!S.serverState?.source_state?.tunable;
}

// ---------------------------------------------------------------- stats
function updateStats(st) {
  $("s-rows").textContent = st.rows_per_s ? st.rows_per_s.toFixed(st.rows_per_s < 10 ? 2 : 0) : "–";
  $("s-infer").textContent = st.infer_ms ? `${st.infer_ms.toFixed(1)} ms` : "–";
  $("s-ips").textContent = st.infer_per_s ? st.infer_per_s.toFixed(1) : "–";
  $("s-flag").textContent = st.flagged_pct != null ? `${st.flagged_pct.toFixed(1)} %` : "–";
  $("s-drop").textContent = st.dropped ?? "–";
  if (st.db_offset != null && Date.now() - S.lastUserInput > 3000) {
    $("off-val").textContent = st.db_offset.toFixed(1);
    if (document.activeElement !== $("off")) $("off").value = st.db_offset;
  }
  drawSpark();
}
function drawSpark() {
  const cv = $("spark"), dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth, h = cv.clientHeight;
  cv.width = w * dpr; cv.height = h * dpr;
  const c = cv.getContext("2d"); c.setTransform(dpr, 0, 0, dpr, 0, 0);
  const d = S.flagHist; if (d.length < 2) return;
  const max = Math.max(10, ...d) * 1.1;
  c.strokeStyle = COLORS.grid; c.lineWidth = 1;
  c.beginPath(); c.moveTo(0, h - 0.5); c.lineTo(w, h - 0.5); c.stroke();
  c.strokeStyle = `rgb(${COLORS.rfi.join(",")})`; c.lineWidth = 2; c.lineJoin = "round";
  c.beginPath();
  d.forEach((v, i) => { const x = (i / (300 - 1)) * w, y = h - 2 - (v / max) * (h - 6); i ? c.lineTo(x, y) : c.moveTo(x, y); });
  c.stroke();
  c.fillStyle = COLORS.text2; c.font = "11px system-ui, sans-serif"; c.textAlign = "right";
  c.fillText(`max ${max.toFixed(0)}%`, w - 2, 11);
}
function drawRamp() {
  const cv = $("ramp"), c = cv.getContext("2d"), img = c.createImageData(cv.width, cv.height);
  for (let x = 0; x < cv.width; x++) {
    const v = Math.round((x / (cv.width - 1)) * 255);
    for (let y = 0; y < cv.height; y++) {
      const p = (y * cv.width + x) * 4;
      img.data[p] = LUT[v * 3]; img.data[p + 1] = LUT[v * 3 + 1]; img.data[p + 2] = LUT[v * 3 + 2]; img.data[p + 3] = 255;
    }
  }
  c.putImageData(img, 0, 0);
}

// ---------------------------------------------------------------- control
async function api(path, body) {
  try {
    const r = await fetch(path, body === undefined ? {} : {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    const j = await r.json();
    if (!r.ok) { toast(j.detail || `request failed (${r.status})`); return null; }
    return j;
  } catch (e) { toast(`cannot reach server: ${e}`); return null; }
}
const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
const touched = () => (S.lastUserInput = Date.now());

for (const b of document.querySelectorAll("[data-mode]")) {
  b.addEventListener("click", () => { touched(); api("/api/mode", { mode: b.dataset.mode }); });
}
$("btn-tune").addEventListener("click", () => {
  touched(); api("/api/tune", { center_hz: parseFloat($("center").value) * 1e6 });
});
$("center").addEventListener("keydown", (e) => { if (e.key === "Enter") $("btn-tune").click(); });
for (const b of document.querySelectorAll("[data-view]")) {
  b.addEventListener("click", () => {
    S.view = b.dataset.view; S.dirty = true; updateFlags();
    for (const o of document.querySelectorAll("[data-view]")) o.classList.toggle("on", o === b);
  });
}
// Pause freezes the picture (and the stats), so it can be inspected with the tooltip. Data that
// arrives meanwhile is dropped: on resume the waterfall continues with live rows.
function setPaused(p) {
  S.paused = p;
  const b = $("btn-pause");
  // Not U+23F8 (pause): browsers draw it as a colour emoji even when asked for text style
  b.innerHTML = p ? '<span class="ico">\u25B6\uFE0E</span> Resume' : '<span class="ico">\u275A\u275A</span> Pause';
  b.setAttribute("aria-pressed", String(p));
  updateConn();
}
function updateConn() {
  const conn = $("conn");
  if (!S.connected) { conn.textContent = "disconnected"; conn.className = "pill pill-bad"; }
  else if (S.paused) { conn.textContent = "paused"; conn.className = "pill pill-paused"; }
  else { conn.textContent = "live"; conn.className = "pill pill-good"; }
}
$("btn-pause").addEventListener("click", () => setPaused(!S.paused));
// A mouse click leaves the button focused, and Space would then press that button again
// instead of pausing. Keyboard activation (detail 0) keeps the focus for keyboard users.
document.addEventListener("click", (e) => { const b = e.target.closest("button"); if (b && e.detail > 0) b.blur(); });
// Overlay view: draw the model's flags, the ground truth, the model's errors (the `diff` layer of
// the side-by-side view) or nothing on the spectrogram.
// Display only, so it also works while paused (the picture is redrawn from the kept layers).
function setFlags(f) {
  S.flags = f; S.dirty = true;
  updateFlags();
}
function flagChoices() { return S.hasGt ? ["off", "gt", "mask", "diff"] : ["off", "mask"]; }
function updateFlags() {
  if (!flagChoices().includes(S.flags)) S.flags = "mask";   // ground truth went away
  for (const b of document.querySelectorAll("[data-flags]")) {
    b.classList.toggle("on", b.dataset.flags === S.flags);
    // side by side has its own panels; ground truth only exists for replay/synthetic data
    b.disabled = S.view !== "overlay" || !flagChoices().includes(b.dataset.flags);
  }
  updateLegend();
}
for (const b of document.querySelectorAll("[data-flags]")) b.addEventListener("click", () => setFlags(b.dataset.flags));
document.addEventListener("keydown", (e) => {
  if (e.repeat || e.ctrlKey || e.metaKey || e.altKey || e.target.closest("input, select, textarea")) return;
  if (e.code === "KeyF" && S.view === "overlay") {   // cycle off -> truth -> model -> errors
    const c = flagChoices();
    e.preventDefault(); setFlags(c[(c.indexOf(S.flags) + 1) % c.length]); return;
  }
  if (e.code !== "Space" || e.target.closest("button")) return;
  e.preventDefault(); setPaused(!S.paused);
});
$("alpha").addEventListener("input", (e) => {
  S.alpha = e.target.value / 100; $("alpha-val").textContent = `${e.target.value}%`; S.dirty = true;
});
const sendThr = debounce((v) => api("/api/params", { threshold: v }), 250);
$("thr").addEventListener("input", (e) => {
  touched(); const v = e.target.value / 100; $("thr-val").textContent = v.toFixed(2); sendThr(v);
});
$("gain").addEventListener("change", (e) => {
  touched(); api("/api/params", { gain: e.target.value === "auto" ? "auto" : parseFloat(e.target.value) });
});
$("auto").addEventListener("change", (e) => { touched(); api("/api/params", { auto_level: e.target.checked }); });
const sendOff = debounce((v) => api("/api/params", { db_offset: v, auto_level: false }), 200);
$("off").addEventListener("input", (e) => {
  touched(); $("off-val").textContent = parseFloat(e.target.value).toFixed(1);
  $("auto").checked = false; sendOff(parseFloat(e.target.value));
});

async function pollState() {
  let st = null;
  try { const r = await fetch("/api/state"); st = r.ok ? await r.json() : { error: (await r.json()).detail }; }
  catch (e) { st = { error: "web server unreachable" }; }
  S.serverState = st;
  const err = $("error");
  err.hidden = !st.error; err.textContent = st.error || "";
  if (st.backend) {
    $("badge-backend").textContent = backendLabel();
    $("badge-backend").title = st.busy ? "Inference running" : "Inference back-end";
    $("badge-source").textContent = `source ${st.source}`;
    $("legend-rfi").textContent = `RFI flagged by ${backendLabel()}`;
  }
  const ss = st.source_state || {};
  const modes = ss.modes || [];
  for (const b of document.querySelectorAll("[data-mode]")) b.disabled = !modes.includes(b.dataset.mode);
  $("btn-tune").disabled = $("center").disabled = !ss.tunable;
  if (Date.now() - S.lastUserInput > 3000) {
    if (ss.center_hz && document.activeElement !== $("center")) $("center").value = (ss.center_hz / 1e6).toFixed(3);
    if (ss.gain !== undefined) {
      const g = String(ss.gain), sel = $("gain");
      if (![...sel.options].some((o) => o.value === g) && g !== "n/a") sel.add(new Option(g));
      sel.value = g; sel.disabled = g === "n/a";
    }
    if (ss.auto_level !== undefined) $("auto").checked = !!ss.auto_level;
    if (st.threshold !== undefined) { $("thr").value = Math.round(st.threshold * 100); $("thr-val").textContent = st.threshold.toFixed(2); }
  }
  updateTitles();
}

// ---------------------------------------------------------------- websocket
function connect() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => { S.connected = true; updateConn(); };
  ws.onmessage = (e) => { if (!S.paused) onBatch(e.data); };
  ws.onclose = () => {
    S.connected = false; updateConn();
    setTimeout(connect, 1500);
  };
}

drawRamp();
updateFlags();
connect();
pollState();
setInterval(pollState, 2000);
requestAnimationFrame(render);
