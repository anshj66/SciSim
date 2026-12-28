// Drawing: result panels, the playback clock and the error ruler.

// ---------------------------------------------------------------- small helpers

export function h(tag, props = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v === false || v == null) continue;
    if (k === "class") el.className = v; else if (["value", "checked", "selected", "disabled", "hidden", "open"].includes(k)) el[k] = v; else el.setAttribute(k, v === true ? "" : v);
  }
  el.append(...kids.flat(3).filter(k => k != null && k !== false));
  return el;
}

export function math(tex, display = false) {
  const el = h(display ? "div" : "span");
  try { katex.render(tex, el, { displayMode: display, throwOnError: false, strict: false }); } catch { el.textContent = tex; }
  return el;
}

// Text with $inline formulas$.
export function rich(text) {
  return text.split(/\$([^$]+)\$/).map((part, i) => i % 2 ? math(part) : part);
}

// x^2 -> x², and units such as kg*m^2/s -> kg m²/s
export const pretty = text => text ? text.replace(/\^(-?\d+)/g, (_, d) => [...d].map(c => "⁰¹²³⁴⁵⁶⁷⁸⁹"[c] ?? "⁻").join("")) : "";
export const prettyUnit = u => !u || u === "1" ? "" : pretty(u.replaceAll("*", " "));

const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const dark = () => document.documentElement.dataset.theme === "dark";
const series = i => css(`--s${(i % 8) + 1}`);
const DASH = { dash: [7, 5], dot: [2, 4] };

// Arrays arrive as base64; decode once and keep.
export function arr(p) {
  if (!p) return null;
  if (!p.data) {
    const bin = atob(p.b64), bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    p.data = p.dtype === "f4" ? new Float32Array(bytes.buffer) : bytes;
  }
  return p.data;
}

const range = a => { let lo = Infinity, hi = -Infinity; for (const v of a) if (v === v && Math.abs(v) < 1e300) { if (v < lo) lo = v; if (v > hi) hi = v; } return [lo, hi]; };
const fmt = v => v === 0 ? "0" : Math.abs(v) >= 1e-3 && Math.abs(v) < 1e5 ? String(Number(v.toPrecision(4))) : v.toExponential(2);

function ticks(lo, hi, n = 6) {
  const raw = (hi - lo) / n, mag = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 2.5, 5, 10].find(s => s * mag >= raw) * mag;
  const out = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return out;
}

// ---------------------------------------------------------------- playback

export class Player {
  constructor() { this.speed = 1; this.playing = false; this.ready = false; this.listeners = []; this.onState = () => {}; this.i = 0; }
  reset(result) {
    this.stop(); this.listeners = []; this.onState = () => {};
    this.clock = result.clock ? arr(result.clock) : null;
    this.ready = !!this.clock; this.i = 0; this.pos = 0;
    this.length = Math.max(8, Math.min(16, (this.clock?.length ?? 0) / 40)); // seconds for the whole run
  }
  add(fn) { this.listeners.push(fn); }
  emit() { if (this.ready) for (const fn of this.listeners) fn(this.i, this.clock[this.i]); }
  refresh() { requestAnimationFrame(() => this.emit()); }
  seek(i) { this.i = Math.max(0, Math.min(this.clock.length - 1, i)); this.pos = this.i; this.emit(); }
  toggle() { this.playing ? this.pause() : this.play(); }
  play() {
    if (!this.ready || this.playing) return;
    if (this.i >= this.clock.length - 1) this.pos = this.i = 0;
    this.playing = true; this.onState(true);
    let last = performance.now();
    const step = now => {
      if (!this.playing) return;
      this.pos += Math.max(0, now - last) / 1000 * this.speed * (this.clock.length - 1) / this.length; last = now;
      const i = Math.floor(this.pos);
      if (i >= this.clock.length - 1) { this.i = this.clock.length - 1; this.emit(); return this.pause(); }
      if (i !== this.i) { this.i = i; this.emit(); }
      requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }
  pause() { if (this.playing) { this.playing = false; this.onState(false); } }
  stop() { this.playing = false; this.ready = false; }
}

// ---------------------------------------------------------------- registry of live plots

let live = [];
export function clearPanels(root = null) {
  live = live.filter(p => {
    if (root && !root.contains(p.el)) return true;
    p.observer?.disconnect();
    if (p.plot) Plotly.purge(p.plot);
    return false;
  });
}
export function redrawTheme() { for (const p of live) p.redraw(); }

// ---------------------------------------------------------------- Plotly

function axis(title, log, extra = {}) {
  return { title: { text: pretty(title), standoff: 6, font: { size: 13.5 } }, type: log ? "log" : "linear", gridcolor: css("--rule"), linecolor: css("--rule-strong"), tickcolor: css("--rule-strong"), ticks: "outside", ticklen: 4, zeroline: false,
    showline: true, automargin: true, exponentformat: "power", hoverformat: ".5~g", ...(log ? { dtick: undefined, minor: { showgrid: false } } : {}), ...extra };
}

function layout(extra) {
  return { font: { family: css("--text"), size: 13, color: css("--ink") }, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", margin: { l: 58, r: 14, t: 10, b: 44 }, hovermode: "closest",
    hoverlabel: { bgcolor: css("--sheet"), bordercolor: css("--rule-strong"), font: { color: css("--ink"), family: css("--text") } }, legend: { orientation: "h", x: 0, y: 1.02, yanchor: "bottom", font: { size: 12.5 } }, ...extra };
}

const RAMPS = {
  sequential: { light: ["#fbfdfb", "#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"], dark: ["#15211c", "#0e3d7e", "#2370cd", "#6aabf1", "#e3f0ff"] },
  diverging: { light: ["#1757ac", "#84b9f3", "#efefef", "#f0a3a0", "#b3261e"], dark: ["#6aabf1", "#1f4e86", "#2b2f2d", "#8c3330", "#f08c86"] },
  sky: { light: ["#05070a", "#3a3428", "#8d7a5a", "#e2cfa4", "#fff9ea"], dark: ["#05070a", "#3a3428", "#8d7a5a", "#e2cfa4", "#fff9ea"] },
};
const ramp = name => RAMPS[name][dark() ? "dark" : "light"];
const colorscale = name => ramp(name).map((c, i, a) => [i / (a.length - 1), c]);
function table256(name) {
  const stops = ramp(name).map(c => [1, 3, 5].map(k => parseInt(c.slice(k, k + 2), 16))), out = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const f = i / 255 * (stops.length - 1), k = Math.min(stops.length - 2, Math.floor(f)), u = f - k;
    for (let c = 0; c < 3; c++) out[3 * i + c] = stops[k][c] + u * (stops[k + 1][c] - stops[k][c]);
  }
  return out;
}

function shade(i, n) { // many curves of the same kind: steps of one hue instead of repeated colours
  const a = dark() ? [0x2a, 0x5f, 0xa8] : [0x9d, 0xc8, 0xf7], b = dark() ? [0xb6, 0xd5, 0xf8] : [0x0e, 0x3d, 0x7e], u = n > 1 ? i / (n - 1) : 0;
  return `rgb(${a.map((v, k) => Math.round(v + u * (b[k] - v))).join(",")})`;
}

function traces(p) {
  const many = p.series.filter(s => !s.ink).length > 8;
  let k = 0;
  return p.series.map((s, i) => {
    const x = arr(s.x), y = arr(s.y), mode = s.mode === "points" ? "markers" : s.mode ?? "lines";
    const odd = /chaotic\)|captured/.test(s.name);
    const color = s.ink ? css("--ink") : many ? (odd ? css("--s2") : shade(k, p.series.length)) : series(s.slot ?? k);
    if (!s.ink) k++;
    const tr = { x, y, name: pretty(s.name), mode, type: x.length > 4000 ? "scattergl" : "scatter", line: { color, width: s.width ?? 2, dash: s.dash ?? undefined, simplify: true },
      marker: { color, size: s.big ? 12 : s.mode === "points" ? 2.6 : 7, symbol: s.big ? "diamond" : mode === "lines+markers" ? ["circle", "square", "triangle-up", "diamond", "x", "cross", "star", "pentagon"][i % 8] : "circle" }, showlegend: p.series.length > 1 && !many, hovertemplate: `%{x}, %{y}<extra>${s.name}</extra>` };
    return tr;
  });
}

function shapes(p) {
  const out = [], line = { color: css("--graphite"), width: 1.2, dash: "dot" };
  for (const m of p.marks ?? []) {
    if (m.x !== undefined) out.push({ type: "line", x0: m.x, x1: m.x, yref: "paper", y0: 0, y1: 1, line });
    if (m.y !== undefined) out.push({ type: "line", y0: m.y, y1: m.y, xref: "paper", x0: 0, x1: 1, line });
  }
  for (const s of p.series ?? []) if (s.base !== undefined) { const x = arr(s.x); out.push({ type: "line", layer: "below", x0: x[0], x1: x[x.length - 1], y0: s.base, y1: s.base, line: { color: css("--rule-strong"), width: 1 } }); }
  for (const c of p.circles ?? []) out.push({ type: "circle", x0: -c.r, x1: c.r, y0: -c.r, y1: c.r, fillcolor: c.fill ? css("--ink") : "rgba(0,0,0,0)", line: { color: css("--ink"), width: 1.2, dash: c.fill ? "solid" : "dot" } });
  return out;
}

function plotBox(height, label) {
  return h("div", { class: "plot", style: `height:${height}px`, role: "img", "aria-label": label });
}

function plotly(host, make, onDraw) {
  const inner = h("div", { style: "width:100%;height:100%" });
  host.prepend(inner);
  const entry = { el: host, plot: inner, redraw: () => { const { data, layout: l } = make(); Plotly.react(inner, data, l, { displayModeBar: false, responsive: true }).then(() => onDraw?.(inner)); } };
  live.push(entry);
  // wait until the panel is in the page, so that Plotly can measure it
  requestAnimationFrame(() => { if (inner.isConnected) { entry.redraw(); inner.on?.("plotly_relayout", () => onDraw?.(inner)); inner.on?.("plotly_afterplot", () => onDraw?.(inner)); } });
  return inner;
}

function linePanel(p, result, player) {
  const host = plotBox(p.height ?? (p.equal ? 400 : 300), `${p.title}: ${p.ylabel} against ${p.xlabel}`);
  const cursor = p.clock && player?.ready ? h("div", { class: "cursor" }) : null;
  if (cursor) host.append(cursor);
  let gd = null, now = 0;
  const place = () => {
    const l = gd?._fullLayout;
    if (!cursor || !l?.xaxis?.d2p) return;
    const x = l.xaxis._offset + l.xaxis.d2p(now), s = l._size;
    cursor.style.cssText = `transform:translate(${x}px,${s.t}px);height:${s.h}px;display:${x < l.xaxis._offset - 1 || x > l.xaxis._offset + l.xaxis._length + 1 ? "none" : "block"}`;
  };
  gd = plotly(host, () => {
    const xa = axis(p.xlabel, p.xlog), ya = axis(p.ylabel, p.ylog);
    if (p.xrange) xa.range = p.xrange;
    if (p.yrange) ya.range = p.yrange;
    if (p.equal) { ya.scaleanchor = "x"; ya.scaleratio = 1; xa.constrain = ya.constrain = "domain"; }
    if (p.ylog) { const [lo, hi] = range(p.series.flatMap(s => [...range(arr(s.y))])); if (lo > 0 && hi > lo) { const a = Math.log10(lo), b = Math.log10(hi), m = Math.max(0.15, 0.05 * (b - a)); ya.range = [a - m, b + m]; } }
    return { data: traces(p), layout: layout({ xaxis: xa, yaxis: ya, shapes: shapes(p) }) };
  }, place);
  if (cursor) player.add((i, t) => { now = t; place(); });
  return host;
}

// Time series of the state, one strip per physical unit so that no axis mixes units.
function statesPanel(p, result, player) {
  const st = result.states, data = arr(st.values), n = st.values.shape[1], t = arr(result.clock);
  const groups = new Map();
  for (const k of p.show) { const u = st.units[k]; if (!groups.has(u)) groups.set(u, []); groups.get(u).push(k); }
  const m = groups.size, host = plotBox(90 + 190 * m, "Time series of the state variables"), cursor = h("div", { class: "cursor" });
  host.append(cursor);
  let gd = null, now = 0;
  const place = () => {
    const l = gd?._fullLayout;
    if (!l?.xaxis?.d2p) return;
    cursor.style.cssText = `transform:translate(${l.xaxis._offset + l.xaxis.d2p(now)}px,${l._size.t}px);height:${l._size.h}px`;
  };
  gd = plotly(host, () => {
    const lay = layout({ xaxis: axis(`Time${result.clock_unit ? ` (${result.clock_unit})` : ""}`, false, { anchor: m > 1 ? `y${m}` : "y" }) }), traces = [];
    let g = 0, c = 0;
    for (const [unit, ks] of groups) {
      const top = 1 - g / m, bottom = 1 - (g + 1) / m + (g < m - 1 ? 0.07 : 0), id = g ? g + 1 : "";
      lay[`yaxis${id}`] = axis(prettyUnit(unit), false, { domain: [bottom, top], anchor: "x" });
      for (const k of ks) { traces.push({ x: t, y: data.subarray(k * n, (k + 1) * n), name: pretty(st.labels[k]), mode: "lines", yaxis: `y${id}`, line: { color: series(c), width: 1.8, dash: c >= 4 ? "dash" : undefined }, hovertemplate: `%{x}, %{y}<extra>${st.labels[k]}</extra>` }); c++; }
      g++;
    }
    lay.showlegend = traces.length > 1;
    return { data: traces, layout: lay };
  }, place);
  if (player?.ready) player.add((i, time) => { now = time; place(); });
  return host;
}

function phasePanel(p, result, player, header) {
  const st = result.states, data = arr(st.values), n = st.values.shape[1], row = k => data.subarray(k * n, (k + 1) * n);
  const pick = { x: p.x, y: p.y };
  const chooser = which => {
    const s = h("select", { "aria-label": which === "x" ? "Horizontal axis" : "Vertical axis" }, st.labels.map((l, k) => h("option", { value: k, selected: k === pick[which] }, pretty(l))));
    s.addEventListener("change", () => { pick[which] = +s.value; entry.redraw(); });
    return s;
  };
  if (st.names.length > 2) header.after(h("p", { class: "choose" }, chooser("y"), " against ", chooser("x")));
  const host = plotBox(400, "Phase portrait"), dot = h("div", { class: "dot" });
  host.append(dot);
  let gd = null, now = 0;
  const place = () => {
    const l = gd?._fullLayout;
    if (!l?.xaxis?.d2p) return;
    dot.style.transform = `translate(${l.xaxis._offset + l.xaxis.d2p(row(pick.x)[now])}px,${l.yaxis._offset + l.yaxis.d2p(row(pick.y)[now])}px)`;
  };
  const name = k => `${pretty(st.labels[k])}${prettyUnit(st.units[k]) ? ` (${prettyUnit(st.units[k])})` : ""}`;
  gd = plotly(host, () => {
    const same = st.units[pick.x] === st.units[pick.y] && /^(x|y|z|vx|vy)\d*$/.test(st.names[pick.x]) && /^(x|y|z|vx|vy)\d*$/.test(st.names[pick.y]) && st.names[pick.x][0] === st.names[pick.y][0] || (st.names[pick.x][0] === "x" && st.names[pick.y][0] === "y" && st.units[pick.x] === st.units[pick.y] && result.clock_unit !== "");
    const ya = axis(name(pick.y), false), xa = axis(name(pick.x), false);
    if (same) { ya.scaleanchor = "x"; xa.constrain = ya.constrain = "domain"; }
    return { data: [{ x: row(pick.x), y: row(pick.y), mode: "lines", type: "scatter", line: { color: series(0), width: 1.2 }, hovertemplate: "%{x}, %{y}<extra></extra>" }], layout: layout({ xaxis: xa, yaxis: ya, showlegend: false }) };
  }, place);
  const entry = live[live.length - 1];
  if (player?.ready) player.add(i => { now = i; place(); });
  return host;
}

// Lengths share one scale; quantities of different kinds each fill the box.
function shape3d(p, paths) {
  if (!/AU/.test(p.labels[0])) return { aspectmode: "cube" };
  const size = ["x", "y", "z"].map(c => { const [lo, hi] = range(paths.flatMap(q => range(q[c]))); return hi - lo; }), m = Math.max(...size);
  return { aspectmode: "manual", aspectratio: Object.fromEntries(size.map((v, i) => ["xyz"[i], Math.max(0.03, v / m)])) };
}

function spacePanel(p, result, player) {
  const host = plotBox(440, `${p.title}, three-dimensional view`);
  const paths = p.paths.map(q => { const d = arr(q.xyz), n = q.xyz.shape[1]; return { name: q.name, x: d.subarray(0, n), y: d.subarray(n, 2 * n), z: d.subarray(2 * n, 3 * n) }; });
  const moving = player?.ready && result.clock.shape[0] === paths[0].x.length;
  let gd = null, drawn = 0;
  gd = plotly(host, () => {
    const ax = t => ({ title: { text: t }, gridcolor: css("--rule-strong"), backgroundcolor: "rgba(0,0,0,0)", zerolinecolor: css("--rule-strong"), color: css("--ink"), exponentformat: "power" });
    const data = paths.map((q, i) => ({ type: "scatter3d", mode: "lines", x: q.x, y: q.y, z: q.z, name: q.name, line: { width: 2.5, color: paths.length > 8 ? shade(i, paths.length) : series(i) }, showlegend: paths.length > 1 && paths.length <= 12, hovertemplate: `%{x:.4~g}, %{y:.4~g}, %{z:.4~g}<extra>${q.name}</extra>` }));
    if (moving) data.push({ type: "scatter3d", mode: "markers", x: paths.map(q => q.x[0]), y: paths.map(q => q.y[0]), z: paths.map(q => q.z[0]), marker: { size: 5, color: css("--ink") }, showlegend: false, hoverinfo: "skip" });
    return { data, layout: layout({ margin: { l: 0, r: 0, t: 0, b: 0 }, uirevision: "keep", scene: { xaxis: ax(p.labels[0]), yaxis: ax(p.labels[1]), zaxis: ax(p.labels[2]), ...shape3d(p, paths), camera: { eye: { x: 1.55, y: -1.65, z: 0.85 } } } }) };
  });
  if (moving) player.add(i => {
    const t = performance.now();
    if (!gd._fullLayout || (player.playing && t - drawn < 90)) return;
    drawn = t;
    Plotly.restyle(gd, { x: [paths.map(q => q.x[i])], y: [paths.map(q => q.y[i])], z: [paths.map(q => q.z[i])] }, [paths.length]);
  });
  return host;
}

function heatPanel(p) {
  const host = plotBox(p.equal ? 440 : p.y.shape[0] < 30 ? 170 : 380, `${p.title}, colour map`);
  plotly(host, () => {
    const [nx, ny] = p.z.shape, z = arr(p.z), rows = [];
    for (let i = 0; i < nx; i++) rows.push(z.subarray(i * ny, (i + 1) * ny));
    const data = [{ type: "heatmap", x: arr(p.x), y: arr(p.y), z: rows, transpose: true, zmin: p.low, zmax: p.high, colorscale: colorscale(p.scale), colorbar: { title: { text: p.unit, side: "right" }, thickness: 12, outlinewidth: 0, exponentformat: "power" }, hovertemplate: "%{x:.4~g}, %{y:.4~g}: %{z:.4~g}<extra></extra>" }];
    if (p.contours) data.push({ type: "contour", x: arr(p.x), y: arr(p.y), z: rows, transpose: true, contours: { coloring: "none" }, line: { color: css("--ink"), width: 0.8 }, showscale: false, hoverinfo: "skip", ncontours: 14, opacity: 0.6 });
    if (p.lines.length) {
      const x = [], y = [];
      for (const l of p.lines) { const d = arr(l); for (let i = 0; i < d.length; i += 2) { x.push(d[i]); y.push(d[i + 1]); } x.push(null); y.push(null); }
      data.push({ x, y, mode: "lines", line: { color: p.scale === "sky" ? "#fff9ea" : css("--ink"), width: 1, dash: p.scale === "sky" ? "dot" : undefined }, hoverinfo: "skip", showlegend: false });
    }
    if (p.points.length) data.push({ x: p.points.map(q => q.x), y: p.points.map(q => q.y), mode: "markers+text", text: p.points.length < 12 ? p.points.map(q => q.sign > 0 ? "+" : q.sign < 0 ? "−" : "") : undefined, textfont: { color: "#fff", size: 15 }, marker: { size: p.points.length < 12 ? 18 : 7, color: p.points.map(q => q.sign > 0 ? "#b3261e" : q.sign < 0 ? "#1757ac" : "#fff9ea"), line: { color: "#fff", width: 1 } }, hoverinfo: "skip", showlegend: false });
    const [x0, x1] = range(arr(p.x)), [y0, y1] = range(arr(p.y));
    const xa = axis(p.xlabel, false, { range: [x0, x1], showgrid: false }), ya = axis(p.ylabel, false, { range: [y0, y1], showgrid: false });
    if (p.equal) { ya.scaleanchor = "x"; xa.constrain = ya.constrain = "domain"; }
    return { data, layout: layout({ xaxis: xa, yaxis: ya }) };
  });
  return host;
}

// ---------------------------------------------------------------- canvas drawing for animations

// Draws an element once and again whenever its width changes. Drawing changes the height, so it
// waits for the next frame instead of disturbing the layout that is being computed.
function drawToWidth(el, draw) {
  let width = -1;
  const observer = new ResizeObserver(() => { if (el.clientWidth !== width) { width = el.clientWidth; requestAnimationFrame(draw); } });
  observer.observe(el);
  return observer;
}

function canvasBox(label, ratio, paint) {
  const canvas = h("canvas", { role: "img", "aria-label": label }), host = h("div", { class: "plot" }, canvas);
  const entry = { el: host, canvas, size: null };
  entry.redraw = () => {
    const w = Math.max(120, host.clientWidth), ht = Math.round(typeof ratio === "function" ? ratio(w) : w * ratio), d = Math.min(3, devicePixelRatio || 1);
    if (canvas.width !== Math.round(w * d) || canvas.height !== Math.round(ht * d)) { canvas.width = Math.round(w * d); canvas.height = Math.round(ht * d); canvas.style.height = `${ht}px`; }
    const g = canvas.getContext("2d");
    g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, w, ht); g.font = `13.5px ${css("--text")}`; g.lineJoin = "round"; g.lineCap = "round";
    paint(g, w, ht);
  };
  entry.observer = drawToWidth(host, () => entry.redraw());
  live.push(entry);
  return { host, redraw: entry.redraw };
}

// Frame with ticks; returns functions from data to pixels.
function frame(g, w, ht, x0, x1, y0, y1, xlabel, ylabel, equal = false) {
  const m = { l: 62, r: 14, t: 10, b: 44 };
  let W = w - m.l - m.r, H = ht - m.t - m.b, ox = m.l, oy = m.t;
  if (equal) { const s = Math.min(W / (x1 - x0), H / (y1 - y0)); ox += (W - s * (x1 - x0)) / 2; oy += (H - s * (y1 - y0)) / 2; W = s * (x1 - x0); H = s * (y1 - y0); }
  const X = v => ox + (v - x0) / (x1 - x0) * W, Y = v => oy + H - (v - y0) / (y1 - y0) * H;
  g.strokeStyle = css("--rule"); g.lineWidth = 1; g.fillStyle = css("--ink"); g.textAlign = "center"; g.textBaseline = "top";
  for (const t of ticks(x0, x1, Math.max(3, W / 90))) { g.beginPath(); g.moveTo(X(t), oy); g.lineTo(X(t), oy + H); g.stroke(); g.fillText(fmt(t), X(t), oy + H + 7); }
  g.textAlign = "right"; g.textBaseline = "middle";
  for (const t of ticks(y0, y1, Math.max(3, H / 55))) { g.beginPath(); g.moveTo(ox, Y(t)); g.lineTo(ox + W, Y(t)); g.stroke(); g.fillText(fmt(t), ox - 7, Y(t)); }
  g.textAlign = "center"; g.textBaseline = "bottom"; g.fillText(pretty(xlabel), ox + W / 2, Math.min(ht - 1, oy + H + 42));
  g.save(); g.translate(Math.max(12, ox - 48), oy + H / 2); g.rotate(-Math.PI / 2); g.textBaseline = "middle"; g.fillText(pretty(ylabel), 0, 0); g.restore();
  g.strokeStyle = css("--rule-strong"); g.strokeRect(ox, oy, W, H);
  return { X, Y, ox, oy, W, H };
}

function movingPanel(p, result, player) {
  const x = arr(p.x), nx = x.length, [x0, x1] = range(x), [y0, y1] = p.yrange;
  let now = 0;
  const legend = h("div", { class: "legend", style: "display:flex;flex-wrap:wrap;gap:.2rem 1.1rem;font-size:.92rem;margin:.1rem 0 .3rem 62px" });
  const label = () => legend.replaceChildren(...p.series.map((s, i) => key(s, i)), ...p.static.filter(s => arr(s.y).length).map(s => key({ name: s.name, ink: true }, 0)));
  const key = (s, i) => { const c = h("canvas", { width: 44, height: 12, style: "width:22px;height:6px;vertical-align:middle;margin-right:.35rem" }), g = c.getContext("2d"); g.scale(2, 2); g.strokeStyle = s.ink ? css("--graphite") : series(i); g.lineWidth = 2; g.setLineDash(DASH[s.dash] ?? []); g.beginPath(); g.moveTo(0, 3); g.lineTo(22, 3); g.stroke(); return h("span", {}, c, s.name); };
  const box = canvasBox(`${p.title}, animated: ${p.ylabel} against ${p.xlabel}`, w => Math.min(380, Math.max(240, w * 0.42)), (g, w, ht) => {
    const f = frame(g, w, ht, x0, x1, y0, y1, p.xlabel, p.ylabel);
    g.save(); g.beginPath(); g.rect(f.ox, f.oy, f.W, f.H); g.clip();
    for (const s of p.static) {
      if (s.band) { g.fillStyle = css("--green-soft"); g.fillRect(f.X(s.band[0]), f.oy, f.X(s.band[1]) - f.X(s.band[0]), f.H); }
      if (s.vline !== undefined) { g.strokeStyle = css("--graphite"); g.setLineDash([3, 4]); g.beginPath(); g.moveTo(f.X(s.vline), f.oy); g.lineTo(f.X(s.vline), f.oy + f.H); g.stroke(); g.setLineDash([]); }
      const y = arr(s.y); if (y.length) curve(g, f, y, 0, css("--graphite"), 1.6);
    }
    p.series.forEach((s, i) => { const d = arr(s.frames); curve(g, f, d, now * nx, series(i), s.faint ? 1 : 2.2, DASH[s.dash], s.faint ? 0.75 : 1); });
    g.restore();
  });
  const curve = (g, f, d, off, color, width, dash = null, alpha = 1) => {
    g.strokeStyle = color; g.lineWidth = width; g.globalAlpha = alpha; g.setLineDash(dash ?? []); g.beginPath();
    for (let i = 0; i < nx; i++) { const X = f.X(x[i]), Y = f.Y(d[off + i]); i ? g.lineTo(X, Y) : g.moveTo(X, Y); }
    g.stroke(); g.setLineDash([]); g.globalAlpha = 1;
  };
  label();
  live[live.length - 1].redraw = (orig => () => { label(); orig(); })(live[live.length - 1].redraw);
  if (player?.ready) player.add(i => { now = i; box.redraw(); });
  return h("div", {}, p.series.length + p.static.length > 1 ? legend : null, box.host);
}

function moviePanel(p, result, player) {
  const [nt, nx, ny] = p.frames.shape, data = arr(p.frames), wall = arr(p.wall), [x0, x1] = range(arr(p.x)), [y0, y1] = range(arr(p.y));
  const off = document.createElement("canvas"); off.width = nx; off.height = ny;
  const img = off.getContext("2d").createImageData(nx, ny);
  let now = 0, lut = null, themed = null;
  const box = canvasBox(`${p.title}, animated map`, 0.86, (g, w, ht) => {
    if (themed !== document.documentElement.dataset.theme) { lut = table256(p.scale); themed = document.documentElement.dataset.theme; }
    const base = now * nx * ny, ink = dark() ? 230 : 25;
    for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
      const q = 4 * ((ny - 1 - j) * nx + i), v = data[base + i * ny + j] * 3, solid = wall && wall[i * ny + j] > 127;
      img.data[q] = solid ? ink : lut[v]; img.data[q + 1] = solid ? ink : lut[v + 1]; img.data[q + 2] = solid ? ink : lut[v + 2]; img.data[q + 3] = 255;
    }
    off.getContext("2d").putImageData(img, 0, 0);
    const f = frame(g, w, ht, x0, x1, y0, y1, p.xlabel, p.ylabel, true);
    g.imageSmoothingEnabled = true; g.drawImage(off, f.ox, f.oy, f.W, f.H);
    g.strokeStyle = css("--rule-strong"); g.strokeRect(f.ox, f.oy, f.W, f.H);
  });
  if (player?.ready) player.add(i => { now = Math.min(nt - 1, i); box.redraw(); });
  return box.host;
}

function scenePanel(p, result, player) {
  const [np, , nt] = p.points.shape, d = arr(p.points), P = (k, c, i) => d[(k * 2 + c) * nt + i];
  let x0, x1, y0, y1;
  if (p.extent) { x0 = y0 = -p.extent; x1 = y1 = p.extent; } else {
    const xs = [], ys = [], step = Math.max(1, Math.floor(nt / 400));
    for (let k = 0; k < np; k++) for (let i = 0; i < nt; i += step) { xs.push(P(k, 0, i)); ys.push(P(k, 1, i)); }
    const q = a => { a.sort((u, v) => u - v); return [a[Math.floor(0.01 * a.length)], a[Math.ceil(0.99 * a.length) - 1]]; };
    [x0, x1] = q(xs); [y0, y1] = q(ys);
    const c = [(x0 + x1) / 2, (y0 + y1) / 2], r = Math.max(x1 - x0, (y1 - y0), 1e-9) * 0.56;
    if (p.links.some(l => l[2] === "spring")) { x0 -= 0.4; x1 += 0.4; y0 = Math.min(y0, -0.6); y1 = Math.max(y1, 0.75); } else { x0 = c[0] - r; x1 = c[0] + r; y0 = c[1] - r; y1 = c[1] + r; }
  }
  const flat = (y1 - y0) < 0.75 * (x1 - x0);
  let now = 0;
  const box = canvasBox("Animated view of the motion", w => flat ? Math.min(300, w * 0.55) : Math.min(420, w), (g, w, ht) => {
    const s = Math.min(w / (x1 - x0), ht / (y1 - y0)), X = v => w / 2 + (v - (x0 + x1) / 2) * s, Y = v => ht / 2 - (v - (y0 + y1) / 2) * s;
    for (const c of p.circles ?? []) {
      g.beginPath(); g.arc(X(0), Y(0), c.r * s, 0, 7); g.strokeStyle = css("--graphite"); g.lineWidth = 1; g.setLineDash(c.fill ? [] : [4, 4]);
      if (c.fill) { g.fillStyle = css("--ink"); g.fill(); } else g.stroke();
      g.setLineDash([]); if (c.r * s > 16) { g.fillStyle = css("--graphite"); g.textAlign = "center"; g.textBaseline = "bottom"; if (!c.fill) g.fillText(c.label, X(0), Y(c.r) - 3); }
    }
    const many = p.trail.length > 8;
    p.trail.forEach((k, j) => {
      const color = many ? shade(j, p.trail.length) : series(p.trail.length === 1 ? 0 : j);
      g.strokeStyle = color; g.lineWidth = 1; g.globalAlpha = 0.45; g.beginPath();
      for (let i = 0; i <= now; i++) i ? g.lineTo(X(P(k, 0, i)), Y(P(k, 1, i))) : g.moveTo(X(P(k, 0, i)), Y(P(k, 1, i)));
      g.stroke(); g.globalAlpha = 1; g.lineWidth = 2.2; g.beginPath();
      const from = Math.max(0, now - Math.round(nt / 25));
      for (let i = from; i <= now; i++) i > from ? g.lineTo(X(P(k, 0, i)), Y(P(k, 1, i))) : g.moveTo(X(P(k, 0, i)), Y(P(k, 1, i)));
      g.stroke();
    });
    g.strokeStyle = css("--ink"); g.lineWidth = 2;
    for (const [a, b, kind] of p.links) {
      const ax = X(P(a, 0, now)), ay = Y(P(a, 1, now)), bx = X(P(b, 0, now)), by = Y(P(b, 1, now)), len = Math.hypot(bx - ax, by - ay) || 1;
      g.beginPath(); g.moveTo(ax, ay);
      if (kind === "spring") { const ux = (bx - ax) / len, uy = (by - ay) / len, turns = 12; g.lineWidth = 1.4; for (let i = 1; i < turns; i++) { const f = 0.12 + 0.76 * i / turns, o = i === 1 || i === turns - 1 ? 0 : (i % 2 ? 6 : -6); g.lineTo(ax + ux * len * f - uy * o, ay + uy * len * f + ux * o); } } else g.lineWidth = 2.4;
      g.lineTo(bx, by); g.stroke();
    }
    for (let k = 0; k < np; k++) {
      const fixed = p.fixed.includes(k), j = p.trail.indexOf(k), size = p.size?.[k] ?? 6;
      if (!size) continue;
      g.beginPath(); g.arc(X(P(k, 0, now)), Y(P(k, 1, now)), size, 0, 7);
      g.fillStyle = fixed ? css("--graphite") : j >= 0 && many ? shade(j, p.trail.length) : series(j >= 0 ? (p.trail.length === 1 ? 0 : j) : 0); g.fill();
      g.strokeStyle = css("--sheet"); g.lineWidth = 1.5; g.stroke();
      if (p.labels?.[k]) {
        const px = X(P(k, 0, now)), left = px + size + 6 + g.measureText(p.labels[k]).width > w;
        g.fillStyle = css("--ink"); g.textAlign = left ? "right" : "left"; g.textBaseline = "middle"; g.fillText(p.labels[k], px + (left ? -1 : 1) * (size + 4), Y(P(k, 1, now)) - 8);
      }
    }
    if (p.unit !== undefined) { // scale bar
      const want = (x1 - x0) / 5, mag = 10 ** Math.floor(Math.log10(want)), L = [5, 2, 1].find(v => v * mag <= want) * mag;
      g.strokeStyle = g.fillStyle = css("--graphite"); g.lineWidth = 1.5; g.beginPath(); g.moveTo(12, ht - 14); g.lineTo(12 + L * s, ht - 14); g.moveTo(12, ht - 18); g.lineTo(12, ht - 10); g.moveTo(12 + L * s, ht - 18); g.lineTo(12 + L * s, ht - 10); g.stroke();
      g.textAlign = "left"; g.textBaseline = "bottom"; g.fillText(`${fmt(L)} ${p.unit}`.trim(), 14, ht - 19);
    }
  });
  if (player?.ready) player.add(i => { now = Math.min(nt - 1, i); box.redraw(); });
  return box.host;
}

// ---------------------------------------------------------------- tables

function grid(columns, rows) {
  const numeric = columns.map((_, i) => rows.length && rows.every(r => r[i] === "-" || r[i] === "" || /^[-−]?[\d,.]+(e-?\d+)?( %| ms| s)?$/.test(r[i])));
  const cell = v => v === "pass" ? h("span", { class: "ok" }, "✓ pass") : v === "FAIL" ? h("span", { class: "no" }, "✗ fail") : pretty(v);
  return h("div", { class: "scroll" }, h("table", {}, h("thead", {}, h("tr", {}, columns.map((c, i) => h("th", { class: numeric[i] ? "num" : null, scope: "col" }, pretty(c))))), h("tbody", {}, rows.map(r => h("tr", {}, r.map((v, i) => h("td", { class: numeric[i] ? "num" : null }, cell(v))))))));
}

function numbersOf(p) {
  const x = arr(p.series[0].x), shared = p.series.every(s => s.x.shape[0] === p.series[0].x.shape[0] && arr(s.x).every((v, i) => v === x[i]));
  if (!shared) return grid(["Curve", p.xlabel || "x", p.ylabel || "y"], p.series.flatMap(s => sample(arr(s.x).length, 14).map(i => [s.name, fmt(arr(s.x)[i]), fmt(arr(s.y)[i])])));
  return grid([p.xlabel || "x", ...p.series.map(s => s.name)], sample(x.length, 40).map(i => [fmt(x[i]), ...p.series.map(s => { const v = arr(s.y)[i]; return v === v ? fmt(v) : "-"; })]));
}
const sample = (n, k) => n <= k ? [...Array(n).keys()] : [...Array(k).keys()].map(i => Math.round(i * (n - 1) / (k - 1)));

// ---------------------------------------------------------------- one panel

export function drawPanel(p, result, player, full) {
  const header = h("header", {}, h("h3", {}, pretty(p.title))), panel = h("section", { class: `panel${full ? " full" : ""}` }, header);
  let body;
  if (p.type === "line") body = linePanel(p, result, player);
  else if (p.type === "states") body = statesPanel(p, result, player);
  else if (p.type === "phase") body = phasePanel(p, result, player, header);
  else if (p.type === "space") body = spacePanel(p, result, player);
  else if (p.type === "heatmap") body = heatPanel(p);
  else if (p.type === "moving") body = movingPanel(p, result, player);
  else if (p.type === "movie") body = moviePanel(p, result, player);
  else if (p.type === "scene") body = scenePanel(p, result, player);
  else if (p.type === "table") body = grid(p.columns, p.rows);
  else if (p.type === "report") body = h("div", {}, h("p", {}, h("a", { href: p.url, target: "_blank", rel: "noopener" }, "Open the report in a new tab")), h("iframe", { class: "report", src: p.url, title: p.title }));
  panel.append(body);
  if (p.type === "line") {
    const b = h("button", { type: "button", class: "quiet", "aria-pressed": "false" }, "Numbers");
    let table = null;
    b.addEventListener("click", () => { if (table) { table.remove(); table = null; } else { table = numbersOf(p); body.after(table); } b.setAttribute("aria-pressed", String(!!table)); });
    header.append(b);
  }
  if (!["table", "report"].includes(p.type)) {
    const b = h("button", { type: "button", class: "quiet" }, "Image");
    b.addEventListener("click", () => saveImage(body, p.title));
    header.append(b);
  }
  if (p.note) panel.append(h("p", { class: "note" }, pretty(p.note)));
  return panel;
}

function saveImage(body, title) {
  const name = `scisim-${title.toLowerCase().replace(/[^a-z0-9]+/g, "-").slice(0, 50)}`, gd = body.querySelector(".js-plotly-plot"), canvas = body.querySelector(".plot canvas, canvas");
  if (gd) return Plotly.downloadImage(gd, { format: "png", filename: name, scale: 2, width: gd.clientWidth, height: gd.clientHeight, setBackground: () => css("--sheet") });
  const out = document.createElement("canvas"); out.width = canvas.width; out.height = canvas.height;
  const g = out.getContext("2d"); g.fillStyle = css("--sheet"); g.fillRect(0, 0, out.width, out.height); g.drawImage(canvas, 0, 0);
  h("a", { href: out.toDataURL("image/png"), download: `${name}.png` }).click();
}

// ---------------------------------------------------------------- the error ruler
// A logarithmic scale like the one on a slide rule, from an error as large as the quantity
// itself down to machine precision. The hairlines move with the clock.

export function drawRuler(items, player) {
  const NS = "http://www.w3.org/2000/svg", svg = document.createElementNS(NS, "svg"), data = items.map(t => arr(t.values));
  const s = (tag, attrs, text) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text !== undefined) e.textContent = text; svg.append(e); return e; };
  const label = h("p", { style: "margin:0 0 .1rem" }), host = h("div", { class: "ruler" }, label, svg);
  let W = 800, hands = [], last = 0;
  const x = v => 14 + (W - 28) * Math.min(16, Math.max(0, -Math.log10(v))) / 16;
  const main = Math.max(0, items.findIndex(t => t.main));
  const build = () => {
    W = Math.max(280, host.clientWidth); svg.setAttribute("viewBox", `0 0 ${W} 74`); svg.replaceChildren(); svg.setAttribute("aria-hidden", "true");
    s("line", { x1: 14, x2: W - 14, y1: 44, y2: 44, class: "scale" });
    for (let d = 0; d <= 16; d++) {
      s("line", { x1: x(10 ** -d), x2: x(10 ** -d), y1: 30, y2: 44, class: "scale" });
      if (d < 16) for (let k = 2; k < 10; k++) s("line", { x1: x(k * 10 ** (-d - 1)), x2: x(k * 10 ** (-d - 1)), y1: k === 5 ? 35 : 39, y2: 44, class: "scale" });
      if (W > 620 || d % 4 === 0) { const t = s("text", { x: x(10 ** -d), y: 59, "text-anchor": "middle" }, d === 0 ? "1" : "10"); if (d) { const u = document.createElementNS(NS, "tspan"); u.setAttribute("dy", "-5"); u.setAttribute("font-size", "9.5"); u.textContent = `−${d}`; t.append(u); } }
    }
    s("text", { x: 10, y: 73, "text-anchor": "start" }, "error as large as the value"); s("text", { x: W - 6, y: 73, "text-anchor": "end" }, "machine precision");
    hands = items.map((t, i) => ({ line: s("line", { y1: 16, y2: 48, class: `hair${i === main ? "" : " minor"}` }), text: s("text", { y: 12, class: i === main ? "name" : "" }, t.name) }));
    place(last);
  };
  const place = i => {
    last = i;
    const at = items.map((_, k) => x(Math.max(1e-16, data[k][i] ?? 1e-16))), order = [...at.keys()].sort((a, b) => at[a] - at[b]);
    const width = order.map(k => hands[k].text.getComputedTextLength?.() || 80), left = order.map((k, j) => Math.min(W - 6 - width[j], Math.max(6, at[k] - width[j] / 2)));
    for (let j = 1; j < order.length; j++) left[j] = Math.max(left[j], left[j - 1] + width[j - 1] + 12);
    for (let j = order.length - 1, limit = W - 6; j >= 0; j--) { left[j] = Math.min(left[j], limit - width[j]); limit = left[j] - 12; }
    const room = width.reduce((a, b) => a + b + 12, 0) < W; // on a narrow screen only the main name is shown
    if (!room) left[order.indexOf(main)] = Math.min(W - 6 - width[order.indexOf(main)], Math.max(6, at[main] - width[order.indexOf(main)] / 2));
    order.forEach((k, j) => {
      const { line, text } = hands[k];
      line.setAttribute("x1", at[k]); line.setAttribute("x2", at[k]);
      text.setAttribute("x", left[j]); text.style.display = room || k === main ? "" : "none";
    });
    const v = data[main][i], digits = Math.max(0, Math.min(16, -Math.log10(Math.max(v, 1e-17))));
    label.textContent = `${items[main].name} now: ${fmt(v)}. ${digits < 1 ? "No digit can be trusted at this moment." : `About ${Math.floor(digits)} correct ${Math.floor(digits) === 1 ? "digit" : "digits"} at this moment.`}`;
  };
  live.push({ el: host, observer: drawToWidth(host, build), redraw: () => {} });
  player.add(i => { if (hands.length) place(i); else last = i; });
  return host;
}
