// SciSim interface. Every number and curve shown here comes from the Python engine; this
// file only builds the controls, asks for runs and draws the results.
import { Player, clearPanels, drawPanel, drawRuler, h, math, pretty, prettyUnit, redrawTheme, rich } from "./panels.js";

const $ = (sel, root = document) => root.querySelector(sel);
const main = $("#main"), index = $("#index"), setup = $("#setup"), shell = $(".shell");
// shown: the finished run on the page, with the request that produced it
let catalog = null, tools = new Map(), tool = null, cfg = null, job = null, shown = null, runToken = 0, expected = null, timer = null;
const player = new Player();

// ---------------------------------------------------------------- requests

async function api(path, { method = "GET", body } = {}) {
  const init = { method, headers: { "X-SciSim": "1" } };
  if (body !== undefined) { init.body = JSON.stringify(body); init.headers["Content-Type"] = "application/json"; }
  let res;
  try { res = await fetch(path, init); } catch { throw new Error("SciSim is not answering. Check that it is still running in the terminal, then try again."); }
  const data = await res.json().catch(() => ({ error: `unexpected answer (${res.status})` }));
  if (!res.ok) throw new Error(data.error || `error ${res.status}`);
  return data;
}

// ---------------------------------------------------------------- index of models

function buildIndex() {
  const search = h("input", { type: "search", placeholder: "Find a model", "aria-label": "Find a model" });
  const groups = catalog.labs.map(lab => {
    const items = lab.tools.map(t => h("li", {}, h("a", { href: `#/tool/${t.id}`, "data-id": t.id, title: t.summary }, t.title)));
    return h("details", { open: ["mechanics", "nonlinear"].includes(lab.id) }, h("summary", {}, lab.title), h("ul", {}, items));
  });
  search.addEventListener("input", () => {
    const q = search.value.trim().toLowerCase();
    groups.forEach((g, i) => {
      let any = false;
      g.querySelectorAll("li").forEach((li, k) => {
        const t = catalog.labs[i].tools[k];
        const hit = !q || `${t.title} ${t.summary} ${catalog.labs[i].title}`.toLowerCase().includes(q);
        li.hidden = !hit; any ||= hit;
      });
      g.hidden = !any;
      if (q) g.open = any;
    });
  });
  index.replaceChildren(search, ...groups);
}

function markIndex(id) {
  index.querySelectorAll("a[data-id]").forEach(a => {
    if (a.dataset.id === id) { a.setAttribute("aria-current", "page"); a.closest("details").open = true; a.scrollIntoView({ block: "nearest" }); }
    else a.removeAttribute("aria-current");
  });
  document.querySelectorAll(".bar nav a").forEach(a => location.hash.startsWith(a.getAttribute("href")) ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
}

// ---------------------------------------------------------------- configuration

function defaults(t) {
  const c = { params: Object.fromEntries(t.params.map(p => [p.name, p.default])), state: {}, solver: null };
  if (t.ode) {
    c.state = Object.fromEntries(t.ode.states.map(s => [s.name, s.default]));
    c.solver = { id: t.ode.default_solver, dt: t.ode.dt, t_end: t.ode.t_end, rtol: 1e-8, atol: 1e-10 };
  }
  return c;
}

function withPreset(t, preset) {
  const c = defaults(t);
  Object.assign(c.params, preset.params);
  if (t.ode) {
    Object.assign(c.state, preset.state);
    if (preset.solver) c.solver.id = preset.solver;
    for (const k of ["dt", "t_end", "rtol", "atol"]) if (preset[k]) c.solver[k] = preset[k];
  }
  return c;
}

const visible = p => !p.when || Object.entries(p.when).every(([k, v]) => v.some(x => String(x) === String(cfg.params[k])));

function request(extra = {}) {
  const params = Object.fromEntries(tool.params.filter(visible).map(p => [p.name, cfg.params[p.name]]));
  return { tool: tool.id, params, state: cfg.state, solver: cfg.solver, ...extra };
}

// ---------------------------------------------------------------- controls

const tidy = v => typeof v === "number" ? Number(v.toPrecision(7)) : v;

function field(spec, value, onChange) {
  const id = `f-${spec.name}`, kind = spec.kind || "float";
  const label = spec.label || spec.name;
  const sym = spec.symbol ? h("span", { class: "sym" }, math(spec.symbol)) : null;
  const hint = spec.help ? h("p", { class: "hint", id: `${id}-hint` }, spec.help) : null;
  const more = hint ? { "aria-describedby": `${id}-hint` } : {};
  if (kind === "bool") {
    const box = h("input", { id, type: "checkbox", checked: !!value, ...more });
    box.addEventListener("change", () => onChange(box.checked));
    return h("div", { class: "field", "data-label": label }, h("label", { for: id }, box, label), hint);
  }
  if (kind === "choice") {
    const sel = h("select", { id, ...more }, spec.choices.map(([v, text]) => {
      const missing = spec.name === "backend" && v === "torch" && !catalog.torch;
      return h("option", { value: String(v), selected: String(v) === String(value), disabled: missing }, missing ? "PyTorch (not installed)" : text);
    }));
    sel.addEventListener("change", () => onChange(spec.choices.find(([v]) => String(v) === sel.value)[0]));
    return h("div", { class: "field", "data-label": label }, h("label", { for: id }, label, sym), sel, hint);
  }
  if (kind === "text") {
    const box = h("input", { id, type: "text", value, spellcheck: false, ...more });
    box.addEventListener("change", () => onChange(box.value));
    return h("div", { class: "field", "data-label": label }, h("label", { for: id }, label, sym), box, hint);
  }
  const box = h("input", { id, type: "number", step: "any", value: tidy(value), ...more });
  const unit = label.includes("(") ? "" : prettyUnit(spec.unit);
  const lo = spec.minimum, hi = spec.maximum;
  let slider = null;
  if (lo != null && hi != null && hi > lo) {
    const log = lo > 0 && (spec.log || hi / lo > 300), whole = kind === "int";
    const to = v => log ? Math.log(v / lo) / Math.log(hi / lo) : (v - lo) / (hi - lo);
    const from = s => { const v = log ? lo * (hi / lo) ** s : lo + s * (hi - lo); return whole ? Math.round(v) : v; };
    const snap = v => { if (whole || !spec.step || log) return Number(v.toPrecision(3)); return Number((Math.round(v / spec.step) * spec.step).toPrecision(8)); };
    slider = h("input", { type: "range", min: 0, max: 1, step: whole && !log ? 1 / Math.max(1, hi - lo) : 0.002, value: to(Math.min(hi, Math.max(lo, value))), "aria-label": `${label}, slider` });
    slider.addEventListener("input", () => { box.value = Math.min(hi, Math.max(lo, snap(from(+slider.value)))); });
    slider.addEventListener("change", () => onChange(+box.value));
    box.addEventListener("input", () => { const v = +box.value; if (box.value !== "" && Number.isFinite(v) && v >= lo && v <= hi) slider.value = to(v); });
  }
  const wrap = h("div", { class: "field", "data-label": label }, h("label", { for: id }, label, sym), h("div", { class: "row" }, box, h("span", { class: "unit" }, unit)), slider, hint);
  box.addEventListener("change", () => {
    const v = +box.value, bad = box.value.trim() === "" || !Number.isFinite(v) || (lo != null && v < lo) || (hi != null && v > hi);
    wrap.classList.toggle("bad", bad);
    if (bad) return say(`${label}: enter a number${lo != null && hi != null ? ` between ${tidy(lo)} and ${tidy(hi)}` : ""}.`, "error");
    onChange(v);
  });
  return wrap;
}

function changed(rebuild = false) {
  expected = null;
  if (rebuild) buildSetup();
  setup.querySelectorAll(".presets button").forEach(b => b.setAttribute("aria-pressed", "false"));
  clearTimeout(timer);
  if (tool.auto) timer = setTimeout(() => run(), 160);
  else if (shown?.tool === tool.id) say("Settings changed. The results below belong to the previous settings. Select Run to update them.");
}

function buildSetup(pressed = null) {
  const parts = [];
  const names = Object.keys(tool.presets);
  if (names.length) {
    parts.push(h("h2", {}, "Examples"), h("div", { class: "presets" }, names.map(n => {
      const b = h("button", { type: "button", "aria-pressed": String(n === pressed) }, n);
      b.addEventListener("click", () => { expected = null; cfg = withPreset(tool, tool.presets[n]); buildSetup(n); run(); });
      return b;
    })));
  }
  const drives = new Set(tool.params.flatMap(p => p.when ? Object.keys(p.when) : []));
  const shown = tool.params.filter(visible);
  if (shown.length) {
    parts.push(h("h2", {}, tool.ode ? "Parameters" : "Settings"));
    for (const p of shown) {
      parts.push(field(p, cfg.params[p.name], async v => {
        cfg.params[p.name] = v;
        if (tool.ode?.dynamic_states && p.name === "n") await reloadStates();
        changed(drives.has(p.name) || (tool.ode?.dynamic_states && p.name === "n"));
      }));
    }
  }
  if (tool.ode) {
    if (tool.ode.states.length) {
      parts.push(h("h2", {}, "Starting state"));
      for (const s of tool.ode.states) parts.push(field({ ...s, kind: "float", step: 0.01 }, cfg.state[s.name] ?? s.default, v => { cfg.state[s.name] = v; changed(); }));
    }
    parts.push(h("h2", {}, "Solver"), ...solverFields());
  }
  const go = h("button", { class: "primary", type: "button", id: "run" }, "Run");
  go.addEventListener("click", () => { closeDrawers(); run(); });
  const reset = h("button", { type: "button" }, "Defaults");
  reset.addEventListener("click", () => { expected = null; cfg = defaults(tool); buildSetup(); if (tool.auto) run(); });
  parts.push(h("div", { class: "go" }, go, reset));
  if (!tool.auto) parts.push(h("p", { class: "hint" }, "This one takes a while, so it starts only when you select Run."));
  const top = setup.scrollTop;
  setup.replaceChildren(...parts);
  setup.scrollTop = top;
}

async function reloadStates() {
  try {
    tool.ode.states = await api("/api/states", { method: "POST", body: { tool: tool.id, params: cfg.params } });
    cfg.state = Object.fromEntries(tool.ode.states.map(s => [s.name, cfg.state[s.name] ?? s.default]));
  } catch (e) { say(e.message, "error"); }
}

function solverFields() {
  const advice = tool.ode.solvers, chosen = advice.find(s => s.id === cfg.solver.id), info = catalog.solvers[cfg.solver.id];
  const groups = [["recommended", "Recommended here"], ["suitable", "Suitable"], ["caution", "With caution"], ["unsuitable", "Does not apply here"]];
  const sel = h("select", { id: "f-solver" }, groups.map(([r, title]) => {
    const of = advice.filter(s => s.rating === r);
    return of.length ? h("optgroup", { label: title }, of.map(s => h("option", { value: s.id, selected: s.id === cfg.solver.id, disabled: r === "unsuitable" }, s.name))) : null;
  }));
  sel.addEventListener("change", () => { cfg.solver.id = sel.value; changed(true); });
  const out = [h("div", { class: "field" }, h("label", { for: "f-solver" }, "Method"), sel, h("p", { class: "hint" }, chosen?.reason ?? ""))];
  const unit = tool.ode.time_unit === "1" ? "" : tool.ode.time_unit;
  if (info.adaptive) {
    out.push(field({ name: "rtol", label: "Relative tolerance", minimum: 1e-13, maximum: 1e-2, log: true }, cfg.solver.rtol, v => { cfg.solver.rtol = v; cfg.solver.atol = v / 100; changed(); }));
  } else {
    out.push(field({ name: "dt", label: "Time step", symbol: "h", unit, minimum: tool.ode.dt / 50, maximum: tool.ode.dt * 40, log: true }, cfg.solver.dt, v => { cfg.solver.dt = v; changed(); }));
  }
  out.push(field({ name: "t_end", label: "Simulated time", symbol: "T", unit, minimum: tool.ode.t_end / 50, maximum: tool.ode.t_end * 25, log: true }, cfg.solver.t_end, v => { cfg.solver.t_end = v; changed(); }));
  return out;
}

// ---------------------------------------------------------------- tool page

function openTool(id, saved = null) {
  tool = tools.get(id);
  if (!tool) return showMessage("There is no model with this name. Choose one from the list.");
  if (tool.ode) tool.ode.states = structuredClone(tool.ode.original);
  shell.classList.remove("wide"); $("#settings").hidden = false;
  document.title = `${tool.title} – SciSim`;
  const first = Object.keys(tool.presets)[0];
  const usePreset = !saved && tool.ode && first;
  cfg = saved ? merge(defaults(tool), saved.request) : usePreset ? withPreset(tool, tool.presets[first]) : defaults(tool);
  expected = saved;
  markIndex(id);
  player.stop(); clearPanels(); shown = null;
  const eq = tool.equations.length ? h("div", { class: "equation" }, tool.equations.slice(0, shownEquations()).map(e => math(e, true))) : null;
  main.replaceChildren(
    h("div", { class: "head" }, h("h1", {}, tool.title), h("p", { class: "summary" }, tool.summary), PHYSICS.has(tool.lab) ? h("p", { class: "regime" }, `Level of theory: ${tool.regime}`) : null, eq),
    h("div", { class: "status", role: "status", id: "status" }), h("div", { id: "notes" }), h("div", { id: "console" }), h("div", { class: "panels", id: "panels" }), h("div", { id: "metrics" }), h("div", { id: "after" }), h("section", { class: "block", id: "analysis", hidden: true }), theory());
  buildSetup(usePreset ? first : null);
  if (tool.auto || saved) run(); else $("#panels").append(h("p", { class: "notice full panel" }, `Choose the settings and select Run. ${tool.lab === "machine learning" ? "Training happens on this computer and usually takes a few seconds." : "Progress is shown here."}`));
}

function merge(base, req) {
  Object.assign(base.params, req.params);
  if (req.state) Object.assign(base.state, req.state);
  if (req.solver && base.solver) Object.assign(base.solver, req.solver);
  return base;
}

const PHYSICS = new Set(["mechanics", "nonlinear", "electromagnetism", "quantum", "relativity"]);
const shownEquations = () => tool.headline;

function theory() {
  const parts = [];
  const list = items => h("ul", {}, items.map(x => h("li", {}, rich(x))));
  if (tool.equations.length > shownEquations()) parts.push(h("h3", {}, "Equations"), h("div", { class: "equation" }, tool.equations.map(e => math(e, true))));
  if (tool.derivation) parts.push(h("h3", {}, tool.ode ? "Where the equations come from" : "How it works"), h("p", {}, rich(tool.derivation)));
  if (tool.assumptions.length) parts.push(h("h3", {}, "Assumptions"), list(tool.assumptions));
  if (tool.limits.length) parts.push(h("h3", {}, "Limiting cases"), list(tool.limits));
  if (tool.ode) {
    const s = catalog.solvers;
    parts.push(h("h3", {}, "Which solver to use"), h("div", { class: "scroll" }, h("table", {}, h("thead", {}, h("tr", {}, ["Method", "Rating", "Why", "Order", "Stability"].map(x => h("th", {}, x)))),
      h("tbody", {}, tool.ode.solvers.map(a => h("tr", {}, h("td", {}, a.name), h("td", {}, a.rating), h("td", {}, a.reason), h("td", {}, String(s[a.id].order)), h("td", {}, plainMath(s[a.id].stability))))))));
  }
  if (tool.references.length) parts.push(h("h3", {}, "References"), list(tool.references));
  return parts.length ? h("section", { class: "block" }, h("h2", {}, "Theory"), h("div", { class: "theory" }, parts)) : h("span");
}

// Stability notes mix words and a little TeX without dollar signs; show them as plain text.
const plainMath = s => s.replaceAll("\\omega", "ω").replaceAll("\\sqrt{2}", "√2").replaceAll("\\le", "≤").replaceAll("\\", "");

function say(text, kind = "", extra = []) {
  const el = $("#status");
  if (!el) return;
  el.className = `status ${kind}`;
  el.replaceChildren(text ? h("span", {}, text) : "", ...extra);
}

async function follow(res, token, label) {
  while (res.state === "queued" || res.state === "running") {
    const cancel = h("button", { type: "button" }, "Cancel");
    const id = res.id;
    cancel.addEventListener("click", () => api(`/api/jobs/${id}/cancel`, { method: "POST", body: {} }).catch(() => {}));
    say(`${label}${res.message ? `: ${res.message}` : ""}`, "", [h("progress", { max: 1, value: res.progress, "aria-label": "Progress" }), h("span", {}, `${Math.round(res.progress * 100)} %, ${res.seconds.toFixed(0)} s`), cancel]);
    await new Promise(r => setTimeout(r, res.seconds > 5 ? 500 : 200));
    if (token !== runToken) return null;
    res = await api(`/api/jobs/${res.id}`);
  }
  return token === runToken ? res : null;
}

async function run(analysis = null) {
  const token = ++runToken;
  if (job && !["done", "failed", "cancelled"].includes(job.state)) api(`/api/jobs/${job.id}/cancel`, { method: "POST", body: {} }).catch(() => {});
  try {
    say(analysis ? "Analysing…" : "Computing…");
    const body = structuredClone(request(analysis ? { analysis: analysis.id, options: analysis.options } : {}));
    let res = await api("/api/run", { method: "POST", body });
    if (token !== runToken) return;
    job = res;
    res = await follow(res, token, analysis ? analysis.title : "Computing");
    if (!res) return;
    job = res;
    if (res.state === "failed") return say(`Could not run: ${res.error}`, "error");
    if (res.state === "cancelled") return say("Cancelled.");
    say(`${analysis ? analysis.title : "Finished"} in ${res.seconds < 10 ? res.seconds.toFixed(2) : res.seconds.toFixed(0)} s.${res.result.status && res.result.status !== "completed" ? ` The run ${res.result.status}.` : ""}`, res.result.status?.startsWith("diverged") ? "error" : "");
    if (analysis) return showAnalysis(analysis, res);
    shown = { ...res, request: body };
    show(shown);
  } catch (e) { if (token === runToken) say(e.message, "error"); }
}

function show(res) {
  const r = res.result, panels = $("#panels");
  const playing = player.playing || !player.ready;
  player.reset(r);
  clearPanels(panels);
  $("#notes").replaceChildren(...r.notes.map(n => h("p", { class: "notice" }, rich(n))));
  $("#console").replaceChildren(...(r.clock ? [transport(r)] : []));
  panels.replaceChildren(...r.panels.map((p, i) => drawPanel(p, r, player, wide(p, i, r.panels))));
  $("#metrics").replaceChildren(metrics(r.metrics));
  $("#after").replaceChildren(...after(res));
  if (!$("#analysis").hidden) { $("#analysis").hidden = true; $("#analysis").replaceChildren(); }
  if (expected) compareSaved(r);
  player.refresh();
  if (r.clock && playing && !matchMedia("(prefers-reduced-motion: reduce)").matches) player.play();
}

const HALF = new Set(["scene", "phase", "space", "movie"]);
function wide(p, i, all) {
  if (["table", "report", "states", "moving"].includes(p.type)) return true;
  const half = k => all[k] && (all[k].half || HALF.has(all[k].type) || (all[k].type === "heatmap" && all[k].equal) || (all[k].type === "line" && all[k].equal && !all[k].height));
  if (half(i)) { // pair up neighbours; a lone one gets the full width
    let run = 0; for (let k = i - 1; k >= 0 && half(k); k--) run++;
    return run % 2 === 0 && !half(i + 1);
  }
  return true;
}

function transport(r) {
  const play = h("button", { type: "button", class: "primary", "aria-label": "Play or pause" }, "Pause"), reset = h("button", { type: "button" }, "Reset");
  const seek = h("input", { type: "range", min: 0, max: r.clock.shape[0] - 1, step: 1, value: 0, "aria-label": "Position in time" });
  const time = h("span", { class: "time" }), speed = h("select", { "aria-label": "Playback speed" }, [0.25, 0.5, 1, 2, 4].map(s => h("option", { value: s, selected: s === player.speed }, `${s}×`)));
  play.addEventListener("click", () => player.toggle());
  reset.addEventListener("click", () => { player.pause(); player.seek(0); });
  seek.addEventListener("input", () => { player.pause(); player.seek(+seek.value); });
  speed.addEventListener("change", () => { player.speed = +speed.value; });
  player.onState = on => { play.textContent = on ? "Pause" : "Play"; };
  player.add((i, t) => { if (document.activeElement !== seek || player.playing) seek.value = i; time.textContent = `${t.toPrecision(4)} ${r.clock_unit}`.trim(); });
  const ruler = r.trust?.length ? drawRuler(r.trust, player) : null;
  return h("div", { class: "console" }, h("div", { class: "transport" }, play, reset, seek, time, speed), ruler);
}

function metrics(items) {
  if (!items.length) return "";
  return h("dl", { class: "metrics" }, items.map(m => h("div", {}, h("dt", {}, pretty(m.label)), h("dd", {}, m.value, prettyUnit(m.unit) ? ` ${prettyUnit(m.unit)}` : "",
    m.good === true ? h("small", { class: "ok" }, "  ✓ as expected") : m.good === false ? h("small", { class: "no" }, "  ✗ not as expected") : "", m.note ? h("small", {}, h("br"), pretty(m.note)) : ""))));
}

function after(res) {
  const out = [], bar = h("div", { class: "actions" });
  if (tool.ode) {
    const row = h("div", { class: "actions" }, h("span", { class: "lead" }, "Go further with these settings:"));
    for (const a of tool.ode.analyses) {
      const b = h("button", { type: "button", title: a.help }, a.title);
      b.addEventListener("click", () => run(a));
      row.append(b);
    }
    out.push(row);
  }
  if (!catalog.read_only && tool.lab !== "research") {
    const save = h("button", { type: "button" }, "Save experiment");
    save.addEventListener("click", () => {
      if ($(".saver")) return $(".saver").remove();
      const name = h("input", { type: "text", "aria-label": "Name", value: tool.title, maxlength: 120 }), note = h("input", { type: "text", "aria-label": "Note", placeholder: "Note (optional)", maxlength: 2000 });
      const ok = h("button", { type: "submit", class: "primary" }, "Save"), no = h("button", { type: "button" }, "Cancel");
      const form = h("form", { class: "saver" }, name, note, ok, no);
      no.addEventListener("click", () => form.remove());
      form.addEventListener("submit", async ev => {
        ev.preventDefault();
        try {
          await api("/api/experiments", { method: "POST", body: { name: name.value, note: note.value, tool: tool.id, request: res.request, summary: { status: res.result.status, metrics: res.result.metrics } } });
          form.replaceWith(h("p", { class: "notice" }, "Saved. Find it under ", h("a", { href: "#/saved" }, "Saved experiments"), "."));
        } catch (e) { say(e.message, "error"); }
      });
      bar.after(form); name.select();
    });
    bar.append(save);
  }
  if (res.result.panels.some(p => p.type !== "report")) {
    bar.append(h("span", { class: "lead" }, "Download the data:"));
    for (const f of ["csv", "json", "npz"]) bar.append(h("a", { class: "button", href: `/api/jobs/${res.id}/export?format=${f}`, download: "" }, f.toUpperCase()));
  }
  return [...out, bar];
}

function showAnalysis(a, res) {
  const box = $("#analysis"), r = res.result;
  clearPanels(box);
  box.hidden = false;
  const extra = [];
  if (a.id === "sensitivity") {
    const sel = h("select", { "aria-label": "Starting offset", style: "width:auto" }, [1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12].map(d => h("option", { value: d, selected: d === (a.options?.delta ?? 1e-6) }, d.toExponential(0))));
    sel.addEventListener("change", () => run({ ...a, options: { delta: +sel.value } }));
    extra.push(h("div", { class: "actions" }, "Starting offset:", sel));
  }
  box.replaceChildren(h("h2", {}, a.title), h("p", {}, a.help), ...extra, ...r.notes.map(n => h("p", { class: "notice" }, n)), h("div", { class: "panels" }, r.panels.map(p => drawPanel(p, r, null, true))), metrics(r.metrics));
  box.scrollIntoView({ block: "start", behavior: "smooth" });
}

function compareSaved(r) {
  const skip = m => ["s", "ms"].includes(m.unit) || /time|ratio|\(s\)/i.test(m.label);
  const now = new Map(r.metrics.map(m => [m.label, m.value]));
  const old = (expected.summary?.metrics ?? []).filter(m => !skip(m));
  const off = old.filter(m => now.get(m.label) !== m.value);
  const text = !old.length ? `Opened “${expected.name}”.` : off.length ? `Opened “${expected.name}”. ${old.length - off.length} of ${old.length} saved numbers were reproduced. Different now: ${off.map(m => `${m.label} (${m.value} before, ${now.get(m.label) ?? "absent"} now)`).join("; ")}.`
    : `Opened “${expected.name}” and ran it again: all ${old.length} saved numbers were reproduced.`;
  $("#notes").prepend(h("p", { class: `notice${off.length ? " error" : ""}` }, text, expected.note ? h("span", {}, h("br"), `Note: ${expected.note}`) : ""));
}

// ---------------------------------------------------------------- other pages

function page(title, ...content) {
  tool = null; runToken++;
  player.stop(); clearPanels();
  setup.replaceChildren(); shell.classList.add("wide"); $("#settings").hidden = true;
  document.title = `${title} – SciSim`;
  markIndex(null);
  main.replaceChildren(h("div", { class: "head" }, h("h1", {}, title)), ...content);
}

const showMessage = text => page("Not found", h("p", { class: "notice" }, text));

async function showSaved() {
  page("Saved experiments", h("p", {}, "Loading…"));
  let list;
  try { list = await api("/api/experiments"); } catch (e) { return main.append(h("p", { class: "notice error" }, e.message)); }
  if (!list.length) return page("Saved experiments", h("p", { class: "notice" }, "Nothing saved yet. Run a model, then select Save experiment below the results. The settings and key numbers are stored, and opening the experiment runs it again."));
  const rows = list.map(e => {
    const del = h("button", { type: "button" }, "Delete");
    const tr = h("tr", {}, h("td", {}, h("a", { href: `#/saved/${e.id}` }, e.name), e.note ? h("div", { class: "hint" }, e.note) : ""), h("td", {}, e.title), h("td", {}, e.saved.replace("T", " ").slice(0, 16)),
      h("td", {}, (e.summary?.metrics ?? []).slice(0, 2).map(m => h("div", {}, `${m.label}: ${m.value} ${m.unit ?? ""}`))), h("td", {}, del));
    del.addEventListener("click", async () => {
      if (del.dataset.sure !== "1") { del.dataset.sure = "1"; del.textContent = "Delete for good?"; setTimeout(() => { del.dataset.sure = ""; del.textContent = "Delete"; }, 3500); return; }
      try { await api(`/api/experiments/${e.id}`, { method: "DELETE", body: {} }); tr.remove(); } catch (err) { del.textContent = err.message; }
    });
    return tr;
  });
  page("Saved experiments", h("p", {}, "Opening an experiment runs it again with the saved settings and compares the numbers."), h("div", { class: "panel scroll" }, h("table", {}, h("thead", {}, h("tr", {}, ["Name", "Model", "Saved", "Key numbers", ""].map(x => h("th", {}, x)))), h("tbody", {}, rows))));
}

async function showReports(url = null) {
  page("Reports", h("p", {}, "Loading…"));
  let list;
  try { list = await api("/api/reports"); } catch (e) { return main.append(h("p", { class: "notice error" }, e.message)); }
  const frame = h("iframe", { class: "report", title: "Report", hidden: true });
  const open = r => { frame.src = r.url; frame.hidden = false; frame.scrollIntoView({ block: "start", behavior: "smooth" }); };
  const rows = list.map(r => {
    const b = h("button", { type: "button" }, "Read");
    b.addEventListener("click", () => open(r));
    return h("tr", {}, h("td", {}, r.title), h("td", {}, r.origin === "user" ? "made here" : "supplied"), h("td", {}, r.mode ?? ""), h("td", {}, b, " ", h("a", { href: r.url, target: "_blank", rel: "noopener" }, "New tab")));
  });
  page("Reports", h("p", {}, "Each report is written from computed results. Run a study again under ", h("a", { href: "#/tool/study-a" }, "Research studies"), " to check it on this computer."),
    list.length ? h("div", { class: "panel scroll" }, h("table", {}, h("thead", {}, h("tr", {}, ["Report", "Origin", "Size", ""].map(x => h("th", {}, x)))), h("tbody", {}, rows))) : h("p", { class: "notice" }, "No reports yet. Open Research studies and run one."), h("p"), frame);
  if (url) open({ url });
}

// ---------------------------------------------------------------- start

function drawer(panel, button, on) { panel.classList.toggle("open", on); button.setAttribute("aria-expanded", String(on)); }
const closeDrawers = () => { drawer(index, $("#menu"), false); drawer(setup, $("#settings"), false); };

async function route() {
  closeDrawers();
  const [, where, id] = location.hash.split("/");
  if (where === "tool") openTool(decodeURIComponent(id ?? ""));
  else if (where === "saved" && id) {
    try { const e = await api(`/api/experiments/${id}`); openTool(e.tool, e); } catch (err) { showMessage(err.message); }
  } else if (where === "saved") showSaved();
  else if (where === "reports") showReports();
  else openTool("double-pendulum");
  window.scrollTo(0, 0);
}

$("#menu").addEventListener("click", () => { const on = !index.classList.contains("open"); closeDrawers(); drawer(index, $("#menu"), on); });
$("#settings").addEventListener("click", () => { const on = !setup.classList.contains("open"); closeDrawers(); drawer(setup, $("#settings"), on); });
main.addEventListener("click", closeDrawers);
const themeButton = $("#theme"), themeName = () => document.documentElement.dataset.theme;
const labelTheme = () => { themeButton.textContent = themeName() === "dark" ? "Light" : "Dark"; themeButton.setAttribute("aria-label", `Switch to the ${themeName() === "dark" ? "light" : "dark"} theme`); };
themeButton.addEventListener("click", () => {
  document.documentElement.dataset.theme = themeName() === "dark" ? "light" : "dark";
  try { localStorage.setItem("scisim-theme", themeName()); } catch { /* not remembered */ }
  labelTheme(); redrawTheme(); player.refresh();
});
labelTheme();
document.addEventListener("keydown", e => {
  if (e.key === " " && player.ready && !/^(INPUT|SELECT|TEXTAREA|BUTTON|A|SUMMARY)$/.test(document.activeElement?.tagName ?? "")) { e.preventDefault(); player.toggle(); }
  if (e.key === "Escape") closeDrawers();
});

try {
  catalog = await api("/api/catalog");
  for (const lab of catalog.labs) for (const t of lab.tools) { if (t.ode) t.ode.original = structuredClone(t.ode.states); tools.set(t.id, t); }
  buildIndex();
  addEventListener("hashchange", route);
  await route();
} catch (e) { main.replaceChildren(h("p", { class: "notice error" }, e.message)); }
