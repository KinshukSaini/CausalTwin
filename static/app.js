// CausalTwin dashboard: plain JS + SVG/canvas, no external dependencies (works offline).
const $ = (s) => document.querySelector(s);
const api = async (path, body) => {
  const r = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(await r.text());
  return r.json();
};

const COLORS = { control: "#22d3ee", sensor: "#a78bfa", environment: "#f59e0b", outcome: "#f43f5e", custom: "#f472b6" };
// Free spots in the graph for user-installed sensors (Custom Lab), in install order.
const SLOTS = [[110, 395], [500, 48], [410, 372], [115, 505]];
const POS = {
  load: [95, 180], spindle_speed: [300, 95], feed_rate: [300, 290], coolant_flow: [300, 470],
  motor_current: [490, 200], ambient_temp: [500, 490], bearing_temp: [655, 360], vibration: [700, 130],
  acoustic: [905, 70], failure: [895, 285], fan_speed: [880, 480],
};
// Rough normal operating points, used only to make abnormal nodes glow.
const NORMAL = {
  ambient_temp: [24, 3], load: [70, 15], spindle_speed: [3250, 400], feed_rate: [410, 45], coolant_flow: [40, 4],
  motor_current: [26, 2.5], bearing_temp: [64, 5], vibration: [4, 1.2], fan_speed: [28, 12], acoustic: [67, 4],
};
const SHORT = {
  ambient_temp: ["Ambient", "Temp"], load: ["Job", "Load"], spindle_speed: ["Spindle", "Speed"], feed_rate: ["Feed", "Rate"],
  coolant_flow: ["Coolant", "Flow"], motor_current: ["Motor", "Current"], bearing_temp: ["Bearing", "Temp"],
  vibration: ["Vibration"], fan_speed: ["Cabinet", "Fan"], acoustic: ["Acoustic"], failure: ["FAILURE"],
};

const S = { meta: null, state: null, graph: null, rec: null, cvc: null, view: "causal", changes: {}, hover: null };

const fmtPct = (x, d = 0) => (x == null || isNaN(x) ? "--" : (x * 100).toFixed(d) + "%");
const fmtDelta = (d) => (d > 0 ? "+" : "−") + Math.abs(d * 100).toFixed(0) + "%";
const fmtVal = (v) => (Math.abs(v) >= 1000 ? v.toFixed(0) : Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(1));
const clock = (t) => { const d = Math.floor(t / 1440), h = Math.floor((t % 1440) / 60), m = t % 60; return `D${d} ${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}`; };
const label = (v) => S.meta.meta[v].label;
const unit = (v) => S.meta.meta[v].unit;
const kind = (v) => S.meta.meta[v].kind;

// ---------------------------------------------------------------- canvas helpers
function ctx2d(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight || +canvas.getAttribute("height");
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  }
  const c = canvas.getContext("2d");
  c.setTransform(dpr, 0, 0, dpr, 0, 0);
  c.clearRect(0, 0, w, h);
  return [c, w, h];
}
function spark(canvas, data, color) {
  const [c, w, h] = ctx2d(canvas);
  if (!data.length) return;
  let lo = Math.min(...data), hi = Math.max(...data);
  if (hi - lo < 1e-9) { hi += 1; lo -= 1; }
  c.beginPath();
  data.forEach((v, i) => { const x = (i / (data.length - 1)) * w, y = h - 2 - ((v - lo) / (hi - lo)) * (h - 4); i ? c.lineTo(x, y) : c.moveTo(x, y); });
  c.strokeStyle = color; c.lineWidth = 1.3; c.stroke();
  c.lineTo(w, h); c.lineTo(0, h); c.closePath();
  const g = c.createLinearGradient(0, 0, 0, h); g.addColorStop(0, color + "40"); g.addColorStop(1, color + "00");
  c.fillStyle = g; c.fill();
}
function lineChart(canvas, series, opts = {}) {
  const [c, w, h] = ctx2d(canvas);
  const pad = { l: 38, r: 10, t: 14, b: 20 };
  const all = series.flatMap((s) => [...s.y, ...(s.lo || []), ...(s.hi || [])]);
  let lo = opts.min ?? Math.min(...all), hi = opts.max ?? Math.max(...all);
  if (opts.minSpan && hi - lo < opts.minSpan) { const m = (hi + lo) / 2; lo = m - opts.minSpan / 2; hi = m + opts.minSpan / 2; }
  if (hi - lo < 1e-9) { hi += 1; lo -= 1; }
  const n = series[0].y.length;
  const X = (i) => pad.l + (i / Math.max(1, n - 1)) * (w - pad.l - pad.r);
  const Y = (v) => pad.t + (1 - (v - lo) / (hi - lo)) * (h - pad.t - pad.b);
  c.font = "10.5px Consolas, monospace"; c.fillStyle = "#5b6782"; c.strokeStyle = "rgba(255,255,255,.06)"; c.lineWidth = 1;
  const ticks = h < 100 ? 1 : 4;
  for (let k = 0; k <= ticks; k++) {
    const v = lo + ((hi - lo) * k) / ticks, y = Y(v);
    c.beginPath(); c.moveTo(pad.l, y); c.lineTo(w - pad.r, y); c.stroke();
    c.fillText(opts.pct ? (v * 100).toFixed(0) + "%" : v.toFixed(opts.dec ?? 0), 2, y + 3);
  }
  if (opts.xlabel) c.fillText(opts.xlabel, w - pad.r - c.measureText(opts.xlabel).width, h - 4);
  if (opts.title) { c.fillStyle = "#8a97b3"; c.fillText(opts.title, pad.l + 4, pad.t + 2); }
  for (const s of series) {
    if (s.lo && s.hi) {
      c.beginPath();
      s.hi.forEach((v, i) => (i ? c.lineTo(X(i), Y(v)) : c.moveTo(X(i), Y(v))));
      for (let i = n - 1; i >= 0; i--) c.lineTo(X(i), Y(s.lo[i]));
      c.closePath(); c.fillStyle = s.color + "22"; c.fill();
    }
    c.beginPath();
    s.y.forEach((v, i) => (i ? c.lineTo(X(i), Y(v)) : c.moveTo(X(i), Y(v))));
    c.strokeStyle = s.color; c.lineWidth = s.width || 2; c.setLineDash(s.dash || []); c.shadowColor = s.color; c.shadowBlur = 8;
    c.stroke(); c.shadowBlur = 0; c.setLineDash([]);
  }
  if (opts.threshold != null) {
    const y = Y(opts.threshold); c.strokeStyle = "rgba(251,191,36,.5)"; c.setLineDash([4, 4]);
    c.beginPath(); c.moveTo(pad.l, y); c.lineTo(w - pad.r, y); c.stroke(); c.setLineDash([]);
    c.fillStyle = "#fbbf24"; c.fillText("target " + (opts.threshold * 100).toFixed(0) + "%", w - pad.r - 64, y - 4);
  }
}

// ---------------------------------------------------------------- header + controls
function buildStatic() {
  const fb = $("#faultBtns");
  for (const [k, name] of Object.entries(S.meta.faults)) {
    const b = document.createElement("button");
    b.className = "fault-btn"; b.dataset.fault = k; b.textContent = name;
    b.onclick = () => api("/api/fault", { name: k, on: !b.classList.contains("on") }).then(poll);
    fb.appendChild(b);
  }
  $("#resetBtn").onclick = () => api("/api/reset", {}).then(() => { resetSliders(); poll(); });
  document.querySelectorAll(".pill.speed button").forEach((b) => (b.onclick = () => {
    api("/api/speed", { speed: +b.dataset.speed });
    document.querySelectorAll(".pill.speed button").forEach((x) => x.classList.toggle("on", x === b));
  }));
  document.querySelectorAll("#graphTabs button").forEach((b) => (b.onclick = () => {
    S.view = b.dataset.view;
    document.querySelectorAll("#graphTabs button").forEach((x) => x.classList.toggle("on", x === b));
    renderGraph(); renderMetrics();
  }));
  $("#wiApply").onclick = () => {
    const ch = Object.fromEntries(Object.entries(S.changes).filter(([, d]) => Math.abs(d) > 1e-9));
    if (Object.keys(ch).length) api("/api/intervene", { changes: ch }).then(() => { resetSliders(); poll(); });
  };
  $("#wiRelease").onclick = () => api("/api/release", {}).then(poll);
  wireLab();
}
// Everything that depends on which variables and controls exist (rebuilt when the Custom Lab changes them).
function applyMeta(meta) {
  S.meta = meta;
  S.labVersion = null;
  meta.vars.forEach((v) => {
    const c = meta.custom.findIndex((x) => x.id === v);
    if (c >= 0) {
      POS[v] = SLOTS[c % SLOTS.length];
      const words = meta.meta[v].label.split(/\s+/);
      SHORT[v] = words.length > 1 ? [words[0], words.slice(1).join(" ")] : [words[0]];
      NORMAL[v] = meta.meta[v].ref;
    }
  });
  S.changes = {};
  for (const v of Object.keys(meta.controls)) S.changes[v] = 0;
  const sens = $("#sensors");
  sens.innerHTML = "";
  for (const v of S.meta.vars) {
    if (v === S.meta.outcome) continue;
    const d = document.createElement("div");
    d.className = "sensor"; d.id = "s-" + v;
    d.innerHTML = `<div class="k"><span>${label(v)}</span><span class="tag ${kind(v)}">${kind(v) === "environment" ? "env" : kind(v) === "custom" ? "lab" : kind(v)}</span></div>
      <div class="v"><span>--</span><small>${unit(v)}</small></div><canvas height="22"></canvas>`;
    sens.appendChild(d);
  }

  const sl = $("#sliders");
  sl.innerHTML = "";
  for (const [v, c] of Object.entries(S.meta.controls)) {
    const d = document.createElement("div");
    d.className = "slider";
    d.innerHTML = `<div class="lab"><span>${label(v)}</span><b class="zero" id="d-${v}">0%</b></div>
      <input type="range" id="r-${v}" min="${Math.round(c.lo * 100)}" max="${Math.round(c.hi * 100)}" step="1" value="0">
      <div class="now" id="n-${v}">--</div>`;
    sl.appendChild(d);
    d.querySelector("input").oninput = (e) => { S.changes[v] = +e.target.value / 100; updateSliderLabels(); scheduleWhatIf(); };
  }
  S.graph = null; S.rec = null; S.lastGoodRec = null;
  renderLab();
  scheduleWhatIf();
}
function resetSliders() {
  for (const v of Object.keys(S.meta.controls)) { S.changes[v] = 0; $("#r-" + v).value = 0; }
  updateSliderLabels(); scheduleWhatIf();
}
function updateSliderLabels() {
  const cur = S.state?.current || {};
  let any = false;
  for (const v of Object.keys(S.meta.controls)) {
    const d = S.changes[v] || 0; any ||= Math.abs(d) > 1e-9;
    const el = $("#d-" + v); el.textContent = d ? fmtDelta(d) : "0%"; el.classList.toggle("zero", !d);
    if (cur[v] != null) $("#n-" + v).textContent = `now ${fmtVal(cur[v])} ${unit(v)}` + (d ? ` → ${fmtVal(cur[v] * (1 + d))}` : "");
  }
  $("#wiApply").disabled = !any;
}

// ---------------------------------------------------------------- live state
function renderState() {
  const st = S.state;
  $("#clock").textContent = clock(st.t);
  $("#gver").textContent = "v" + st.graph_version;
  $("#gnext").textContent = st.next_discovery_in + " min";
  document.querySelectorAll(".fault-btn").forEach((b) => b.classList.toggle("on", !!st.faults[b.dataset.fault]));

  const r = st.risk?.smooth ?? 0;
  $("#riskNum").textContent = (r * 100).toFixed(0);
  $("#gArc").style.strokeDashoffset = 283 * (1 - Math.min(1, r));
  $("#riskCI").textContent = st.risk ? `80% band ${fmtPct(st.risk.lo)} – ${fmtPct(st.risk.hi)}` : "";
  $(".risk-panel").classList.toggle("alert", r > 0.3);
  const hist = st.risk_history.map((x) => x[1]);
  if (hist.length > 1) lineChart($("#riskHist"), [{ y: hist, color: r > 0.3 ? "#f43f5e" : "#22d3ee", width: 1.6 }], { min: 0, max: 1, pct: true, title: "risk history" });

  for (const v of S.meta.vars) {
    if (v === S.meta.outcome) continue;
    const el = $("#s-" + v);
    if (!el || st.current[v] == null) continue; // state from before a Custom Lab change
    el.querySelector(".v span").textContent = fmtVal(st.current[v]);
    el.classList.toggle("held", v in st.overrides);
    spark(el.querySelector("canvas"), st.series[v].slice(-120), COLORS[kind(v)]);
  }
  updateSliderLabels();

  const log = $("#log");
  log.innerHTML = st.events.map((e) => `<div class="ev ${e.type}"><span class="t">${clock(e.t)}</span>${e.text}</div>`).reverse().join("");
  const c = st.calibration;
  $("#calib").textContent = c && c.n ? `live calibration: predicted ${fmtPct(c.predicted)} vs observed ${fmtPct(c.observed)} over ${c.n} forecasts` : "calibrating…";
  updateNodes();
}

// ---------------------------------------------------------------- causal graph
const NS = "http://www.w3.org/2000/svg";
const el = (tag, attrs = {}, parent) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
};
const R = (v) => (v === "failure" ? 44 : 36);
function curve(a, b, bend = 0.12) {
  const [x1, y1] = POS[a], [x2, y2] = POS[b];
  const dx = x2 - x1, dy = y2 - y1, len = Math.hypot(dx, dy);
  const ux = dx / len, uy = dy / len;
  const sx = x1 + ux * R(a), sy = y1 + uy * R(a), ex = x2 - ux * (R(b) + 6), ey = y2 - uy * (R(b) + 6);
  const mx = (sx + ex) / 2 - uy * len * bend, my = (sy + ey) / 2 + ux * len * bend;
  return { d: `M${sx},${sy} Q${mx},${my} ${ex},${ey}`, mid: [(sx + 2 * mx + ex) / 4, (sy + 2 * my + ey) / 4] };
}
function bestPathEdges() {
  const st = S.state, rec = S.rec;
  const set = new Set();
  if (!rec || !rec.best || !st || (st.risk?.smooth ?? 0) < 0.05) return set;
  const opt = rec.options.find((o) => o.var === rec.best.var);
  const p = opt?.paths?.[0];
  if (p) for (let k = 0; k < p.length - 1; k++) set.add(p[k] + ">" + p[k + 1]);
  return set;
}
function renderGraph() {
  const svg = $("#graph");
  svg.innerHTML = "";
  const defs = el("defs", {}, svg);
  for (const [id, col] of [["pos", "#fb7185"], ["neg", "#22d3ee"], ["gold", "#fbbf24"], ["ok", "#34d399"], ["bad", "#f43f5e"], ["miss", "#f59e0b"]]) {
    const m = el("marker", { id: "m-" + id, viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto-start-reverse" }, defs);
    el("path", { d: "M0,0 L10,5 L0,10 z", fill: col }, m);
  }
  const glow = el("filter", { id: "glow", x: "-50%", y: "-50%", width: "200%", height: "200%" }, defs);
  el("feGaussianBlur", { stdDeviation: 6 }, glow);
  const gEdges = el("g", {}, svg), gNodes = el("g", {}, svg), gBadges = el("g", {}, svg);
  const g = S.graph;
  if (!g) return;
  const path = bestPathEdges();
  const legend = $("#graphLegend");

  if (S.view === "corr") {
    for (const e of g.corr_edges) {
      const [x1, y1] = POS[e.source], [x2, y2] = POS[e.target];
      el("line", { x1, y1, x2, y2, stroke: "#a78bfa", "stroke-width": 1 + Math.abs(e.r) * 4, opacity: 0.15 + Math.abs(e.r) * 0.6 }, gEdges);
    }
    legend.innerHTML = `<span><i style="background:#a78bfa"></i>|correlation| ≥ 0.3 (no direction, no causality)</span>`;
  } else {
    const truth = S.view === "truth";
    const found = new Set(g.edges.map((e) => e.source + ">" + e.target));
    for (const e of g.edges) {
      const key = e.source + ">" + e.target;
      const { d, mid } = curve(e.source, e.target);
      let col = e.sign > 0 ? "#fb7185" : "#22d3ee", mk = e.sign > 0 ? "pos" : "neg";
      if (truth) { col = e.true ? "#34d399" : "#f43f5e"; mk = e.true ? "ok" : "bad"; }
      const onPath = !truth && path.has(key);
      if (onPath) { col = "#fbbf24"; mk = "gold"; }
      const w = Math.min(8, 1.5 + e.strength * 20);
      const op = 0.35 + 0.65 * e.confidence;
      el("path", { d, class: "edge-base" + (onPath ? " path" : ""), stroke: col, "stroke-width": w + 3 }, gEdges);
      const p = el("path", { d, class: "edge flow" + (onPath ? " path" : ""), stroke: col, "stroke-width": w, opacity: op, "marker-end": `url(#m-${mk})`, "data-k": key }, gEdges);
      p.style.animationDuration = Math.max(0.6, 2.6 - e.strength * 6) + "s";
      const hit = el("path", { d, class: "edge-hit" }, gEdges);
      hit.onmousemove = (ev) => showTip(ev, edgeTip(e));
      hit.onmouseleave = hideTip;
      if (g.added && g.added.some(([a, b]) => a === e.source && b === e.target) && g.version > 1) {
        const t = el("text", { x: mid[0], y: mid[1] - 8, class: "badge-new", "text-anchor": "middle" }, gBadges); t.textContent = "NEW";
      }
    }
    if (truth) {
      for (const [a, b] of S.meta.true_edges) {
        if (found.has(a + ">" + b)) continue;
        const { d } = curve(a, b);
        el("path", { d, class: "edge", stroke: "#f59e0b", "stroke-width": 2, "stroke-dasharray": "6 6", "marker-end": "url(#m-miss)" }, gEdges);
      }
      legend.innerHTML = `<span><i style="background:#34d399"></i>correct link</span><span><i style="background:#f43f5e"></i>spurious link</span><span><i style="background:#f59e0b"></i>missed link</span>`;
    } else {
      legend.innerHTML = `<span><i style="background:#fb7185"></i>increases</span><span><i style="background:#22d3ee"></i>decreases</span><span><i style="background:#fbbf24"></i>recommended causal path</span><span>width = effect strength · opacity = bootstrap confidence</span>`;
    }
  }

  for (const v of S.meta.vars) {
    const [x, y] = POS[v];
    const gn = el("g", { class: "node" + (v === "failure" ? " failure" : ""), id: "gn-" + v, transform: `translate(${x},${y})` }, gNodes);
    const col = COLORS[kind(v)];
    el("circle", { r: R(v) + 8, class: "halo", fill: col, opacity: 0.0, filter: "url(#glow)" }, gn);
    el("circle", { r: R(v), class: "core", fill: "#0b1222", stroke: col }, gn);
    const lines = SHORT[v];
    lines.forEach((ln, i) => { const t = el("text", { y: (i - (lines.length - 1) / 2) * 16 - 2 }, gn); t.textContent = ln; });
    const tv = el("text", { y: R(v) + 18, class: "val" }, gn); tv.textContent = "";
    gn.onmouseenter = () => focusNode(v);
    gn.onmouseleave = () => focusNode(null);
    gn.onmousemove = (ev) => showTip(ev, nodeTip(v));
    gn.addEventListener("mouseleave", hideTip);
    if (path.size && [...path].some((k) => k.split(">").includes(v))) gn.classList.add("path");
  }
  updateNodes();
}
function updateNodes() {
  const st = S.state;
  if (!st || !S.graph) return;
  for (const v of S.meta.vars) {
    const gn = document.getElementById("gn-" + v);
    if (!gn) continue;
    if (v !== "failure" && st.current[v] == null) continue; // state from before a Custom Lab change
    const halo = gn.querySelector(".halo"), val = gn.querySelector(".val");
    let a;
    if (v === "failure") { a = st.risk?.smooth ?? 0; val.textContent = fmtPct(a) + " risk"; }
    else {
      const [c, s] = NORMAL[v]; a = Math.min(1, Math.max(0, Math.abs(st.current[v] - c) / s - 1) / 2.5);
      val.textContent = fmtVal(st.current[v]) + " " + unit(v);
    }
    halo.setAttribute("opacity", (0.08 + 0.75 * a).toFixed(2));
    halo.setAttribute("r", R(v) + 6 + 14 * a);
  }
}
function focusNode(v) {
  const edges = document.querySelectorAll("#graph .edge, #graph .edge-base");
  if (!v) { edges.forEach((e) => e.classList.remove("dim")); document.querySelectorAll("#graph .node").forEach((n) => n.classList.remove("dim")); return; }
  const keep = new Set([v]);
  document.querySelectorAll("#graph .edge").forEach((e) => {
    const k = e.dataset.k; if (!k) return;
    const [a, b] = k.split(">");
    if (a === v || b === v) { keep.add(a); keep.add(b); }
  });
  document.querySelectorAll("#graph .edge").forEach((e) => {
    const k = e.dataset.k; if (!k) return;
    const [a, b] = k.split(">");
    e.classList.toggle("dim", !(a === v || b === v));
    e.previousSibling?.classList.toggle("dim", !(a === v || b === v));
  });
  document.querySelectorAll("#graph .node").forEach((n) => n.classList.toggle("dim", !keep.has(n.id.slice(3))));
}
function edgeTip(e) {
  return `<b>${label(e.source)} → ${label(e.target)}</b>
    <div class="row"><span>effect</span><span>${e.sign > 0 ? "increases" : "decreases"}</span></div>
    <div class="row"><span>strength (partial r)</span><span>${e.strength.toFixed(3)}</span></div>
    <div class="row"><span>lag</span><span>${e.lag} min</span></div>
    <div class="row"><span>p-value</span><span>${e.pval.toExponential(1)}</span></div>
    <div class="row"><span>bootstrap confidence</span><span>${fmtPct(e.confidence)}</span></div>
    <div class="row"><span>ground truth</span><span style="color:${e.true ? "#34d399" : "#f43f5e"}">${e.true ? "real ✓" : "spurious ✗"}</span></div>`;
}
function nodeTip(v) {
  const g = S.graph;
  const causes = g.edges.filter((e) => e.target === v).map((e) => label(e.source));
  const effects = g.edges.filter((e) => e.source === v).map((e) => label(e.target));
  const fit = g.fit[v];
  return `<b>${label(v)}</b> <span style="color:#7d8aa6">· ${kind(v)}</span>
    <div class="row"><span>causes</span><span>${causes.join(", ") || "exogenous"}</span></div>
    <div class="row"><span>affects</span><span>${effects.join(", ") || "none"}</span></div>
    ${fit != null ? `<div class="row"><span>mechanism fit R²</span><span>${fit.toFixed(3)}</span></div>` : ""}`;
}
function showTip(ev, html) {
  const tip = $("#tip"), box = $(".graph-box").getBoundingClientRect();
  tip.innerHTML = html; tip.style.opacity = 1;
  let x = ev.clientX - box.left + 14, y = ev.clientY - box.top + 14;
  if (x + 240 > box.width) x -= 260;
  tip.style.left = x + "px"; tip.style.top = y + "px";
}
function hideTip() { $("#tip").style.opacity = 0; }

function renderMetrics() {
  const g = S.graph; if (!g) return;
  const c = g.scores.causal, k = g.scores.correlation;
  $("#metrics").innerHTML = `
    <div class="metric good"><div class="k">Causal precision</div><div class="v">${fmtPct(c.precision)} <small>${c.tp}/${c.tp + c.fp} links real</small></div></div>
    <div class="metric good"><div class="k">Causal recall</div><div class="v">${fmtPct(c.recall)} <small>${c.tp}/${c.tp + c.fn} true links found</small></div></div>
    <div class="metric bad"><div class="k">Correlation baseline</div><div class="v">${fmtPct(k.precision)} <small>precision · ${k.fp} spurious of ${k.tp + k.fp}</small></div></div>
    <div class="metric"><div class="k">Re-learned</div><div class="v">${g.elapsed.toFixed(1)}s <small>on last ${g.window} min · v${g.version}</small></div></div>`;
}

// ---------------------------------------------------------------- recommendation
function renderRec() {
  const st = S.state;
  let rec = S.rec;
  if (!rec || !st || S.recHover) return;
  // Hysteresis: alert turns on above 15% risk and only off below 4%, so the advice does not flicker.
  const r = st.risk?.smooth ?? 0;
  if (r > 0.15) S.alert = true; else if (r < 0.04) S.alert = false;
  if (rec.best && rec.baseline >= 0.05) S.lastGoodRec = rec;
  let stale = false;
  if (S.alert && (!rec.best || rec.baseline < 0.05) && S.lastGoodRec) { rec = S.lastGoodRec; stale = true; }
  S.shownRec = rec;
  const hero = $("#recHero");
  const held = Object.keys(st.overrides);
  const heldTxt = held.length ? `<div class="applied">⚡ Active intervention: ${held.map((v) => `${label(v)} ${fmtDelta(st.overrides[v] - 1)}`).join(", ")}</div>` : "";
  const best = rec.best;
  if (rec.baseline < 0.05 || !best) {
    hero.className = "rec-hero idle";
    const faultOn = Object.values(st.faults).some(Boolean);
    hero.innerHTML = rec.baseline < 0.05
      ? (held.length
        ? `<div class="eyebrow">Status</div><div class="healthy">✓ Failure averted</div>
           <div class="why" style="margin-top:6px">${faultOn ? "The fault is still present, but the" : "The"} intervention holds the 30-min failure risk at ${fmtPct(rec.baseline)}. Release it in the what-if panel once the root cause is repaired.</div>${heldTxt}`
        : `<div class="eyebrow">Status</div><div class="healthy">✓ System healthy</div>
           <div class="why" style="margin-top:6px">Predicted 30-min failure risk ${fmtPct(rec.baseline)}. ${faultOn ? "A fault is active; CausalTwin is watching the risk build." : "Inject a fault above to watch CausalTwin find the cause and the smallest fix."}</div>`)
      : `<div class="eyebrow">Status</div><div class="action">No single control can prevent this</div><div class="why">See the combined intervention below.</div>${heldTxt}`;
  } else {
    hero.className = "rec-hero" + (rec.baseline > 0.3 ? " urgent" : "");
    const opt = rec.options.find((o) => o.var === best.var);
    hero.innerHTML = `
      <div class="eyebrow">Recommended · smallest effective intervention${stale ? ` · from ${st.t - rec.t} min ago, risk easing` : ""}</div>
      <div class="action"><span class="delta">${fmtDelta(best.delta)}</span> ${label(best.var)}</div>
      <div class="vals">${fmtVal(best.from_value)} → ${fmtVal(best.to_value)} ${unit(best.var)}</div>
      <div class="risk-flow"><span class="from">${fmtPct(best.risk_before)}</span><span class="arrow"></span><span class="to">${fmtPct(best.risk_after)}</span></div>
      <div class="why">${opt?.why || ""} ${best.reaches_target ? "" : "<br><b>Best single change available; it does not reach the 10% target.</b>"}</div>
      <div style="display:flex;gap:8px"><button class="primary" id="applyBest">Apply intervention</button><button class="ghost" id="previewBest">Preview in what-if</button></div>
      ${heldTxt}`;
  }

  const maxRed = Math.max(0.01, ...rec.options.map((o) => o.reduction));
  let html = rec.options.map((o) => {
    const decoy = o.negligible && (!o.paths || !o.paths.length);
    const isBest = best && o.var === best.var && rec.baseline >= 0.05;
    const eff = o.negligible ? "no meaningful effect" : `${fmtDelta(o.delta)} → risk ${fmtPct(o.risk_after)}`;
    return `<div class="opt ${o.negligible ? "neg" : ""}">
      <div class="top"><span class="name">${label(o.var)}${isBest ? '<span class="chip best">best</span>' : ""}${decoy ? '<span class="chip decoy">correlated, not causal</span>' : ""}</span><span class="eff">${eff}</span></div>
      <div class="bar"><i style="width:${Math.max(0, (o.reduction / maxRed) * 100)}%"></i></div>
      <div class="why">${o.why || ""}</div></div>`;
  }).join("");
  if (rec.combo) {
    const c = rec.combo;
    html = `<div class="combo">🧩 <b>Combined intervention:</b> ${c.changes.map((x) => `${fmtDelta(x.delta)} ${label(x.var)}`).join(" + ")} → risk ${fmtPct(c.risk_before)} → <b>${fmtPct(c.risk_after)}</b>
      <div style="margin-top:6px"><button class="primary small" id="applyCombo">Apply both</button></div></div>` + html;
  }
  $("#recList").innerHTML = rec.baseline < 0.05 ? `<div class="opt"><div class="why">Intervention options appear when the risk rises. Hover the graph to explore the learned mechanisms.</div></div>` : html;
}
// Clicks are delegated and the panel does not re-render while the pointer is over it,
// so a refresh can never swallow a click.
function wireRecPanel() {
  const panel = $(".rec-panel");
  panel.addEventListener("mouseenter", () => (S.recHover = true));
  panel.addEventListener("mouseleave", () => { S.recHover = false; renderRec(); });
  panel.addEventListener("click", (ev) => {
    const id = ev.target.closest("button")?.id, rec = S.shownRec;
    if (!rec) return;
    if (id === "applyBest" && rec.best) {
      api("/api/intervene", { changes: { [rec.best.var]: rec.best.delta } }).then(() => { S.recHover = false; poll(); pollRec(); });
    } else if (id === "applyCombo" && rec.combo) {
      api("/api/intervene", { changes: Object.fromEntries(rec.combo.changes.map((x) => [x.var, x.delta])) }).then(() => { S.recHover = false; poll(); pollRec(); });
    } else if (id === "previewBest" && rec.best) {
      resetSliders(); S.changes[rec.best.var] = rec.best.delta; $("#r-" + rec.best.var).value = Math.round(rec.best.delta * 100);
      updateSliderLabels(); scheduleWhatIf(); $(".whatif-panel").scrollIntoView({ behavior: "smooth", block: "center" });
    }
  });
}

function reachesOutcome(v) {
  // Directed path v -> ... -> failure through confident learned edges?
  const adj = {};
  for (const e of S.graph?.edges || []) if (e.confidence >= 0.5) (adj[e.source] ||= []).push(e.target);
  const seen = new Set([v]), stack = [v];
  while (stack.length) {
    const x = stack.pop();
    if (x === S.meta.outcome) return true;
    for (const y of adj[x] || []) if (!seen.has(y)) { seen.add(y); stack.push(y); }
  }
  return false;
}
function renderCvc() {
  const rows = S.cvc; if (!rows) return;
  const base = rows[0]?.baseline ?? 0;
  const maxE = Math.max(0.02, ...rows.map((r) => r.effect));
  const quiet = base < 0.05;
  $("#cvc").innerHTML = (quiet ? `<div class="why" style="color:#7d8aa6;font-size:12px;margin-bottom:6px">Risk is low right now, so every causal effect is near zero. Inject a fault to compare.</div>` : "") +
    rows.map((r) => {
      const decoy = Math.abs(r.corr) > 0.3 && !reachesOutcome(r.var);
      return `<div class="cvc-row ${decoy ? "decoy" : ""}"><div class="n">${label(r.var)}<small>${decoy ? "correlated, not causal" : kind(r.var)}</small></div>
        <div class="cvc-bars">
          <div class="cvc-bar c"><i style="width:${Math.abs(r.corr) * 100}%"></i><span>${Math.abs(r.corr).toFixed(2)}</span></div>
          <div class="cvc-bar e"><i style="width:${Math.max(0, r.effect / maxE) * 100}%"></i><span>${(r.effect * 100).toFixed(1)} pp</span></div>
        </div></div>`;
    }).join("");
}

// ---------------------------------------------------------------- what-if
let wiTimer = null, wiBusy = false;
function scheduleWhatIf() { clearTimeout(wiTimer); wiTimer = setTimeout(runWhatIf, 120); }
async function runWhatIf() {
  if (wiBusy) { scheduleWhatIf(); return; }
  wiBusy = true;
  try {
    const ch = Object.fromEntries(Object.entries(S.changes).filter(([, d]) => Math.abs(d) > 1e-9));
    const r = await api("/api/whatif", { changes: ch });
    const any = Object.keys(ch).length > 0;
    $("#wiBase").textContent = fmtPct(r.baseline.risk);
    $("#wiAlt").textContent = any ? fmtPct(r.intervened.risk) : "--";
    const series = [{ y: r.baseline.curve, lo: r.baseline.curve_lo, hi: r.baseline.curve_hi, color: "#f43f5e" }];
    if (any) series.push({ y: r.intervened.curve, lo: r.intervened.curve_lo, hi: r.intervened.curve_hi, color: "#22d3ee" });
    lineChart($("#wiRisk"), series, { min: 0, max: 1, pct: true, threshold: 0.1, title: "cumulative failure probability", xlabel: "minutes ahead → 30" });
    const ts = [{ y: r.trajectories.baseline.bearing_temp, color: "#f43f5e", width: 1.6, dash: [5, 4] }];
    if (any) ts.push({ y: r.trajectories.intervened.bearing_temp, color: "#22d3ee", width: 1.6 });
    lineChart($("#wiTemp"), ts, { title: "bearing temperature °C (expected path)", dec: 1, minSpan: 6 });
  } catch (e) { console.error(e); }
  wiBusy = false;
}

// ---------------------------------------------------------------- Custom Lab
const PRESETS = {
  humidity: { label: "Humidity", unit: "%", mean: 45, sd: 8, causes: [["ambient_temp", 0.8]], effects: [["bearing_temp", 0.5]] },
  oil: { label: "Oil Pressure", unit: "bar", mean: 3, sd: 0.4, causes: [["spindle_speed", -0.6]], effects: [["failure", -0.6]] },
  dust: { label: "Dust Level", unit: "µg/m³", mean: 30, sd: 6, causes: [["vibration", 0.7]], effects: [] },
};
function varOptions(includeOutcome, selected) {
  return S.meta.vars.filter((v) => includeOutcome || v !== S.meta.outcome)
    .map((v) => `<option value="${v}" ${v === selected ? "selected" : ""}>${label(v)}</option>`).join("");
}
function addLinkRow(box, isEffect, v, k = 0.5) {
  const row = document.createElement("div");
  row.className = "link-row";
  row.innerHTML = `<select>${varOptions(isEffect, v || (isEffect ? "bearing_temp" : "ambient_temp"))}</select>
    <input type="range" min="-1" max="1" step="0.1" value="${k}"><b></b><button class="x" title="remove">✕</button>`;
  const rng = row.querySelector("input"), out = row.querySelector("b");
  const show = () => { const x = +rng.value; out.textContent = (x > 0 ? "+" : "") + x.toFixed(1); out.className = x > 0 ? "pos" : x < 0 ? "neg" : ""; };
  rng.oninput = show; show();
  row.querySelector(".x").onclick = () => { row.remove(); emptyHints(); };
  box.appendChild(row); emptyHints();
}
function emptyHints() {
  for (const [id, txt] of [["#labCauses", "none: it varies on its own"], ["#labEffects", "none: it affects nothing (a pure symptom)"]]) {
    const box = $(id), hint = box.querySelector(".empty");
    const rows = box.querySelectorAll(".link-row").length;
    if (!rows && !hint) box.insertAdjacentHTML("beforeend", `<div class="empty">${txt}</div>`);
    if (rows && hint) hint.remove();
  }
}
function readLinks(id) {
  return [...$(id).querySelectorAll(".link-row")].map((r) => ({ var: r.querySelector("select").value, strength: +r.querySelector("input").value }))
    .filter((l) => Math.abs(l.strength) > 1e-9);
}
function loadPreset(p) {
  $("#labName").value = p.label; $("#labUnit").value = p.unit; $("#labMean").value = p.mean; $("#labSd").value = p.sd;
  $("#labCauses").innerHTML = ""; $("#labEffects").innerHTML = "";
  p.causes.forEach(([v, k]) => addLinkRow($("#labCauses"), false, v, k));
  p.effects.forEach(([v, k]) => addLinkRow($("#labEffects"), true, v, k));
  emptyHints();
}
function labMsg(id, text, cls = "") { const m = $(id); m.textContent = text; m.className = "lab-msg " + cls; }
async function labCall(path, body, method = "POST") {
  const r = await fetch(path, { method, headers: { "Content-Type": "application/json" }, body: body ? JSON.stringify(body) : undefined });
  const j = await r.json();
  if (!r.ok) throw new Error(typeof j.detail === "string" ? j.detail : (j.detail?.[0]?.msg || "Request failed"));
  return j;
}
async function labRebuild(promise, msgId, okText) {
  $(".lab-panel").classList.add("busy");
  labMsg(msgId, "Replaying history and re-learning the causal graph…");
  try {
    applyMeta(await promise);
    await poll(); await pollRec();
    labMsg(msgId, okText, "ok");
  } catch (e) { labMsg(msgId, e.message, "err"); }
  $(".lab-panel").classList.remove("busy");
}
function wireLab() {
  document.querySelectorAll("[data-preset]").forEach((b) => (b.onclick = () => loadPreset(PRESETS[b.dataset.preset])));
  $("#addCause").onclick = () => addLinkRow($("#labCauses"), false);
  $("#addEffect").onclick = () => addLinkRow($("#labEffects"), true);
  $("#labInstall").onclick = () => {
    const body = {
      label: $("#labName").value.trim(), unit: $("#labUnit").value.trim(),
      mean: +$("#labMean").value, sd: +$("#labSd").value,
      causes: readLinks("#labCauses"), effects: readLinks("#labEffects"),
    };
    if (!body.label) return labMsg("#labMsg", "Give the sensor a name", "err");
    if (!(body.sd > 0)) return labMsg("#labMsg", "Variability must be above 0", "err");
    labRebuild(labCall("/api/custom/sensor", body), "#labMsg",
      "Installed. The AI was not told the links; check the graph (NEW badges) and 'vs Ground truth'.");
  };
  $("#labReset").onclick = () => labRebuild(labCall("/api/custom/reset", {}), "#labMsg", "Lab cleared.");
  $("#ctrlAdd").onclick = () => {
    const body = { var: $("#ctrlVar").value, lo: +$("#ctrlLo").value / 100, hi: +$("#ctrlHi").value / 100, cost: +$("#ctrlCost").value };
    labRebuild(labCall("/api/custom/control", body), "#ctrlMsg", `${label(body.var)} is now a control: see the what-if sliders and the intervention engine.`);
  };
  loadPreset(PRESETS.humidity);
}
function renderLab() {
  const m = S.meta;
  const choices = m.vars.filter((v) => v !== m.outcome && !(v in m.controls));
  $("#ctrlVar").innerHTML = choices.map((v) => `<option value="${v}">${label(v)}</option>`).join("");
  // keep the link pickers in sync with the current variable list
  document.querySelectorAll("#labCauses .link-row select, #labEffects .link-row select").forEach((sel) => {
    const isEffect = !!sel.closest("#labEffects"), cur = sel.value;
    sel.innerHTML = varOptions(isEffect, m.vars.includes(cur) ? cur : undefined);
  });
  const custom = Object.entries(m.controls).filter(([v]) => !m.builtin_controls.includes(v));
  $("#labControls").innerHTML = custom.map(([v, c]) => `<div class="ctrl-row"><span>${label(v)}<small>${(c.lo * 100).toFixed(0)}% … +${(c.hi * 100).toFixed(0)}% · cost ${c.cost}</small></span>
      <button class="ghost tiny" data-rmctrl="${v}">remove</button></div>`).join("");
  document.querySelectorAll("[data-rmctrl]").forEach((b) => (b.onclick = () =>
    labRebuild(labCall("/api/custom/control/" + b.dataset.rmctrl, null, "DELETE"), "#ctrlMsg", "Control removed.")));
  $("#labInstall").disabled = m.custom.length >= m.max_custom;
  if (m.custom.length >= m.max_custom) labMsg("#labMsg", `Maximum of ${m.max_custom} lab sensors installed`);
  renderLabStatus();
}
function renderLabStatus() {
  const m = S.meta, g = S.graph;
  if (!m) return;
  const box = $("#labSensors");
  if (!m.custom.length) { box.innerHTML = `<div class="empty">No lab sensors yet. Pick a preset or design your own, then install it.</div>`; return; }
  const found = new Map((g?.edges || []).map((e) => [e.source + ">" + e.target, e]));
  const html = m.custom.map((c) => {
    const links = [...c.causes.map((l) => [l.var, c.id, l.strength]), ...c.effects.map((l) => [c.id, l.var, l.strength])];
    const items = links.map(([a, b, k]) => {
      const e = found.get(a + ">" + b);
      const st = e ? `<span class="found">✓ found · ${fmtPct(e.confidence)} conf</span>` : `<span class="miss" title="Too weak to detect in 3000 min of data. Slow-moving causes need a stronger link.">not found</span>`;
      return `<li><span>${label(a)} → ${label(b)} <span style="color:#7d8aa6">(${k > 0 ? "+" : ""}${k.toFixed(1)})</span></span>${st}</li>`;
    });
    const spurious = (g?.edges || []).filter((e) => (e.source === c.id || e.target === c.id) && !e.true);
    if (spurious.length) items.push(...spurious.map((e) => `<li><span>${label(e.source)} → ${label(e.target)}</span><span class="miss">spurious</span></li>`));
    if (!links.length) items.push(`<li><span>no hidden links</span></li>`);
    return `<div class="inst"><div class="top"><span>${c.label}<small>${c.unit ? c.unit + " · " : ""}typical ${c.mean} ± ${c.sd}</small></span>
      <button class="ghost tiny" data-rmsensor="${c.id}">remove</button></div><ul>${items.join("")}</ul></div>`;
  }).join("");
  if (box.dataset.html !== html) {
    box.innerHTML = html; box.dataset.html = html;
    box.querySelectorAll("[data-rmsensor]").forEach((b) => (b.onclick = () =>
      labRebuild(labCall("/api/custom/sensor/" + b.dataset.rmsensor, null, "DELETE"), "#labMsg", "Sensor removed.")));
  }
}

// ---------------------------------------------------------------- polling
async function poll() {
  try {
    S.state = await api("/api/state");
    if (S.labVersion !== null && S.labVersion !== S.state.lab_version) { applyMeta(await api("/api/meta")); }
    S.labVersion = S.state.lab_version;
    if (!S.graph || S.graph.version !== S.state.graph_version) {
      S.graph = await api("/api/graph");
      renderGraph(); renderMetrics();
    }
    renderState();
    renderLabStatus();
  } catch (e) { console.error(e); }
}
async function pollRec() {
  try {
    const r = await api("/api/recommendation");
    const prevBest = S.rec?.best?.var, prevRisky = (S.rec?.baseline ?? 0) >= 0.05;
    // Skip results computed before a Custom Lab change (they mention variables or controls that no longer exist).
    if (r.rec && r.rec.options.some((o) => !(o.var in S.meta.controls))) return;
    if ((r.corr_vs_causal || []).some((d) => !S.meta.meta[d.var])) return;
    S.rec = r.rec; S.cvc = r.corr_vs_causal;
    renderRec(); renderCvc();
    if (prevBest !== S.rec?.best?.var || prevRisky !== (S.rec.baseline >= 0.05)) renderGraph();
  } catch (e) { console.error(e); }
}

(async function main() {
  S.meta = await api("/api/meta");
  buildStatic();
  applyMeta(S.meta);
  wireRecPanel();
  await poll(); await pollRec(); runWhatIf();
  setInterval(poll, 500);
  setInterval(pollRec, 1500);
  setInterval(runWhatIf, 2500);
  window.addEventListener("resize", () => { renderState(); runWhatIf(); });
})();
