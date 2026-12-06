// Small, dependency-free SVG charts. Every chart is a <figure> with a caption, an accessible
// description, a legend when there is more than one series, and a "Show data table" alternative.

const NS = "http://www.w3.org/2000/svg";
let uid = 0;

// Apple-style palette: blue for predictions, indigo for a second series, grey for observed or baseline values, red for risk.
export const COLORS = { teal: "#0071e3", slate: "#5e5ce6", amber: "#ff9f0a", rust: "#d70015", green: "#34c759", grey: "#aeaeb2", pine: "#1d1d1f", tint: "#d6e8fb" };
export const MODEL_COLORS = { B0: COLORS.grey, B1: COLORS.amber, C1: COLORS.teal, E1: COLORS.slate, E2: COLORS.green };

export function h(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") e.className = v;
    else if (k === "text") e.textContent = v;
    else if (k.startsWith("on") && typeof v === "function") e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    e.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return e;
}

function s(tag, attrs = {}, text) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== null && v !== undefined) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
}

export const fmt = {
  pct: (v, d = 0) => (v === null || v === undefined || Number.isNaN(v) ? "n/a" : `${(v * 100).toFixed(d)}%`),
  num: (v, d = 2) => (v === null || v === undefined || Number.isNaN(v) ? "n/a" : Number(v).toFixed(d)),
  int: (v) => (v === null || v === undefined ? "n/a" : Number(v).toLocaleString()),
  prob: (v) => (v === null || v === undefined || Number.isNaN(v) ? "n/a" : v < 0.01 ? "<1%" : v > 0.99 ? ">99%" : `${Math.round(v * 100)}%`),
};

function dataTable(headers, rows) {
  const t = h("table", {}, h("thead", {}, h("tr", {}, headers.map((x) => h("th", { scope: "col" }, x)))),
    h("tbody", {}, rows.map((r) => h("tr", {}, r.map((c, i) => h(i === 0 ? "th" : "td", i === 0 ? { scope: "row" } : { class: "num" }, c))))));
  return h("details", { class: "data-table" }, h("summary", {}, "Show data table"), h("div", { class: "table-wrap" }, t));
}

function frame(title, desc, svgEl, legend, table, note) {
  const id = `c${++uid}`;
  svgEl.setAttribute("role", "img");
  svgEl.setAttribute("aria-labelledby", `${id}-t ${id}-d`);
  svgEl.prepend(s("desc", { id: `${id}-d` }, desc));
  svgEl.prepend(s("title", { id: `${id}-t` }, title));
  return h("figure", { class: "chart" }, h("figcaption", {}, title), svgEl, legend, note ? h("p", { class: "chart-note" }, note) : null, table);
}

function legendFor(series) {
  if (series.length < 2) return null;
  return h("div", { class: "legend", "aria-hidden": "true" },
    series.map((sr) => h("span", {}, h("span", { class: "sw", style: `background:${sr.color}` }), sr.name)));
}

// Left margin wide enough for the longest tick label plus the rotated axis title, so they never collide
// (fixed 52px margins let five-digit counts such as "25000" run into "Enrollments").
function leftMargin(tickLabels, hasTitle) {
  const longest = Math.max(1, ...tickLabels.map((t) => String(t).length));
  return Math.max(52, Math.ceil(longest * 6.4) + (hasTitle ? 30 : 14));
}

// Axis ticks for large counts read as 25k rather than 25000; tooltips and data tables keep the full value.
const compact = (fmtFn, max) => (max >= 10000 ? (v) => (v === 0 ? "0" : `${+(v / 1000).toFixed(v % 1000 ? 1 : 0)}k`) : fmtFn);

function niceMax(v) {
  if (!(v > 0)) return 1;
  const p = 10 ** Math.floor(Math.log10(v));
  for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= v) return m * p;
  return 10 * p;
}

// Vertical grouped bar chart.
export function barChart({ title, labels, series, yLabel = "", valueFormat = (v) => fmt.num(v, 0), note, yMax, height = 260, desc }) {
  const max = yMax ?? niceMax(Math.max(0, ...series.flatMap((sr) => sr.values.map((v) => v ?? 0))));
  const ticks = 4;
  const tickFmt = compact(valueFormat, max);
  const tickText = Array.from({ length: ticks + 1 }, (_, i) => tickFmt((max * i) / ticks));
  const W = 640, H = height, L = leftMargin(tickText, !!yLabel), R = 12, T = 14, B = 46;
  const svgEl = s("svg", { viewBox: `0 0 ${W} ${H}` });
  const pw = W - L - R, ph = H - T - B;
  const axis = s("g", { class: "axis" });
  for (let i = 0; i <= ticks; i++) {
    const v = (max * i) / ticks, y = T + ph - (v / max) * ph;
    axis.append(s("line", { x1: L, x2: W - R, y1: y, y2: y, class: "gridline" }));
    axis.append(s("text", { x: L - 6, y: y + 4, "text-anchor": "end" }, tickText[i]));
  }
  if (yLabel) axis.append(s("text", { x: 12, y: T + ph / 2, transform: `rotate(-90 12 ${T + ph / 2})`, "text-anchor": "middle" }, yLabel));
  svgEl.append(axis);
  const gw = pw / labels.length, bw = Math.max(4, (gw * 0.72) / series.length);
  labels.forEach((lab, i) => {
    series.forEach((sr, j) => {
      const v = sr.values[i] ?? 0;
      const bh = (Math.max(0, v) / max) * ph;
      const x = L + i * gw + gw * 0.14 + j * bw;
      const r = s("rect", { x, y: T + ph - bh, width: bw - 3, height: Math.max(0, bh), rx: Math.min(4, bw / 3), fill: sr.color });
      r.append(s("title", {}, `${sr.name ? sr.name + ", " : ""}${lab}: ${valueFormat(v)}`));
      svgEl.append(r);
    });
    svgEl.append(s("text", { x: L + i * gw + gw / 2, y: H - B + 18, "text-anchor": "middle", class: "axis", fill: "#8e8e93", "font-size": 11 }, lab));
  });
  const rows = labels.map((lab, i) => [lab, ...series.map((sr) => valueFormat(sr.values[i] ?? 0))]);
  return frame(title, desc || `${title}. ${labels.length} categories.`, svgEl, legendFor(series), dataTable(["Category", ...series.map((x) => x.name || "Value")], rows), note);
}

// Line chart over checkpoints with optional interval band.
export function lineChart({ title, x, series, band, yDomain, yLabel = "", xLabel = "Checkpoint week", valueFormat = (v) => fmt.num(v, 2), xFormat = (v) => `W${v}`, note, desc, height = 260 }) {
  const vals = series.flatMap((sr) => sr.values).concat(band ? band.lo.concat(band.hi) : []).filter((v) => v !== null && v !== undefined);
  const [y0, y1] = yDomain || [Math.min(0, ...vals), niceMax(Math.max(...vals, 0.01))];
  const W = 640, H = height, L = leftMargin([0, 1, 2, 3, 4].map((i) => valueFormat(y0 + ((y1 - y0) * i) / 4)), !!yLabel), R = 16, T = 14, B = 48;
  const svgEl = s("svg", { viewBox: `0 0 ${W} ${H}` });
  const pw = W - L - R, ph = H - T - B;
  const X = (i) => L + (x.length === 1 ? pw / 2 : (i / (x.length - 1)) * pw);
  const Y = (v) => T + ph - ((Math.min(Math.max(v, y0), y1) - y0) / (y1 - y0)) * ph; // values outside the domain are pinned to the edge
  const axis = s("g", { class: "axis" });
  for (let i = 0; i <= 4; i++) {
    const v = y0 + ((y1 - y0) * i) / 4;
    axis.append(s("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), class: "gridline" }));
    axis.append(s("text", { x: L - 6, y: Y(v) + 4, "text-anchor": "end" }, valueFormat(v)));
  }
  x.forEach((xv, i) => axis.append(s("text", { x: X(i), y: H - B + 18, "text-anchor": "middle" }, xFormat(xv))));
  axis.append(s("text", { x: L + pw / 2, y: H - 8, "text-anchor": "middle" }, xLabel));
  if (yLabel) axis.append(s("text", { x: 12, y: T + ph / 2, transform: `rotate(-90 12 ${T + ph / 2})`, "text-anchor": "middle" }, yLabel));
  svgEl.append(axis);
  if (band) {
    const pts = [];
    x.forEach((_, i) => band.hi[i] != null && pts.push(`${X(i)},${Y(band.hi[i])}`));
    for (let i = x.length - 1; i >= 0; i--) band.lo[i] != null && pts.push(`${X(i)},${Y(band.lo[i])}`);
    svgEl.append(s("polygon", { points: pts.join(" "), fill: band.color || COLORS.tint, opacity: 0.8 }));
  }
  series.forEach((sr) => {
    const pts = x.map((_, i) => (sr.values[i] == null ? null : [X(i), Y(sr.values[i])])).filter(Boolean);
    if (pts.length > 1) svgEl.append(s("polyline", { points: pts.map((p) => p.join(",")).join(" "), fill: "none", stroke: sr.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-dasharray": sr.dash || null }));
    x.forEach((xv, i) => {
      if (sr.values[i] == null) return;
      const c = s("circle", { cx: X(i), cy: Y(sr.values[i]), r: 4, fill: sr.marker === "hollow" ? "#fff" : sr.color, stroke: sr.color, "stroke-width": 2 });
      c.append(s("title", {}, `${sr.name}, ${xFormat(xv)}: ${valueFormat(sr.values[i])}`));
      svgEl.append(c);
    });
  });
  const leg = legendFor(series.concat(band ? [{ name: band.name || "Interval", color: band.color || COLORS.tint }] : []));
  const headers = [xLabel, ...series.map((sr) => sr.name)].concat(band ? ["Interval low", "Interval high"] : []);
  const rows = x.map((xv, i) => [xFormat(xv), ...series.map((sr) => valueFormat(sr.values[i])), ...(band ? [valueFormat(band.lo[i]), valueFormat(band.hi[i])] : [])]);
  return frame(title, desc || `${title} across ${x.length} checkpoints.`, svgEl, leg, dataTable(headers, rows), note);
}

// Reliability diagram: predicted vs observed with the diagonal.
export function calibrationChart({ title, points, note }) {
  const W = 420, H = 360, L = 52, R = 14, T = 12, B = 48;
  const svgEl = s("svg", { viewBox: `0 0 ${W} ${H}` });
  const pw = W - L - R, ph = H - T - B;
  const X = (v) => L + v * pw, Y = (v) => T + ph - v * ph;
  const axis = s("g", { class: "axis" });
  for (let i = 0; i <= 4; i++) {
    const v = i / 4;
    axis.append(s("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), class: "gridline" }));
    axis.append(s("text", { x: L - 6, y: Y(v) + 4, "text-anchor": "end" }, fmt.pct(v)));
    axis.append(s("text", { x: X(v), y: H - B + 18, "text-anchor": "middle" }, fmt.pct(v)));
  }
  axis.append(s("text", { x: L + pw / 2, y: H - 8, "text-anchor": "middle" }, "Mean predicted probability"));
  axis.append(s("text", { x: 12, y: T + ph / 2, transform: `rotate(-90 12 ${T + ph / 2})`, "text-anchor": "middle" }, "Observed event rate"));
  svgEl.append(axis);
  svgEl.append(s("line", { x1: X(0), y1: Y(0), x2: X(1), y2: Y(1), stroke: "#aeaeb2", "stroke-dasharray": "5 4" }));
  const pts = points.map((p) => `${X(p.mean_predicted)},${Y(p.observed_rate)}`).join(" ");
  svgEl.append(s("polyline", { points: pts, fill: "none", stroke: COLORS.teal, "stroke-width": 2 }));
  points.forEach((p) => {
    const c = s("circle", { cx: X(p.mean_predicted), cy: Y(p.observed_rate), r: 4, fill: COLORS.teal });
    c.append(s("title", {}, `predicted ${fmt.pct(p.mean_predicted, 1)}, observed ${fmt.pct(p.observed_rate, 1)}, n=${p.n}`));
    svgEl.append(c);
  });
  const rows = points.map((p) => [fmt.pct(p.mean_predicted, 1), fmt.pct(p.observed_rate, 1), fmt.int(p.n)]);
  return frame(title, `${title}. Points on the dashed diagonal mean predicted probabilities match observed rates.`, svgEl,
    h("div", { class: "legend" }, h("span", {}, h("span", { class: "sw", style: `background:${COLORS.teal}` }), "Model (bins of equal size)"), h("span", {}, "Dashed line: perfect calibration")),
    dataTable(["Mean predicted", "Observed rate", "n"], rows), note);
}

// Confusion matrix heatmap (rows = actual, columns = predicted).
export function heatmap({ title, labels, matrix, note }) {
  const n = labels.length, cell = Math.max(26, Math.min(48, 420 / n));
  // Layout follows the labels: long grade names ("Able to Push") are angled above the grid instead of colliding, the left
  // margin fits the longest row label, and the width fits the caption under the grid (wider than a 3-grade grid).
  const caption = "Rows: actual outcome. Columns: predicted grade.";
  const longest = Math.max(1, ...labels.map((l) => String(l).length)) * 6.3;
  const rotate = longest > cell - 4;
  const L = Math.max(60, Math.ceil(longest) + 16), T = rotate ? Math.ceil(longest * 0.65) + 18 : 30;
  const W = Math.max(L + n * cell + 10 + (rotate ? Math.ceil(longest * 0.77) : 0), caption.length * 6.2 + 24), H = T + n * cell + 44;
  const svgEl = s("svg", { viewBox: `0 0 ${W} ${H}` });
  const max = Math.max(1, ...matrix.flat());
  matrix.forEach((row, i) => row.forEach((v, j) => {
    const a = v / max;
    const r = s("rect", { x: L + j * cell, y: T + i * cell, width: cell - 2, height: cell - 2, rx: 3, fill: `rgba(0,113,227,${0.06 + 0.94 * a})` });
    r.append(s("title", {}, `actual ${labels[i]}, predicted ${labels[j]}: ${v}`));
    svgEl.append(r);
    if (cell >= 30) svgEl.append(s("text", { x: L + j * cell + cell / 2 - 1, y: T + i * cell + cell / 2 + 4, "text-anchor": "middle", "font-size": 11, fill: a > 0.55 ? "#fff" : "#1d1d1f" }, v));
  }));
  labels.forEach((lab, i) => {
    svgEl.append(s("text", { x: L - 6, y: T + i * cell + cell / 2 + 4, "text-anchor": "end", "font-size": 11, fill: "#6e6e73" }, lab));
    const cx = L + i * cell + cell / 2, cy = T - 8;
    svgEl.append(rotate
      ? s("text", { x: cx, y: cy, "text-anchor": "start", "font-size": 11, fill: "#6e6e73", transform: `rotate(-40 ${cx} ${cy})` }, lab)
      : s("text", { x: cx, y: cy, "text-anchor": "middle", "font-size": 11, fill: "#6e6e73" }, lab));
  });
  svgEl.append(s("text", { x: W / 2, y: H - 10, "text-anchor": "middle", "font-size": 12, fill: "#6e6e73" }, caption));
  const rows = matrix.map((row, i) => [labels[i], ...row.map(String)]);
  return frame(title, `${title}: counts of actual (rows) by predicted (columns).`, svgEl, null, dataTable(["Actual \\ Predicted", ...labels], rows), note);
}

// One slim horizontal stacked bar (e.g. risk tiers), with a row per segment giving its count and share.
export function stackedBar({ title, segments, note }) {
  const W = 640, H = 12;
  const svgEl = s("svg", { viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: "none", style: "height:10px" });
  const total = segments.reduce((a, b) => a + b.value, 0) || 1;
  let x = 0;
  segments.forEach((sg) => {
    const w = (sg.value / total) * W;
    if (w <= 0) return;
    const r = s("rect", { x, y: 0, width: Math.max(1, w - 3), height: H, fill: sg.color });
    r.append(s("title", {}, `${sg.label}: ${sg.value} (${fmt.pct(sg.value / total, 1)})`));
    svgEl.append(r);
    x += w;
  });
  const rowsEl = h("div", { "aria-hidden": "true", style: "margin-top:12px" }, segments.map((sg) => h("div", { class: "tierrow" },
    h("span", { class: "k" }, h("span", { class: "sw", style: `background:${sg.color}` }), sg.label),
    h("span", { class: "v" }, fmt.int(sg.value), h("span", {}, fmt.pct(sg.value / total, sg.value > 0 && sg.value / total < 0.01 ? 1 : 0))))));
  const rows = segments.map((sg) => [sg.label, fmt.int(sg.value), fmt.pct(sg.value / total, 1)]);
  return frame(title, `${title}. ${segments.map((sg) => `${sg.label} ${sg.value}`).join(", ")}.`, svgEl, rowsEl,
    dataTable(["Tier", "Count", "Share"], rows), note);
}
