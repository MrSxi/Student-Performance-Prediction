import { barChart, calibrationChart, COLORS, fmt, h, heatmap, lineChart, MODEL_COLORS, stackedBar } from "./charts.js";

const main = document.getElementById("main");
const live = document.getElementById("live");
const titleEl = document.getElementById("title");
const crumbEl = document.getElementById("crumb");
const actionsEl = document.getElementById("actions");
const state = { status: null, filters: null, checkpoint: null, term: null, course: "all", studentTerm: null, evalCk: null, evalHead: null, blocking: null };

const TIER = { high: "High - priority review", elevated: "Elevated", lower: "Lower" };
const TARGET_TITLES = { term_gpa: "Final term GPA", letter: "Letter grade / ordinal outcome", risk_fw: "At-risk: fail or withdrawal",
  risk_gpa: "At-risk: term GPA below threshold", score_proxy: "Course mark or coursework score (0-100)" };
const markTitle = (kind) => (kind === "external" ? "Final course mark" : "Coursework score proxy");
const ICONS = {
  class: '<circle cx="9" cy="8" r="3.2"/><path d="M3 20c.6-3.4 3-5.5 6-5.5s5.4 2.1 6 5.5"/><circle cx="17" cy="9" r="2.5"/><path d="M16.5 14.6c2.4.2 4 2 4.5 5.4"/>',
  search: '<circle cx="11" cy="11" r="6"/><path d="m20 20-4.5-4.5"/>',
  upload: '<path d="M12 15V4m0 0-4 4m4-4 4 4"/><path d="M4 15v4a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-4"/>',
};

// ------------------------------------------------------------------ helpers
async function api(path, opts = {}) {
  const res = await fetch(path, { headers: opts.body && !(opts.body instanceof FormData) ? { "Content-Type": "application/json" } : {}, ...opts });
  const ct = res.headers.get("content-type") || "";
  const data = ct.includes("application/json") ? await res.json() : await res.text();
  if (!res.ok) {
    const detail = typeof data === "object" ? (data.detail?.errors || data.errors || data.detail || JSON.stringify(data)) : data;
    const err = new Error(Array.isArray(detail) ? detail.join("; ") : String(detail));
    err.status = res.status;
    err.payload = data;
    throw err;
  }
  return data;
}
const post = (path, body) => api(path, { method: "POST", body: JSON.stringify(body) });
const announce = (msg) => { live.textContent = ""; setTimeout(() => { live.textContent = msg; }, 30); };
const errorBox = (e) => h("div", { class: "error", role: "alert" }, h("strong", {}, "Something went wrong. "), e.message || String(e));
const card = (...kids) => h("div", { class: "card" }, ...kids);
const present = (xs) => xs.flat().filter((x) => x !== null && x !== undefined && x !== false);
const icon = (name) => { const sp = h("span", { class: "ic", "aria-hidden": "true" }); sp.innerHTML = `<svg viewBox="0 0 24 24">${ICONS[name]}</svg>`; return sp; };

// Plain-language explanation shown on hover or keyboard focus.
const tip = (text) => h("button", { type: "button", class: "tip-i", "data-tip": text, "aria-label": `Explanation: ${text}` }, "i");

// Results that look wrong at first sight (a measure getting worse later in the term, nobody or nearly everybody flagged),
// explained in bold where they appear. The rules are in studentpred/alerts.py and dashboard.py.
const alertBoxes = (alerts) => (alerts || []).map((a) => h("p", { class: "callout warn alert", role: "note" },
  h("span", {}, h("strong", {}, a.headline), " ", a.detail)));

function cardHead(title, sub, right) {
  return h("div", { class: "card-head" }, h("div", {}, h("h2", {}, ...[title].flat()), sub ? h("p", { class: "sub" }, ...[sub].flat()) : null), right || null);
}

function block(label, id, ...kids) {
  return h("section", { class: "block", id }, label ? h("h2", { class: "sec" }, label) : null, ...kids);
}

function page({ title, crumb = "", lede = null, actions = [] }, ...content) {
  titleEl.textContent = title;
  crumbEl.textContent = crumb;
  actionsEl.replaceChildren(...present([actions]));
  const blocking = state.blocking ? h("p", { class: "callout danger", role: "status", style: "margin-bottom:18px" }, h("span", {}, h("strong", {}, `${state.blocking.head}. `), ...state.blocking.text)) : null;
  main.replaceChildren(...present([blocking, lede ? h("p", { class: "lede" }, lede) : null, ...content]));
  titleEl.focus({ preventScroll: true });
  document.title = `${title} - Student Prediction Prototype`;
}

function tierBadge(tier) {
  if (!tier) return h("span", { class: "badge neutral" }, "Not scored");
  if (tier === TIER.high) return h("span", { class: "badge high" }, "High - priority review");
  if (tier === TIER.elevated) return h("span", { class: "badge elevated" }, "Elevated");
  return h("span", { class: "badge lower" }, "Lower");
}

function supportBadge(t) {
  if (!t || !t.enabled) return h("span", { class: "badge unsupported" }, "Not supported by this dataset");
  if (t.kind === "proxy") return h("span", { class: "badge proxy" }, "Proxy outcome");
  if (t.kind === "external") return h("span", { class: "badge proxy" }, "Real outcome, other institution's scale");
  return h("span", { class: "badge true" }, "Supported");
}

function statusBadge(st) {
  const map = { legacy_unconfirmed: ["legacy", "Legacy - unconfirmed"], provisional: ["provisional", "Provisional"],
    user_reported_unconfirmed: ["user", "User-reported - confirm"], confirmed: ["true", "Confirmed"] };
  const [cls, txt] = map[st] || ["neutral", st];
  return h("span", { class: `badge ${cls}` }, txt);
}

function unsupported(title, reason) {
  return card(cardHead(title), h("div", { class: "empty" }, h("strong", {}, "Not supported by this dataset. "), reason || ""));
}

function seg(label, options, value, onChange) {
  const id = `seg-${label.replace(/[^a-z0-9]+/gi, "-")}`;
  const wrap = h("div", { class: "field" }, h("span", { class: "label", id }, label));
  const group = h("div", { class: "seg", role: "group", "aria-labelledby": id });
  options.forEach((o) => {
    group.append(h("button", { type: "button", "aria-pressed": String(o.value === value), onclick: () => onChange(o.value) }, o.label));
  });
  wrap.append(group);
  return wrap;
}

function selectField(label, id, options, value, onChange) {
  const sel = h("select", { id, onchange: (e) => onChange(e.target.value) }, options.map((o) => h("option", { value: o.value, selected: o.value === value }, o.label)));
  return h("div", { class: "field" }, h("label", { for: id }, label), sel);
}

function kpi(value, label, ctx, help) {
  const isText = typeof value === "string" && !/^[\d,.<>%n/a ]+$/.test(value);
  return card(h("div", { class: "kpi" }, h("span", { class: `value${isText ? " text" : ""}` }, value),
    h("span", { class: "label" }, label, help ? tip(help) : null), ctx ? h("span", { class: "ctx" }, ctx) : null));
}

const linkBtn = (text, href, cls = "btn") => h("a", { class: cls, href }, text);

// ------------------------------------------------------------------ banner & router
function renderBanner() {
  const b = document.getElementById("mode-banner");
  const st = state.status;
  if (!st) return;
  const m = st.model;
  const ds = st.active_dataset;
  let cls = st.mode, head, text;
  if (!m) {
    cls = "disabled";
    head = "No trained model";
    text = [`Active dataset "${ds}" has no model yet. Run: python -m studentpred train --dataset ${ds}`];
  } else if (m.disabled_reason) {
    cls = "disabled";
    head = "Predictions disabled";
    text = [m.disabled_reason];
  } else if (m.is_synthetic) {
    head = "Synthetic sample data";
    text = ["Generated records, not real students and not AURAK data. Metrics show that the pipeline runs; they are not evidence of real-world performance."];
  } else if (st.mode === "public") {
    head = `Public-data demonstration (${ds.toUpperCase()})`;
    text = ["Not AURAK data. Outcomes are dataset-specific proxies where labelled; nothing here validates an AURAK GPA or letter-grade model."];
  } else {
    head = "Authorised institutional mode";
    text = ["Use only within the recorded approval; every flag requires human review."];
  }
  b.className = `mode-banner ${cls}`;
  b.replaceChildren(h("div", { class: "mb-head" }, h("span", {}, h("span", { class: "dot", "aria-hidden": "true" }), head), h("a", { href: "#/settings" }, "Change")),
    h("p", {}, ...text));
  state.blocking = cls === "disabled" ? { head, text } : null;
}

const routes = { overview: renderOverview, cohort: renderCohort, student: renderStudent, batch: renderBatch, evaluation: renderEvaluation, docs: renderDocs, settings: renderSettings };
const ALIASES = { home: "overview", class: "cohort", reference: "docs" };

async function route() {
  let name = (location.hash.replace(/^#\//, "").split("?")[0] || "overview");
  name = ALIASES[name] || name;
  const fn = routes[name] || renderOverview;
  document.querySelectorAll("#nav a").forEach((a) => (a.dataset.route === name ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current")));
  closeMenu();
  main.replaceChildren(h("p", { class: "loading", role: "status" }, "Loading..."));
  window.scrollTo(0, 0);
  try {
    await fn();
  } catch (e) {
    page({ title: "Unable to load" }, errorBox(e));
  }
}

async function refreshStatus() {
  state.status = await api("/api/status");
  state.filters = state.status.model ? await api("/api/filters").catch(() => null) : null;
  if (state.filters) {
    state.term = state.term && state.filters.terms.some((t) => t.term_id === state.term) ? state.term : state.filters.default_term;
    state.checkpoint = state.filters.checkpoints.includes(state.checkpoint) ? state.checkpoint : state.filters.checkpoints[Math.min(2, state.filters.checkpoints.length - 1)];
  }
  renderBanner();
}

// mobile menu
const side = document.getElementById("side");
const menuBtn = document.getElementById("menu-btn");
function closeMenu() { side.classList.remove("open"); menuBtn.setAttribute("aria-expanded", "false"); }
menuBtn.addEventListener("click", () => { const open = side.classList.toggle("open"); menuBtn.setAttribute("aria-expanded", String(open)); });

// ------------------------------------------------------------------ Home (Overview)
async function renderOverview() {
  const st = state.status;
  const m = st.model;
  if (!m) {
    page({ title: "Overview", crumb: `Dataset: ${st.active_dataset}` },
      card(cardHead("No model is trained for the active dataset yet", "Train one from the Model folder:"),
        h("pre", { class: "mono" }, `python -m studentpred train --dataset ${st.active_dataset}`)));
    return;
  }
  const trained = m.created_at.replace("T", " ").replace("+00:00", " UTC");
  const start = (ic, title, text, href) => h("a", { class: "card start", href }, icon(ic), h("div", {}, h("h3", {}, title), h("p", {}, text)), h("span", { class: "arr", "aria-hidden": "true" }, "›"));
  const support = Object.entries(m.targets).map(([t, s]) => h("tr", {}, h("th", { scope: "row" }, TARGET_TITLES[t] || t), h("td", {}, supportBadge(s)),
    h("td", { class: "small muted" }, s.enabled ? s.definition : s.reason)));
  const a = st.assumptions;
  page({ title: "Overview", crumb: `${st.active_dataset} model · trained ${trained}`,
    lede: "A checkpoint early-warning prototype. Use Class view for group views, One student for one pseudonymous record, and Model quality for the evidence.",
    actions: [linkBtn("Model quality", "#/evaluation", "btn ghost"), linkBtn("Open class view", "#/cohort")] },
  block("Start here", null, h("div", { class: "grid cols-3" },
    start("class", "See the class", "Risk tiers, grade mix and a priority list for any week.", "#/cohort"),
    start("search", "Look up a student", "Risk over time and the main reasons behind it.", "#/student"),
    start("upload", "Score a file", "Upload checkpoint rows and download predictions.", "#/batch"))),
  block("This model", null,
    h("div", { class: "grid cols-4" },
      kpi(fmt.int(m.counts.students), "Students", "in the stored demo terms"),
      kpi(fmt.int(m.counts.courses), "Courses / modules", "with stored predictions"),
      kpi(m.counts.terms.join(", "), "Terms", "with stored predictions"),
      kpi(trained, "Last trained", "training and evaluation")),
    h("div", { class: "grid split" },
      card(cardHead("What this dataset can and cannot predict", "Outputs a dataset cannot support are blocked, never replaced by another target."),
        h("div", { class: "table-wrap" }, h("table", {}, h("thead", {}, h("tr", {}, h("th", {}, "Output"), h("th", {}, "Status"), h("th", {}, "Definition or reason"))), h("tbody", {}, support)))),
      card(cardHead("Model status", null, h("a", { class: "linkbtn", href: "#/docs" }, "Model card")), h("dl", { class: "kv" },
        h("dt", {}, "Dataset"), h("dd", {}, `${st.active_dataset} - ${m.dataset_version}`),
        h("dt", {}, "Model version"), h("dd", { class: "mono" }, m.artifact_version),
        h("dt", {}, "Gradient-boosting backend"), h("dd", {}, m.gbdt_backend),
        h("dt", {}, "Validation scope"), h("dd", {}, m.validation_scope),
        h("dt", {}, "Split"), h("dd", {}, m.split.description))))),
  block("Before you use it", null, h("div", { class: "grid cols-2" },
    card(cardHead("Disclaimers"), h("ul", { class: "rows" }, st.disclaimers.map((d) => h("li", {}, d))),
      h("p", { class: "note" }, "Risk scores are support signals, not diagnoses. Uncertainty is shown with every estimate.")),
    card(cardHead("Assumptions in force", "Placeholders stay marked until they are confirmed."), h("table", {}, h("tbody", {},
      h("tr", {}, h("th", { scope: "row" }, "Grading scale"), h("td", { class: "num" }, statusBadge(a.grading_scale))),
      h("tr", {}, h("th", { scope: "row" }, "Academic calendar"), h("td", { class: "num" }, statusBadge(a.calendar))),
      h("tr", {}, h("th", { scope: "row" }, `Withdrawal deadline: end of week ${a.withdrawal_deadline.week}`), h("td", { class: "num" }, statusBadge(a.withdrawal_deadline.status))),
      h("tr", {}, h("th", { scope: "row" }, "Risk tiers and advisor capacity"), h("td", { class: "num" }, statusBadge(a.risk_tiers))),
      h("tr", {}, h("th", { scope: "row" }, "Good-standing threshold"), h("td", { class: "num" }, statusBadge(a.good_standing))))),
      h("p", { class: "note" }, a.withdrawal_deadline.source))),
  h("div", { class: "card", style: "margin-top:16px" }, cardHead("Data notes", `Licence: ${m.licence}`),
    m.notes.length ? h("ul", { class: "rows" }, m.notes.map((n) => h("li", {}, n))) : h("p", { class: "muted" }, "None."))));
}

// ------------------------------------------------------------------ Class view (Cohort)
async function renderCohort() {
  if (!state.filters) return renderOverview();
  const f = state.filters;
  const data = await post("/api/cohort", { checkpoint: state.checkpoint, term_id: state.term, course_id: state.course });
  const controls = [
    seg("Week", f.checkpoints.map((k) => ({ value: k, label: `W${k}` })), state.checkpoint, (v) => { state.checkpoint = v; route(); }),
    selectField("Term", "term-sel", f.terms.map((t) => ({ value: t.term_id, label: `${t.term_id} (${t.role === "test" ? "held-out test term" : t.role === "calibration" ? "calibration term" : "calibration and held-out test courses"})` })), state.term, (v) => { state.term = v; route(); }),
    selectField("Course", "course-sel", [{ value: "all", label: "All courses" }].concat(f.courses.map((c) => ({ value: c, label: c }))), state.course, (v) => { state.course = v; route(); })];
  const head = { title: "Class view", crumb: "Students", actions: controls };
  if (data.empty) {
    page(head, h("div", { class: "empty" }, data.message || "No students in this selection."));
    return;
  }
  const parts = [h("p", { class: "note", style: "margin:0 0 16px" }, `Retrospective view of term ${data.term_id} at the end of week ${data.checkpoint}. ${data.scope_note} `,
    "Counts below refer to this selection only, never to a whole institution.")];
  const md = data.missing_data;
  parts.push(h("div", { class: "grid cols-4" },
    kpi(fmt.int(data.denominator), "Course enrolments in scope", `${fmt.int(data.n_students)} students · the denominator`, "Every share and count on this page is out of this number of course enrolments."),
    kpi(fmt.int(md.insufficient_history), "Insufficient history", "week-0 course baseline only", "Too little earlier data for a personal estimate, so these students get the course's typical risk."),
    md.coursework_recorded === false ? kpi("not recorded", "Coursework", "this dataset has no coursework records", "This dataset has no coursework or assignment marks, so coursework cannot be counted here. Online activity is still used.")
      : kpi(fmt.int(md.no_coursework_due_yet), "No coursework due yet", "by this checkpoint"),
    kpi(md.lms_not_used_at_this_checkpoint ? "not used" : fmt.int(md.no_lms_activity), md.lms_not_used_at_this_checkpoint ? "LMS activity" : "No LMS activity so far",
      md.lms_not_used_at_this_checkpoint ? "excluded at week 0" : "no logins or clicks recorded")));
  const r = data.risk;
  if (r.unsupported) parts.push(block("Risk", null, unsupported("At-risk", r.reason)));
  else {
    const tc = r.tier_counts;
    const ww = r.withdrawal_window;
    if (ww.applies) parts.push(h("p", { class: `callout ${ww.open_after_checkpoint ? "info" : "warn"}`, style: "margin-top:16px" }, ww.open_after_checkpoint
      ? `Withdrawal is still possible until the end of week ${ww.deadline_week}.`
      : `The withdrawal period closed at the end of week ${ww.deadline_week}; from here the risk event means a final F only.`));
    const cut = fmt.pct(r.elevated_threshold, r.elevated_threshold < 0.1 ? 1 : 0);
    const riskParts = [h("div", { class: "grid cols-2" },
      card(cardHead(["Risk tiers", tip(`High = the top ${r.capacity} enrolments by risk (advisor capacity), if their chance is at least ${cut}. Elevated = chance at least ${cut}. Lower = everyone else.`)],
        [h("strong", {}, "Event: "), r.event_definition], statusBadge(r.tiers_status)),
        ...alertBoxes(r.tier_notes),
        stackedBar({ title: `Risk tiers at week ${data.checkpoint} (n = ${r.n_scored} scored)`, segments: [
          { label: "High - priority review", short: "High", value: tc[TIER.high], color: COLORS.rust },
          { label: "Elevated", value: tc[TIER.elevated], color: COLORS.amber },
          { label: "Lower", value: tc[TIER.lower], color: COLORS.green }] }),
        h("p", { class: "note" }, `High = the top ${r.capacity} course enrollments in this term's cohort (advisor capacity) whose probability is at least ${cut}; `,
          `Elevated = probability at least ${cut}`, r.elevated_threshold < r.elevated_threshold_configured
            ? ` (${r.relative_multiplier} times the usual rate of ${fmt.pct(r.usual_rate, 1)}, because the configured ${fmt.pct(r.elevated_threshold_configured)} is out of reach for this rare outcome). `
            : ". ", statusBadge(r.tiers_status), " Thresholds are placeholders until the advising team sets capacity.")),
      card(barChart({ title: "Distribution of predicted risk", labels: r.histogram.bins.slice(0, -1).map((b, i) => `${Math.round(b * 100)}-${Math.round(r.histogram.bins[i + 1] * 100)}%`),
        series: [{ name: "Enrollments", values: r.histogram.counts, color: COLORS.teal }], yLabel: "Enrollments",
        note: `Mean predicted risk ${fmt.pct(r.mean_probability, 1)}. Retrospective observed event rate ${fmt.pct(r.observed_event_rate_retrospective, 1)} (known only after the term).` })))];
    if (data.review_list && data.review_list.length) {
      riskParts.push(card(cardHead("Priority review list (pseudonymous)", "Open a record to see the evidence and reasons. Review context before any outreach."),
        h("div", { class: "table-wrap" }, h("table", {}, h("thead", {}, h("tr", {}, h("th", {}, "Student"), h("th", {}, "Course"), h("th", { class: "num" }, "Risk"), h("th", {}, "Tier"), h("th", { class: "num" }, h("span", { class: "visually-hidden" }, "Action")))),
          h("tbody", {}, data.review_list.slice(0, 15).map((x) => h("tr", {}, h("td", { class: "mono" }, x.student_id), h("td", {}, x.course_id),
            h("td", { class: "num" }, fmt.prob(x.probability), h("span", { class: "riskbar", "aria-hidden": "true" }, h("i", { style: `width:${Math.round((x.probability || 0) * 100)}%;${x.tier === TIER.high ? "" : `background:${COLORS.amber}`}` }))),
            h("td", {}, tierBadge(x.tier)),
            h("td", { class: "num" }, h("button", { class: "linkbtn", type: "button", "aria-label": `Open ${x.student_id}`, onclick: () => { state.studentSel = x.student_id; state.studentTerm = data.term_id; location.hash = "#/student"; } }, "Open")))))))));
    }
    parts.push(block("Risk", "risk", ...riskParts));
  }
  const g = data.grades;
  const gradeParts = [];
  if (g.unsupported) gradeParts.push(unsupported("Grade distribution", g.reason));
  else {
    gradeParts.push(card(cardHead(g.kind === "proxy" ? "Predicted ordinal outcome (proxy)" : g.kind === "external" ? "Predicted letter grades (other institution's scale)" : "Predicted letter grades", g.definition),
      barChart({ title: "Expected count per grade (sum of probabilities) vs retrospective observed", labels: g.labels,
        series: [{ name: "Expected (predicted)", values: g.expected_counts, color: COLORS.teal }, { name: "Observed after the term (retrospective)", values: g.observed_counts_retrospective, color: COLORS.grey }],
        yLabel: "Enrollments", valueFormat: (v) => fmt.num(v, 0), note: `Observed counts cover the ${g.n_graded_retrospective} graded enrollments; withdrawn or absent students have no grade.` })));
  }
  const gp = data.gpa;
  gradeParts.push(h("div", { class: "grid cols-2" },
    gp.unsupported ? unsupported("Term GPA", gp.reason) : card(cardHead(["Predicted term GPA", tip("Each student's middle estimate. The interval is the range the actual GPA should fall in most of the time.")]),
      barChart({ title: `Predicted term GPA (median ${fmt.num(gp.median_predicted)}; ${gp.n} students)`, labels: gp.histogram.bins.slice(0, -1).map((b, i) => `${b.toFixed(1)}-${gp.histogram.bins[i + 1].toFixed(1)}`),
        series: [{ name: "Students", values: gp.histogram.counts, color: COLORS.teal }], yLabel: "Students",
        note: `Average ${Math.round(gp.nominal_coverage * 100)}% interval width: ${fmt.num(gp.mean_interval_width)} grade points. ${gp.n_below_threshold_risk_elevated} students have an elevated probability of a term GPA below ${gp.threshold}.` })),
    data.score_proxy ? card(cardHead(markTitle(data.score_proxy.kind), data.score_proxy.definition),
      barChart({ title: `Predicted ${markTitle(data.score_proxy.kind).toLowerCase()} (0-100)`, labels: ["0-10", "10-20", "20-30", "30-40", "40-50", "50-60", "60-70", "70-80", "80-90", "90-100"],
        series: [{ name: "Enrollments", values: data.score_proxy.histogram, color: COLORS.slate }], yLabel: "Enrollments",
        note: `Mean ${fmt.num(data.score_proxy.mean_predicted, 1)}; mean interval width ${fmt.num(data.score_proxy.mean_interval_width, 1)} points.` })) : null));
  parts.push(block("Grades and marks", "grades", ...gradeParts));
  const tr = data.trend;
  parts.push(block("Across the term", "trend", card(lineChart({ title: "Across checkpoints for this selection", x: tr.map((t) => t.checkpoint),
    series: [{ name: "Mean predicted risk", values: tr.map((t) => t.mean_probability), color: COLORS.teal },
      { name: "Observed event rate (retrospective)", values: tr.map((t) => t.observed_event_rate_retrospective), color: COLORS.grey, dash: "5 4", marker: "hollow" }],
    yDomain: [0, 1], valueFormat: (v) => fmt.pct(v, 0), yLabel: "Probability / rate",
    note: `High-tier counts by week: ${tr.map((t) => `W${t.checkpoint} ${t.n_high ?? "withheld (no model skill)"} (of ${t.denominator})`).join(", ")}. The population shrinks as students withdraw.` }))));
  if (data.accuracy) parts.push(accuracySection(data.accuracy, data));
  page(head, ...parts);
}

// "How accurate was it here?": every measurable result for this week, term and course, with a plain comment
const VERDICT_CLASS = { "Very strong": "true", Strong: "true", Good: "proxy", Fair: "provisional", Weak: "high" };
function accuracySection(acc, data) {
  const scope = `Week ${data.checkpoint}, term ${data.term_id}, ${data.course_id === "all" ? "all courses" : `course ${data.course_id}`}.`;
  const cards = acc.groups.map((g) => card(
    cardHead(g.title, `${fmt.int(g.n)} rows with a known result`, h("span", { class: `badge ${VERDICT_CLASS[g.verdict] || "neutral"}` }, g.verdict)),
    g.metrics.length ? h("div", { class: "grid cols-3 metric-grid" }, g.metrics.map((m) => h("div", { class: "subcard metric" },
      h("p", { class: "metric-label" }, m.label), h("p", { class: "metric-value" }, m.value), h("p", { class: "metric-meaning" }, m.meaning)))) : null,
    ...alertBoxes(g.alerts),
    h("p", { class: "why" }, h("strong", {}, "Why: "), g.comment),
    g.excluded_note ? h("p", { class: "note" }, g.excluded_note) : null));
  return block("How accurate was it here?", "accuracy",
    h("p", { class: "note", style: "margin:0 0 14px" }, `${scope} ${acc.note}`), h("div", { class: "stack" }, cards));
}

// ------------------------------------------------------------------ One student
async function renderStudent() {
  if (!state.filters) return renderOverview();
  const f = state.filters;
  const term = state.studentTerm || state.term;
  const search = h("input", { type: "search", id: "stu-q", "aria-describedby": "stu-help", placeholder: "Type part of a pseudonymous ID", autocomplete: "off" });
  const list = h("ul", { class: "combo-list", id: "stu-list", "aria-label": "Matching pseudonymous IDs" });
  const detail = h("div", { id: "stu-detail" });
  const markCurrent = () => list.querySelectorAll("button").forEach((b) => b.setAttribute("aria-current", String(b.textContent === state.studentSel)));
  async function doSearch() {
    const res = await post("/api/students/search", { query: search.value, term_id: term });
    list.replaceChildren(...res.student_ids.map((id) => h("li", {}, h("button", { type: "button", onclick: () => load(id) }, id))));
    if (!res.student_ids.length) list.replaceChildren(h("li", { class: "muted small" }, "No matches."));
    markCurrent();
  }
  async function load(id) {
    state.studentSel = id;
    markCurrent();
    detail.replaceChildren(h("p", { class: "loading", role: "status" }, "Loading record..."));
    try {
      detail.replaceChildren(...present(studentView(await post("/api/student", { student_id: id, term_id: term }))));
      announce(`Loaded record ${id}`);
    } catch (e) {
      detail.replaceChildren(errorBox(e));
    }
  }
  search.addEventListener("input", () => { clearTimeout(search._t); search._t = setTimeout(doSearch, 200); });
  const searchIcon = h("span", { "aria-hidden": "true" });
  searchIcon.innerHTML = `<svg viewBox="0 0 24 24">${ICONS.search}</svg>`;
  page({ title: "One student", crumb: "Students",
    actions: [selectField("Term", "stu-term", f.terms.map((t) => ({ value: t.term_id, label: t.term_id })), term, (v) => { state.studentTerm = v; route(); })] },
  card(cardHead("Find a student", "Select a pseudonymous ID. Identifiers are sent only in request bodies, never in page addresses."),
    h("div", { class: "field" }, h("label", { for: "stu-q" }, "Pseudonymous student ID"), h("div", { class: "search-box" }, searchIcon.firstChild, search),
      h("span", { id: "stu-help", class: "small muted" }, "Demo data use pseudonymous or synthetic IDs only.")), list),
  h("div", { style: "margin-top:16px" }, detail));
  await doSearch();
  if (state.studentSel) await load(state.studentSel);
}

// One shared grid for all rows, so the bars line up whatever the label length (e.g. "Distinction").
function probBars(probs) {
  return h("div", { class: "prob-bars" }, Object.entries(probs).reverse().map(([lab, p]) => h("div", { class: "prob-bar" }, h("span", { class: "lab" }, lab),
    h("span", { class: "track", role: "img", "aria-label": `${lab}: ${fmt.pct(p, 0)}` }, h("span", { class: "fill", style: `width:${(p * 100).toFixed(1)}%` })),
    h("span", { class: "num" }, fmt.pct(p, 0)))));
}

// Predicted mark (0-100) with its likely range drawn on a 0-100 track.
function scoreCard(sp) {
  const clamp = (v) => Math.max(0, Math.min(100, v));
  const [lo, hi] = sp.interval;
  const cov = sp.nominal_coverage != null ? `${fmt.pct(sp.nominal_coverage, 0)} ` : "";
  return h("div", { class: "subcard" }, h("h3", {}, markTitle(sp.kind)),
    h("p", { class: "kpi" }, h("span", { class: "value" }, fmt.num(sp.value, 1)),
      h("span", { class: "label" }, "predicted, out of 100", tip(`The line marks the estimate. The shaded part is the ${cov}interval: the likely range for this student's ${sp.kind === "external" ? "final mark" : "coursework score"}.`))),
    h("div", { class: "range", role: "img", "aria-label": `Estimate ${fmt.num(sp.value, 1)} out of 100, likely range ${fmt.num(lo, 1)} to ${fmt.num(hi, 1)}` },
      h("span", { class: "band", style: `left:${clamp(lo)}%;width:${clamp(hi) - clamp(lo)}%` }), h("span", { class: "mark", style: `left:${clamp(sp.value)}%` })),
    h("div", { class: "range-scale", "aria-hidden": "true" }, h("span", {}, "0"), h("span", {}, "50"), h("span", {}, "100")),
    h("p", { class: "small", style: "margin:10px 0 0" }, `Likely range ${fmt.num(lo, 1)} to ${fmt.num(hi, 1)} (${cov}interval).`));
}

// Suggested actions for an advisor: rules in studentpred/advice.py, shared with the PDF report.
// The advisor reviews the suggestions: accept or reject each one (or all), add their own, and save. Saved reviews are
// stored on this computer (studentpred/reviews.py) and the PDF report then uses the agreed list.
const ADVISOR_KEY = "studentpred.advisorName";
const loadName = () => { try { return localStorage.getItem(ADVISOR_KEY) || ""; } catch { return ""; } };
const keepName = (v) => { try { localStorage.setItem(ADVISOR_KEY, v); } catch { /* storage blocked: the name is still sent */ } };

// Same rule as reviews.action_key, so each action has its own id even if the server sends none (an older server
// process): without it, every action shared one id and a single click rejected all of them.
const actionKey = (title) => String(title).toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 60);

function actionsCard(adv, ctx) {
  const suggested = (adv?.actions || []).map((a, i) => ({ ...a, key: a.key || actionKey(a.title) || `action-${i}` }));
  const rid = `${ctx.enrollment_id}|${ctx.checkpoint}`;
  let saved = (ctx.d.reviews || {})[rid] || null;
  const st = { decisions: {}, manual: [], dirty: false };
  const reset = () => {
    suggested.forEach((a) => { st.decisions[a.key] = saved?.decisions?.[a.key]?.status || "pending"; });
    st.manual = (saved?.manual || []).map((m) => ({ ...m }));
    st.dirty = false;
  };
  reset();
  const kindLabel = { priority: "Priority", support: "Support", strength: "Strength", routine: "Routine", manual: "Added by advisor" };
  const badge = h("span", { class: "badge neutral" });
  const statusLine = h("p", { class: "small muted", style: "margin:0 0 10px" });
  const listWrap = h("div", {});
  const manualWrap = h("div", {});
  const msg = h("div", { role: "status", class: "small", style: "margin-top:8px" });
  const uid = rid.replace(/[^A-Za-z0-9]+/g, "-");

  const draw = () => {
    const n = { accepted: 0, rejected: 0, pending: 0 };
    suggested.forEach((a) => { n[st.decisions[a.key]] += 1; });
    badge.className = `badge ${saved ? "true" : "neutral"}`;
    badge.textContent = saved ? "Reviewed" : "Not reviewed";
    statusLine.textContent = (saved ? `Reviewed by ${saved.reviewed_by} on ${saved.reviewed_at.slice(0, 10)}. ` : "Not reviewed by an advisor yet. ")
      + `${n.accepted} accepted, ${n.rejected} rejected, ${n.pending} to decide` + (st.manual.length ? `, ${st.manual.length} added` : "") + "."
      + (st.dirty ? " Unsaved changes." : "");
    listWrap.replaceChildren(suggested.length ? h("ol", { class: "act-list" }, suggested.map((a) => {
      const s = st.decisions[a.key];
      const set = (v) => { st.decisions[a.key] = s === v ? "pending" : v; st.dirty = true; draw(); };
      return h("li", { class: `${a.kind} st-${s}`, "aria-label": `${kindLabel[a.kind] || ""} action, ${s === "pending" ? "not decided" : s}` },
        h("span", {}, h("span", { class: "act-title" }, a.title), h("span", { class: "act-detail" }, a.detail),
          a.because ? h("span", { class: "act-why" }, `Why: ${a.because}`) : null,
          h("span", { class: "rev-btns", role: "group", "aria-label": `Decision for: ${a.title}` },
            h("button", { type: "button", class: "rev ok", "aria-pressed": String(s === "accepted"), onclick: () => set("accepted") }, "✓ Accept"),
            h("button", { type: "button", class: "rev no", "aria-pressed": String(s === "rejected"), onclick: () => set("rejected") }, "✕ Reject"))));
    })) : h("p", { class: "muted small" }, "No suggestions for this week."));
    manualWrap.replaceChildren(...(st.manual.length ? [h("p", { class: "rev-sub" }, "Added by the advisor"),
      h("ol", { class: "act-list" }, st.manual.map((m, i) => h("li", { class: "manual st-accepted" },
        h("span", {}, h("span", { class: "act-title" }, m.title), m.detail ? h("span", { class: "act-detail" }, m.detail) : null,
          h("span", { class: "rev-btns" }, h("button", { type: "button", class: "rev no", "aria-label": `Remove: ${m.title}`,
            onclick: () => { st.manual.splice(i, 1); st.dirty = true; draw(); } }, "Remove"))))))] : []));
  };

  const addTitle = h("input", { type: "text", id: `add-t-${uid}`, maxlength: "120", placeholder: "e.g. Book a meeting with the course tutor" });
  const addDetail = h("textarea", { id: `add-d-${uid}`, maxlength: "600", rows: "2", placeholder: "Details (optional)" });
  const addBtn = h("button", { type: "button", class: "btn secondary", onclick: () => {
    const title = addTitle.value.trim();
    if (!title) { addTitle.focus(); return; }
    if (st.manual.length >= 10) { msg.replaceChildren(h("span", { class: "muted" }, "At most 10 added actions per week.")); return; }
    st.manual.push({ title, detail: addDetail.value.trim() });
    addTitle.value = ""; addDetail.value = ""; st.dirty = true; draw(); addTitle.focus();
  } }, "Add action");
  const addForm = h("details", { class: "rev-add" }, h("summary", {}, "Add your own action"),
    h("div", { class: "field" }, h("label", { for: `add-t-${uid}` }, "Action"), addTitle),
    h("div", { class: "field" }, h("label", { for: `add-d-${uid}` }, "Details"), addDetail), h("div", { class: "btn-row" }, addBtn));

  const who = h("input", { type: "text", id: `rev-by-${uid}`, maxlength: "80", value: loadName() || saved?.reviewed_by || "", placeholder: "Your name" });
  const saveBtn = h("button", { type: "button", class: "btn", onclick: async () => {
    const name = who.value.trim();
    if (name.length < 2) { msg.replaceChildren(h("span", { class: "muted" }, "Enter your name before saving, so the review is signed.")); who.focus(); return; }
    saveBtn.disabled = true;
    try {
      const res = await post("/api/student/review", { student_id: ctx.d.student_id, term_id: ctx.d.term_id, enrollment_id: String(ctx.enrollment_id),
        checkpoint: ctx.checkpoint, reviewed_by: name, decisions: st.decisions, manual: st.manual });
      keepName(name);
      ctx.d.reviews = { ...(ctx.d.reviews || {}), [rid]: res.review };
      saved = res.review;
      reset(); draw();
      msg.replaceChildren(h("span", { class: "rev-ok" }, "Saved. The PDF report now uses this list."));
      announce("Review saved");
    } catch (e) {
      msg.replaceChildren(errorBox(e));
    } finally {
      saveBtn.disabled = false;
    }
  } }, "Save review");
  const acceptAll = h("button", { type: "button", class: "btn secondary", disabled: suggested.length ? null : true,
    onclick: () => { suggested.forEach((a) => { st.decisions[a.key] = "accepted"; }); st.dirty = true; draw(); } }, "Accept all");
  const undo = h("button", { type: "button", class: "linkbtn", onclick: () => { reset(); draw(); msg.replaceChildren(); } }, "Undo changes");

  draw();
  return h("div", { class: "subcard review" },
    h("div", { class: "rev-head" }, h("h3", {}, "Actions to help student"), badge), statusLine, listWrap, manualWrap, addForm,
    h("div", { class: "rev-foot" }, h("div", { class: "field" }, h("label", { for: `rev-by-${uid}` }, "Reviewed by"), who),
      h("div", { class: "btn-row" }, acceptAll, saveBtn, undo)), msg,
    h("p", { class: "small muted foot" }, "Suggestions come from fixed rules based on the reasons shown. The advisor decides what fits: accept or reject each one, add your own, then save. They are not proven to change the outcome."));
}

async function downloadReport(d, weeks, btn) {
  const label = btn.querySelector(".lbl");
  btn.disabled = true;
  label.textContent = "Preparing PDF...";
  try {
    const res = await fetch("/api/student/report", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ student_id: d.student_id, term_id: d.term_id, weeks }) });
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || `The report could not be created (${res.status}).`);
    const name = (res.headers.get("content-disposition") || "").match(/filename="([^"]+)"/)?.[1] || "student-report.pdf";
    const url = URL.createObjectURL(await res.blob());
    const a = h("a", { href: url, download: name, style: "display:none" });
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
    announce("PDF report downloaded");
  } catch (e) {
    btn.after(errorBox(e));
  } finally {
    btn.disabled = false;
    label.textContent = "Download PDF report";
  }
}

function studentView(d) {
  const weeks = {}; // enrollment_id -> week shown on screen; the PDF report uses the same weeks
  const dl = h("button", { type: "button", class: "btn", title: "A plain-language report for the week shown in each course",
    onclick: () => downloadReport(d, weeks, dl) });
  dl.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 4v11m0 0-4-4m4 4 4-4"/><path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/></svg>';
  dl.append(h("span", { class: "lbl" }, "Download PDF report"));
  const out = [h("div", { class: "record-bar" }, h("p", { class: "note" }, `Record ${d.student_id}, term ${d.term_id}. ${d.scope_note}`),
    h("div", { class: "btn-row" }, dl))];
  if (d.term_gpa_supported && d.term_gpa.length) {
    const x = d.term_gpa.map((g) => g.checkpoint);
    out.push(card(lineChart({ title: "Predicted term GPA by checkpoint (median and interval)", x,
      series: [{ name: "Predicted GPA", values: d.term_gpa.map((g) => (g.insufficient_history ? null : g.value)), color: COLORS.teal }],
      band: { lo: d.term_gpa.map((g) => g.interval[0]), hi: d.term_gpa.map((g) => g.interval[1]), name: "Prediction interval", color: COLORS.tint },
      yDomain: [0, 4], valueFormat: (v) => fmt.num(v, 2), yLabel: "GPA (4.0 scale)",
      note: d.retrospective_term_gpa != null ? `Retrospective: the actual term GPA was ${fmt.num(d.retrospective_term_gpa)} (known only after the term).` : "" })));
  } else if (!d.term_gpa_supported) {
    out.push(unsupported("Term GPA", "This dataset has no GPA, so no GPA estimate is produced."));
  }
  d.courses.forEach((c) => {
    const tr = c.trajectory;
    // open at the checkpoint selected on the Class view page when this course has it, otherwise the latest one
    const atCohortCk = tr.findIndex((t) => t.checkpoint === state.checkpoint);
    const pickIdx = { i: atCohortCk >= 0 ? atCohortCk : tr.length - 1 };
    const body = h("div", {});
    const render = () => {
      const t = tr[pickIdx.i];
      weeks[c.enrollment_id] = t.checkpoint;
      const p = t.prediction;
      const rk = p?.outputs?.risk_fw || {};
      const lt = p?.outputs?.letter || {};
      const sp = p?.outputs?.score_proxy || {};
      const factors = (rk.top_factors || []).map((f) => h("div", { class: "factor" },
        h("span", {}, f.label, " ", f.controllable ? h("span", { class: "tag ctrl" }, "can change") : h("span", { class: "tag" }, "background / fixed"),
          h("span", { class: "small muted", style: "display:block" }, `Main inputs: ${(f.main_features || []).join(", ")}`)),
        h("span", { class: f.contribution > 0 ? "dir-up" : "dir-down" }, f.contribution > 0 ? "↑ raises risk" : "↓ lowers risk")));
      const ev = Object.entries(t.evidence).filter(([, v]) => v !== null).map(([k, v]) => h("tr", {}, h("th", { scope: "row" }, k), h("td", { class: "num" }, fmt.num(v, 2))));
      const scoreBox = sp.status === "ok" ? scoreCard(sp)
        : sp.status === "no_signal" ? h("div", { class: "subcard" }, h("h3", {}, markTitle(sp.kind)), h("div", { class: "empty" }, sp.note || "No estimate at this week.")) : null;
      body.replaceChildren(...present([
        h("div", { class: "grid cols-3 stu-grid", style: "margin-top:14px" },
          h("div", { class: "subcard" }, h("h3", {}, `Risk at week ${t.checkpoint}`),
            rk.status === "ok" ? h("div", {}, h("p", { class: "kpi" }, h("span", { class: "value" }, fmt.prob(rk.probability)),
              h("span", { class: "label" }, rk.calibrated ? `calibrated (${rk.calibration_method})` : rk.calibration_method, tip("Calibrated means the chance can be read literally: of students shown 30%, about 3 in 10 had the event."))),
            tierBadge(rk.tier), h("p", { class: "small" }, h("strong", {}, "Event: "), rk.event_definition), h("p", { class: "small muted" }, `Model ${rk.model}. `, statusBadge("provisional"), " tier thresholds."))
              : rk.status === "insufficient_history" || rk.status === "no_signal" ? h("div", { class: "callout warn" }, h("span", {}, rk.note, ` Baseline: ${fmt.pct(rk.course_baseline_probability, 0)}.`))
                : h("div", { class: "empty" }, rk.reason || rk.status)),
          h("div", { class: "subcard" }, h("h3", {}, lt.kind === "proxy" ? "Outcome probabilities (proxy)" : "Letter-grade probabilities"),
            lt.probabilities ? probBars(lt.probabilities) : h("div", { class: "empty" }, lt.reason || "Not available"),
            lt.predicted_grade ? h("p", { class: "small", style: "margin:10px 0 0" }, h("strong", {}, "Predicted grade: "), lt.predicted_grade,
              lt.grade_rule && lt.grade_rule !== "argmax" ? tip(`For this dataset the predicted grade is the ${lt.grade_rule === "median" ? "median" : "probability-weighted average"} of the chances above, not just the tallest bar (most likely: ${lt.most_likely}). It lands closer to the real grade on average.`) : null) : null,
            lt.p_C_or_better != null ? h("p", { class: "small" }, `P(C or better) = ${fmt.pct(lt.p_C_or_better, 0)}`) : null,
            lt.p_passing != null ? h("p", { class: "small" }, `P(passing outcome) = ${fmt.pct(lt.p_passing, 0)}`) : null,
            lt.conditional_note ? h("p", { class: "small muted" }, lt.conditional_note) : null,
            lt.band_fallback ? h("p", { class: "small muted" }, "Sparse grades: modelled on 5 bands and expanded with training frequencies.") : null,
            lt.calibration ? h("p", { class: "small muted" }, `Probabilities: ${lt.calibration}.`) : null),
          scoreBox),
        h("div", { class: "grid cols-2 stu-grid" },
          h("div", { class: "subcard" }, h("h3", {}, "Main reasons (model view)"), factors.length ? factors : h("p", { class: "muted small" }, "No explanation available."),
            h("p", { class: "small muted foot" }, "Directions compare this student with the model's average training case, grouped into plain-language areas. ",
              (rk.top_factors?.[0]?.method || "") + ". Reasons describe the model, not causes.")),
          actionsCard(t.advice, { d, enrollment_id: c.enrollment_id, checkpoint: t.checkpoint })),
        p?.warnings?.length ? h("div", { class: "callout warn small", style: "margin-top:14px" }, h("span", {}, h("strong", {}, "Data-quality warnings: "), p.warnings.join(" "))) : null,
        h("details", { class: "data-table", style: "margin-top:14px" }, h("summary", {}, `Evidence available by the end of week ${t.checkpoint}`), h("div", { class: "table-wrap" }, h("table", {}, h("tbody", {}, ev)))),
        h("p", { class: "note" }, `Model version ${p?.model_version || "n/a"}. ${p?.advisory_notice || ""}`)]));
    };
    const ckButtons = seg(`Checkpoint (${c.course_id})`, tr.map((t, i) => ({ value: i, label: `W${t.checkpoint}` })), pickIdx.i, (v) => {
      pickIdx.i = v;
      ckButtons.querySelectorAll("button").forEach((b, i) => b.setAttribute("aria-pressed", String(i === v)));
      render();
    });
    const series = [{ name: "Risk (fail or withdraw)", values: tr.map((t) => t.prediction?.outputs?.risk_fw?.probability ?? null), color: COLORS.rust }];
    render();
    const ro = c.retrospective_outcome;
    const allCks = state.filters.checkpoints;
    const lastCk = tr[tr.length - 1].checkpoint;
    const gone = lastCk < allCks[allCks.length - 1] ? h("p", { class: "callout info small", style: "margin-bottom:14px" },
      `No predictions after week ${lastCk}: the student was no longer enrolled in this course at later checkpoints (for example, a withdrawal).`) : null;
    out.push(h("section", { class: "block", style: "margin-top:16px" }, card(cardHead(`Course ${c.course_id}`, "Pick a week to see the prediction at that point."), gone,
      lineChart({ title: "Risk trajectory across checkpoints", x: tr.map((t) => t.checkpoint), series, yDomain: [0, 1], valueFormat: (v) => fmt.pct(v, 0), yLabel: "Probability", height: 200 }),
      h("div", { style: "margin-top:14px" }, ckButtons), body,
      h("details", { class: "data-table" }, h("summary", {}, "Retrospective outcome (not available at prediction time)"),
        h("p", { class: "small" }, ro.note, ` Event occurred: ${ro.event === null ? "n/a" : ro.event ? "yes" : "no"}. Grade: ${ro.grade ?? "none (withdrawn or absent)"}.`, ro.final_mark != null ? ` Final mark: ${fmt.num(ro.final_mark, 1)}.` : "")))));
  });
  return out;
}

// ------------------------------------------------------------------ Score a file (Batch)
async function renderBatch() {
  if (!state.status.model) return renderOverview();
  const input = h("input", { type: "file", id: "batch-file", accept: ".csv,text/csv" });
  const report = h("div", { id: "batch-report" });
  const results = h("div", { id: "batch-results" });
  let token = null;
  const steps = ["Prepare a file", "Validate", "Score and download"].map((t, i) => h("li", { class: i === 0 ? "active" : "" }, h("span", { class: "n" }, String(i + 1)), t));
  const setStep = (done) => steps.forEach((li, i) => { li.className = i < done ? "done" : i === done ? "active" : ""; });
  const scoreBtn = h("button", { class: "btn", type: "button", disabled: true }, "Score validated file");
  const validateBtn = h("button", { class: "btn secondary", type: "button" }, "Validate");
  input.addEventListener("change", () => setStep(input.files.length ? 1 : 0));
  validateBtn.addEventListener("click", async () => {
    results.replaceChildren();
    if (!input.files.length) { report.replaceChildren(h("div", { class: "error", style: "margin-top:14px" }, "Choose a CSV file first.")); return; }
    const fd = new FormData();
    fd.append("file", input.files[0]);
    report.replaceChildren(h("p", { class: "loading", role: "status" }, "Validating..."));
    try {
      const res = await api("/api/batch/validate", { method: "POST", body: fd });
      const r = res.report;
      token = res.token;
      scoreBtn.disabled = !r.ok;
      setStep(r.ok ? 2 : 1);
      const mapRows = r.columns.map((c) => h("tr", {}, h("td", { class: "mono" }, c.column), h("td", {}, c.status.replace("_", " "))));
      report.replaceChildren(h("div", { style: "margin-top:16px" }, h("h3", {}, r.ok ? "Validation passed" : "Validation failed"),
        h("p", { class: `callout ${r.ok ? "ok" : "danger"}` }, `${fmt.int(r.n_rows)} rows. ${r.ok ? "Ready to score after you confirm." : "Fix the errors and validate again."}`),
        r.errors.length ? h("ul", { class: "list-plain", style: "margin-top:10px" }, r.errors.map((e) => h("li", {}, e))) : null,
        r.warnings.length ? h("div", { class: "callout warn small", style: "margin-top:10px" }, h("ul", { class: "list-plain" }, r.warnings.map((e) => h("li", {}, e)))) : null,
        h("details", { class: "data-table" }, h("summary", {}, "Column mapping"), h("div", { class: "table-wrap" }, h("table", {}, h("thead", {}, h("tr", {}, h("th", {}, "Column"), h("th", {}, "Status"))), h("tbody", {}, mapRows)))),
        h("p", { class: "note" }, res.note)));
      announce(r.ok ? "Validation passed" : "Validation failed");
    } catch (e) {
      report.replaceChildren(errorBox(e));
    }
  });
  scoreBtn.addEventListener("click", async () => {
    scoreBtn.disabled = true;
    results.replaceChildren(h("p", { class: "loading", role: "status" }, "Scoring..."));
    try {
      const res = await post("/api/batch/score", { token, explain: false });
      const rows = res.records.slice(0, 50).map((r) => {
        const rk = r.outputs.risk_fw, lt = r.outputs.letter, gp = r.outputs.term_gpa;
        return h("tr", {}, h("td", { class: "mono" }, r.student_id), h("td", {}, r.course_id), h("td", { class: "num" }, `W${r.checkpoint}`),
          h("td", { class: "num" }, rk.status === "ok" ? fmt.prob(rk.probability) : rk.status), h("td", {}, rk.tier ? tierBadge(rk.tier) : ""),
          h("td", {}, lt.predicted_grade || lt.most_likely || lt.status), h("td", { class: "num" }, gp.status === "ok" ? `${fmt.num(gp.value)} (${fmt.num(gp.interval[0])}-${fmt.num(gp.interval[1])})` : gp.status));
      });
      const dl = h("button", { class: "btn", type: "button" }, "Download results CSV");
      dl.addEventListener("click", async () => {
        const resp = await fetch("/api/batch/download", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ token: res.download_token }) });
        const blob = await resp.blob();
        const a = h("a", { href: URL.createObjectURL(blob), download: "predictions.csv" });
        document.body.append(a); a.click(); a.remove();
      });
      setStep(3);
      results.replaceChildren(h("div", { style: "margin-top:16px" }, h("h3", {}, "Results"),
        h("p", {}, `Scored ${res.summary.rows} rows. Status counts: ${Object.entries(res.summary.by_status).map(([k, v]) => `${k} ${v}`).join(", ")}.`),
        h("p", { class: "note", style: "margin:0 0 12px" }, "Tiers in a batch are relative to the rows in this file (per term). Every flag requires human review."),
        h("div", { class: "btn-row" }, dl),
        h("div", { class: "table-wrap", style: "margin-top:14px" }, h("table", {}, h("thead", {}, h("tr", {}, ["Student", "Course", "Week", "Risk", "Tier", "Predicted grade", "Term GPA (interval)"].map((x, i) => h("th", { class: [2, 3, 6].includes(i) ? "num" : null }, x)))), h("tbody", {}, rows))),
        res.records.length > 50 ? h("p", { class: "note" }, "Showing the first 50 rows; the CSV has all rows.") : null));
      announce("Scoring finished");
    } catch (e) {
      results.replaceChildren(errorBox(e));
    } finally {
      scoreBtn.disabled = false;
    }
  });
  page({ title: "Score a file", crumb: "Tools",
    lede: "Upload checkpoint snapshot rows for the loaded model's dataset. Files stay on this computer; nothing is sent to a remote service.",
    actions: [h("a", { class: "btn ghost", href: "/api/batch/template", download: "snapshot_template.csv" }, "Download column template")] },
  h("ol", { class: "steps", "aria-label": "Progress" }, steps),
  card(cardHead("1. Prepare a file", "Start from the template, or create snapshots from a dataset with the command line:"),
    h("pre", { class: "mono" }, `python -m studentpred snapshots --dataset ${state.status.active_dataset} --checkpoint 8 --out week8.csv`),
    h("div", { class: "btn-row" }, h("a", { class: "btn secondary", href: "/api/batch/template", download: "snapshot_template.csv" }, "Download column template"))),
  card(cardHead("2. Validate", "Checks every column and row before anything is scored."),
    h("div", { class: "field drop" }, h("label", { for: "batch-file" }, "Snapshot CSV file"), input),
    h("div", { class: "btn-row", style: "margin-top:14px" }, validateBtn), report),
  card(cardHead("3. Score and download", "Available once the file passes validation."), h("div", { class: "btn-row" }, scoreBtn), results));
}

// ------------------------------------------------------------------ Model quality (Evaluation)
const PRIMARY = { risk: ["pr_auc", "roc_auc", "brier", "calibration_intercept", "calibration_slope", "precision_at_capacity", "recall_at_capacity", "ece"],
  ordinal: ["qwk", "macro_f1", "within_one", "accuracy", "brier", "log_loss"], regression: ["mae", "rmse", "r2", "coverage", "mean_width"] };
const MAIN_METRIC = { risk: "pr_auc", ordinal: "qwk", regression: "mae" };
const METRIC_LABELS = { pr_auc: "PR-AUC", roc_auc: "ROC-AUC", brier: "Brier (lower better)", calibration_intercept: "Calibration intercept (0 ideal)",
  calibration_slope: "Calibration slope (1 ideal)", precision_at_capacity: "Precision at capacity", recall_at_capacity: "Recall at capacity",
  ece: "Calibration error (lower better)", qwk: "Weighted kappa", macro_f1: "Macro-F1", within_one: "Within one grade", accuracy: "Exact accuracy",
  log_loss: "Log loss (lower better)", mae: "MAE (lower better)", rmse: "RMSE (lower better)", r2: "R squared", coverage: "Interval coverage",
  mean_width: "Mean interval width" };
const METRIC_TIPS = {
  pr_auc: "How well the model ranks students who later had the event above those who did not, judged on the flagged group. Higher is better; the event rate is the no-skill level.",
  qwk: "Agreement with the actual grade, with partial credit for near misses. 1 = perfect, 0 = chance.",
  mae: "Average size of the error, in the outcome's own units. Lower is better.",
};
const GLOSSARY = {
  risk: "PR-AUC: how well the model ranks students who later had the event above those who did not, judged on the flagged group (higher is better; the event rate is the no-skill level). ROC-AUC: ranking quality overall (0.5 = chance). Brier: average squared error of the probabilities. Calibration intercept and slope: whether probabilities mean what they say. Precision and recall at capacity: of the students advisors could contact, how many had the event, and how many of all events they would reach.",
  ordinal: "Weighted kappa: agreement with the actual grade, giving partial credit for near misses (1 = perfect, 0 = chance). Macro-F1: average accuracy across grades, so rare grades count equally. Within one grade: share predicted within one step of the actual grade.",
  regression: "MAE: average absolute error in the outcome's units. Interval coverage: share of actual outcomes inside the prediction interval; it should be close to the nominal level." };

async function renderEvaluation() {
  if (!state.status.model) return renderOverview();
  const { evaluation: ev, manifest, alerts: evAlerts = {} } = await api("/api/evaluation");
  const cks = Object.keys(ev.checkpoints);
  state.evalCk = cks.includes(state.evalCk) ? state.evalCk : cks[Math.min(2, cks.length - 1)];
  const ckEval = ev.checkpoints[state.evalCk];
  const skipped = Object.entries(ckEval.skipped_heads || {});
  const skippedNote = skipped.length ? h("p", { class: "callout warn small", style: "margin-bottom:16px" }, h("span", {}, h("strong", {}, `Not trained at week ${state.evalCk}: `),
    skipped.map(([k, r]) => `${TARGET_TITLES[k] || k}: ${r}`).join(" "))) : null;
  const weekSeg = seg("Week", cks.map((k) => ({ value: k, label: `W${k}` })), state.evalCk, (v) => { state.evalCk = v; route(); });
  const heads = Object.keys(ckEval.heads);
  const lede = "Baselines and models per checkpoint, kept separate by split. Public or synthetic results never validate an AURAK model.";
  if (!heads.length) {
    page({ title: "Model quality", crumb: "Tools", lede: "No model could be trained at this checkpoint.", actions: [weekSeg] }, skippedNote);
    return;
  }
  state.evalHead = heads.includes(state.evalHead) ? state.evalHead : heads[0];
  const he = ckEval.heads[state.evalHead];
  const keys = PRIMARY[he.kind];
  const actions = [weekSeg, selectField("Output", "eval-head", heads.map((x) => ({ value: x, label: TARGET_TITLES[x] || x })), state.evalHead, (v) => { state.evalHead = v; route(); })];
  const rows = [];
  for (const m of ["B0", "B1", "C1", "E1", "E2"]) {
    for (const sp of ["train", "calibration", "test"]) {
      const mm = he.models[m]?.[sp];
      if (!mm) continue;
      const ci = mm.ci95 || {};
      rows.push(h("tr", {}, h("th", { scope: "row" }, `${m}${m === he.selected_model ? " (selected)" : ""}`), h("td", {}, sp === "train" ? "train (in-sample, optimistic)" : sp === "calibration" ? "calibration (used for selection)" : "held-out test"),
        h("td", { class: "num" }, fmt.int(mm.n)), ...keys.map((k) => h("td", { class: "num" }, mm[k] == null ? "n/a" : fmt.num(mm[k], 3), ci[k] ? h("div", { class: "small muted" }, `[${fmt.num(ci[k][0], 3)}, ${fmt.num(ci[k][1], 3)}]`) : null))));
    }
  }
  const hist = he.test_by_student_history || {};
  const histText = Object.entries(hist).map(([g, v]) => `${g.replace("_", " ")}: n=${v.n}${v.note ? ` (${v.note})` : ", " + Object.entries(v).filter(([k]) => !["n", "students"].includes(k)).map(([k, x]) => `${METRIC_LABELS[k] || k.replace("_", " ")} ${x == null ? "n/a" : typeof x === "number" ? (Number.isInteger(x) ? x : fmt.num(x, 3)) : x}`).join(", ")}`).join("; ");
  const mk = MAIN_METRIC[he.kind];
  const sel = he.models[he.selected_model];
  const selCi = sel?.test?.ci95?.[mk];
  const hasFairness = he.kind === "risk";
  const jumpTo = (id) => document.getElementById(id)?.scrollIntoView({ behavior: "smooth", block: "start" });
  const jump = h("nav", { class: "jump", "aria-label": "On this page" }, [["Summary", "eval-summary"], ["Charts", "eval-charts"],
    hasFairness ? ["Fairness", "eval-fairness"] : null, he.course_transfer ? ["Course transfer", "eval-transfer"] : null, ["Technical details", "eval-tech"]]
    .filter(Boolean).map(([t, id]) => h("button", { type: "button", onclick: () => jumpTo(id) }, t)));

  const parts = [jump,
    manifest.test_term_note ? h("p", { class: "callout warn small", style: "margin-bottom:16px" }, manifest.test_term_note) : null,
    skippedNote,
    block(null, "eval-summary", card(cardHead(TARGET_TITLES[state.evalHead] || state.evalHead, `Week ${state.evalCk} · held-out test results`),
      h("div", { class: "grid cols-3" },
        h("div", { class: "subcard" }, h("p", { class: "small muted", style: "margin:0 0 6px" }, `${METRIC_LABELS[mk] || mk}, selected model`, METRIC_TIPS[mk] ? tip(METRIC_TIPS[mk]) : null),
          h("div", { class: "bignum" }, sel?.test?.[mk] == null ? "n/a" : fmt.num(sel.test[mk], 3)),
          h("div", { class: "bignum-ci" }, selCi ? `95% interval ${fmt.num(selCi[0], 3)} to ${fmt.num(selCi[1], 3)}` : he.kind === "regression" ? "Lower is better." : "Higher is better.")),
        h("div", { class: "subcard" }, h("p", { class: "small muted", style: "margin:0 0 6px" }, "Selected model", tip("B0 is a simple baseline rule, B1 a simple statistical model, C1 gradient boosting, E1 (risk only) the average of B1 and C1, and E2 (risk only) the average of B1, C1 and a random forest. The simplest model that does the job is kept.")),
          h("div", { class: "bignum" }, he.selected_model), h("p", { class: "small", style: "margin:6px 0 0" }, he.selection_reason)),
        h("div", { class: "subcard" }, h("p", { class: "small muted", style: "margin:0 0 6px" }, "Test students and records"),
          h("div", { class: "bignum" }, sel?.test?.n == null ? "n/a" : fmt.int(sel.test.n)), h("p", { class: "small muted", style: "margin:6px 0 0" }, "Scored once per training run, never used to choose the model."))),
      ...alertBoxes(evAlerts[state.evalCk]?.[state.evalHead]),
      he.no_skill ? h("p", { class: "callout warn small" }, "No model showed skill on the calibration term at this checkpoint: the app shows a labelled baseline instead of individual predictions.") : null,
      he.feature_choice ? h("p", { class: "note" }, h("strong", {}, "Features: "), he.feature_choice) : null,
      histText ? h("p", { class: "note" }, h("strong", {}, "New vs returning students (selected model, test term): "), histText) : null,
      h("p", { class: "note" }, `${manifest.is_synthetic ? "SYNTHETIC data: these numbers only show the pipeline runs. " : ""}Split: ${manifest.split.description}. Training rows are in-sample; selection and calibration use the calibration term; the test term is scored once per training run. 95% intervals come from resampling students in the test term.`),
      h("details", { class: "data-table", style: "margin-top:14px" }, h("summary", {}, "Show all numbers (every model and split)"),
        h("div", { class: "table-wrap" }, h("table", {}, h("thead", {}, h("tr", {}, h("th", {}, "Model"), h("th", {}, "Split"), h("th", { class: "num" }, "n"), ...keys.map((k) => h("th", { class: "num" }, METRIC_LABELS[k] || k)))), h("tbody", {}, rows))),
        h("p", { class: "note" }, GLOSSARY[he.kind]),
        he.info?.calibration_checks ? h("p", { class: "note" }, h("strong", {}, "Calibration checks: "), Object.entries(he.info.calibration_checks).map(([m, n]) => `${m}: ${n}`).join("; ")) : null,
        he.eligibility ? h("p", { class: "note" }, h("strong", {}, "Qualification on the calibration term: "), Object.entries(he.eligibility).map(([m, n]) => `${m} ${n}`).join("; ")) : null)))];

  // trend of the main metric across checkpoints on the test term, then head-specific charts
  const trendX = cks.filter((k) => ev.checkpoints[k].heads[state.evalHead]).map(Number);
  // drops at other weeks for this output, headline only (the selected week's full explanation is in the summary above)
  const otherWeeks = trendX.filter((k) => String(k) !== String(state.evalCk))
    .flatMap((k) => (evAlerts[k]?.[state.evalHead] || []).filter((a) => a.metric !== "calibration_slope").map((a) => h("li", {}, h("strong", {}, a.headline), " Open week ", `W${k}`, " for the explanation.")));
  const charts = [card(lineChart({ title: `Held-out test ${METRIC_LABELS[mk] || mk} by checkpoint`, x: trendX,
    series: ["B0", "B1", "C1", "E1", "E2"].filter((m) => he.models[m]).map((m) => ({ name: m, color: MODEL_COLORS[m], values: trendX.map((k) => ev.checkpoints[k].heads[state.evalHead].models[m]?.test?.[mk] ?? null) })),
    valueFormat: (v) => fmt.num(v, 2), yLabel: METRIC_LABELS[mk] || mk, note: he.kind === "regression" ? "Lower is better for MAE." : "Higher is better." }),
    otherWeeks.length ? h("div", { class: "callout warn small alert", style: "margin-top:12px" }, h("span", {}, h("strong", {}, "Other weeks where the selected model's results get worse: "),
      h("ul", { class: "list-plain", style: "margin:6px 0 0" }, otherWeeks))) : null)];
  if (he.kind === "risk") {
    charts.push(h("div", { class: "grid cols-2" },
      card(calibrationChart({ title: `Calibration on the test term (${he.selected_model})`, points: sel.calibration_curve || [],
        note: `Calibration method: ${he.info.calibration_method}. Intercept ${fmt.num(sel.test.calibration_intercept, 2)} (0 is ideal), slope ${fmt.num(sel.test.calibration_slope, 2)} (1 is ideal).` })),
      card(lineChart({ title: "Decision curve (net benefit by threshold)", x: (sel.decision_curve || []).map((d) => d.threshold),
        series: [{ name: "Model", values: sel.decision_curve.map((d) => d.net_benefit_model), color: COLORS.teal },
          { name: "Contact everyone", values: sel.decision_curve.map((d) => d.net_benefit_treat_all), color: COLORS.grey, dash: "5 4" },
          { name: "Contact no one", values: sel.decision_curve.map(() => 0), color: COLORS.pine, dash: "2 3" }],
        xLabel: "Probability threshold for contacting a student", valueFormat: (v) => fmt.num(v, 3), xFormat: (v) => v.toFixed(2), yLabel: "Net benefit",
        yDomain: [-0.05, Math.max(0.05, ...sel.decision_curve.map((d) => Math.max(d.net_benefit_model, d.net_benefit_treat_all))) * 1.15],
        note: "Above both reference lines means acting on the model adds value at that threshold. Values below -0.05 are pinned to the bottom edge." }))));
  } else if (he.kind === "ordinal" && sel.confusion_matrix) {
    charts.push(card(heatmap({ title: `Confusion matrix on the test term (${he.selected_model})`, labels: he.labels, matrix: sel.confusion_matrix,
      note: `Within-one-grade accuracy ${fmt.pct(sel.test.within_one, 1)}; quadratic weighted kappa ${fmt.num(sel.test.qwk, 3)}.` })));
  } else if (he.kind === "regression") {
    charts.push(card(cardHead(["Interval coverage", tip("The share of actual outcomes that fell inside the predicted range. It should be close to the stated level.")]), h("p", { style: "margin:0" },
      `Nominal coverage ${fmt.pct(he.nominal_coverage)}. Observed test coverage for the selected model: ${fmt.pct(sel.test.coverage, 1)} with mean width ${fmt.num(sel.test.mean_width, 2)}.`)));
  }
  parts.push(block("Charts", "eval-charts", ...charts));
  if (hasFairness) {
    let fair;
    if (he.fairness) fair = fairnessCard(he.fairness);
    else if (state.evalHead === "risk_fw") fair = card(cardHead("Subgroup audit (test term)"),
      h("p", { class: "callout warn" }, "Not run: this dataset provides no audit attributes for these students, and the app never infers protected attributes. A fairness audit is still required before any use."));
    else fair = h("p", { class: "note" }, "The subgroup audit is run for the primary risk event (fail or withdrawal); see that output.");
    parts.push(block("Fairness", "eval-fairness", fair));
  }
  if (he.course_transfer) parts.push(block("Course transfer", "eval-transfer", h("details", { class: "card" }, h("summary", {}, "Course-transfer check", h("span", { class: "sub" }, he.course_transfer.description)),
    h("div", { class: "table-wrap" }, h("table", {}, h("thead", {}, h("tr", {}, ["Held-out courses", "n", "PR-AUC unseen", "PR-AUC unseen, no history", "PR-AUC seen", "ROC-AUC unseen", "ROC-AUC unseen, no history", "ROC-AUC seen"].map((x, i) => h("th", { class: i ? "num" : null }, x)))),
      h("tbody", {}, he.course_transfer.results.map((r) => h("tr", {}, h("td", {}, r.held_out_courses.join(", ")), h("td", { class: "num" }, r.n_test),
        h("td", { class: "num" }, fmt.num(r.unseen_course_pr_auc, 3)), h("td", { class: "num" }, fmt.num(r.unseen_course_no_history_pr_auc, 3)), h("td", { class: "num" }, fmt.num(r.seen_course_pr_auc, 3)),
        h("td", { class: "num" }, fmt.num(r.unseen_course_roc_auc, 3)), h("td", { class: "num" }, fmt.num(r.unseen_course_no_history_roc_auc, 3)), h("td", { class: "num" }, fmt.num(r.seen_course_roc_auc, 3))))))))));
  parts.push(block("Technical details", "eval-tech", h("details", { class: "card" }, h("summary", {}, "Training details for this head", h("span", { class: "sub" }, "Raw settings and fitted values, as stored with the model.")),
    h("pre", { class: "mono", style: "white-space:pre-wrap" }, JSON.stringify(he.info, null, 2)))));
  page({ title: "Model quality", crumb: "Tools", lede, actions }, ...parts);
}

function fairnessCard(f) {
  const blocks = Object.entries(f.attributes).map(([attr, a]) => h("div", { style: "margin-top:16px" }, h("h3", {}, attr),
    a.groups.length ? h("div", { class: "table-wrap" }, h("table", {}, h("thead", {}, h("tr", {}, ["Group", "n", "Event rate", "Mean predicted", "Calibration gap", "Recall at threshold", "False-positive rate"].concat(f.high_tier_reported ? ["Share in High tier", "Recall in High tier"] : [], ["PR-AUC", "ABROCA vs rest"]).map((x, i) => h("th", { class: i ? "num" : null }, x)))),
      h("tbody", {}, a.groups.map((g) => h("tr", {}, h("td", {}, g.group), h("td", { class: "num" }, fmt.int(g.n)), h("td", { class: "num" }, fmt.pct(g.event_rate, 1)),
        h("td", { class: "num" }, fmt.pct(g.mean_predicted, 1)), h("td", { class: "num" }, fmt.num(g.calibration_in_the_large, 3)), h("td", { class: "num" }, fmt.pct(g.recall_at_threshold, 1)),
        h("td", { class: "num" }, fmt.pct(g.false_positive_rate, 1)),
        f.high_tier_reported ? h("td", { class: "num" }, fmt.pct(g.high_tier_rate, 1)) : null, f.high_tier_reported ? h("td", { class: "num" }, fmt.pct(g.recall_high_tier, 1)) : null,
        h("td", { class: "num" }, fmt.num(g.pr_auc, 3)), h("td", { class: "num" }, fmt.num(g.abroca_vs_rest, 3))))))) : h("p", { class: "muted small" }, "No group large enough to report."),
    a.suppressed.length ? h("p", { class: "note" }, `Suppressed (too small to be stable): ${a.suppressed.map((x) => x.group).join(", ")}.`) : null));
  return card(cardHead(["Subgroup audit (test term)", tip("Checks whether the model works about equally well for different groups of students. Group details are used only here, never as model inputs.")],
    `Protected attributes are used only here, never as model inputs. "At threshold" columns use the Elevated cut-off (${fmt.pct(f.threshold)})${f.high_tier_reported ? "; \"High tier\" columns use the capacity-limited review list, assigned per term as on the Class view page" : ""}. Groups need at least ${f.min_group_size} students and ${f.min_group_events} events and non-events.`), ...blocks);
}

// ------------------------------------------------------------------ Reference (Documentation)
function renderMarkdown(md) {
  const out = h("div", { class: "md" });
  const lines = md.split("\n");
  let i = 0;
  const inline = (t) => {
    const frag = document.createDocumentFragment();
    t.split(/(\*\*[^*]+\*\*)/).forEach((part) => frag.append(part.startsWith("**") && part.endsWith("**") ? h("strong", {}, part.slice(2, -2)) : part));
    return frag;
  };
  while (i < lines.length) {
    const l = lines[i];
    if (l.startsWith("|")) {
      const rows = [];
      while (i < lines.length && lines[i].startsWith("|")) { rows.push(lines[i]); i++; }
      const cells = rows.filter((r) => !/^\|[-| ]+\|$/.test(r)).map((r) => r.split("|").slice(1, -1).map((c) => c.trim()));
      out.append(h("div", { class: "table-wrap" }, h("table", {}, h("thead", {}, h("tr", {}, cells[0].map((c) => h("th", {}, inline(c))))), h("tbody", {}, cells.slice(1).map((r) => h("tr", {}, r.map((c) => h("td", {}, inline(c)))))))));
      continue;
    }
    if (l.startsWith("### ")) out.append(h("h3", {}, inline(l.slice(4))));
    else if (l.startsWith("## ")) out.append(h("h2", {}, inline(l.slice(3))));
    else if (l.startsWith("# ")) out.append(h("h2", {}, inline(l.slice(2))));
    else if (l.startsWith("> ")) out.append(h("blockquote", {}, inline(l.slice(2))));
    else if (l.startsWith("- ")) {
      const ul = h("ul", { class: "list-plain" });
      while (i < lines.length && lines[i].startsWith("- ")) { ul.append(h("li", {}, inline(lines[i].slice(2)))); i++; }
      out.append(ul);
      continue;
    } else if (l.trim()) out.append(h("p", {}, inline(l)));
    i++;
  }
  return out;
}

async function renderDocs() {
  const st = state.status;
  const feats = await api("/api/features");
  const settings = (await api("/api/settings")).settings;
  const ev = st.model ? await api("/api/evaluation") : null;
  const card_md = st.model ? await api("/api/model-card") : "";
  const grading = settings.grading_scale;
  const section = (title, sub, open, ...kids) => h("details", { class: "card", open: open || null, style: "margin-top:12px" }, h("summary", {}, title, sub ? h("span", { class: "sub" }, sub) : null), ...kids);
  const featRows = feats.features.map((f) => h("tr", { "data-q": `${f.name} ${f.description} ${f.group}`.toLowerCase() }, h("td", { class: "mono" }, f.name), h("td", {}, f.description), h("td", {}, f.group), h("td", {}, f.controllable ? "yes" : "no"), h("td", {}, f.used_at_checkpoints.join(", ") || "not used")));
  const featFilter = h("input", { type: "search", id: "feat-q", placeholder: "Filter features", autocomplete: "off",
    oninput: (e) => { const q = e.target.value.trim().toLowerCase(); featRows.forEach((r) => { r.hidden = q && !r.dataset.q.includes(q); }); } });
  page({ title: "Reference", crumb: "Settings & help", lede: "Definitions, configuration, feature dictionary and the generated model card." },
    section("Label definitions (active model)", "What each prediction means.", true,
      ev ? h("table", {}, h("tbody", {}, Object.entries(ev.manifest.label_definitions).map(([k, v]) => h("tr", {}, h("th", { scope: "row" }, TARGET_TITLES[k] || k), h("td", {}, v || "not supported"))))) : h("p", {}, "No model.")),
    section("Grading scale in configuration", null, false, h("p", { class: "small" }, statusBadge(grading.status), " ", grading.source),
      h("table", {}, h("thead", {}, h("tr", {}, ["Grade", "Percentage", "Points"].map((x, i) => h("th", { class: i === 2 ? "num" : null }, x)))), h("tbody", {}, grading.bands.map((b) => h("tr", {}, h("td", {}, b.letter), h("td", {}, `${b.min_pct}-${b.max_pct}`), h("td", { class: "num" }, fmt.num(b.points, 1))))))),
    section("Checkpoints and thresholds", null, false, h("ul", { class: "rows" },
      h("li", {}, `Checkpoints: weeks ${settings.calendar.checkpoints.join(", ")}; cut-off = end of week k (day 7k-1); week 0 = before classes.`),
      h("li", {}, `Teaching weeks ${settings.calendar.teaching_weeks}; final exam week ${settings.calendar.final_exam_week}.`),
      h("li", {}, `Withdrawal deadline: end of week ${settings.calendar.withdrawal_deadline_week} (`, statusBadge(settings.calendar.withdrawal_deadline_status), ")."),
      h("li", {}, `Secondary risk event: term GPA below ${settings.risk.gpa_threshold}.`),
      h("li", {}, `Elevated tier from p = ${settings.risk.elevated_threshold}${settings.risk.elevated_relative_multiplier > 0 ? `, or ${settings.risk.elevated_relative_multiplier} times the usual rate if that is lower (rare outcomes)` : ""}; advisor capacity ${settings.risk.advisor_capacity_mode === "fraction" ? fmt.pct(settings.risk.advisor_capacity_fraction) + " of the cohort" : settings.risk.advisor_capacity_count + " students"} (`, statusBadge(settings.risk.tiers_status), ")."),
      h("li", {}, `Good standing: CGPA at least ${settings.academic_standing.good_standing_min_cgpa} (`, statusBadge(settings.academic_standing.status), ")."),
      h("li", {}, `Privacy guidance: delete derived exports after ${settings.privacy.retention_days_guidance} days. ${settings.privacy.retention_note}`))),
    section("Feature dictionary", `${feats.features.length} model inputs and when each is used.`, false,
      h("p", { class: "small" }, "Never used as inputs: ", feats.excluded.join("; "), "."),
      h("div", { class: "field", style: "margin:10px 0 6px;max-width:320px" }, h("label", { for: "feat-q" }, "Search the dictionary"), featFilter),
      h("div", { class: "table-wrap" }, h("table", {}, h("thead", {}, h("tr", {}, ["Feature", "Description", "Group", "Student can change it?", "Used at weeks"].map((x) => h("th", {}, x)))),
        h("tbody", {}, featRows)))),
    st.model ? section("Model card", "Full write-up of data, methods and results for the active model.", false, renderMarkdown(card_md)) : null);
}

// ------------------------------------------------------------------ Settings
async function renderSettings() {
  const { settings, audit } = await api("/api/settings");
  const s = structuredClone(settings);
  const msg = h("div", { id: "settings-msg", "aria-live": "polite" });
  const num = (label, id, get, set, step = "any") => {
    const inp = h("input", { type: "number", id, value: get(), step, oninput: (e) => set(e.target.value === "" ? null : Number(e.target.value)) });
    return h("div", { class: "field" }, h("label", { for: id }, label), inp);
  };
  const txt = (label, id, get, set) => h("div", { class: "field" }, h("label", { for: id }, label), h("input", { type: "text", id, value: get() ?? "", oninput: (e) => set(e.target.value) }));
  const chk = (label, id, get, set) => h("div", { class: "field" }, h("label", { for: id }, h("input", { type: "checkbox", id, checked: get(), onchange: (e) => set(e.target.checked) }), ` ${label}`));
  const ds = selectField("Active dataset", "set-ds", [{ value: "synthetic", label: "synthetic (sample mode)" }, { value: "oulad", label: "oulad (public mode)" }, { value: "kuleuven", label: "kuleuven (public mode)" }, { value: "sed", label: "sed (public mode)" }, { value: "institutional", label: "institutional (authorised mode)" }],
    s.active_dataset, (v) => { s.active_dataset = v; s.mode = { synthetic: "sample", oulad: "public", kuleuven: "public", sed: "public", institutional: "institutional" }[v]; });
  const gradeRows = s.grading_scale.bands.map((b, i) => h("tr", {}, h("td", {}, h("input", { type: "text", "aria-label": `Grade ${i + 1} letter`, value: b.letter, size: 3, oninput: (e) => (b.letter = e.target.value) })),
    h("td", {}, h("input", { type: "number", "aria-label": `Grade ${b.letter} minimum %`, value: b.min_pct, step: "any", oninput: (e) => (b.min_pct = Number(e.target.value)) })),
    h("td", {}, h("input", { type: "number", "aria-label": `Grade ${b.letter} maximum %`, value: b.max_pct, step: "any", oninput: (e) => (b.max_pct = Number(e.target.value)) })),
    h("td", {}, h("input", { type: "number", "aria-label": `Grade ${b.letter} points`, value: b.points, step: "any", oninput: (e) => (b.points = Number(e.target.value)) }))));
  const reason = h("textarea", { id: "set-reason", required: true, rows: 1, "aria-describedby": "reason-help" });
  const save = h("button", { class: "btn", type: "button" }, "Validate and save");
  save.addEventListener("click", async () => {
    msg.replaceChildren();
    try {
      const res = await api("/api/settings", { method: "PUT", body: JSON.stringify({ settings: s, reason: reason.value, changed_by: "local admin" }) });
      msg.replaceChildren(h("div", { class: "callout ok" }, `Saved ${res.changes.length} change(s). Settings that affect labels or checkpoints (calendar, grading scale, GPA threshold, coverage) take effect after retraining.`));
      await refreshStatus();
      announce("Settings saved");
    } catch (e) {
      const errs = e.payload?.errors || e.payload?.detail || [e.message];
      msg.replaceChildren(h("div", { class: "error", role: "alert" }, h("strong", {}, "Not saved. "), h("ul", { class: "list-plain" }, (Array.isArray(errs) ? errs : [JSON.stringify(errs)]).map((x) => h("li", {}, typeof x === "string" ? x : `${(x.loc || []).filter((k) => k !== "body").join(" > ").replace(/^reason$/, "Reason for this change").replace(/^settings > /, "")}: ${x.msg}`)))));
    }
  });
  page({ title: "Settings", crumb: "Settings & help", lede: "Administrators can change calendar, grading, risk definition, thresholds and capacity here. Every change is validated and recorded with a reason." },
    card(cardHead("Data and safety", "Outputs a dataset cannot support are always blocked; they are never replaced by another target."),
      h("div", { class: "controls" }, ds, chk("Predictions enabled (switch off to block all predictions)", "set-enabled", () => s.predictions_enabled, (v) => (s.predictions_enabled = v))),
      h("h3", { style: "margin-top:20px" }, "Institutional data-use approval"), h("p", { class: "small muted", style: "margin-top:0" }, s.institutional.note),
      h("div", { class: "controls" }, chk("Approval recorded", "set-auth", () => s.institutional.authorized, (v) => (s.institutional.authorized = v)),
        txt("Approval reference", "set-ref", () => s.institutional.approval_reference, (v) => (s.institutional.approval_reference = v)),
        txt("Approved by", "set-by", () => s.institutional.approved_by, (v) => (s.institutional.approved_by = v)))),
    h("div", { class: "grid cols-2" },
      card(cardHead("Academic calendar", [statusBadge(s.calendar.status), " ", s.calendar.source]), h("div", { class: "controls" },
        num("Teaching weeks", "set-tw", () => s.calendar.teaching_weeks, (v) => (s.calendar.teaching_weeks = v), "1"),
        num("Final exam week", "set-fw", () => s.calendar.final_exam_week, (v) => (s.calendar.final_exam_week = v), "1"),
        txt("Checkpoints (weeks, comma-separated)", "set-cks", () => s.calendar.checkpoints.join(", "), (v) => (s.calendar.checkpoints = v.split(",").map((x) => Number(x.trim())).filter((x) => !Number.isNaN(x)))),
        num("Withdrawal deadline (end of week)", "set-wd", () => s.calendar.withdrawal_deadline_week, (v) => (s.calendar.withdrawal_deadline_week = v), "1"),
        num("Score release lag (days after submission)", "set-lag", () => s.calendar.score_release_lag_days, (v) => (s.calendar.score_release_lag_days = v), "1")),
        h("p", { class: "note" }, statusBadge(s.calendar.withdrawal_deadline_status), " ", s.calendar.withdrawal_deadline_source),
        h("p", { class: "note" }, statusBadge(s.calendar.score_release_lag_status), " Coursework scores count at a checkpoint only once released. Features stop the day before the final-exam week, so week ", String(s.calendar.final_exam_week), " means \"all coursework, before the exam\".")),
      card(cardHead(["Risk definition and tiers", tip("Tiers turn a probability into a review priority. High is capped by how many students advisors can contact.")], [statusBadge(s.risk.tiers_status), " ", s.risk.tiers_note]), h("div", { class: "controls" },
        chk("Secondary event: term GPA below threshold", "set-sec", () => s.risk.secondary_event_enabled, (v) => (s.risk.secondary_event_enabled = v)),
        num("GPA threshold", "set-gpa", () => s.risk.gpa_threshold, (v) => (s.risk.gpa_threshold = v)),
        selectField("Capacity mode", "set-capm", [{ value: "fraction", label: "Fraction of cohort" }, { value: "count", label: "Fixed number of students" }], s.risk.advisor_capacity_mode, (v) => (s.risk.advisor_capacity_mode = v)),
        num("Capacity fraction (0-1)", "set-capf", () => s.risk.advisor_capacity_fraction, (v) => (s.risk.advisor_capacity_fraction = v)),
        num("Capacity count", "set-capc", () => s.risk.advisor_capacity_count, (v) => (s.risk.advisor_capacity_count = v), "1"),
        num("Elevated threshold (probability)", "set-elev", () => s.risk.elevated_threshold, (v) => (s.risk.elevated_threshold = v)),
        num("Rare outcomes: Elevated from this multiple of the usual rate (0 = off)", "set-elev-rel", () => s.risk.elevated_relative_multiplier,
          (v) => (s.risk.elevated_relative_multiplier = v))),
      h("p", { class: "note" }, "When the outcome is rare (for example a 1% fail rate), no student may ever reach the Elevated threshold. "
        + "Elevated then starts at the multiple of the usual rate set here, if that is lower. Common outcomes keep the threshold above."))),
    card(cardHead("Grading scale", [statusBadge(s.grading_scale.status), " ", s.grading_scale.source, ". List grades best first; bands must not overlap."]),
      h("div", { class: "table-wrap" }, h("table", { class: "grade-table" }, h("thead", {}, h("tr", {}, ["Letter", "Min %", "Max %", "Points"].map((x) => h("th", {}, x)))), h("tbody", {}, gradeRows))),
      h("div", { class: "controls", style: "margin-top:14px" }, num("Good-standing minimum CGPA", "set-gs", () => s.academic_standing.good_standing_min_cgpa, (v) => (s.academic_standing.good_standing_min_cgpa = v)))),
    h("div", { class: "grid cols-2" },
      card(cardHead("Fairness audit", "Which groups the audit checks, and the minimum size for a stable result."), h("div", { class: "controls" },
        num("Minimum group size", "set-fmin", () => s.fairness.min_group_size, (v) => (s.fairness.min_group_size = v), "1"),
        num("Minimum events per group", "set-fev", () => s.fairness.min_group_events, (v) => (s.fairness.min_group_events = v), "1"),
        txt("Audit attributes (comma-separated)", "set-fattr", () => s.fairness.audit_attributes.join(", "), (v) => (s.fairness.audit_attributes = v.split(",").map((x) => x.trim()).filter(Boolean))))),
      card(cardHead("Modelling", "Modelling and label settings take effect when the model is retrained."), h("div", { class: "controls" },
        num("Interval coverage (0.5-0.99)", "set-cov", () => s.model.interval_coverage, (v) => (s.model.interval_coverage = v)),
        selectField("Calibration method", "set-cal", ["auto", "sigmoid", "isotonic"].map((x) => ({ value: x, label: x })), s.model.calibration_method, (v) => (s.model.calibration_method = v)),
        selectField("Gradient boosting backend", "set-gb", ["auto", "lightgbm", "sklearn_hgb"].map((x) => ({ value: x, label: x })), s.model.gbdt_backend, (v) => (s.model.gbdt_backend = v))))),
    card(cardHead("Change history", "Every saved change, newest last, with its reason."), audit.length ? h("div", { class: "table-wrap" }, h("table", {}, h("thead", {}, h("tr", {}, ["When (UTC)", "By", "Reason", "Changes"].map((x) => h("th", {}, x)))),
      h("tbody", {}, audit.map((a) => h("tr", {}, h("td", {}, a.timestamp), h("td", {}, a.changed_by), h("td", {}, a.reason), h("td", { class: "small" }, a.changes.map((c) => `${c.path}: ${c.old == null ? "(not set)" : JSON.stringify(c.old)} -> ${c.new == null ? "(not set)" : JSON.stringify(c.new)}`).join("; "))))))) : h("p", { class: "muted", style: "margin:0" }, "No changes recorded yet.")),
    h("div", { class: "savebar", role: "region", "aria-label": "Save changes" }, h("div", { class: "row" },
      h("div", { class: "field" }, h("label", { for: "set-reason" }, "Reason for this change (required, stored in the audit log)"), reason,
        h("span", { id: "reason-help", class: "small muted" }, "For example: 'Registrar confirmed withdrawal deadline'.")), save), msg));
}

// ------------------------------------------------------------------ boot
window.addEventListener("hashchange", route);
(async () => {
  try {
    await refreshStatus();
  } catch (e) {
    main.replaceChildren(errorBox(e));
    return;
  }
  if (!location.hash) location.hash = "#/overview";
  else route();
})();
