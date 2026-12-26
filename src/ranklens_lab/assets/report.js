"use strict";

// This document never interpolates query, document or review data into markup.
const $ = id => document.getElementById(id);
const {report, corpus} = JSON.parse($("ranklens-data").textContent);
const {rows, k} = report;
const byId = new Map(rows.map(row => [row.id, row]));
const colors = {
  gained: "#129477", lost: "#df5c55", stable_hit: "#5356c7",
  missed: "#a5b2cb", unanswerable: "#df9f39"
};
const labels = {
  compare: ["Comparison", "对比分析"], blind: ["Blind review", "盲审"],
  offline: ["Local report", "本地报告"], import: ["Import grades", "导入评分"],
  export: ["Export grades", "导出评分"], compareTitle: ["Retrieval comparison", "检索表现对比"],
  blindTitle: ["Relevance review", "相关性复核"],
  help: ["Grade the shuffled results before revealing ranks. Export to save your work.",
         "先判断随机打乱的文档，再查看排名。关闭前请导出评分。"],
  baseline: ["Baseline", "原方案"], candidate: ["Candidate", "新方案"],
  metrics: ["Retrieval metrics", "检索指标"], transitions: ["Hit transitions", "命中变化"],
  queries: ["queries", "条查询"], metric: ["Metric", "指标"], delta: ["Change", "变化"],
  count: ["query pairs", "条配对查询"], unanswerable: ["No positives", "无正例"],
  gained: ["Gained", "新增命中"], lost: ["Lost", "丢失命中"], stable_hit: ["Both hit", "均命中"],
  missed: ["Both miss", "均未命中"], interval: ["95% CI", "95% 区间"],
  false_return_rate: ["False return rate", "无正例返回率"], mean_pairs: ["Pairs/query", "平均计算对数"],
  note: ["Δ = candidate − baseline. Queries without positives are excluded from relevance metrics.",
         "变化值为新方案减去原方案。相关性指标不计无正例的查询。"],
  list: ["Query explorer", "逐条分析"], queue: ["Review queue", "待审列表"],
  search: ["Search query or ID", "搜索问题或编号"], all: ["All outcomes", "全部结果"],
  tags: ["All diagnostics", "全部诊断"], next: ["Next page", "下一页"], prev: ["Previous page", "上一页"],
  unjudged_top: ["Unjudged top result", "首位未标注"],
  known_negative_top: ["Known negative at top", "首位为已知负例"],
  absent_from_pool: ["Missing from pool", "候选池缺失正例"],
  below_cutoff: ["Below cutoff", "正例排名靠后"], reordered: ["Reordered", "顺序改变"],
  pool_changed: ["Pool changed", "候选池发生变化"], empty_result: ["Empty ranking", "未返回文档"],
  returned_for_unanswerable: ["Results without positives", "无正例时返回了文档"],
  possible_missing_label: ["Possible missing label", "疑似漏标"],
  none: ["No matching queries", "没有匹配的查询"], empty: ["No results", "未返回文档"],
  unknown: ["Unjudged", "未标注"], grade: ["Grade", "相关度"], full: ["Full text", "完整文本"],
  more: ["Show remaining results", "查看其余结果"], document: ["Document", "文档"],
  positives: ["Labeled positives", "已标注正例"], reveal: ["Reveal ranks & labels", "显示排名与标注"],
  hide: ["Hide ranks & labels", "隐藏排名与标注"], review: ["Review query", "复核该问题"],
  clear: ["Clear", "清除"], graded: ["Reviewed", "已评分"], noText: ["Document text unavailable", "无文档正文"],
  invalid: ["Invalid or conflicting review on line", "无效或冲突的评分所在行"],
  gate: ["Release checks failed", "未通过回归检查"],
  failed: ["Could not read reviews", "无法读取评分"], loaded: ["Grades imported", "已导入评分"],
  footer: ["Offline report  ·  Grades stay in memory until export. Grading does not change the original metrics.",
           "离线报告  ·  评分仅在当前页面保留，请及时导出。评分不会改变原始指标。"]
};
const gradeLabels = [
  ["0 · Irrelevant", "0 · 无关"], ["1 · Related", "1 · 相关"],
  ["2 · Useful", "2 · 有帮助"], ["3 · Direct answer", "3 · 直接回答"]
];
const language = new URLSearchParams(location.search).get("lang");
let zh = language === "zh" || (!language && navigator.language.startsWith("zh"));
const tr = key => Object.hasOwn(labels, key) ? labels[key][+zh] : key;
const pageSize = 8;
let review = location.hash === "#review";
let current = rows[0]?.id, page = 0, shown = rows, reveal = false;
const decisions = new Map();
const shuffled = new Map();
const keyOf = (id, doc) => JSON.stringify([id, doc]);
const pool = row => [...new Set([...row.baseline, ...row.candidate])];

function element(tag, text = "", style = "") {
  const el = document.createElement(tag);
  el.textContent = text;
  if (style) el.className = style;
  return el;
}

function action(label, handler) {
  const button = element("button", label);
  button.addEventListener("click", handler);
  return button;
}

function format(value, signed = false, latency = false) {
  if (!Number.isFinite(value)) return "—";
  return (value > 0 && signed ? "+" : "") + value.toFixed(latency ? 1 : 3);
}

function summary() {
  $("size").textContent = rows.length.toLocaleString(zh ? "zh" : "en");
  $("cutoff").textContent = "Top " + k;
  $("note").textContent = tr("note");
  if (report.failures?.length) {
    const warning = element("div", tr("gate") + " · " + report.failures.join(" · "), "negative");
    warning.setAttribute("role", "alert");
    $("note").append(warning);
  }
  const table = $("metrics");
  table.replaceChildren();
  const names = {hit: "Hit", recall: "Recall", precision: "Precision", mrr: "MRR",
    ndcg: "nDCG", false_return_rate: tr("false_return_rate"), mean_pairs: tr("mean_pairs"),
    p50_ms: "P50 (ms)", p95_ms: "P95 (ms)"};
  const cols = ["metric", "baseline", "candidate", "delta"];
  const ci = report.ci95 || {};
  if (Object.keys(ci).length) cols.push("interval");
  const head = table.createTHead().insertRow();
  for (const name of cols) head.append(element("th", tr(name)));
  const body = table.createTBody();
  for (const [key, name] of Object.entries(names)) {
    const latency = key.endsWith("_ms");
    const cost = latency || key === "mean_pairs" || key === "false_return_rate";
    if (cost && ![report.baseline[key], report.candidate[key]].some(Number.isFinite)) continue;
    const row = body.insertRow();
    row.insertCell().textContent = cost ? name : name + "@" + k;
    row.insertCell().textContent = format(report.baseline[key], false, latency);
    row.insertCell().textContent = format(report.candidate[key], false, latency);
    const change = report.delta[key];
    const diff = row.insertCell();
    diff.textContent = format(change, true, latency);
    if (change) diff.className = (cost ? -change : change) > 0 ? "positive" : "negative";
    if (cols.length === 5) {
      const interval = ci[key] ? ci[key].map(x => format(x, true, latency)).join(" … ") : "—";
      row.insertCell().textContent = interval;
      if (ci[key]) diff.append(element("small", tr("interval") + " " + interval, "mobile-ci"));
    }
  }
  $("legend").replaceChildren();
  $("chart").replaceChildren();
  let offset = 0;
  for (const [status, color] of Object.entries(colors)) {
    const count = report.counts[status] || 0;
    const fraction = count / Math.max(1, rows.length) * 100;
    if (count) {
      const arc = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      const attrs = {cx: 60, cy: 60, r: 50, pathLength: 100, fill: "none", stroke: color,
        "stroke-width": 15, transform: "rotate(-90 60 60)", "stroke-dashoffset": -offset,
        "stroke-dasharray": [fraction, 100].join(" ")};
      for (const [key, value] of Object.entries(attrs)) arc.setAttribute(key, value);
      $("chart").append(arc);
      offset += fraction;
    }
    const button = action("", () => {
      $("status").value = $("status").value === status ? "" : status;
      filter();
    });
    button.dataset.status = status;
    const dot = element("i");
    dot.style.backgroundColor = color;
    button.append(dot, tr(status), element("b", String(count)));
    $("legend").append(button);
  }
}

function filter(reset = true) {
  const term = $("search").value.trim().toLowerCase();
  const status = $("status").value, tag = $("tags").value;
  for (const button of $("legend").children) {
    const active = status === button.dataset.status;
    button.classList.toggle("active-filter", active);
    button.setAttribute("aria-pressed", String(active));
  }
  shown = rows.filter(row =>
    (!term || row.query.toLowerCase().includes(term) || row.id.toLowerCase().includes(term)) &&
    (review || ((!status || row.status === status) && (!tag || row.tags.includes(tag)))));
  const index = reset ? -1 : shown.findIndex(row => row.id === current);
  if (index < 0) {
    current = shown[0]?.id;
    reveal = false;
  }
  page = Math.floor(Math.max(0, index) / pageSize);
  list();
  details();
}

function list() {
  const start = page * pageSize;
  $("range").textContent = shown.length ?
    (start + 1) + "–" + Math.min(start + pageSize, shown.length) + " / " + shown.length : "0";
  $("prev").disabled = page === 0;
  $("next").disabled = start + pageSize >= shown.length;
  $("queries").replaceChildren();
  for (const row of shown.slice(start, start + pageSize)) {
    const button = action("", () => {
      current = row.id;
      reveal = false;
      for (const other of $("queries").children) other.setAttribute("aria-current", String(other === button));
      details();
    });
    button.dataset.query = row.id;
    button.setAttribute("aria-current", String(row.id === current));
    const line = element("span", "", "line");
    line.append(element("small", row.id));
    if (review) {
      const docs = pool(row);
      const n = docs.filter(d => decisions.has(keyOf(row.id, d))).length;
      line.append(element("small", n + " / " + docs.length, "label"));
    } else {
      line.append(element("span", tr(row.status), "badge " + row.status));
    }
    button.append(line, element("span", row.query, "query"));
    $("queries").append(button);
  }
}

function judgment(row, doc) {
  const known = Object.hasOwn(row.qrels, doc);
  const grade = known ? row.qrels[doc] : null;
  return element("span", known ? tr("grade") + " " + grade : tr("unknown"),
    "badge " + (known ? (grade > 0 ? "relevant" : "zero") : "unknown"));
}

function documentCard(row, doc, index) {
  const card = element("article", "", "doc");
  const line = element("div", "", "line");
  const hasText = Object.hasOwn(corpus, doc) && corpus[doc];
  const hidden = review && !reveal;
  line.append(element("span", review ? tr("document") + " " + (index + 1) : "#" + (index + 1), "rank"));
  if (!hidden || !hasText) line.append(element("strong", doc, "id"));
  if (!hidden) {
    if (row.hints?.includes(doc)) line.append(element("small", tr("possible_missing_label"), "badge unknown"));
    line.append(judgment(row, doc));
  }
  card.append(line);
  if (review && reveal) {
    const ranks = ["baseline", "candidate"].map(run => {
      const rank = row[run].indexOf(doc) + 1;
      return tr(run) + " " + (rank || "—");
    });
    card.append(element("small", ranks.join("  /  ")));
  }
  if (hasText) {
    const text = corpus[doc];
    if (text.length <= 240 || review) card.append(element("p", text));
    else {
      const full = element("details");
      full.append(element("summary", tr("full")), element("p", text));
      card.append(element("p", text.slice(0, 240) + "…"), full);
    }
  } else if (review) card.append(element("p", tr("noText")));
  if (review) card.append(gradeButtons(row.id, doc));
  return card;
}

function gradeButtons(id, doc) {
  const group = element("div", "", "grades");
  const key = keyOf(id, doc);
  function update() {
    for (const button of group.querySelectorAll("[data-grade]")) {
      const chosen = decisions.get(key)?.grade === Number(button.dataset.grade);
      button.setAttribute("aria-pressed", String(chosen));
    }
    clear.disabled = !decisions.has(key);
  }
  function gradeDocument(grade) {
    if (grade === null) decisions.delete(key);
    else decisions.set(key, {id, doc_id: doc, grade});
    update();
    exportButton();
    list();
    $("feedback").hidden = true;
  }
  gradeLabels.forEach((name, grade) => {
    const button = action(name[+zh], () => gradeDocument(grade));
    button.dataset.grade = grade;
    group.append(button);
  });
  const clear = action(tr("clear"), () => gradeDocument(null));
  group.append(clear);
  update();
  return group;
}

// Bound initial DOM size for long rankings. Additional documents remain accessible.
function appendBatch(container, docs, render, start = 0) {
  const end = start + 10;
  docs.slice(start, end).forEach((doc, i) => container.append(render(doc, i + start)));
  if (docs.length > end) {
    const more = action(tr("more") + " (" + (docs.length - end) + ")", () => {
      more.remove();
      appendBatch(container, docs, render, end);
    });
    container.append(more);
  }
}

function details() {
  const row = byId.get(current);
  const box = $("details");
  box.replaceChildren();
  if (!row) {
    box.append(element("p", tr("none")));
    return;
  }
  const line = element("div", "", "line");
  line.append(element("small", row.id));
  if (review) {
    const button = action(tr(reveal ? "hide" : "reveal"), () => {
      reveal = !reveal;
      details();
    });
    button.id = "reveal";
    line.append(button);
  } else {
    line.append(action(tr("review"), () => setMode(true)));
  }
  box.append(line, element("h3", row.query));
  if (review) {
    if (!shuffled.has(row.id)) {
      const docs = pool(row);
      for (let i = docs.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [docs[i], docs[j]] = [docs[j], docs[i]];
      }
      shuffled.set(row.id, docs);
    }
    const docs = shuffled.get(row.id);
    if (!docs.length) box.append(element("p", tr("empty")));
    appendBatch(box, docs, (doc, i) => documentCard(row, doc, i));
    return;
  }
  const tags = element("div", "", "tags");
  tags.append(element("span", tr(row.status), "badge " + row.status));
  for (const tag of row.tags) tags.append(element("span", tr(tag), "label"));
  const positives = Object.keys(row.qrels).filter(id => row.qrels[id] > 0);
  box.append(tags, element("small", tr("positives") + " · " + (positives.join(", ") || "—")));
  const rankings = element("div", "", "rankings");
  for (const [run, metric] of [["baseline", "before"], ["candidate", "after"]]) {
    const column = element("div");
    const top = element("div", "", "line");
    top.append(element("strong", tr(run), "run"), element("small", "nDCG@" + k + " " + format(row[metric].ndcg)));
    column.append(top);
    if (!row[run].length) column.append(element("p", tr("empty")));
    appendBatch(column, row[run], (doc, i) => documentCard(row, doc, i));
    rankings.append(column);
  }
  box.append(rankings);
}

function exportButton() {
  $("export").disabled = !decisions.size;
  $("export").textContent = tr("export") + " (" + decisions.size + ")";
}

function save() {
  const jsonl = [...decisions.values()].map(x => JSON.stringify(x) + "\n");
  const link = element("a");
  const url = URL.createObjectURL(new Blob(jsonl, {type: "application/x-ndjson"}));
  link.href = url;
  link.download = "ranklens-grades.jsonl";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}

async function load(event) {
  const file = event.target.files[0];
  if (!file) return;
  const pending = new Map();
  let line = 0;
  try {
    const data = await file.text();
    for (const raw of data.split("\n")) {
      line++;
      if (!raw.trim()) continue;
      const {id, doc_id, grade} = JSON.parse(raw);
      const key = keyOf(id, doc_id);
      const row = byId.get(id);
      if (!row || !pool(row).includes(doc_id) || !Number.isInteger(grade) || grade < 0 ||
          grade > 3 || pending.has(key) || (decisions.has(key) && decisions.get(key).grade !== grade)) {
        throw new Error("invalid");
      }
      pending.set(key, {id, doc_id, grade});
    }
    for (const [key, value] of pending) decisions.set(key, value);
    $("feedback").className = "";
    $("feedback").textContent = tr("loaded") + " · " + pending.size;
    exportButton();
    list();
    details();
  } catch {
    $("feedback").className = "error";
    $("feedback").textContent = line ? tr("invalid") + " " + line : tr("failed");
  }
  $("feedback").hidden = false;
  event.target.value = "";
}

function select(id, name, options) {
  const el = $(id);
  const previous = el.value;
  el.setAttribute("aria-label", tr(name));
  el.replaceChildren(new Option(tr(name), ""));
  for (const value of options) el.add(new Option(tr(value), value));
  el.value = previous;
}

function render() {
  if (location.hostname === "huang-yuchi.github.io") {
    $("public-demo").hidden = false;
    $("comparison-link").href = "./comparison.html?lang=" + (zh ? "zh" : "en");
    $("comparison-link").textContent = zh ? "策略对照 ↗" : "Compare policies ↗";
    $("results-link").href = "./results.html?lang=" + (zh ? "zh" : "en");
    $("results-link").textContent = zh ? "实验总览 ↗" : "Benchmarks ↗";
    $("viewer-link").href = "./viewer.html?lang=" + (zh ? "zh" : "en");
    $("viewer-link").textContent = zh ? "打开报告 ↗" : "Report viewer ↗";
    $("budget-link").href = "./lab.html?lang=" + (zh ? "zh" : "en");
    $("budget-link").textContent = zh ? "重排预算实验室 ↗" : "Budget Lab ↗";
    $("study-link").textContent = zh ? "为什么重排会让效果变差？" : "Why reranking can hurt";
    $("try-demo").textContent = zh
      ? "9 条自编示例 · 评分仅保留在浏览器里。"
      : "9 synthetic queries · Grades stay in your browser.";
    $("project-link").textContent = "GitHub ↗";
    $("project-link").href = "https://github.com/Huang-Yuchi/ranklens-lab" + (zh ? "/blob/main/README.zh-CN.md" : "#quick-install");
  }
  document.documentElement.lang = zh ? "zh" : "en";
  for (const el of document.querySelectorAll("[data-t]")) el.textContent = tr(el.dataset.t);
  $("compare-tab").setAttribute("aria-pressed", String(!review));
  $("review-tab").setAttribute("aria-pressed", String(review));
  $("language").textContent = zh ? "English" : "中文";
  $("language").lang = zh ? "en" : "zh";
  $("heading").textContent = tr(review ? "blindTitle" : "compareTitle");
  $("subtitle").textContent = review ? tr("help") : rows.length + " " + tr("count") + "  ·  Top " + k;
  $("list-title").textContent = tr(review ? "queue" : "list");
  $("search").placeholder = tr("search");
  $("search").setAttribute("aria-label", tr("search"));
  for (const id of ["prev", "next"]) $(id).setAttribute("aria-label", tr(id));
  $("overview").hidden = $("tags").hidden = $("status").hidden = review;
  $("feedback").hidden = true;
  select("status", "all", Object.keys(colors));
  select("tags", "tags", [...new Set(rows.flatMap(row => row.tags))].sort());
  exportButton();
  if (!review) summary();
  filter(false);
}

function setMode(value) {
  review = value;
  reveal = false;
  render();
}

for (const id of ["prev", "next"]) {
  $(id).onclick = () => {
    page += id === "prev" ? -1 : 1;
    current = shown[page * pageSize]?.id;
    reveal = false;
    list();
    $("queries").scrollTop = 0;
    details();
  };
}
$("search").oninput = $("status").onchange = $("tags").onchange = () => filter();
$("compare-tab").onclick = () => setMode(false);
$("review-tab").onclick = () => setMode(true);
$("language").onclick = () => { zh = !zh; render(); };
$("export").onclick = save;
$("import").onclick = () => $("import-file").click();
$("import-file").onchange = load;
window.addEventListener("hashchange", () => setMode(location.hash === "#review"));
render();
