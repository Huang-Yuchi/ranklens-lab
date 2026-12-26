"use strict";

(() => {
  const root = "./";
  const $ = id => document.getElementById(id);
  const sample = JSON.parse($("fixture").textContent);
  const statuses = ["lost", "gained", "stable_hit", "missed", "unanswerable"];
  const keys = ["hit", "ndcg", "mrr", "recall", "precision"];
  const pageSize = 5;
  const rankLimit = 8;

  const strings = {
    en: {
      title: "Which results got worse?", sample: "Demo data", local: "Local file",
      open: "Open report.json", private: "Drop a file anywhere · Stays on this device",
      limit: "RankLens report.json v1 · 12 MiB · 10,000 queries max",
      reset: "Clear file", lab: "Budget lab", review: "Blind review", guide: "File guide ↗",
      drop: "Drop one report.json to inspect its rankings",
      impact: "What moved the average?", variables: "Choose a metric",
      lost: "Lost hits", gained: "New hits", stable_hit: "Kept hits", missed: "Both missed",
      unanswerable: "No positive", all: "All", group: "Filter by hit status",
      search: "Query or ID", sort: "Sort queries", asc: "Drops first", desc: "Gains first",
      file: "File order", next: "Next page", prev: "Previous page", export: "Export IDs",
      baseline: "Baseline", candidate: "Candidate", ci: "Paired 95% CI", noCI: "No interval in file",
      exclude: "No labeled positives. Ranking metrics are undefined.",
      empty: "No matches. Try another filter or clear the search.", none: "No results",
      range: "Recomputed from saved ranks · No CI", original: "File", missing: "No label", grade: "Grade",
      tag: "Cutoff", rank: "First positive", outside: "Absent", noGrade: "No labeled positives",
      down: "The candidate’s first positive lies below the cutoff.",
      gone: "No positive remains in the candidate pool. Check retrieval before tuning the ranker.",
      unknown: "The top result has no judgment. Review it before treating it as irrelevant.",
      topZero: "The new top result is labeled irrelevant.",
      emptyPool: "The candidate returned no documents.",
      legend: "Grades 1–3 are relevant. A missing label counts as zero for scoring.",
      more: "See all IDs", invalid: "Could not open this file. Choose a valid RankLens v1 report.json.",
      oversized: "Open a single file up to 12 MiB with at most 10,000 queries.",
      inconsistent: "Scores or counts disagree with the rankings and labels. Regenerate the report.",
      context: (n, m, k) => `${n} queries · ${m} with positives · Cutoff ${k} · Baseline → Candidate`,
      explain: (n, k) => `Each group’s total change divided by ${n} queries with positives. Both misses score zero. Click a bar to filter by Hit@${k}.`,
      summary: (a, b, n) => `${a}–${b} of ${n} matches`,
      shown: n => `First ${n} ranks shown. Expand the ID list to inspect the rest.`,
    },
    zh: {
      title: "哪些检索结果退步了？", sample: "自编示例", local: "本地文件",
      open: "打开 report.json", private: "拖入文件即可查看 · 数据仅在本机处理",
      limit: "RankLens report.json v1 · 上限 12 MiB、10,000 条查询",
      reset: "清除文件", lab: "预算实验室", review: "盲审演示", guide: "文件说明 ↗",
      drop: "松开鼠标，查看这份 report.json 的排名变化",
      impact: "哪些查询影响了均分？", variables: "选择排序指标",
      lost: "丢失命中", gained: "新增命中", stable_hit: "均命中", missed: "均未命中",
      unanswerable: "无正例", all: "全部", group: "按命中变化筛选",
      search: "搜索问题或 ID", sort: "问题排序方式", asc: "退步优先", desc: "提升优先",
      file: "原始顺序", next: "下一页", prev: "上一页", export: "导出查询 ID",
      baseline: "基线", candidate: "新方案", ci: "配对 95% 置信区间", noCI: "报告未提供置信区间",
      exclude: "没有已标注正例，无法计算排序指标。",
      empty: "没有匹配结果，请更换筛选条件或清空搜索。", none: "未返回结果",
      range: "已按保存的排名重新计分，未重算区间", original: "原值", missing: "未标注", grade: "等级",
      tag: "截断", rank: "首个正例", outside: "未召回", noGrade: "没有已标注的正例",
      down: "新方案中的首个正例位于截断位置之后。",
      gone: "新方案的候选池中没有正例，建议先检查召回。",
      unknown: "首位文档尚未标注，建议复核后再判断它是否相关。",
      topZero: "新方案的首位文档已被标注为不相关。",
      emptyPool: "新方案未返回文档。",
      legend: "等级 1–3 表示相关。未标注的文档在计分时按 0 处理。",
      more: "查看全部文档 ID", invalid: "文件无法解析，请选择有效的 RankLens v1 report.json。",
      oversized: "每次打开一个文件，文件不超过 12 MiB，最多 10,000 条查询。",
      inconsistent: "分数或统计与排名、标注不一致，请重新生成报告。",
      context: (n, m, k) => `共 ${n} 条查询 · ${m} 条含正例 · 截断位置 ${k} · 基线 → 新方案`,
      explain: (n, k) => `各组分差之和除以 ${n} 条含正例的查询。均未命中组贡献为零。点击图条可按 Hit@${k} 筛选。 `,
      summary: (a, b, n) => `第 ${a}–${b} 条，共 ${n} 条`,
      shown: n => `仅绘制前 ${n} 名，展开下方列表可查看全部文档。 `,
    },
  };

  // Recompute metric values from judgments and rankings. Never use a document
  // ID as a DOM selector or as an inherited object key.
  const object = x => x !== null && typeof x === "object" && !Array.isArray(x);
  const id = x => typeof x === "string" && x.length > 0 && x.trim() === x;
  const grade = (r, d) => Object.hasOwn(r.qrels, d) ? r.qrels[d] : null;
  const close = (x, y) => Number.isFinite(x) && Math.abs(x - y) < 1e-9;
  const discount = (v, i) => (2 ** v - 1) / Math.log2(i + 2);
  const dcg = grades => grades.reduce((sum, v, i) => sum + discount(v, i), 0);
  const check = (ok, code = "invalid") => { if (!ok) throw new Error(code); };

  // Score the same saved pools at another depth. A new cutoff never inherits
  // intervals, tags or aggregate scores from the input file.
  function rescore(source, k) {
    const counts = Object.fromEntries(statuses.map(s => [s, 0]));
    const rows = source.rows.map(({id, query, qrels, baseline, candidate}) => {
      const grades = Object.values(qrels).filter(g => g > 0).sort((a, b) => b - a);
      const ideal = dcg(grades.slice(0, k));
      function score(docs) {
        if (!ideal) return {};
        const top = docs.slice(0, k).map(d => grade({qrels}, d) ?? 0);
        const n = top.filter(Boolean).length;
        return {
          ndcg: dcg(top) / ideal, hit: Number(n > 0), mrr: n ? 1 / (top.findIndex(Boolean) + 1) : 0,
          recall: n / grades.length, precision: n / k,
        };
      }
      const before = score(baseline), after = score(candidate);
      const status = !ideal ? "unanswerable" : before.hit
        ? (after.hit ? "stable_hit" : "lost")
        : (after.hit ? "gained" : "missed");
      counts[status]++;
      return {id, query, qrels, baseline, candidate, before, after, status};
    });
    const n = rows.length - counts.unanswerable;
    const baseline = {}, candidate = {}, delta = {};
    if (n) {
      for (const key of keys) {
        baseline[key] = rows.reduce((total, r) => total + (r.before[key] ?? 0), 0) / n;
        candidate[key] = rows.reduce((total, r) => total + (r.after[key] ?? 0), 0) / n;
        delta[key] = candidate[key] - baseline[key];
      }
    }
    return {rows, k, baseline, candidate, counts, delta, ci95: {}};
  }

  function verify(report) {
    const { k, rows, counts, baseline, candidate, delta, ci95 } = report;
    check(report.schema_version === 1 && Number.isSafeInteger(k) && k > 0);
    check(Array.isArray(rows) && rows.length && [counts, baseline, candidate, delta, ci95].every(object));
    check(rows.length <= 10000, "oversized");
    const ids = new Set();
    for (const row of rows) {
      check(object(row) && id(row.id) && !ids.has(row.id));
      ids.add(row.id);
      check(typeof row.query === "string" && row.query.trim() && object(row.qrels));
      check(Object.entries(row.qrels).every(([d, g]) => id(d) && Number.isInteger(g) && g >= 0 && g <= 3));
      for (const docs of [row.baseline, row.candidate]) {
        check(Array.isArray(docs) && docs.every(id) && docs.length === new Set(docs).size);
      }
    }
    const calculated = rescore(report, k);
    for (const [i, row] of rows.entries()) {
      const expected = calculated.rows[i];
      for (const side of ["before", "after"]) {
        check(object(row[side]));
        if (expected.status === "unanswerable") check(!Object.keys(row[side]).length);
        else for (const key of keys) check(close(row[side][key], expected[side][key]), "inconsistent");
      }
      check(row.status === expected.status, "inconsistent");
    }
    for (const s of statuses) check(counts[s] === calculated.counts[s], "inconsistent");
    const n = rows.length - counts.unanswerable;
    for (const key of keys) {
      if (!n) {
        check(![baseline, candidate, delta, ci95].some(x => Object.hasOwn(x, key)));
        continue;
      }
      check(close(baseline[key], calculated.baseline[key]) && close(candidate[key], calculated.candidate[key])
        && close(delta[key], candidate[key] - baseline[key]), "inconsistent");
      if (Object.hasOwn(ci95, key)) {
        const bounds = ci95[key];
        check(Array.isArray(bounds) && bounds.length === 2 && bounds.every(Number.isFinite)
          && bounds[0] >= -1.000000001 && bounds[1] <= 1.000000001 && bounds[0] <= bounds[1]);
      }
    }
    return report;
  }

  const language = new URLSearchParams(location.search).get("lang");
  let lang = (language || navigator.language).startsWith("zh") ? "zh" : "en";
  let text = strings[lang];
  let source = verify(sample), report = source;
  let metric = "ndcg", group = "all", visible = [], page = 0, selected = null;
  let failure = "", request = 0;
  const number = value => Number.isFinite(value) ? value.toFixed(4) : "—";
  const signed = value => (value > 0 ? "+" : "") + number(value);
  const change = row => row.after[metric] - row.before[metric];
  const tone = value => value > 0 ? "up" : value < 0 ? "down" : "neutral";
  const label = () => document.querySelector(`[data-metric="${metric}"]`).textContent + "@" + report.k;

  function node(tag, content, cls) {
    const el = document.createElement(tag);
    if (content != null) el.textContent = content;
    if (cls) el.className = cls;
    return el;
  }

  function svg(tag, attributes) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [name, value] of Object.entries(attributes)) el.setAttribute(name, value);
    return el;
  }

  function pressed(el, active) {
    el.setAttribute("aria-pressed", String(active));
  }

  function filter(status) {
    group = status;
    refresh(true);
  }

  function controls() {
    for (const s of ["all", ...statuses]) {
      const button = node("button", null, s);
      button.type = "button";
      button.dataset.status = s;
      button.onclick = () => filter(s);
      $("filters").append(button);
    }
    for (const s of ["lost", "gained", "stable_hit"]) {
      const button = node("button", null, "bar");
      button.type = "button";
      button.dataset.status = s;
      button.onclick = () => filter(group === s ? "all" : s);
      $("bars").append(button);
    }
  }

  function drawImpact() {
    const { rows, counts, k, baseline, candidate, ci95, delta } = report;
    const n = rows.length - counts.unanswerable;
    $("context").textContent = text.context(rows.length, n, k);
    $("source").textContent = source === sample ? text.sample : text.local;
    $("source").className = source === sample ? "sample" : "local";
    $("reset").hidden = source === sample;
    $("metric").textContent = "Δ " + label();
    const max = rows.reduce((v, r) => Math.max(v, r.baseline.length, r.candidate.length), source.k);
    const depths = new Set([max, source.k]);
    for (let d = 1; d <= Math.min(max, 100); d++) depths.add(d);
    for (let d = 200; d < max; d *= 2) depths.add(d);
    $("cutoff").replaceChildren(...Array.from(depths).sort((a, b) => a - b)
      .map(d => new Option(d + (d === source.k ? " · " + text.original : ""), String(d))));
    $("cutoff").value = String(k);
    $("cutoff").disabled = max === 1;
    $("delta").textContent = signed(delta[metric]);
    $("delta").className = tone(delta[metric]);
    $("before").textContent = text.baseline + " " + number(baseline[metric]);
    $("after").textContent = text.candidate + " " + number(candidate[metric]);
    const interval = ci95[metric];
    $("ci").textContent = interval ? text.ci + "  [" + interval.map(signed).join(", ") + "]" : (source === report ? text.noCI : text.range);
    $("explain").textContent = n ? text.explain(n, k) : text.exclude;
    document.querySelectorAll("[data-metric]").forEach(btn => pressed(btn, btn.dataset.metric === metric));
    document.querySelectorAll("#filters button").forEach(btn => {
      const s = btn.dataset.status;
      btn.replaceChildren(text[s], node("b", s === "all" ? rows.length : counts[s]));
    });
    const bars = Array.from($("bars").children);
    const groups = new Map(bars.map(btn => [btn.dataset.status, 0]));
    for (const row of rows) {
      if (groups.has(row.status)) groups.set(row.status, groups.get(row.status) + change(row) / n);
    }
    const scale = Math.max(0.00001, ...Array.from(groups.values(), Math.abs));
    for (const btn of bars) {
      const s = btn.dataset.status;
      const value = groups.get(s);
      const plot = svg("svg", {viewBox: "0 0 400 24", preserveAspectRatio: "none", "aria-hidden": true});
      const width = 198 * Math.abs(value) / scale;
      plot.append(
        svg("rect", {x: 0, y: 6, width: 400, height: 12, rx: 4, class: "track"}),
        svg("rect", {x: value < 0 ? 200 - width : 200, y: 6, width, height: 12, rx: 3, class: tone(value)}),
        svg("path", {d: "M200 1v22", class: "zero"}),
      );
      btn.replaceChildren(node("span", text[s]), node("b", counts[s]), plot,
        node("strong", n ? signed(value) : "—", tone(value)));
    }
  }

  function rankColumn(row, docs) {
    const list = node("ol");
    for (const [i, doc] of docs.slice(0, rankLimit).entries()) {
      const g = grade(row, doc);
      const item = node("li", null, g === null ? "unjudged" : g > 0 ? "relevant" : "irrelevant");
      const name = node("bdi", doc);
      name.title = doc;
      if (i < report.k) item.classList.add("inside");
      item.append(node("span", i + 1), name, node("em", g === null ? text.missing : text.grade + " " + g));
      list.append(item);
    }
    return docs.length ? list : node("p", text.none, "muted");
  }

  function trace(row) {
    const left = row.baseline.slice(0, rankLimit);
    const right = row.candidate.slice(0, rankLimit);
    const height = Math.max(left.length, right.length, 1) * 46;
    const lines = svg("svg", {viewBox: "0 0 120 " + height, height, preserveAspectRatio: "none", "aria-hidden": true});
    for (const [i, doc] of left.entries()) {
      const j = right.indexOf(doc);
      if (j < 0) continue;
      const a = i * 46 + 23, b = j * 46 + 23;
      const positive = grade(row, doc) > 0;
      const path = svg("path", {
        d: `M0 ${a} C54 ${a}, 66 ${b}, 120 ${b}`,
        class: positive ? tone(i - j) : "neutral",
      });
      if (positive) lines.append(path);
      else lines.prepend(path);
    }
    return lines;
  }

  function drawDetail() {
    const box = $("detail");
    const row = selected;
    box.replaceChildren();
    if (!row) {
      box.append(node("p", text.empty, "empty"));
      return;
    }
    const title = node("div", null, "line meta");
    title.append(node("strong", text[row.status], row.status), node("bdi", row.id),
      node("span", label() + "  " + number(row.before[metric]) + " → " + number(row.after[metric])));
    const question = node("h2", row.query);
    question.dir = "auto";
    const first = docs => docs.findIndex(d => grade(row, d) > 0) + 1;
    const oldRank = first(row.baseline), newRank = first(row.candidate);
    const where = rank => rank ? "#" + rank : text.outside;
    const rank = row.status === "unanswerable" ? text.noGrade :
      text.rank + "  " + where(oldRank) + " → " + where(newRank);
    const changeText = node("p", rank, "shift");
    const titles = node("div", null, "line heading");
    titles.append(node("b", text.baseline), node("span", text.tag + " K = " + report.k), node("b", text.candidate));
    const map = node("div", null, "trace");
    map.append(rankColumn(row, row.baseline), trace(row), rankColumn(row, row.candidate));
    box.append(title, question, changeText, titles, map);
    const notes = [];
    if (row.status === "lost" || row.status === "missed") notes.push(newRank ? text.down : text.gone);
    if (row.candidate.length === 0) notes.push(text.emptyPool);
    else if (grade(row, row.candidate[0]) === null) notes.push(text.unknown);
    else if (grade(row, row.candidate[0]) === 0) notes.push(text.topZero);
    if (notes.length) box.append(node("p", notes.join(" "), "note"));
    const truncated = Math.max(row.baseline.length, row.candidate.length) > rankLimit;
    box.append(node("p", text.legend + (truncated ? " " + text.shown(rankLimit) : ""), "muted"));
    if (truncated || [...row.baseline, ...row.candidate].some(d => d.length > 8)) {
      const details = node("details");
      details.append(node("summary", text.more));
      for (const side of ["baseline", "candidate"]) {
        details.append(node("b", text[side]), node("pre", JSON.stringify(row[side], null, 2)));
      }
      box.append(details);
    }
  }

  function drawQueue() {
    const start = page * pageSize;
    const end = Math.min(start + pageSize, visible.length);
    $("count").textContent = text.summary(visible.length ? start + 1 : 0, end, visible.length);
    $("prev").disabled = page === 0;
    $("next").disabled = end === visible.length;
    $("export").disabled = visible.length === 0;
    const items = $("results");
    items.replaceChildren();
    for (const row of visible.slice(start, end)) {
      const btn = node("button", null, "query");
      btn.type = "button";
      const title = node("span", row.query);
      title.dir = "auto";
      const info = node("small");
      info.append(node("strong", text[row.status], row.status), node("bdi", row.id));
      btn.append(title, node("b", signed(change(row)), tone(change(row))), info);
      pressed(btn, row === selected);
      btn.onclick = () => {
        selected = row;
        for (const item of items.children) pressed(item, item === btn);
        drawDetail();
        if (matchMedia("(max-width: 800px)").matches) $("detail").scrollIntoView({block: "start"});
      };
      items.append(btn);
    }
    drawDetail();
  }

  function refresh(resetPage = false) {
    if (resetPage) { selected = null; page = 0; }
    for (const btn of document.querySelectorAll("[data-status]")) pressed(btn, btn.dataset.status === group);
    const term = $("find").value.trim().toLowerCase();
    const matches = value => value.toLowerCase().includes(term);
    const sort = $("sort").value;
    visible = report.rows.filter(r => (group === "all" || r.status === group) &&
      (!term || matches(r.id) || matches(r.query) || r.baseline.some(matches) || r.candidate.some(matches)));
    if (sort !== "file") {
      visible.sort((x, y) => {
        if (x.status === "unanswerable") return Number(y.status !== "unanswerable");
        if (y.status === "unanswerable") return -1;
        return (sort === "asc" ? 1 : -1) * (change(x) - change(y));
      });
    }
    selected ??= visible[page * pageSize];
    drawQueue();
  }

  function error(code = "") {
    failure = code;
    $("error").hidden = !code;
    $("error").textContent = code ? text[code] : "";
  }

  function translate() {
    text = strings[lang];
    document.documentElement.lang = lang;
    document.title = text.title + " · RankLens Lab";
    $("lang").textContent = lang === "zh" ? "English" : "中文";
    for (const el of document.querySelectorAll("[data-t]")) el.textContent = text[el.dataset.t];
    for (const a of document.querySelectorAll("[data-url]")) {
      a.href = root + (a.dataset.url === "lab" ? "lab.html?lang=" + lang : "index.html?lang=" + lang + "#review");
    }
    for (const [name, key] of Object.entries({
      find: "search", sort: "sort", prev: "prev", next: "next", filters: "group", metrics: "variables",
    })) $(name).setAttribute("aria-label", text[key]);
    $("find").placeholder = text.search;
    error(failure);
    drawImpact();
    refresh();
  }

  function setReport(next) {
    source = report = next;
    error();
    metric = "ndcg";
    group = "all";
    $("find").value = "";
    $("sort").value = "asc";
    drawImpact();
    refresh(true);
  }

  async function open(files) {
    const token = ++request;
    try {
      check(files.length === 1 && files[0].size <= 12 * 1024 * 1024, "oversized");
      const raw = await files[0].arrayBuffer();
      if (token !== request) return;
      const value = JSON.parse(new TextDecoder("utf-8", {fatal: true}).decode(raw));
      setReport(verify(value));
    } catch (e) {
      if (token === request) error(["inconsistent", "oversized"].includes(e.message) ? e.message : "invalid");
    }
  }

  function download() {
    const json = JSON.stringify(visible.map(r => r.id), null, 2);
    const url = URL.createObjectURL(new Blob([json + "\n"], {type: "application/json"}));
    const a = node("a");
    a.download = "ranklens-query-ids.json";
    a.href = url;
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  $("pick").onclick = () => $("file").click();
  $("file").onchange = e => {
    if (e.target.files.length) open(Array.from(e.target.files));
    e.target.value = "";
  };
  document.addEventListener("dragover", event => {
    event.preventDefault();
    if (event.dataTransfer.types.includes("Files")) $("drop").hidden = false;
  });
  document.addEventListener("dragleave", event => {
    if (!event.relatedTarget) $("drop").hidden = true;
  });
  document.addEventListener("drop", event => {
    event.preventDefault();
    $("drop").hidden = true;
    open(Array.from(event.dataTransfer.files));
  });
  $("reset").onclick = () => { request++; setReport(sample); $("pick").focus(); };
  $("lang").onclick = () => { lang = lang === "zh" ? "en" : "zh"; translate(); };
  $("export").onclick = download;
  $("cutoff").onchange = () => {
    const k = Number($("cutoff").value);
    report = k === source.k ? source : rescore(source, k);
    group = "all";
    drawImpact();
    refresh(true);
  };
  $("sort").onchange = () => refresh(true);
  $("find").oninput = () => refresh(true);
  for (const [name, step] of [["prev", -1], ["next", 1]]) {
    $(name).onclick = () => { page += step; selected = visible[page * pageSize]; drawQueue(); };
  }
  for (const btn of document.querySelectorAll("[data-metric]")) {
    btn.onclick = () => { metric = btn.dataset.metric; drawImpact(); refresh(true); };
  }
  controls();
  translate();
  document.querySelector("main").hidden = false;
})();
