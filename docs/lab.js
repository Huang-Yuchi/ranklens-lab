// The page only reads committed aggregates. All edits select existing experiments.
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const metricNames = { ndcg: "nDCG@10", hit1: "Hit@1", mrr: "MRR@10" };
  const policies = {
    learned: { color: "#5145cd", tint: "#efedff", light: "#ada7ff", dash: "" },
    gap: { color: "#007c73", tint: "#e0f6f0", light: "#74edcf", dash: "" },
    fixed: { color: "#ad5d08", tint: "#fff1dc", light: "#ffcd89", dash: "" },
    random: { color: "#606d87", tint: "#e8edf5", light: "#c7d6f2", dash: "5 4" }
  };
  const depthColors = { 0: "#8295b9", 2: "#beb3ff", 5: "#73bdf8", 10: "#59dfbc" };
  const copy = {
    en: {
      title: "Reranking under a fixed budget",
      dataset: "Dataset",
      share: "Share",
      copied: "Link copied with this dataset, budget, policy and metric.",
      manual: "Copy this link to share the current settings.",
      report: "Review demo",
      viewer: "Open a report",
      results: "Results",
      quality: "Ranking quality",
      metric: "Quality metric",
      budget: "Pair budget per query",
      chartNote: "Drag the slider or pick a point. Each pair is one query and one passage. The cap applies to the batch.",
      strategy: "Policy",
      learned: "Learned routing",
      gap: "Smallest gap",
      fixed: "Fixed depth",
      random: "Random",
      bm25: "BM25",
      full: "Full top 10",
      scored: "Scored pairs",
      depth: "Reranking depth",
      skip: "Skip",
      changed: "First-place hits vs BM25",
      gained: "gained",
      lost: "lost",
      compare: "At this budget",
      protocol: "Study & code",
      pairs: "Pairs",
      ci: "Δ nDCG@10 vs BM25 · 95% CI",
      caution: "The table compares each policy with BM25 on the same queries. Exploring many settings on one test split cannot establish which will win on new data. Pair counts measure scoring work. Actual latency requires a separate timing run.",
      comparison: "Learned routing vs",
      ledger: "All per-query rows at the study budget · CSV",
      wins: "Gained / lost",
      over: "Over budget",
      more: "How the policies and metrics work",
      about: {
        learned: "Ridge regression estimates the nDCG gain of each depth from first-stage features. A knapsack solver allocates the batch budget to maximize predicted gain.",
        gap: "Prioritize queries with the smallest gap between the two highest BM25 scores. Rerank up to ten candidates per selected query, skipping pools that no longer fit.",
        fixed: "Use the same depth for all queries, up to the available candidates. A budget below two skips reranking because a single score cannot change the order.",
        random: "Select queries in a fixed, reproducible random order and rerank up to ten candidates per query while the budget allows. This is a single draw.",
        ndcg: "Rewards relevant results near the top, normalized against an ideal ranking. The paired interval uses changes on the same queries.",
        hit1: "Fraction of queries whose first result is relevant. Gains and losses compare each first result with BM25.",
        mrr: "Average of the reciprocal rank of the first relevant result, with zero for misses in the first ten.",
        full: "The full run scores every rerankable candidate up to rank ten. BM25 scores no pairs with the reranker. Both references stay fixed when you change the budget."
      }
    },
    zh: {
      title: "同样的预算，怎么重排更划算？",
      dataset: "数据集",
      share: "分享",
      copied: "已复制链接，保留当前数据集、预算、策略和指标。",
      manual: "请复制下方链接以分享当前设置。",
      report: "盲审演示",
      viewer: "打开报告",
      results: "实验总览",
      quality: "排序质量",
      metric: "评测指标",
      budget: "每条查询平均打分预算",
      chartNote: "拖动滑块或点选图中数据。每对包含一条查询和一段候选文本，预算按整批分配。",
      strategy: "策略",
      learned: "学习式路由",
      gap: "小分差优先",
      fixed: "固定深度",
      random: "随机选择",
      bm25: "BM25",
      full: "全部重排前十",
      scored: "实际打分对数",
      depth: "重排深度",
      skip: "跳过",
      changed: "首位命中变化（相对 BM25）",
      gained: "新增",
      lost: "丢失",
      compare: "当前预算下的对比",
      protocol: "实验与代码",
      pairs: "打分对数",
      ci: "相对 BM25 的 Δ nDCG@10 · 95% 区间",
      caution: "配对区间只比较当前策略与 BM25。在同一测试集上反复尝试多个设置，无法证明哪组在新数据上最优。打分对数反映计算量，实际时延需要单独测量。",
      comparison: "学习式路由对比",
      ledger: "下载主实验全部逐条结果 · CSV",
      wins: "新增 / 丢失",
      over: "超出预算",
      more: "理解策略和指标",
      about: {
        learned: "根据首轮检索特征，用岭回归预测不同重排深度带来的 nDCG 增益，再通过背包算法在整批预算内最大化预测总增益。",
        gap: "优先选择 BM25 前两名分差最小的查询，每条最多重排前十个候选。剩余预算不够时跳过该查询。",
        fixed: "所有查询使用同样的重排深度，最多处理已有的候选。平均预算小于 2 时跳过重排，因为只给第一名打分无法改变顺序。",
        random: "按固定的随机顺序选择查询，在预算允许范围内每条最多重排前十个候选。这里只展示一次可复现的随机选择。",
        ndcg: "相关证据排得越靠前，得分越高。分数按理想排序归一化，配对区间由同一批查询上的分数变化计算。",
        hit1: "第一名为相关文档的查询占比。新增与丢失是逐条对比 BM25 后发生的首位命中变化。",
        mrr: "取第一条相关文档名次的倒数，再对所有查询求平均。前十名中没有命中时记零。",
        full: "全部重排为每个查询前十条内所有能重排的候选打分，BM25 则完全跳过重排。两条参考结果不随预算变化。"
      }
    }
  };

  const study = window.RANKLENS_STUDY;
  const data = study?.datasets;
  const url = new URL(location.href);
  let zh = url.searchParams.get("lang") === "zh" ||
    (!url.searchParams.has("lang") && navigator.language.startsWith("zh"));
  const tr = (key) => copy[zh ? "zh" : "en"][key];
  const count = (n) => n.toLocaleString(zh ? "zh-CN" : "en-US");
  const signed = (n, digits = 4) => {
    const value = Math.abs(n).toFixed(digits);
    return (Number(value) === 0 ? "" : n > 0 ? "+" : "−") + value;
  };
  const percentage = (x) => (x * 100).toFixed(2) + "%";
  const interval = (p) => `[${signed(p.ci[0])}, ${signed(p.ci[1])}]`;
  const sign = (x) => x > 0 ? "positive" : x < 0 ? "negative" : "";
  const node = (tag, text = "", css = "") => {
    const el = document.createElement(tag);
    el.textContent = text;
    if (css) el.className = css;
    return el;
  };
  const svg = (tag, attrs, label = "") => {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
    if (label) el.textContent = label;
    return el;
  };
  const setText = (id, text) => { $(id).textContent = text; };
  const setColors = (el, id) => {
    el.style.setProperty("--series", policies[id].color);
    el.style.setProperty("--light", policies[id].light);
    el.style.setProperty("--tint", policies[id].tint);
  };

  function validate(ds) {
    if (!/^[a-z0-9_-]+$/i.test(ds.id) || !Number.isInteger(ds.test) || ds.test < 1) {
      throw Error("Invalid dataset");
    }
    if (ds.points.length !== 46) throw Error("Unexpected policy count");
    for (const id of [...Object.keys(policies), "bm25", "full"]) {
      const rows = ds.points.filter((p) => p.policy === id);
      const reference = id === "bm25" || id === "full";
      if (rows.length !== (reference ? 1 : 11)) throw Error(`Incomplete series ${id}`);
      const budgets = new Set();
      for (const p of rows) {
        const b = p.budget / ds.test;
        if (!Number.isInteger(b) || b < 0 || b > 10 || budgets.has(b)) throw Error("Invalid cap");
        budgets.add(b);
        if (![p.ndcg, p.hit1, p.mrr, ...p.ci].every(Number.isFinite) ||
            p.ci.length !== 2 || p.ci[0] > p.ci[1] ||
            [p.ndcg, p.hit1, p.mrr].some((v) => v < 0 || v > 1)) throw Error("Invalid metric");
        const spend = Object.entries(p.depths).reduce((sum, [d, n]) => sum + Number(d) * n, 0);
        if (![p.pairs, p.gained, p.lost, ...Object.values(p.depths)].every(
          (v) => Number.isInteger(v) && v >= 0
        ) || spend !== p.pairs || p.pairs > p.budget || p.gained + p.lost > ds.test ||
            Object.values(p.depths).reduce((a, v) => a + v, 0) !== ds.test) {
          throw Error("Invalid allocation");
        }
      }
    }
  }

  try {
    if (!data?.length) throw Error("Missing lab-data.js");
    data.forEach(validate);
  } catch (error) {
    $("error").hidden = false;
    setText("error", zh ? "无法读取实验结果。请检查 lab-data.js 后重试。" :
      "Could not load the benchmark. Check lab-data.js and reload.");
    console.error(error);
    return;
  }

  const param = (key, allowed, fallback) => {
    const value = url.searchParams.get(key);
    return allowed.includes(value) ? value : fallback;
  };
  let dataset = data.find((d) => d.id === url.searchParams.get("dataset")) ||
    data.find((d) => d.id === "scifact") || data[0];
  let policy = param("policy", Object.keys(policies), "learned");
  let metric = param("metric", Object.keys(metricNames), "ndcg");
  let budget = Number(param("budget", Array.from({ length: 11 }, (_, i) => String(i)), "3"));
  let series, bm25, full, coords;
  const point = () => series[policy][budget];
  const score = (v) => metric === "hit1" ? percentage(v) : v.toFixed(4);
  const batchCap = (b) => zh ? `上限 ${count(b * dataset.test)} 对` : `${count(b * dataset.test)} pair limit`;

  function loadDataset() {
    $("dataset").value = dataset.id;
    bm25 = dataset.points.find((d) => d.policy === "bm25");
    full = dataset.points.find((d) => d.policy === "full");
    series = {};
    for (const id of Object.keys(policies)) {
      series[id] = dataset.points.filter((p) => p.policy === id).sort((a,b) => a.budget - b.budget);
    }
  }

  function marker(id, x, y, r, fill, border, weight = 2) {
    const attrs = { fill, stroke: border, "stroke-width": weight };
    if (id === "fixed") return svg("rect", { ...attrs, x: x-r, y: y-r, width: 2*r, height: 2*r });
    if (id === "gap") return svg("path", { ...attrs, d: `M${x} ${y-r*1.35}l${r*1.3} ${r*1.35}l${-r*1.3} ${r*1.35}l${-r*1.3} ${-r*1.35}Z` });
    return svg("circle", { ...attrs, cx: x, cy: y, r });
  }

  function swatch(id) {
    const { color, dash } = policies[id];
    const icon = svg("svg", { class: "mark", viewBox: "0 0 24 14", "aria-hidden": true });
    icon.append(svg("line", { x1: 0, x2: 24, y1: 7, y2: 7, stroke: color,
      "stroke-dasharray": dash, "stroke-width": 2 }));
    icon.append(marker(id, 12, 7, 3, id === "learned" ? color : "white", color, 1.6));
    return icon;
  }

  function localize() {
    document.documentElement.lang = zh ? "zh" : "en";
    document.title = tr("title") + " · RankLens Lab";
    setText("language", zh ? "English" : "中文");
    $("language").lang = zh ? "en" : "zh";
    for (const el of document.querySelectorAll("[data-i]")) el.textContent = tr(el.dataset.i);
    for (const el of document.querySelectorAll(".report-link")) {
      el.href = "./index.html?lang=" + (zh ? "zh" : "en");
    }
    for (const el of document.querySelectorAll(".viewer-link")) {
      el.href = "./viewer.html?lang=" + (zh ? "zh" : "en");
    }
    for (const el of document.querySelectorAll(".results-link")) {
      el.href = "./results.html?lang=" + (zh ? "zh" : "en");
    }
    $("share-url").setAttribute("aria-label", tr("manual"));
    $("export").setAttribute("aria-label", zh ? "下载全部预算的 CSV" : "Download all budgets as CSV");
    $("metrics").setAttribute("aria-label", tr("metric"));
    $("legend").setAttribute("aria-label", tr("strategy"));
    $("guide").replaceChildren();
    for (const [key, body] of Object.entries(tr("about"))) {
      const group = node("div");
      group.append(node("h3", metricNames[key] || tr(key)), node("p", body));
      $("guide").append(group);
    }
    for (const btn of $("legend").children) {
      btn.replaceChildren(swatch(btn.dataset.policy), tr(btn.dataset.policy));
    }
    const selected = $("control").value || "fixed";
    $("control").replaceChildren();
    for (const id of ["fixed", "gap", "random", "full", "bm25"]) {
      $("control").add(new Option(tr(id), id));
    }
    $("control").value = selected;
  }

  // A linear axis with labelled bounds lets small, signed changes stay legible.
  function draw() {
    const graph = $("graph");
    const { width, height } = graph.getBoundingClientRect();
    if (!width || !height) return;
    const chart = $("chart");
    const styles = getComputedStyle($("scale"));
    const left = parseFloat(styles.marginLeft);
    const right = width - parseFloat(styles.marginRight);
    const top = 20;
    const bottom = height - 12;
    const values = dataset.points.map((p) => p[metric]);
    const lo = Math.min(...values);
    const hi = Math.max(...values);
    const target = Math.max(hi - lo, .004) / 4;
    const order = 10 ** Math.floor(Math.log10(target));
    const step = [1, 2, 2.5, 5, 10].find((n) => n * order >= target) * order;
    const low = Math.max(0, Math.floor(lo / step) * step);
    const high = Math.min(1, Math.ceil(hi / step) * step);
    const min = low === high ? Math.max(0, low - step) : low;
    const max = low === high ? Math.min(1, high + step) : high;
    const x = (i) => left + i / 10 * (right - left);
    const y = (v) => bottom - (bottom - top) * (v - min) / (max - min);
    coords = { left, right, x, y };
    chart.replaceChildren();
    const p = point();
    const px = x(budget), py = y(p[metric]);
    const { color, tint } = policies[policy];
    chart.setAttribute("viewBox", `0 0 ${width} ${height}`);
    chart.setAttribute("aria-label", `${dataset.name} · ${tr(policy)} · ${batchCap(budget)} · ${metricNames[metric]} ${score(p[metric])}`);
    const add = (tag, attrs, text) => chart.append(svg(tag, attrs, text));
    add("rect", { x: left, y: top, width: px - left, height: height - top, fill: tint, opacity: .57 });
    for (let i = 0; i < 11; i++) {
      add("line", { x1: x(i), y1: top, x2: x(i), y2: height, stroke: "#e5ebf4", "stroke-dasharray": "2 4" });
    }
    for (let i = 0; i <= Math.round((max - min) / step); i++) {
      const v = min + step * i;
      add("line", { x1: left, x2: right, y1: y(v), y2: y(v), stroke: "#dde5f0" });
      const decimals = Math.max(0, Math.ceil(-Math.log10(step))) + (step / order === 2.5 ? 1 : 0);
      const text = metric === "hit1" ? (v * 100).toFixed(Math.max(0, decimals - 2)) + "%" :
        v.toFixed(Math.max(2, decimals));
      add("text", { x: left - 9, y: y(v) + 4, "text-anchor": "end" }, text);
    }
    const baseY = y(bm25[metric]);
    add("line", { x1: left, x2: right, y1: baseY, y2: baseY,
      stroke: "#7e8ca6", "stroke-width": 1.4, "stroke-dasharray": "3 5" });
    add("line", { x1: px, x2: px, y1: top, y2: height + 10,
      stroke: color, "stroke-width": 1.4, "stroke-dasharray": "4 3", opacity: .8 });
    // All methods share the same integer evaluation grid.
    for (const id of [...Object.keys(policies).filter((key) => key !== policy), policy]) {
      const selected = id === policy;
      const style = policies[id];
      const path = series[id].map((row, i) => {
        const h = y(row[metric]);
        return `${i === 0 ? "M" : "L"}${x(i)} ${h}`;
      }).join(" ");
      add("path", { d: path, fill: "none", stroke: style.color, opacity: selected ? 1 : .76,
        "stroke-width": selected ? 3.2 : 1.9, "stroke-linejoin": "round", "stroke-dasharray": style.dash });
      series[id].forEach((row, i) => {
        chart.append(marker(id, x(i), y(row[metric]), selected ? 3.7 : 2.8,
          selected ? style.color : "white", selected ? "white" : style.color, 1.5));
      });
    }
    add("text", { x: budget < 5 ? right - 2 : left + 2, y: baseY - 9,
      class: "baseline", "text-anchor": budget < 5 ? "end" : "start" }, "BM25");
    add("circle", { cx: px, cy: py, r: 12, fill: color, opacity: .16 });
    chart.append(marker(policy, px, py, 6, color, "white", 2));
    const dx = Math.min(right - 32, Math.max(left + 32, px));
    const dy = py < 40 ? py + 28 : py - 26;
    add("rect", { x: dx - 32, y: dy - 12, width: 64, height: 24, fill: color, rx: 6 });
    add("text", { x: dx, y: dy + 4.3, "text-anchor": "middle", class: "value" }, score(p[metric]));
  }

  function hover(event) {
    if (!coords) return;
    const rect = $("graph").getBoundingClientRect();
    const mouseX = event.clientX - rect.left;
    const i = Math.max(0, Math.min(10, Math.round(
      10 * (mouseX - coords.left) / (coords.right - coords.left)
    )));
    const tooltip = $("tooltip");
    tooltip.replaceChildren(node("strong", batchCap(i)));
    for (const [id, rows] of Object.entries(series)) {
      const line = node("p", tr(id), id === policy ? "active" : "");
      line.append(node("b", score(rows[i][metric])));
      tooltip.append(line);
    }
    tooltip.hidden = false;
    const x = coords.x(i);
    const edge = rect.width - tooltip.offsetWidth;
    const start = x + 13 > edge ? x - tooltip.offsetWidth - 13 : x + 13;
    tooltip.style.left = Math.max(0, Math.min(start, edge)) + "px";
    tooltip.style.top = event.clientY - rect.top < rect.height / 2 ?
      Math.max(0, rect.height - tooltip.offsetHeight) + "px" : "0";
    return i;
  }

  // Render the current allocation from observed counts, including any unspent budget.
  function renderReadout() {
    const p = point();
    const d = p[metric] - bm25[metric];
    const fullDelta = p[metric] - full[metric];
    const change = (value) => metric === "hit1" ?
      signed(value * 100, 2) + (zh ? " 个百分点" : " pp") : signed(value);
    const fewer = (100 * (1 - p.pairs / full.pairs)).toFixed(1).replace(/\.0$/, "");
    setText("policy", tr(policy));
    setText("score", score(p[metric]));
    setText("metric-name", metricNames[metric]);
    const baseline = node("span");
    baseline.append(node("b", change(d), sign(d)), zh ? " 相对 BM25" : " vs BM25");
    const reference = node("span");
    reference.append(node("b", change(fullDelta), sign(fullDelta)), zh ? " 相对全部重排" : " vs full");
    $("delta").replaceChildren(baseline, reference);
    setText("spent", `${count(p.pairs)} / ${count(full.pairs)}`);
    $("cost").firstElementChild.style.width = (100 * p.pairs / full.pairs) + "%";
    setText("saving", zh ? `比全部重排少打分 ${fewer}%` : `${fewer}% fewer pairs than full reranking`);
    setText("test-size", zh ? `${count(dataset.test)} 条查询` : `${count(dataset.test)} queries`);
    $("allocation").replaceChildren();
    $("depths").replaceChildren();
    for (const [depth, color] of Object.entries(depthColors)) {
      const min = { 0: 0, 2: 1, 5: 3, 10: 6 }[depth];
      let n = 0;
      for (let d = min; d <= Number(depth); d++) n += p.depths[d] || 0;
      if (n) {
        const segment = node("i");
        segment.style.flex = String(n);
        segment.style.setProperty("--depth", color);
        $("allocation").append(segment);
      }
      const entry = node("div");
      entry.style.setProperty("--depth", color);
      const key = depth === "0" ? tr("skip") : depth === "2" ? "2" : min + "–" + depth;
      entry.append(node("dt", key), node("dd", count(n)));
      $("depths").append(entry);
    }
    setText("net", (zh ? "净变化 " : "Net ") + signed(p.gained - p.lost, 0));
    setText("gained", "+" + count(p.gained));
    setText("lost", (p.lost ? "−" : "") + count(p.lost));
    setText("announcement", [dataset.name, tr(policy), batchCap(budget), metricNames[metric],
      score(p[metric]), tr("scored"), count(p.pairs)].join(" · "));
  }

  function forest(row, limit) {
    const toX = (v) => 60 + 55 * v / limit;
    const plot = svg("svg", { class: "forest", "aria-hidden": true, viewBox: "0 0 120 18" });
    const color = policies[row.policy]?.color || "#536483";
    const [a, b] = row.ci.map(toX);
    plot.append(svg("path", { d: "M60 0V18", stroke: "#9cacbf", "stroke-width": 1.2 }));
    plot.append(svg("path", { d: `M${a} 5V13M${b} 5V13M${a} 9H${b}`, stroke: color, "stroke-width": 1.6 }));
    plot.append(svg("circle", { cx: toX(row.ndcg - bm25.ndcg), cy: 9, r: 3.5, fill: color }));
    return plot;
  }

  function renderTable() {
    const p = point();
    const rows = [...Object.values(series).map((runs) => runs[budget]), bm25, full];
    const limit = Math.max(.0001, ...rows.flatMap((r) => [...r.ci, r.ndcg - bm25.ndcg]).map(Math.abs));
    const current = document.activeElement?.closest("#comparison button");
    $("comparison").replaceChildren();
    for (const row of rows) {
      const id = row.policy;
      const trEl = node("tr");
      const header = node("th");
      header.scope = "row";
      if (policies[id]) {
        const button = node("button");
        button.dataset.policy = id;
        button.setAttribute("aria-pressed", String(policy === id));
        button.append(swatch(id), tr(id));
        header.append(button);
      } else {
        header.textContent = tr(id);
        if (row.pairs > p.budget) header.append(node("span", tr("over"), "over"));
      }
      if (policy === id) trEl.className = "chosen";
      const ci = node("td", "", "interval");
      if (row === bm25) {
        ci.textContent = zh ? "基线" : "Reference";
      } else {
        const cell = node("div");
        cell.append(forest(row, limit), node("span", interval(row)));
        ci.append(cell);
      }
      const changes = node("td", "", "narrow-hide");
      changes.append(node("span", "+" + count(row.gained), "up"), " / ",
        node("span", (row.lost ? "−" : "") + count(row.lost), "down"));
      trEl.append(header, node("td", count(row.pairs)), node("td", row.ndcg.toFixed(4)), ci,
        node("td", percentage(row.hit1), "narrow-hide"), node("td", row.mrr.toFixed(4), "narrow-hide"), changes);
      $("comparison").append(trEl);
    }
    if (current) $("comparison").querySelector(`[data-policy="${policy}"]`).focus({ preventScroll: true });
    setText("description", tr("about")[policy]);
    const uncertainty = p.ci[0] <= 0 && p.ci[1] >= 0 ?
      (zh ? "区间包含 0。" : "The interval includes zero.") :
      (zh ? "区间不含 0。" : "The interval excludes zero.");
    const summary = `${signed(p.ndcg - bm25.ndcg)} · 95% CI ${interval(p)}`;
    setText("confidence", `${tr(policy)} · Δ nDCG@10 ${zh ? "相对" : "vs"} BM25  ${summary}  ${uncertainty}`);
  }

  // The query-level ledger covers one predefined cap, independent of the slider.
  function renderContrast() {
    const id = $("control").value;
    const result = dataset.contrasts?.[id];
    $("pairs-analysis").hidden = !result;
    if (!result) return;
    const cap = study.anchor;
    const learned = series.learned[cap];
    const reference = id === "bm25" ? bm25 : id === "full" ? full : series[id][cap];
    setText("contrast-title", zh ? `主实验的配对比较 · 平均每条查询预算 ${cap} 对` :
      `Direct paired comparison · study budget of ${cap} pairs per query`);
    const signClass = result.ci[0] > 0 ? "up" : result.ci[1] < 0 ? "down" : "";
    const cost = [count(learned.pairs), count(reference.pairs)];
    const diff = node("b", signed(result.delta), signClass);
    const direction = zh ? `${tr("learned")} − ${tr(id)}，打分 ${cost[0]} 对与 ${cost[1]} 对。` :
      `${tr("learned")} − ${tr(id)} · ${cost[0]} vs ${cost[1]} scored pairs. `;
    $("contrast").replaceChildren(direction, "Δ nDCG@10 ", diff, " · 95% CI ", interval(result));
    const n = count(study.samples);
    setText("assumptions", zh ?
      `本表固定使用主实验预算，不随滑块变化。以同一查询为单位对两种策略的分差重复抽样 ${n} 次，每次保留事先确定的重排方案。BM25 和全部重排作为独立参考。CSV 包含所有数据集的主实验结果，无查询原文。` :
      `This comparison stays at the study budget as you move the slider. It uses ${n} paired bootstrap draws of query-level differences with allocations held fixed. BM25 and full reranking are unconstrained references. The CSV covers every dataset and omits query text.`);
  }

  function viewLink() {
    // Avoid copying the local project path into a shared URL.
    const link = new URL(location.protocol === "file:" ?
      document.querySelector('link[rel="canonical"]').href : location.href);
    link.search = new URLSearchParams({ lang: zh ? "zh" : "en", dataset: dataset.id,
      budget, policy, metric }).toString();
    return link.href;
  }

  function render() {
    $("tooltip").hidden = $("share-status").hidden = $("share-url").hidden = true;
    setColors($("app"), policy);
    setText("context", [dataset.name, ...(zh ? [
      `测试 ${count(dataset.test)} 条`, `校准 ${count(dataset.dev)} 条`, `${count(dataset.docs)} 篇文档`
    ] : [
      `${count(dataset.test)} test queries`, `${count(dataset.dev)} calibration queries`, `${count(dataset.docs)} documents`
    ]), dataset.model].join("   ·   "));
    setText("model", `BM25   →   ${dataset.model}   ·   ${zh ? "基于已保存分数回放" : "Replay of precomputed scores"}`);
    for (const btn of $("metrics").children) {
      btn.setAttribute("aria-pressed", String(btn.dataset.metric === metric));
    }
    for (const btn of $("legend").children) {
      btn.setAttribute("aria-pressed", String(btn.dataset.policy === policy));
    }
    $("budget").value = budget;
    $("budget").setAttribute("aria-valuetext", `${budget} · ${batchCap(budget)}`);
    const fill = `calc(${budget * 10}% + ${10 - 2 * budget}px)`;
    $("budget").style.setProperty("--progress", `linear-gradient(90deg, var(--series) ${fill}, #e1e6f1 ${fill})`);
    for (const el of $("ticks").children) el.classList.toggle("current", Number(el.textContent) === budget);
    setText("cap", `${budget} / 10`);
    setText("allowance", batchCap(budget));
    renderReadout();
    renderTable();
    renderContrast();
    draw();
    // A local HTML file can be opened without granting it navigation privileges.
    if (location.protocol !== "file:") history.replaceState(null, "", viewLink());
  }

  function exportCsv() {
    const keys = Array.from({ length: 11 }, (_, i) => i);
    const rows = [
      ["dataset", "policy", "queries", "budget_pairs", "scored_pairs", "ndcg@10", "hit@1",
       "mrr@10", "gained@1", "lost@1", "ndcg_delta_ci95_low", "ndcg_delta_ci95_high",
       ...keys.map((d) => "count_depth_" + d)],
      ...dataset.points.map((p) => [dataset.id, p.policy, dataset.test, p.budget, p.pairs,
        p.ndcg, p.hit1, p.mrr, p.gained, p.lost, ...p.ci, ...keys.map((d) => p.depths[d] || 0)])
    ];
    const csv = rows.map((row) => row.join(",")).join("\r\n") + "\r\n";
    const link = node("a");
    link.href = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
    link.download = `ranklens-${dataset.id}-budgets.csv`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }

  async function share() {
    const address = viewLink();
    $("share-url").hidden = true;
    try {
      await navigator.clipboard.writeText(address);
      setText("share-status", tr("copied"));
    } catch {
      setText("share-status", tr("manual"));
      $("share-url").value = address;
      $("share-url").hidden = false;
      $("share-url").select();
    }
    $("share-status").hidden = false;
  }

  for (const ds of data) $("dataset").add(new Option(ds.name, ds.id));
  for (const id of Object.keys(policies)) {
    const button = node("button");
    button.dataset.policy = id;
    setColors(button, id);
    $("legend").append(button);
  }
  for (let i = 0; i <= 10; i++) $("ticks").append(node("span", String(i)));
  $("language").onclick = () => { zh = !zh; localize(); render(); };
  $("dataset").onchange = (event) => {
    dataset = data.find((d) => d.id === event.target.value);
    loadDataset();
    render();
  };
  $("metrics").onclick = (event) => {
    const btn = event.target.closest("button");
    if (btn) { metric = btn.dataset.metric; render(); }
  };
  $("legend").onclick = $("comparison").onclick = (event) => {
    const btn = event.target.closest("button");
    if (btn) { policy = btn.dataset.policy; render(); }
  };
  $("budget").oninput = () => { budget = Number($("budget").value); render(); };
  $("graph").onpointermove = (event) => {
    if (event.pointerType !== "touch") hover(event);
  };
  $("graph").onpointerleave = () => { $("tooltip").hidden = true; };
  $("graph").onclick = (event) => {
    budget = hover(event);
    const y = event.clientY - $("graph").getBoundingClientRect().top;
    let min = 12;
    for (const id of [policy, ...Object.keys(policies)]) {
      const distance = Math.abs(coords.y(series[id][budget][metric]) - y);
      if (distance < min) { min = distance; policy = id; }
    }
    render();
  };
  $("export").onclick = exportCsv;
  $("share").onclick = share;
  $("control").onchange = renderContrast;
  loadDataset();
  localize();
  $("app").hidden = false;
  render();
  new ResizeObserver(draw).observe($("graph"));
})();
