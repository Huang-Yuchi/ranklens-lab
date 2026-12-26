"use strict";

(() => {
  const $ = id => document.getElementById(id);
  const data = window.RANKLENS_RESULTS;
  if (!data?.scaling || !data?.tokens || !data?.streaming) {
    $("error").hidden = false;
    $("error").textContent = "Keep results-data.js beside results.html. 请把 results-data.js 和 results.html 放在同一目录。";
    return;
  }
  const planner = data.scaling.results.filter(r => r.name !== "synthetic");
  const trials = data.streaming.trials;
  const names = {fiqa: "FiQA", scifact: "SciFact", nfcorpus: "NFCorpus", arguana: "ArguAna", scidocs: "SCIDOCS"};
  const integer = n => n.toLocaleString("en-US");
  const median = values => [...values].sort((x, y) => x - y)[Math.floor(values.length / 2)];
  const signed = n => (n > 0 ? "+" : "") + n.toFixed(4);
  const docs = {
    en: {
      comparison: "Compare policies", lab: "Budget lab", viewer: "Report viewer", review: "Blind review",
      title: "How far does a reranking budget go?",
      subtitle: "Compare planner time, model inputs and request latency. Each measures a different cost.",
      explore: "Try a budget →", open: "Inspect my report ↗",
      speed: "planning speedup over exact DP",
      planner: "Time to allocate a batch",
      bounded: "Bounded", exact: "Exact DP", time: "Time in ms · Log scale", data: "Collection",
      how: "How the bound works ↗", raw: "↓ JSON",
      tokens: "Same pair count, same cost?",
      allocation: "Policy", pairs: "Pairs", over: "vs cap",
      fixed: "Fixed top 3", matched_pair_policy: "Matched pairs", token_policy: "Limit tokens",
      tokenMethod: "Count input tokens ↗", mode: "Budget", calls: "Calls",
      async: "Latency under load", spread: "3 trials", latency: "Latency percentile",
      individual: "Individual", pooled: "Pooled", packed: "Pooled + pack",
      asyncMethod: "Run the workload ↗", external: "Does routing transfer to unseen domains?",
      protocol: "Read the frozen protocol ↗", test: "Test set", ref: "Control",
      effect: "← Control better       Router better →", gap: "Small gaps first",
      adjustment: "98.75% CI · Bonferroni · 4 comparisons", inspect: "Inspect individual timings and throughput",
      seed: "Seed", callsLong: "Scorer calls", rate: "Queries/s",
      selected: r => `${names[r.name]} · ${integer(r.queries)} queries`,
      match: n => `matching depths across ${n} BEIR test sets at the same pair caps.`,
      limit: n => `Each dot is one planner run. Values are medians of ${n} runs. Retrieval, gain prediction and model inference are excluded. Select a row to compare.`,
      cap: n => `The fixed plan sets the cap at ${integer(n)} input tokens, excluding padding.`,
      changed: (n, k, base, matched) => `The token plan changed ${n} depths versus the original ${base}-pair plan. The matched control uses ${matched} pairs. Each input is capped at ${k} tokens.`,
      source: (gpu, burst) => `SciFact · Bursts of ${burst} · ${gpu}`,
      tail: (p, v, n) => `Medians of three runs. Packed ${p} peaked at ${v} ms. Pooling also changed the work from ${n[0]} to ${n[1]} scored pairs.`,
      design: (d, n) => `Router frozen after ${integer(d.calibration)} source examples · ${integer(n)} new queries · Groups of up to ${d.width} · ${d.rate} scores per query on average at most.`,
      findings: (a, b, n) => `Of ${n} paired intervals, ${a} favor the router, ${b} favor the control and ${n - a - b} include zero. Each interval resamples whole batches, conditional on one fitted router and batch order.`,
    },
    zh: {
      comparison: "策略对照", lab: "预算实验室", viewer: "报告查看器", review: "盲审演示",
      title: "同样的重排预算，能做多少事？",
      subtitle: "分别衡量分配预算的时间、模型输入量和请求延迟，观察三种成本如何变化。",
      explore: "调整重排预算 →", open: "查看我的报告 ↗",
      speed: "有界求解相对精确规划的加速比",
      planner: "分配一批查询的预算需要多久？",
      bounded: "有界求解", exact: "精确规划", time: "耗时（毫秒）· 对数轴", data: "数据集",
      how: "了解求解器的误差上界 ↗", raw: "↓ JSON",
      tokens: "打分次数相同，成本也相同吗？",
      allocation: "分配策略", pairs: "打分对数", over: "与上限之差",
      fixed: "固定前三", matched_pair_policy: "等次数分配", token_policy: "限制 token",
      tokenMethod: "查看输入长度的计算方式 ↗", mode: "预算模式", calls: "调用次数",
      async: "并发请求的延迟", spread: "三轮实测", latency: "延迟百分位",
      individual: "逐条分配", pooled: "共享预算", packed: "共享并拼批",
      asyncMethod: "复现并发请求 ↗", external: "换到未见过的领域，还能提高排序质量吗？",
      protocol: "查看预先固定的实验方案 ↗", test: "测试集", ref: "对照组",
      effect: "← 对照组更好       分配器更好 →", gap: "小分差优先",
      adjustment: "98.75% 区间 · Bonferroni 校正 · 4 组对比", inspect: "查看逐轮计时与请求吞吐量",
      seed: "种子", callsLong: "打分函数调用次数", rate: "每秒查询数",
      selected: r => `${names[r.name]} · ${integer(r.queries)} 条查询`,
      match: n => `条查询的重排深度一致。两种求解器在 ${n} 个 BEIR 测试集上使用相同的打分次数上限。`,
      limit: n => `每个点代表一次计时，右侧显示 ${n} 次实测的中位数。仅统计预算规划，不含检索、收益预测和模型推理。点击行可切换数据集。`,
      cap: n => `按固定前三的输入量设置上限，共 ${integer(n)} 个 token，不计批次补齐。`,
      changed: (n, k, base, matched) => `与原方案（打分 ${base} 次）相比，按长度分配改变了 ${n} 条查询的重排深度。表中等次数对照组打分 ${matched} 次。每对输入最多 ${k} 个 token。`,
      source: (gpu, burst) => `SciFact · 每批提交 ${burst} 个请求 · ${gpu}`,
      tail: (p, v, n) => `表中为三轮中位数，拼批的 ${p} 最高达 ${v} 毫秒。共享预算后，打分对数从 ${n[0]} 增加到 ${n[1]}。`,
      design: (d, n) => `用 ${integer(d.calibration)} 条源域数据校准分配器并冻结。新领域共 ${integer(n)} 条查询，每批最多 ${d.width} 条，平均每题最多打分 ${d.rate} 次。`,
      findings: (a, b, n) => `${n} 个配对区间中，${a} 个支持分配器更优，${b} 个支持对照组更优，${n - a - b} 个包含零。固定分配器和分批顺序后，按整批重采样计算区间。`,
    },
  };

  let language = (new URLSearchParams(location.search).get("lang") || navigator.language).startsWith("zh") ? "zh" : "en";
  let t = docs[language];
  let selected = "fiqa", metric = "p95";

  function node(tag, value, cls) {
    const el = document.createElement(tag);
    if (value != null) el.textContent = value;
    if (cls) el.className = cls;
    return el;
  }

  function shape(tag, attrs = {}) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
    return el;
  }

  function plot(height = 42) {
    return shape("svg", {height, width: "100%", "aria-hidden": true});
  }

  function line(root, x1, x2, y1, y2, cls) {
    root.append(shape("line", {x1: x1 + "%", x2: x2 + "%", y1, y2, class: cls}));
  }

  function dot(root, x, y, kind, value) {
    const circle = shape("circle", {cx: x + "%", cy: y, r: 3.4, class: kind});
    const title = shape("title");
    title.textContent = value;
    circle.append(title);
    root.append(circle);
  }

  function selectRow(name) {
    selected = name;
    const r = planner.find(r => r.name === name);
    $("selected").textContent = t.selected(r);
    $("speed").textContent = (r.exact.median_ms / r.bounded.median_ms).toFixed(1) + "×";
    $("duration").textContent = r.exact.median_ms.toFixed(2) + " ms → " + r.bounded.median_ms.toFixed(2) + " ms";
    for (const row of $("times").children) row.setAttribute("aria-pressed", String(row.dataset.name === selected));
  }

  function renderPlan() {
    const n = planner.reduce((v, r) => v + r.queries, 0);
    const changes = planner.reduce((v, r) => v + r.exact.differing_choices, 0);
    $("matches").textContent = integer(n - changes) + " / " + integer(n);
    $("agreement").textContent = t.match(planner.length);
    $("boundary").textContent = t.limit(data.scaling.repeats);
    $("times").replaceChildren();
    // Log axis spans 1–500 ms. Five vertical offsets keep close trials visible.
    const x = ms => 2 + 96 * Math.log(ms) / Math.log(500);
    for (const r of planner) {
      const row = node("button", null, "timing");
      row.dataset.name = r.name;
      row.onclick = () => selectRow(r.name);
      const chart = plot(46);
      for (const tick of [1, 10, 100, 500]) line(chart, x(tick), x(tick), 0, 46, "guide");
      const a = x(r.bounded.median_ms), b = x(r.exact.median_ms);
      line(chart, a, b, 23, 23, "segment");
      const caption = node("span", names[r.name]);
      caption.append(node("small", integer(r.queries) + (language === "zh" ? " 条" : " queries")));
      row.setAttribute("aria-label", [t.selected(r), t.bounded + " " + r.bounded.median_ms + " ms",
        t.exact + " " + r.exact.median_ms + " ms"].join(", "));
      row.append(caption, chart);
      for (const kind of ["bounded", "exact"]) {
        const times = r[kind].times_ms;
        const center = x(r[kind].median_ms);
        line(chart, center, center, 5, 41, kind);
        times.forEach((v, i) => dot(chart, x(v), i * 8 + 7, kind, v + " ms"));
        row.append(node("b", r[kind].median_ms.toFixed(2), kind));
      }
      $("times").append(row);
    }
    selectRow(selected);
  }

  function renderTokens() {
    const r = data.tokens.results.find(x => x.dataset === $("collection").value);
    $("allowance").textContent = t.cap(r.token_cap);
    $("token-list").replaceChildren();
    for (const policy of ["fixed", "matched_pair_policy", "token_policy"]) {
      const value = r[policy];
      const diff = value.tokens - r.token_cap;
      const line = node("div", null, "token-row");
      const gap = node("b", (diff > 0 ? "+" : "") + integer(diff), diff > 0 ? "over" : diff < 0 ? "under" : "");
      line.append(node("span", t[policy]), node("span", integer(value.pairs)), node("span", integer(value.tokens)), gap,
        node("span", value.ndcg10.toFixed(6)));
      $("token-list").append(line);
    }
    $("token-note").textContent = t.changed(r.changed_depths, data.tokens.max_length, integer(r.pair_policy.pairs), integer(r.matched_pair_policy.pairs));
  }

  function mode(row) {
    return row.max_batch === 1 ? "individual" : row.pack ? "packed" : "pooled";
  }

  function renderTrials() {
    const stream = data.streaming;
    $("hardware").textContent = t.source(stream.device, stream.burst);
    $("latency").textContent = metric + " · ms";
    $("latencies").setAttribute("aria-label", t.latency);
    for (const btn of $("latencies").children) btn.setAttribute("aria-pressed", String(btn.dataset.metric === metric));
    $("trials").replaceChildren();
    const time = r => r.latency_ms[metric];
    const max = Math.max(...trials.map(time));
    const x = v => 3 + 94 * v / max;
    const pairs = [];
    for (const group of ["individual", "pooled", "packed"]) {
      const runs = trials.filter(r => mode(r) === group);
      const values = runs.map(time);
      const chart = plot(32);
      line(chart, 3, 97, 16, 16, "rail");
      line(chart, x(Math.min(...values)), x(Math.max(...values)), 16, 16, "range");
      values.forEach((v, i) => dot(chart, x(v), 8 + i * 8, "bounded", v + " ms"));
      const row = node("div", null, "trial-row");
      row.append(node("span", t[group]), chart, node("b", median(values).toFixed(2)),
        node("span", median(runs.map(r => r.counts.scorer_calls))), node("span", median(runs.map(r => r.ndcg10)).toFixed(4)));
      $("trials").append(row);
      pairs.push(median(runs.map(r => r.counts.attempted_pairs)));
    }
    const peak = Math.max(...trials.filter(r => mode(r) === "packed").map(time));
    $("tail").textContent = t.tail(metric, peak.toFixed(2), pairs);
  }

  function renderTransfer() {
    const experiment = data.transfer;
    const entries = Object.entries(experiment?.datasets || {});
    if (!entries.length) return;
    $("transfer").hidden = false;
    $("design").textContent = t.design(experiment, entries.reduce((n, [, r]) => n + r.info.queries, 0));
    $("effects").replaceChildren();
    const rows = entries.flatMap(([name, r]) =>
      Object.entries(r.contrasts).map(([ref, comparison]) => ({name, ref, ...comparison})));
    const limit = Math.max(0.0001, ...rows.flatMap(r => r.interval.map(Math.abs)));
    const x = v => 50 + 47 * v / limit;
    let wins = 0, losses = 0;
    for (const r of rows) {
      const [lo, hi] = r.interval;
      if (lo > 0) wins++;
      if (hi < 0) losses++;
      const chart = plot(36);
      const kind = lo > 0 ? "bounded" : hi < 0 ? "over" : "exact";
      line(chart, 50, 50, 0, 36, "zero");
      line(chart, x(lo), x(hi), 18, 18, kind);
      for (const bound of [lo, hi]) line(chart, x(bound), x(bound), 12, 24, kind);
      dot(chart, x(r.delta), 18, kind, r.delta);
      const row = node("div", null, "effect-row");
      row.append(node("b", names[r.name]), node("span", t[r.ref]), chart,
        node("b", signed(r.delta), kind), node("span", "[" + r.interval.map(signed).join(", ") + "]"));
      $("effects").append(row);
    }
    $("findings").textContent = t.findings(wins, losses, rows.length);
  }

  function renderRaw() {
    const box = $("observations");
    box.replaceChildren();
    function table(head, rows) {
      const frame = node("div", null, "scroll");
      frame.tabIndex = 0;
      const table = node("table");
      const tr = node("tr");
      for (const h of head) tr.append(node("th", h));
      table.append(tr);
      for (const values of rows) {
        const row = node("tr");
        for (const v of values) row.append(node("td", v));
        table.append(row);
      }
      frame.append(table);
      box.append(frame);
    }
    table([t.data, t.planner, ...Array.from({length: data.scaling.repeats}, (_, i) => "#" + (i + 1) + " (ms)")],
      planner.flatMap(r => ["bounded", "exact"].map(key => [names[r.name], t[key], ...r[key].times_ms])));
    table([t.mode, t.seed, t.pairs, t.callsLong, t.rate, "p50 (ms)", "p95 (ms)", "p99 (ms)", "nDCG@10"],
      trials.map(r => [t[mode(r)], r.seed, r.counts.attempted_pairs, r.counts.scorer_calls,
        r.queries_per_second, r.latency_ms.p50, r.latency_ms.p95, r.latency_ms.p99, r.ndcg10]));
  }

  function render() {
    t = docs[language];
    document.documentElement.lang = language;
    document.title = t.title + " · RankLens Lab";
    for (const el of document.querySelectorAll("[data-t]")) el.textContent = t[el.dataset.t];
    for (const link of document.querySelectorAll("[data-page]")) {
      link.href = "./" + link.dataset.page + ".html?lang=" + language + (link.dataset.page === "index" ? "#review" : "");
    }
    $("lang").textContent = language === "zh" ? "English" : "中文";
    $("collection").setAttribute("aria-label", t.data);
    renderPlan();
    renderTokens();
    renderTrials();
    renderTransfer();
    renderRaw();
  }

  for (const r of data.tokens.results) $("collection").add(new Option(names[r.dataset], r.dataset));
  $("collection").value = "nfcorpus";
  $("collection").onchange = renderTokens;
  for (const btn of $("latencies").children) btn.onclick = () => {
    metric = btn.dataset.metric;
    renderTrials();
  };
  $("lang").onclick = () => {
    language = language === "en" ? "zh" : "en";
    render();
  };
  render();
  document.querySelector("main").hidden = false;
})();
