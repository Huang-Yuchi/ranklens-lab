"""Generate or verify the self-contained bilingual component comparison page."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from ranklens_lab.data import read_json, write_text

DOCS = Path(__file__).resolve().parents[1] / "docs"
PAGE = DOCS / "comparison.html"


def render():
    data = read_json(DOCS / "controlled.json")
    for dataset in data["datasets"].values():
        for effect in dataset["contrasts"].values():
            if max(map(abs, (*effect["ci95"], effect["delta"]))) > 0.025:
                raise ValueError("An effect exceeds the chart axis. Update the scale and labels.")
    ledger = (DOCS / "controlled.csv").read_text(encoding="utf-8")
    if hashlib.sha256(ledger.encode()).hexdigest() != data["ledger_sha256"]:
        raise ValueError("controlled.csv and controlled.json are out of sync")
    rows = csv.DictReader(ledger.splitlines())
    # Each policy needs only one character per query. Never embed query text or IDs.
    fields = rows.fieldnames[8:]
    for ds in data["datasets"].values():
        ds["actions"] = {p: [] for p in fields}
    for row in rows:
        ds = data["datasets"][row["dataset"]]
        for p, sequence in ds["actions"].items():
            if len(sequence) != int(row["row"]):
                raise ValueError("Unexpected row order")
            sequence.append("0123456789A"[int(row[p])])
    for ds in data["datasets"].values():
        for p, sequence in ds["actions"].items():
            if len(sequence) != ds["queries"]:
                raise ValueError("Incomplete query ledger")
            ds["actions"][p] = "".join(sequence)
    packed = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return TEMPLATE.replace("__DATA__", packed)


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="theme-color" content="#172642">
<meta name="description" content="Compare model class, ranking priority, prefix flexibility and budget optimizers on five BEIR retrieval collections.">
<meta property="og:title" content="What changes reranking quality? · RankLens Lab">
<meta property="og:description" content="Explore 50 comparisons across 3,677 queries. Check matched costs, paired uncertainty and per-query reranking decisions.">
<meta property="og:type" content="website">
<meta property="og:url" content="https://huang-yuchi.github.io/ranklens-lab/comparison.html">
<meta property="og:image" content="https://huang-yuchi.github.io/ranklens-lab/comparison.png">
<meta name="referrer" content="no-referrer">
<link rel="canonical" href="https://huang-yuchi.github.io/ranklens-lab/comparison.html">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Reranking comparisons · RankLens Lab</title>
<style>
:root{
 --ink:#142544;--muted:#546683;--accent:#4845c8;--line:#dae2ee;--mint:#75ebcf;
 --mono:ui-monospace,"Cascadia Mono",Consolas,monospace;
 font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;
 color:var(--ink);background:#f5f7fb;font-variant-numeric:tabular-nums;
}
*{box-sizing:border-box}
body,h1,h2,p{margin:0}
[hidden]{display:none!important}
a{color:var(--accent);text-decoration:none;font-weight:600}
a:hover{text-decoration:underline;text-underline-offset:4px}
:focus-visible{outline:3px solid #827ef4;outline-offset:2px}
button,select{
 border:1px solid #cfd8e8;border-radius:8px;background:white;color:inherit;
 font:inherit;font-weight:600;cursor:pointer;min-height:36px;padding:0 10px;max-width:100%;
}
button:hover,select:hover{border-color:var(--accent);color:var(--accent)}
.wrap{width:min(92%,1232px);margin-inline:auto}
header{background:white;border-bottom:1px solid var(--line)}
nav,.line,.filters,.pillars,footer,.links,.row,.label{display:flex;align-items:center;flex-wrap:wrap;gap:16px}
nav{gap:25px;min-height:63px;font-size:14px}
nav a{color:#465576}
.repo{display:inline-flex;align-items:center;gap:7px;padding:7px 14px;background:var(--accent);color:white;border-radius:8px}
.repo:hover{background:#3533a6;text-decoration:none}
.brand{display:flex;align-items:center;gap:7px;margin-right:auto;color:var(--ink);font-size:21px;font-weight:730;letter-spacing:-.045em}
.brand svg{color:var(--accent)}
#lang{font-size:13px;min-height:32px}
.line,footer{justify-content:space-between}
.intro{margin:26px 0 20px}
h1{font-size:clamp(27px,2.65vw,36px);font-weight:710;letter-spacing:-.035em;line-height:1.26}
h2{font-size:20px;line-height:1.35;letter-spacing:-.02em}
:lang(zh) h1,:lang(zh) h2{letter-spacing:0}
p{color:var(--muted)}
.intro p{margin-top:6px}
.pillars{border-left:1px solid var(--line);padding-left:25px;font-size:13px;color:var(--muted);gap:27px}
.pillars b{display:block;font-size:22px;color:var(--ink);line-height:1.26}
.hero,section,details{background:white;box-shadow:inset 0 0 0 1px var(--line),0 6px 22px #23395308;border-radius:16px}
section,details{margin-top:17px;padding:21px 26px}
.hero{display:grid;grid-template-columns:32% minmax(0,1fr);padding:0}
aside{background:radial-gradient(ellipse at 100% 0,#34447d,transparent 74%),#172641;
 color:#d8e1fa;border-radius:16px 0 0 16px;padding:26px 28px;display:flex;flex-direction:column;justify-content:center}
aside small,aside p{font-size:13px;color:inherit}
aside b,aside strong{color:white}
#name{font-weight:680;font-size:19px;color:white}
#name:before{content:"";display:inline-block;vertical-align:3px;width:9px;height:9px;border-radius:50%;background:var(--mint);box-shadow:0 0 0 4px #ffffff12;margin-right:11px}
#delta{font-size:clamp(42px,4.45vw,68px);line-height:1.15;letter-spacing:-.042em;color:var(--mint);margin:10px 0 3px}
#ci{font:14px/1.6 var(--mono);color:white}
#method{margin-bottom:3px}
.cards{display:grid;grid-template-columns:1fr 1fr;margin:19px 0 15px;padding:15px 0;border-block:1px solid #ffffff38;gap:0}
.cards>div{display:flex;flex-direction:column;justify-content:space-between;gap:4px}
.cards>div+div{border-left:1px solid #ffffff38;padding-left:15px}
.cards b{font:600 21px var(--mono)}
.cards small{font-size:12px}
.cards span{font-size:13px;color:white;line-height:1.35;font-weight:550}
#evidence{margin-bottom:3px}
.chart{padding:21px 26px 20px;min-width:0}
.filters{gap:12px;justify-content:space-between;font-size:14px}
.filters label{display:flex;flex-direction:column;gap:5px;font-size:13px;color:var(--muted);font-weight:600;min-width:0}
.filters select{color:var(--ink);font-size:14px}
.filters label:first-child{flex:1}
#control{color:var(--accent);background:#f6f6ff;border-color:#bfbcff}
#question{min-height:3em;font-size:14px;margin:12px 0 8px}
.chart-grid{display:grid;grid-template-columns:98px minmax(80px,1fr) 82px 172px;gap:10px;align-items:center;padding:0 10px}
.chart-grid>*:nth-child(n+3){text-align:right}
.legend{font-size:12px;color:var(--muted);line-height:1.3;margin-bottom:5px}
.scale{display:flex;justify-content:space-between;color:var(--muted);font:11px var(--mono)}
.point{min-height:49px;width:100%;background:transparent;border:0;text-align:left;font-size:14px}
.point:hover{background:#f3f5fb}
.point[aria-pressed=true]{background:#f0f2ff;box-shadow:inset 3px 0 0 var(--accent);color:var(--accent)}
.point b,.range{font:600 14px var(--mono)}
.range{font-size:12px;font-weight:400}
.bar{position:relative;height:100%;display:flex;align-items:center;background:linear-gradient(to right,transparent calc(50% - .6px),#c0c9db calc(50% - .6px),#c0c9db calc(50% + .6px),transparent calc(50% + .6px))}
.bar i,.bar em{position:absolute;background:currentColor}
.bar i{height:3px}
.bar i:before,.bar i:after{content:"";position:absolute;top:-4px;height:11px;width:2px;background:currentColor}
.bar i:after{right:0}
.bar em{width:11px;height:11px;border:2px solid white;border-radius:50%;transform:translateX(-50%);box-shadow:0 0 0 1px}
.neg{color:#b03f28}
.pos{color:#00785e}
#axis{text-align:center;font-size:12px;margin:6px 0 10px}
.note{border-top:1px solid var(--line);padding-top:10px;font-size:13px}
#summary{font-size:14px;margin-top:6px}
.row{gap:10px}
.row label{display:flex;align-items:center;gap:6px;font-size:13px;color:var(--muted)}
.row select{font-size:14px;color:var(--ink)}
#allocations{display:grid;grid-template-columns:148px repeat(30,minmax(0,1fr)) 74px;align-items:center;gap:4px;margin:18px 0 12px}
#allocations .slot{text-align:center;border-radius:5px;font:600 13px/32px var(--mono)}
.grid-label{font-weight:600;line-height:1.25;font-size:13px}
.total{text-align:right;font:600 14px var(--mono)}
#allocations .dim{font-size:11px;text-align:center;color:var(--muted)}
.d0{background:#edf1f8;color:#485c79}
.d2{background:#d7f3ec;color:#005047}
.d5{background:#a3dcd1;color:#0a4644}
.d10{background:#146f69;color:white}
.label{justify-content:space-between;gap:8px;font-size:13px}
#change{font-weight:600}
summary{cursor:pointer;color:var(--ink);font-weight:650}
details p{margin:12px 0;font-size:14px}
.links,footer{font-size:13px;gap:13px}
footer{margin:21px 0 33px}
@media(max-width:1100px){
 .wrap{width:95%}
 .chart-grid{grid-template-columns:87px minmax(68px,1fr) 76px 159px;gap:7px;padding-inline:8px}
 .chart,aside,section,details{padding:18px}
 .pillars{gap:15px;padding-left:15px}
 #allocations{grid-template-columns:126px repeat(30,minmax(0,1fr)) 62px;gap:3px}
}
@media(max-width:940px){
 .hero{display:flex;flex-direction:column}
 aside{order:1;border-radius:0 0 16px 16px;display:grid;grid-template-columns:1fr 1.2fr;column-gap:18px}
 .cards{grid-column:2;grid-row:1 / 6;border:0;padding:0;margin:0;align-items:center}
 #name{font-size:17px}
 #delta{font-size:37px;margin:5px 0}
 aside p,#evidence{grid-column:1 / -1}
 #evidence{margin-top:11px}
 .pillars{display:none}
 #allocations{grid-template-columns:120px repeat(30,minmax(0,1fr)) 44px;gap:2px}
 #allocations .slot{font-size:11px}
 nav{gap:12px}
}
@media(max-width:780px){
 #allocations{display:flex;flex-wrap:wrap;align-items:center;gap:4px}
 #allocations .dim{display:none}
 .grid-label{width:100%;margin:9px 0 2px}
 #allocations .slot{flex:0 0 calc((100% - 56px) / 15)}
 #allocations .total{flex:1 0 100%;font-size:12px}
 #allocations{margin:4px 0}
 nav a.secondary{display:none}
}
@media(max-width:640px){
 .wrap{width:94%}
 nav{min-height:54px}
 nav a:not(.brand,.repo){display:none}
 .repo{font-size:13px;padding:6px 10px}
 .intro{margin:18px 0 13px}
 .intro p{font-size:14px}
 .chart,aside,section,details{padding:14px}
 .chart-grid{grid-template-columns:72px minmax(55px,1fr) 69px;gap:4px}
 .chart-grid>:nth-child(4){display:none}
 .point,.point b{font-size:12px}
 .point{min-height:39px}
 .scale{font-size:10px}
 .legend{font-size:11px}
 .filters{display:grid;grid-template-columns:minmax(0,1fr);gap:7px}
 .filters label{gap:3px;font-size:12px}
 .filters select{font-size:13px;width:100%}
 .filters label+label{display:none}
 #question{min-height:0;margin:10px 0;font-size:13px}
 aside{display:flex;gap:2px}
 .cards{margin:10px 0;padding:10px 0;border-block:1px solid #ffffff38;align-items:stretch}
 #evidence{margin-top:0}
 .row{gap:8px;flex-wrap:wrap}
 .row select{font-size:13px;min-height:34px}
 #allocations .slot{flex-basis:calc((100% - 36px) / 10)}
 #ci{font-size:13px}
 h2{font-size:18px}
 .line{gap:8px}
}
@media(max-width:420px){
 .brand{font-size:18px}
 nav{gap:7px}
 .repo{font-size:12px;padding-inline:7px}
 .brand svg{width:24px}
 #control{padding:0 4px}
}
</style>
</head>
<body>
<header><nav class="wrap">
 <a href="./results.html" class="brand home"><svg aria-hidden="true" width="30" height="30" viewBox="0 0 34 34" fill="none" stroke="currentColor" stroke-linecap="round"><circle cx="14.5" cy="14.5" r="11.5" stroke-width="3.6"/><path d="M23 23l7 7" stroke-width="4.5"/><path d="M9 18v-3m5.5 3v-8m5.5 8v-5" stroke-width="2.8"/></svg>RankLens Lab</a>
 <a class="home" data-word="home" href="./results.html"></a>
 <a class="secondary" data-word="design" data-doc="controlled" href="./controlled.md"></a>
 <a class="repo" href="https://github.com/Huang-Yuchi/ranklens-lab">GitHub ↗</a>
 <button id="lang">中文</button>
</nav></header>
<noscript>Please enable JavaScript to explore the comparisons. 请启用 JavaScript 查看对照实验。</noscript>
<main class="wrap">
 <div class="intro line">
   <div><h1 data-word="title"></h1><p data-word="subtitle"></p></div>
   <div class="pillars">
    <span><b id="count"></b><span data-word="queries"></span></span>
    <span><b id="batches"></b><span data-word="batches"></span></span>
    <span><b id="tests"></b><span data-word="tests"></span></span>
   </div>
 </div>
 <section class="hero">
   <aside aria-live="polite">
     <div id="name"></div><small id="population"></small>
     <strong id="delta"></strong>
     <small id="method"></small>
     <div id="ci"></div>
     <div class="cards">
       <div><span id="nameA"></span><b id="scoreA"></b><small id="pairsA"></small></div>
       <div><span id="nameB"></span><b id="scoreB"></b><small id="pairsB"></small></div>
     </div>
     <b id="evidence"></b>
     <p id="interpretation"></p>
   </aside>
   <div class="chart">
     <div class="filters">
       <label><span data-word="contrast"></span><select id="control"></select></label>
       <label><span data-word="dataset"></span><select id="dataset"></select></label>
     </div>
     <p id="question"></p>
     <div class="chart-grid legend">
       <span data-word="dataset"></span>
       <div class="scale" aria-hidden="true"><span>−.025</span><span>0</span><span>+.025</span></div>
       <span>Δ nDCG@10</span><span data-word="ci"></span>
     </div>
     <div id="forest"></div>
     <p id="axis" data-word="axis"></p>
     <p class="note" id="takeaway"></p>
   </div>
 </section>
 <section>
  <div class="line">
    <h2 data-word="batchTitle"></h2>
    <div class="row">
     <label id="seedWrap"><span data-word="seed"></span><select id="seed"></select></label>
     <label><span data-word="batch"></span><select id="batch"></select></label>
    </div>
  </div>
  <p id="summary"></p>
  <div id="allocations"></div>
  <div class="label"><span id="change"></span><p data-word="legend"></p></div>
 </section>
 <details>
  <summary data-word="read"></summary>
  <p id="method1"></p><p id="method2"></p><p id="method3"></p>
  <div class="links">
    <a data-word="design" data-doc="controlled" href="./controlled.md"></a>
    <a data-word="ledger" download href="./controlled.csv"></a>
    <a data-word="raw" download href="./controlled.json"></a>
  </div>
 </details>
 <footer>
   <a class="home" data-word="home" href="./results.html"></a>
   <a data-word="cutoff" data-doc="cutoff" href="./cutoff.md"></a>
   <a data-word="pilot" data-doc="labpilot" href="./labpilot.md"></a>
 </footer>
</main>
<script id="measurements" type="application/json">__DATA__</script>
<script>
"use strict";
const el = id => document.getElementById(id);
const data = JSON.parse(el("measurements").textContent);
const sets = data.datasets;
const names = {scifact:"SciFact", nfcorpus:"NFCorpus", fiqa:"FiQA", arguana:"ArguAna", scidocs:"SCIDOCS"};
const params = new URLSearchParams(location.search);
if (location.protocol === "https:" || location.protocol === "http:") {
 const docs = document.querySelector(".repo").href + "/blob/main/docs/";
 document.querySelectorAll("[data-doc]").forEach(node=>{node.href=docs+node.dataset.doc+".md";});
}
let zh = params.has("lang") ? params.get("lang")==="zh" : navigator.language.startsWith("zh");
const tx = (en, cn) => zh ? cn : en;
const number = n => n.toLocaleString("en-US",{maximumFractionDigits:1});
const score = n => n.toFixed(5);
const delta = n => (n > 0 ? "+" : n < 0 ? "−" : "") + score(Math.abs(n));
const ci = e => "[" + e.ci95.map(delta).join(", ") + "]";
const text = (id,s) => { el(id).textContent = s; };
const words = {
 title:["What changes reranking quality?", "哪些因素改变了重排效果？"],
 subtitle:["Hold the budget fixed. Compare the model, the allowed depths and the planner.", "固定预算上限，分别比较预测模型、可选重排深度和分配算法。"],
 home:["All results","实验总览"],design:["Experiment design","实验说明"],queries:["Test queries","测试查询"],
 tests:["Comparisons","对照实验"],batches:["Batches","查询批次"],contrast:["What changes?","选择对照实验"],
 dataset:["Dataset","数据集"],ci:["95% interval","95% 区间"],
 axis:["Left favors B   ·   Right favors A   ·   Select a row for details", "左侧偏向 B   ·   右侧偏向 A   ·   选择数据集查看详情"],
 batchTitle:["Where did the budget go?","打分次数分给了哪些问题？"],batch:["Batch","批次"],seed:["MLP seed","MLP 种子"],
 legend:["One cell per query. 0 skips reranking. Larger numbers score more documents.", "每格代表一个问题。0 表示跳过，数字越大，重排的文档越多。"],
 read:["How to read the intervals and check the data","如何解读统计结果与复核数据"],
 raw:["Full results · JSON","完整结果 · JSON"],ledger:["Query decisions · CSV","逐题分配 · CSV"],
 cutoff:["Academic baselines","论文方法对照"],pilot:["LabPilot integration","LabPilot 接入"]
};
const controls = {
 "ridge_flex-ridge_ten":["Ridge · Flexible vs fixed depths","岭回归 · 多深度与二选一"],
 "mlp_flex-mlp_ten":["MLP · Flexible vs fixed depths","MLP · 多深度与二选一"],
 "mlp_dp-ridge_dp":["MLP vs ridge · Shared cap","MLP 与岭回归 · 相同预算上限"],
 "mlp_ten-ridge_ten":["MLP vs ridge · Same spend","MLP 与岭回归 · 相同打分次数"],
 "ridge_ten-gap_ten":["Ridge vs gap · Same spend","岭回归与分差 · 相同打分次数"],
 "mlp_ten-gap_ten":["MLP vs gap · Same spend","MLP 与分差 · 相同打分次数"],
 "ridge_dp-ridge_swap":["Ridge · Reassign the same depths","岭回归 · 重新分配相同深度"],
 "mlp_dp-mlp_swap":["MLP · Reassign the same depths","MLP · 重新分配相同深度"],
 "ridge_dp-ridge_greedy":["Ridge · Exact vs greedy","岭回归 · 精确与贪心算法"],
 "mlp_dp-mlp_greedy":["MLP · Exact vs greedy","MLP · 精确与贪心算法"]
};
const menu = (id, options, selected) => {
 const target = el(id);
 target.replaceChildren(...Object.entries(options).map(([key,value])=>new Option(value,key)));
 if (Object.hasOwn(options,selected)) target.value=selected;
};
function label(key) {
 const [model,suffix] = key.split("_");
 const kind = model==="ridge" ? tx("Ridge","岭回归") : model==="mlp" ? "MLP" : tx("Gap","分差");
 const rule = {dp:tx("DP","动态规划"),ten:"0 / 10",flex:"0 / 2 / 5 / 10",swap:tx("Gap order","按分差"),greedy:tx("Greedy","贪心")};
 return kind + " · " + rule[suffix];
}
function explain(control) {
 if (control.includes("flex")) return tx(
   "Can intermediate depths help? A can score 2, 5 or 10 documents. B can only score 10. Both can skip and both spend exactly the same amount.",
   "允许重排两篇或五篇有帮助吗？A 可以选 2、5、10 篇，B 只能选 10 篇。两者都能跳过，且每批实际打分次数相同。");
 if (control.endsWith("_ten")) return tx(
   "Who picks the better queries? Both sides score the same number of ten-document lists. Gap prioritizes the smallest difference between the first two scores.",
   "谁更擅长挑出值得重排的问题？双方选取同样多的问题，每题重排十篇。分差规则优先选择前两名得分最接近的问题。");
 if (control.includes("swap")) return tx(
   "Does assigning the right depth matter? B reuses A’s depth counts but gives the deepest prefixes to the smallest first-stage score gaps within each eligible group.",
   "同样的深度分给谁更好？B 在每组可选深度相同的问题中，沿用 A 各个深度的次数，把最长前缀分给前两名得分最接近的问题。");
 if (control.includes("greedy")) return tx(
   "Both use the same forecasts. A optimizes total predicted gain. B takes the best affordable gain per pair and locks that query. Actual spending can differ.",
   "两者使用相同的收益预测。A 最大化整批预测收益。B 每步选择每次打分收益最高的可行方案，然后锁定该问题。实际用量可能不同。");
 return tx("Does a neural predictor help? Both models use the same seven features and exact planner. Each can leave capacity unused. MLP scores average five runs.",
   "神经网络的预测更有用吗？两者使用相同的七个特征和精确规划器，均可保留未用预算。MLP 给出五次训练的平均表现。");
}
function forest(control, chosen) {
 const holder = el("forest");
 holder.replaceChildren();
 for (const [key,name] of Object.entries(names)) {
   const effect = sets[key].contrasts[control];
   const row = document.createElement("button");
   row.className="chart-grid point";
   row.dataset.key=key;
   row.setAttribute("aria-pressed",String(key===chosen));
   row.innerHTML='<span></span><span class="bar" aria-hidden="true"><i></i><em></em></span><b></b><span class="range"></span>';
   row.firstChild.textContent=name;
   row.querySelector("b").textContent=delta(effect.delta);
   row.lastChild.textContent=ci(effect);
   row.setAttribute("aria-label",name+" Δ nDCG@10 "+delta(effect.delta)+" "+tx(...words.ci)+" "+ci(effect));
   const mark = row.querySelector(".bar");
   const [lo,hi]=effect.ci95;
   const x = n => (50 + n*2000)+"%";
   mark.classList.add(effect.delta<0?"neg":"pos");
   mark.firstChild.style.left=x(lo);
   mark.firstChild.style.width=(hi-lo)*2000+"%";
   mark.lastChild.style.left=x(effect.delta);
   row.onclick=()=>{
     el("dataset").value=key;
     update(true);
     holder.querySelector('[aria-pressed="true"]').focus({preventScroll:true});
   };
   holder.append(row);
 }
}
function allocations() {
 const ds = sets[el("dataset").value];
 const control = el("control").value;
 const mlp=control.includes("mlp");
 el("seedWrap").hidden=!mlp;
 const seed = el("seed").value;
 const i=Number(el("batch").value)-1;
 const start=i*data.batch;
 const tracks=control.split("-").map(p=>ds.actions[p.replace("mlp","mlp"+seed)].slice(start,start+data.batch));
 const n=tracks[0].length;
 const container=el("allocations");
 container.replaceChildren();
 const add=(s,css)=>{
   const cell=document.createElement("span");
   cell.textContent=s;
   cell.className=css;
   container.append(cell);
   return cell;
 };
 add(tx("Query","查询序号"),"dim");
 for(let q=0;q<data.batch;q++)add(q<n?q+1:"","dim");
 add(tx("Pairs","打分"),"dim");
 const totals=[];
 for(let j=0;j<2;j++) {
   const tag=["A","B"][j];
   add(el("name"+tag).textContent,"grid-label");
   const values=Array.from(tracks[j],v=>parseInt(v,16));
   values.forEach((d,q)=>{
     const hint=tx("Query "+(q+1)+" · "+d+" pairs","第 "+(q+1)+" 题 · 打分 "+d+" 次");
     add(d,"slot d"+(d===0?0:d<5?2:d<10?5:10)).title=hint;
   });
   for(let q=n;q<data.batch;q++)add("","dim");
   const spent=values.reduce((s,d)=>s+d,0);
   totals.push(spent);
   add(spent,"total");
 }
 const changed=Array.from(tracks[0]).filter((d,q)=>d!==tracks[1][q]).length;
 text("summary",el("dataset").selectedOptions[0].text+" · "+tx(
    n+" queries · Up to "+n*data.rate+" pair scores per policy.",
    n+" 条查询 · 每个方案最多打分 "+n*data.rate+" 次。")+
    (mlp?tx(" Showing one seed here. The chart averages all five."," 这里展示一次训练的分配。上图取五次平均值。"):""));
 text("change",tx(changed+" of "+n+" assignments changed",n+" 题中有 "+changed+" 题的深度不同")+" · A "+totals[0]+" / B "+totals[1]);
 // Local-file navigation may forbid replacing the URL. The chart remains usable.
 try {
  const state=new URLSearchParams({lang:zh?"zh":"en",dataset:el("dataset").value,control,batch:i+1,seed});
  history.replaceState(null,"","?"+state);
 }catch{}
}
function update(reset=false) {
 const control=el("control").value;
 const key=el("dataset").value;
 const ds=sets[key];
 const e=ds.contrasts[control];
 const isMLP=control.includes("mlp");
 text("question",explain(control));
 forest(control,key);
 const [a,b]=control.split("-");
 text("name",names[key]);
 text("population",tx(number(ds.queries)+" queries in "+ds.batches+" batches",number(ds.queries)+" 条查询 · "+ds.batches+" 批"));
 text("delta",delta(e.delta));
 el("delta").style.color=e.delta<0?"#ffb399":"var(--mint)";
 text("method","Δ nDCG@10 · A − B");
 text("ci",tx("95% CI ","95% 区间 ")+ci(e));
 for(const [p,s] of [[a,"A"],[b,"B"]]) {
   const stat=ds.policies[p];
   text("name"+s,s+" · "+label(p));
   text("score"+s,score(stat.ndcg));
   text("pairs"+s,tx(number(stat.pairs)+" pairs","打分 "+number(stat.pairs)+" 次"));
 }
 text("evidence","Holm p = "+e.p_holm.toFixed(4));
 text("interpretation",e.p_holm>=.05?tx("The difference remains uncertain after adjustment across all 50 comparisons.","对全部 50 项比较进行校正后，差异仍不确定。"):tx("The adjusted p-value is below .05.","校正后 p 值低于 0.05。"));
 const note = control.includes("_ten") && ds.eligible_ten < ds.queries
 ? tx("79 queries with fewer than ten candidates keep their original rankings and count toward the mean.","79 条候选不足十篇的问题沿用原排名，全部计入均值。")
 : tx("Each line shows the pointwise 95% interval for a paired difference. The dot marks its estimate. Zero means equal observed scores.","横线为配对差值的单项 95% 区间，圆点为差值估计。零表示实测分数相同。");
 const spreads=[a,b].map((p,i)=>p.startsWith("mlp")?(i?"B":"A")+" ±"+score(ds.policies[p].seed_sd):"").filter(Boolean);
 text("takeaway",note+(isMLP?tx(" SD over five MLP runs · "," 五次 MLP 训练的标准差 · ")+spreads.join(" / "):""));
 menu("batch",Object.fromEntries(Array.from({length:ds.batches},(_,i)=>[i+1,(i+1)+" / "+ds.batches])),reset?"1":el("batch").value||params.get("batch"));
 allocations();
}
function translate(){
 document.documentElement.lang=zh?"zh":"en";
 document.title=tx(...words.title)+" · RankLens Lab";
 text("lang",zh?"English":"中文");
 document.querySelectorAll("[data-word]").forEach(node=>{node.textContent=tx(...words[node.dataset.word]);});
 document.querySelectorAll(".home").forEach(node=>{node.href="./results.html?lang="+document.documentElement.lang;});
 menu("control",Object.fromEntries(Object.entries(controls).map(([key,w])=>[key,tx(...w)])),el("control").value||params.get("control"));
 text("method1",tx("Higher nDCG@10 rewards relevant documents near the top. Pair counts measure model scoring work. They do not predict latency or answer quality.",
  "nDCG@10 越高，说明相关文档在前十名中排得越靠前。打分次数衡量重排工作量，无法直接推算延迟或回答质量。"));
 text("method2",tx("These exploratory comparisons reuse five previously inspected test sets. We resampled whole batches 8,000 times for the 95% intervals. They describe one partition and its fitted predictors.",
  "本轮探索性分析复用五个此前已查看的测试集。整批配对重采样 8,000 次得到单项 95% 区间，条件是给定的模型和分批方式。"));
 text("method3",tx("The paired test swaps A and B for whole batches. After Holm adjustment, none of the 50 comparisons meets the .05 threshold. This does not establish equivalence. Check a fresh domain before deployment.",
  "配对检验按整批交换 A 和 B。Holm 校正后，50 项比较均未达到 0.05 的显著性阈值。这也无法证明效果完全相同。部署前请用新数据验证。"));
 update();
}
const total=field=>number(Object.values(sets).reduce((sum,v)=>sum+v[field],0));
text("count",total("queries"));
text("batches",total("batches"));
text("tests",Object.keys(controls).length*Object.keys(sets).length);
menu("dataset",names,params.get("dataset")||"arguana");
menu("seed",Object.fromEntries(data.seeds.map(s=>[s,s])),params.get("seed")||"42");
el("lang").onclick=()=>{zh=!zh; translate();};
el("dataset").onchange=()=>update(true);
el("control").onchange=()=>update();
el("batch").onchange=el("seed").onchange=allocations;
translate();
</script>
</body>
</html>
"""


def check(channel, screenshots=False):
    """Exercise both languages and all fifty contrasts in an offline browser."""
    from playwright.sync_api import sync_playwright

    report = read_json(DOCS / "controlled.json")
    assert PAGE.read_text(encoding="utf-8") == render(), "regenerate comparison.html"
    errors = []
    with sync_playwright() as driver:
        browser = driver.chromium.launch(channel=channel)
        page = browser.new_page(viewport={"width": 1280, "height": 920}, offline=True)
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.on(
            "request",
            lambda req: errors.append(req.url) if not req.url.startswith("file:") else None,
        )
        page.goto(PAGE.as_uri() + "?lang=zh&dataset=arguana&control=ridge_flex-ridge_ten")
        assert page.locator("#delta").inner_text() == "+0.00960"
        for link in page.locator("[data-doc]").all():
            filename = link.get_attribute("data-doc") + ".md"
            assert link.get_attribute("href") == "./" + filename
            assert (DOCS / filename).is_file()
        if screenshots:
            page.set_viewport_size({"width": 1320, "height": 1150})
            for lang, filename in (("zh", "comparison-zh.png"), ("en", "comparison.png")):
                page.goto(PAGE.as_uri() + "?lang=" + lang)
                page.evaluate("document.fonts.ready")
                y = page.locator("details").bounding_box()["y"]
                page.screenshot(
                    path=DOCS / filename, clip=dict(x=0, y=0, width=1320, height=int(y))
                )
            page.goto(PAGE.as_uri() + "?lang=zh")
        assert page.locator("#forest button").count() == len(report["datasets"])
        for name, dataset in report["datasets"].items():
            page.locator(f'.point[data-key="{name}"]').press("Enter")
            assert page.locator("#dataset").input_value() == name
            page.locator("#batch").select_option(str(dataset["batches"]))
            n = dataset["queries"] - (dataset["batches"] - 1) * report["batch"]
            assert page.locator(".slot").count() == 2 * n
            for key, result in dataset["contrasts"].items():
                page.locator("#control").select_option(key)
                shown = page.locator("#delta").inner_text().replace("−", "-")
                assert abs(float(shown) - result["delta"]) < 0.0000051
                assert f"{result['p_holm']:.4f}" in page.locator("#evidence").inner_text()
                for suffix, policy in zip(("A", "B"), key.split("-"), strict=True):
                    assert (
                        page.locator("#score" + suffix).inner_text()
                        == f"{dataset['policies'][policy]['ndcg']:.5f}"
                    )
                assert (
                    max(map(int, page.locator(".total").all_text_contents())) <= n * report["rate"]
                )
        page.locator("#control").select_option("mlp_dp-ridge_dp")
        page.locator("#seed").select_option("11711")
        page.reload()
        assert page.locator("#seed").input_value() == "11711"
        page.locator("summary").click()
        for width in (320, 375, 540, 640, 760, 800, 940, 965, 1200, 1440):
            page.set_viewport_size({"width": width, "height": 820})
            for language in ("en", "zh"):
                page.locator("#lang").click()
                assert page.locator("html").get_attribute("lang") == language
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (
                    width,
                    language,
                )
                assert page.locator("nav .repo").is_visible()
        # Serve only this local file at a simulated Pages URL, with network disabled.
        web = browser.new_page(offline=True)
        web.on("pageerror", lambda err: errors.append(str(err)))
        base = "https://huang-yuchi.github.io/ranklens-lab/comparison.html"
        web.route(
            "**/*",
            lambda route: (
                route.fulfill(path=PAGE, content_type="text/html; charset=utf-8")
                if route.request.url.partition("?")[0] == base
                else route.abort()
            ),
        )
        web.goto(base + "?lang=en&dataset=fiqa&control=mlp_dp-ridge_dp&seed=109&batch=2")
        web.locator("#lang").click()
        web.reload()
        assert web.locator("#seed").input_value() == "109"
        assert web.locator("#dataset").input_value() == "fiqa"
        assert web.locator("#control").input_value() == "mlp_dp-ridge_dp"
        assert web.locator("#batch").input_value() == "2"
        assert web.locator("html").get_attribute("lang") == "zh"
        assert web.locator("footer .home").get_attribute("href") == "./results.html?lang=zh"
        for link in web.locator("[data-doc]").all():
            name = link.get_attribute("data-doc")
            assert (
                link.get_attribute("href")
                == f"https://github.com/Huang-Yuchi/ranklens-lab/blob/main/docs/{name}.md"
            )
        browser.close()
    assert not errors, errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Check the saved report with Playwright"
    )
    parser.add_argument("--channel", help="Installed Chromium channel, for example chrome")
    parser.add_argument(
        "--screenshots", action="store_true", help="Also refresh bilingual PNGs when checking"
    )
    args = parser.parse_args()
    if args.check or args.screenshots:
        check(args.channel, args.screenshots)
        print("Verified both languages, all 50 contrasts and the offline mobile layouts.")
    else:
        write_text(PAGE, render())
