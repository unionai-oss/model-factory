/* "How the model works": a right-side drawer with an illustration of the pointer decision model.
   Everything here is hand-written: the distributions are log-normal bumps around a made-up estimate, and the
   cost is a small re-implementation of the benchmark's cost model (Section "Cost model and metrics"):
   dominant-share pricing on an m6i.xlarge, OOM retry at double memory, throttling, GPU ladder, start-up
   overheads, and retry/lateness penalties priced at the label request. It is an illustration, not the model. */
(function () {
  "use strict";
  var MEM = [256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576, 32768, 49152, 65536];
  var MEM_L = ["256Mi", "384Mi", "512Mi", "768Mi", "1Gi", "1.5Gi", "2Gi", "3Gi", "4Gi", "6Gi", "8Gi", "12Gi", "16Gi", "24Gi", "32Gi", "48Gi", "64Gi"];
  var CPU = [0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8];
  var GPU = [0, 1, 1.5, 2, 3, 4, 6, 8, 10, 12, 15, 22, 32, 44, 64, 88, 120, 176];
  var GPU_L = GPU.map(function (g) { return g ? g + "GiB" : "none"; });
  // the machines a GPU request lands on, cheapest first for a given size; the OOM ladder climbs by capacity
  var DEV = [["T4", 15, 0.526], ["L4", 22, 0.98], ["A10G", 22, 1.21], ["L40S", 44, 2.24], ["4xL4", 88, 4.60], ["8xT4", 120, 7.82], ["4xL40S", 176, 10.49]];
  var LADDER = [0, 1, 3, 4, 5, 6];
  var THETA = 0.5;  // give no GPU when P(none) >= theta

  function deviceFor(gib) { var best = null; DEV.forEach(function (d, i) { if (d[1] >= gib && (best === null || d[2] < DEV[best][2])) best = i; }); return best === null ? 6 : best; }
  function cpuPrice(mib, c) { return 0.192 * Math.max(c / 4, mib / 1024 / 16); }
  function cellUp(arr, v) { for (var i = 0; i < arr.length; i++) if (arr[i] >= v - 1e-9) return i; return arr.length - 1; }

  /** Simulated cost of a request {m, c, g} for a run with need {mem, cpuPeak, cpuMean, gpu}; one nominal hour. */
  function simulate(req, need, label) {
    var ev = [], cost = 0, pen = 0, labelCost = label ? label.base : 0, labelRate = label ? label.rate : 0;
    if (need.gpu > 0) {
      var dev;
      if (req.g === 0) { cost += 0.02 * cpuPrice(MEM[req.m], CPU[req.c]); pen += labelCost; ev.push("no GPU: fails at start, retried on a T4"); dev = 0; }
      else dev = deviceFor(GPU[req.g]);
      var step = LADDER.indexOf(dev); if (step < 0) step = LADDER.findIndex(function (k) { return DEV[k][1] >= DEV[dev][1]; });
      for (var a = 0; a < 6; a++) {
        var d = DEV[dev];
        if (d[1] >= need.gpu) { cost += 1.05 * d[2]; ev.push(ev.length ? "runs on " + d[0] : "runs first try on " + d[0]); break; }
        cost += 0.55 * d[2]; pen += labelCost; ev.push("CUDA OOM on " + d[0]);
        step = Math.min(LADDER.length - 1, step + 1); dev = LADDER[step];
      }
      return { total: cost + pen, cost: cost, pen: pen, ev: ev };
    }
    var mem = MEM[req.m], c = CPU[req.c], onGpu = req.g > 0;
    var price = function (mm) { return onGpu ? DEV[deviceFor(GPU[req.g])][2] : cpuPrice(mm, c); };
    var ovh = onGpu ? 0.05 : 0.02;
    var dur = Math.max(1, need.cpuMean / c) + 0.05 * Math.max(0, need.cpuPeak / c - Math.max(1, need.cpuMean / c));
    if (onGpu) ev.push("a GPU node for a CPU task");
    for (var k = 0; k < 8; k++) {
      if (mem >= need.mem) {
        cost += (dur + ovh) * price(mem); pen += (dur - 1) * labelRate;
        ev.push((k ? "fits at " + fmtMem(mem) : "runs first try") + (dur > 1.005 ? ", throttled +" + Math.round((dur - 1) * 100) + "% time" : ""));
        break;
      }
      cost += (0.5 * dur + ovh) * price(mem); pen += labelCost;
      ev.push("OOM at " + fmtMem(mem));
      mem = mem * 2;
    }
    return { total: cost + pen, cost: cost, pen: pen, ev: ev };
  }
  function fmtMem(mib) { return mib >= 1024 ? (+(mib / 1024).toFixed(2)) + "Gi" : Math.round(mib) + "Mi"; }

  function labelOf(need) {
    if (need.gpu > 0) { var g = cellUp(GPU, need.gpu), d = DEV[deviceFor(GPU[g])][2]; return { req: { m: 0, c: 0, g: g }, base: 1.05 * d, rate: d }; }
    var m = cellUp(MEM, need.mem), c = cellUp(CPU, need.cpuPeak), p = cpuPrice(MEM[m], CPU[c]);
    return { req: { m: m, c: c, g: 0 }, base: 1.02 * p, rate: p };
  }
  function cheapest(need) {
    var label = labelOf(need), best = null;
    if (need.gpu > 0) for (var g = 1; g < GPU.length; g++) { var r = simulate({ m: 0, c: 0, g: g }, need, label); if (!best || r.total < best.total) best = { req: { m: 0, c: 0, g: g }, total: r.total }; }
    else for (var m = 0; m < MEM.length; m++) for (var c = 0; c < CPU.length; c++) {
      var s = simulate({ m: m, c: c, g: 0 }, need, label);
      if (!best || s.total < best.total - 1e-12) best = { req: { m: m, c: c, g: 0 }, total: s.total };
    }
    best.label = label;
    return best;
  }

  // ── the hand-written "model": a log-normal bump per axis ──
  function phi(x) { var t = 1 / (1 + 0.2316419 * Math.abs(x)), d = 0.3989423 * Math.exp(-x * x / 2); var p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274)))); return x > 0 ? 1 - p : p; }
  function bump(cells, mu, sigma) {
    var out = [], prev = 0;
    for (var j = 0; j < cells.length; j++) {
      var hi = j === cells.length - 1 ? 1 : phi((Math.log2(cells[j]) - mu) / sigma);
      out.push(Math.max(0, hi - prev)); prev = hi;
    }
    return out;
  }
  function norm(p) { var s = p.reduce(function (a, b) { return a + b; }, 0); return p.map(function (v) { return v / s; }); }

  var EX = [
    { id: "pandas", name: "pandas join", fam: "pandas_join", corpus: "RightSizeMem", unit: "MiB", what: "orders.parquet", lo: 5, hi: 400, def: 15.5, hist: 49.05,
      need: function (s) { return { work: 170 + 10.2 * s, cpuPeak: 1.1, cpuMean: 0.99, gpu: 0 }; }, cold: 1.14, pool: 0,
      meta: function (s) { return "orders: parquet, " + s.toFixed(2) + " MiB, " + Math.round(s * 40860).toLocaleString("en-US") + " rows, schema=[order_id: int64, sku: int64, qty: int32, price: double, ts: int64]\ncatalog: parquet, 9.43 MiB, 80,000 rows, schema=[sku: int64, attr0..attr11: double, brand: string]"; },
      imports: ["import pandas as pd"],
      sig: ["orders", "catalog"], body: [
        "orders = pd.read_parquet(orders_path)",
        "catalog = pd.read_parquet(catalog_path)",
        "joined = orders.merge(catalog, on=\"sku\", how=\"inner\")",
        "joined[\"revenue\"] = joined[\"qty\"] * joined[\"price\"]",
        "by_brand = joined.groupby(\"brand\", observed=True)[\"revenue\"].sum()",
        "return {\"rows\": int(len(joined)), \"brands\": int(len(by_brand))}"] },
    { id: "pool", name: "process pool", fam: "process_pool", corpus: "RightSizeCPU", unit: "MiB", what: "docs.csv", lo: 1, hi: 200, def: 20, hist: 60,
      need: function (s) { return { work: 180 + 4 * (55 + 0.9 * s), cpuPeak: 3.9, cpuMean: 3.45, gpu: 0 }; }, cold: 0.9, pool: 4,
      meta: function (s) { return "docs: csv, " + s.toFixed(2) + " MiB, header: id,text"; },
      imports: ["import csv", "from concurrent.futures import ProcessPoolExecutor", "from collections import Counter"],
      sig: ["docs"], body: [
        "with open(docs_path) as f:",
        "    texts = [row[\"text\"] for row in csv.DictReader(f)]",
        "chunks = [texts[i::16] for i in range(16)]",
        "with ProcessPoolExecutor(max_workers=4) as pool:",
        "    counts = sum(pool.map(count_ngrams, chunks), Counter())",
        "return {\"ngrams\": len(counts)}  # count_ngrams: 3-grams per doc"] },
    { id: "torch", name: "PyTorch fine-tune (GPU)", fam: "gpt_train", corpus: "RightSizeGPU", unit: "tokens", what: "sequence length", lo: 256, hi: 8192, def: 1025, hist: 1025, log: true,
      need: function (s) { return { work: 6144, cpuPeak: 3, cpuMean: 2.2, gpu: 2.6 + 0.0047 * s }; }, cold: 1.18, pool: 0, cuda: true,
      meta: function (s) { return "tokens: npy, shape=(17737, " + Math.round(s) + "), dtype=int32"; },
      imports: ["import numpy as np", "import torch", "from model import GPT  # 124M parameters"],
      sig: ["tokens"], body: [
        "data = torch.from_numpy(np.load(tokens_path)).long()",
        "model = GPT(n_layer=12, n_head=12, d_model=768).cuda()",
        "opt = torch.optim.AdamW(model.parameters(), lr=3e-4)",
        "for batch in data.split(8):",
        "    x = batch.cuda()",
        "    with torch.autocast(\"cuda\", dtype=torch.float16):",
        "        loss = model(x[:, :-1], targets=x[:, 1:])",
        "    loss.backward(); opt.step(); opt.zero_grad()",
        "return {\"loss\": float(loss)}"] },
    { id: "duckdb", name: "DuckDB query (held out)", fam: "duckdb_sql", corpus: "RightSizeMem", unit: "MiB", what: "events.parquet", lo: 10, hi: 2000, def: 120, hist: 300, unseen: true,
      need: function (s) { return { work: 210 + 2.4 * s, cpuPeak: 2.6, cpuMean: 1.9, gpu: 0 }; }, cold: 0.62, pool: 0,
      meta: function (s) { return "events: parquet, " + s.toFixed(2) + " MiB, " + Math.round(s * 20050).toLocaleString("en-US") + " rows, schema=[account_id: int64, ts: int64, kind: string, amount: double]"; },
      imports: ["import duckdb"],
      sig: ["events"], body: [
        "con = duckdb.connect()",
        "top = con.execute(\"\"\"",
        "    SELECT account_id, kind, sum(amount) AS total, count(*) AS n",
        "    FROM read_parquet(?) GROUP BY ALL ORDER BY total DESC LIMIT 100",
        "\"\"\", [events_path]).fetchall()",
        "return {\"accounts\": len(top)}"] },
    { id: "agent", name: "agentic fan-out", fam: "agent_fanout", corpus: "agentic (added families)", unit: "MiB", what: "requests.jsonl", lo: 0.2, hi: 40, def: 2, hist: 5, log: true,
      need: function (s) { return { work: 210 + 9 * s, cpuPeak: 0.45, cpuMean: 0.2, gpu: 0 }; }, cold: 1.3, pool: 0,
      meta: function (s) { return "requests: jsonl, " + s.toFixed(2) + " MiB, first record keys: ['id', 'question', 'tools']"; },
      imports: ["import asyncio, json", "import httpx"],
      sig: ["requests"], body: [
        "reqs = [json.loads(l) for l in open(requests_path)]",
        "sem = asyncio.Semaphore(32)",
        "async with httpx.AsyncClient(base_url=LLM_URL) as client:",
        "    async def one(r):",
        "        async with sem:",
        "            return (await client.post(\"/v1/chat\", json=r)).json()",
        "    answers = await asyncio.gather(*(one(r) for r in reqs))",
        "return {\"answered\": len(answers)}"] }
  ];

  // ── state ───────────────────────────────────────────────
  var S = { ex: 0, size: null, platform: "job", tmpfs: true, history: true };

  function accounting(ex, s, platform, tmpfs) {
    if (ex.need(s).gpu > 0) return 0;
    if (platform === "flyte") return 70;                       // the measured Flyte runtime
    return 48 + (tmpfs ? (ex.unit === "MiB" ? s : 0) : 0);    // boto3, plus staged bytes on a memory-backed volume
  }
  function needAt(ex, s) {
    var n = ex.need(s);
    return { mem: n.work + accounting(ex, s, S.platform, S.tmpfs), cpuPeak: n.cpuPeak, cpuMean: n.cpuMean, gpu: n.gpu };
  }

  function heads(ex, s) {
    var need = needAt(ex, s), hist = S.history;
    var bias = hist ? 1.04 : ex.cold, sig = hist ? 0.3 : 0.62;
    if (ex.unseen) sig += 0.22;
    var isGpu = need.gpu > 0;
    var pm = norm(bump(MEM, Math.log2(need.mem * bias), isGpu ? 1.3 : sig));
    var pc = norm(bump(CPU, Math.log2(need.cpuPeak * (hist ? 1.02 : (ex.pool ? 1.0 : Math.sqrt(ex.cold)))), isGpu ? 1.1 : sig * 0.75));
    var pNone = isGpu ? (hist ? 0.004 : 0.02) : (hist ? 0.996 : 0.975);
    var gb = isGpu ? bump(GPU.slice(1), Math.log2(need.gpu * bias), sig * 0.7) : bump(GPU.slice(1), Math.log2(3), 0.9);
    gb = norm(gb).map(function (v) { return v * (1 - pNone); });
    return { mem: pm, cpu: pc, gpu: [pNone].concat(gb), need: need };
  }
  function argmax(p) { var b = 0; p.forEach(function (v, i) { if (v > p[b]) b = i; }); return b; }
  function mid(cells, j) { return j === 0 ? cells[0] * 0.8 : Math.sqrt(cells[j - 1] * cells[j]); }

  /** The expected-cost read-out: the joint request with the lowest expected cost ratio, axes independent. */
  function expectedCost(ex, H) {
    var isGpu = H.need.gpu > 0, cands = [], labels = [];
    if (H.gpu[0] < THETA) {  // give a GPU: only the GPU axis matters (memory and cores come with the node)
      for (var g = 1; g < GPU.length; g++) if (H.gpu[g] > 1e-3) labels.push({ p: H.gpu[g], need: { mem: 1024, cpuPeak: 1, cpuMean: 1, gpu: mid(GPU.slice(1), g - 1) } });
      for (var g2 = 1; g2 < GPU.length; g2++) cands.push({ m: 0, c: 0, g: g2 });
    } else {
      var base = ex.need(S.size);
      for (var m = 0; m < MEM.length; m++) if (H.mem[m] > 2e-3) for (var c = 0; c < CPU.length; c++) if (H.cpu[c] > 2e-3)
        labels.push({ p: H.mem[m] * H.cpu[c], need: { mem: mid(MEM, m), cpuPeak: mid(CPU, c), cpuMean: mid(CPU, c) * base.cpuMean / base.cpuPeak, gpu: isGpu ? H.need.gpu : 0 } });
      for (var m2 = 0; m2 < MEM.length; m2++) for (var c2 = 0; c2 < CPU.length; c2++) cands.push({ m: m2, c: c2, g: 0 });
    }
    var z = labels.reduce(function (a, l) { return a + l.p; }, 0);
    labels.forEach(function (l) { l.p /= z; l.best = cheapest(l.need); });
    var best = null;
    cands.forEach(function (r) {
      var e = 0;
      for (var i = 0; i < labels.length; i++) { var l = labels[i]; e += l.p * simulate(r, l.need, l.best.label).total / l.best.total; }
      if (!best || e < best.e) best = { req: r, e: e };
    });
    return best;
  }

  /** Rules-sized, as the paper describes it, with this widget's constants. */
  function rulesSized(ex, s) {
    var n = ex.need(s), isGpu = n.gpu > 0;
    if (isGpu) {
      if (S.history) { var hp = ex.need(ex.hist).gpu; return { m: 0, c: 0, g: cellUp(GPU, hp * 1.2 * (ex.log ? s / ex.hist : 1)) }; }
      return { m: 0, c: 0, g: cellUp(GPU, 15) };  // CUDA in the code, no history: one T4
    }
    var acct = accounting(ex, s, S.platform, S.tmpfs), mem, cpu;
    if (S.history) {
      var hn = ex.need(ex.hist), hacct = accounting(ex, ex.hist, S.platform, S.tmpfs);
      mem = (hn.work) * (s / ex.hist) + acct;            // closest earlier run, scaled by the input-size ratio
      cpu = hn.cpuPeak * 1.2;
    } else {
      mem = 300 + 3.0 * (ex.unit === "MiB" ? s : 0) + acct;  // a + k * input MiB, tuned on validation first runs
      cpu = ex.pool || 1;                                   // declared pool size, or one core
    }
    return { m: cellUp(MEM, mem * 1.1), c: cellUp(CPU, cpu), g: 0 };
  }

  // ── rendering ───────────────────────────────────────────
  function h(tag, cls, parent, text) { var e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; if (parent) parent.appendChild(e); return e; }
  function sv(tag, attrs, parent) { var e = document.createElementNS("http://www.w3.org/2000/svg", tag); for (var k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; }
  var MK = {
    pick: function (s) { sv("path", { d: "M5,0L10,9H0Z", fill: "var(--s2)" }, s); },
    rule: function (s) { sv("rect", { x: 1, y: 1, width: 8, height: 8, rx: 1.5, fill: "var(--rule-c)" }, s); },
    best: function (s) { sv("path", { d: "M5,0L10,5L5,10L0,5Z", fill: "var(--s3)" }, s); },
    label: function (s) { sv("circle", { cx: 5, cy: 5, r: 3.6, fill: "none", stroke: "var(--ink)", "stroke-width": 1.5 }, s); }
  };
  function mkIcon(kind) { var s = sv("svg", { viewBox: "0 0 10 10", "aria-hidden": "true" }); MK[kind](s); return s; }

  function esc(s) { return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;"); }
  /** A small Python/YAML highlighter for the prompt preview (the page's code uses pandoc's). */
  function hlPy(line) {
    var out = "", re = /(#.*$)|("""|"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')|(@[\w.]+)|\b(import|from|as|def|async|await|return|with|for|in|if|else|None|True|False|lambda)\b|\b(int|float|len|open|range|dict|str|sum|list)\b|\b(\d+(?:\.\d+)?(?:e-?\d+)?)\b/g, last = 0, m;
    while ((m = re.exec(line))) {
      out += esc(line.slice(last, m.index));
      var cls = m[1] ? "co" : m[2] ? "st" : m[3] ? "at" : m[4] ? "kw" : m[5] ? "dv" : "dv";
      out += '<span class="' + cls + '">' + esc(m[0]) + "</span>";
      last = re.lastIndex;
    }
    return out + esc(line.slice(last));
  }
  function hlYaml(line) {
    var m = /^(\s*-?\s*)([\w.\/-]+)(:)(.*)$/.exec(line);
    if (!m) return esc(line);
    var rest = m[4].replace(/(#.*)$/, "\u0000$1");
    var parts = rest.split("\u0000");
    return esc(m[1]) + '<span class="fk">' + esc(m[2]) + "</span>" + esc(m[3]) + '<span class="st">' + esc(parts[0]) + "</span>" + (parts[1] ? '<span class="co">' + esc(parts[1]) + "</span>" : "");
  }

  function promptText(ex, s) {
    var L = [], flyte = S.platform === "flyte", fn = ex.fam;
    L.push(["hd", flyte ? "### Flyte task code" : "### Job code (job.py)"]);
    var code = [];
    if (flyte) code = ["import flyte", "from flyte.io import File"].concat(ex.imports, ["", "env = flyte.TaskEnvironment(name=\"" + fn.replace(/_/g, "-") + "\", image=...)", "", "@env.task", "async def " + fn + "(" + ex.sig.map(function (a) { return a + ": File"; }).join(", ") + ") -> dict:"],
      ex.sig.map(function (a) { return "    " + a + "_path = await " + a + ".download()"; }), ex.body.map(function (b) { return "    " + b; }));
    else code = ex.imports.concat(["import json, os, sys", ex.cuda ? "" : "import boto3", "", (ex.id === "agent" ? "async " : "") + "def " + fn + "(" + ex.sig.map(function (a) { return a + "_path: str"; }).join(", ") + ") -> dict:"],
      ex.body.map(function (b) { return "    " + b; }), ["", "if __name__ == \"__main__\":", "    ...  # fetch inputs to /data, run, write result.json"]);
    code.filter(function (l, i) { return !(l === "" && code[i - 1] === ""); }).forEach(function (l) { L.push(["py", l]); });
    if (!flyte) {
      L.push(["hd", "### Job manifest"]);
      ["apiVersion: batch/v1", "kind: Job", "spec:", "  template:", "    spec:", "      containers:", "        - name: main",
        "          command: [python, /app/job.py]", "          resources: {}  # to be decided", "          volumeMounts: [{name: data, mountPath: /data}]",
        "      volumes:", "        - name: data", S.tmpfs ? "          emptyDir: {medium: Memory}" : "          emptyDir: {}"].forEach(function (l) { L.push(["yaml", l, /emptyDir/.test(l)]); });
    }
    L.push(["hd", "### This run's inputs"]);
    ex.meta(s).split("\n").forEach(function (l, i) { L.push(["tx", l, i === 0]); });
    L.push(["hd", "### Earlier runs of this job (container memory peaks, from the cluster's metrics)"]);
    if (S.history) {
      var hn = ex.need(ex.hist), peak = hn.work + accounting(ex, ex.hist, S.platform, S.tmpfs);
      var what = ex.unit === "MiB" ? ex.what.split(".")[0] + ": " + ex.hist.toFixed(2) + " MiB" : "tokens: shape=(17737, " + ex.hist + ")";
      L.push(["tx", "- inputs " + what + " -> " + (hn.gpu ? "peak GPU memory " + hn.gpu.toFixed(1) + " GiB" : "peak memory " + Math.round(peak) + " MiB, mean " + hn.cpuMean.toFixed(2) + " cores")]);
    } else L.push(["tx", "(none: this is the first run)", true]);
    L.push(["hd", "### Options"]);
    L.push(["tx", "memory: 256Mi, 384Mi, 512Mi, … , 48Gi, 64Gi"]);
    L.push(["tx", "cpu: 0.25, 0.5, 0.75, 1, … , 7, 8"]);
    L.push(["tx", "gpu: none, 1GiB, 1.5GiB, … , 120GiB, 176GiB"]);
    return L;
  }

  var D = {};  // drawer elements
  function build() {
    var scrim = h("div", "scrim", document.body);
    // a viewport-sized clip box, so the closed drawer (translated off to the right) adds no horizontal overflow
    var layer = h("div", "drawer-layer", document.body);
    var dr = h("aside", "drawer", layer);
    dr.id = "model-drawer";
    dr.setAttribute("role", "dialog"); dr.setAttribute("aria-modal", "true"); dr.setAttribute("aria-labelledby", "drawer-title");
    var hd = h("div", "dh", dr);
    var tw = h("div", "", hd);
    var t = h("h2", "", tw, "How the model works"); t.id = "drawer-title";
    h("span", "badge", tw, "illustration · hand-written logic, not the trained model");
    var x = h("button", "x", hd); x.type = "button"; x.setAttribute("aria-label", "Close");
    x.innerHTML = '<svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true"><path d="M2 2l10 10M12 2L2 12" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>';
    var db = h("div", "db", dr);
    h("p", "", db, "The decision model reads one prompt (the task's code, its manifest or Flyte task, the inputs' metadata and earlier runs' peaks) and, in one forward pass, three pointer heads score every option on every axis. A read-out then turns the three distributions into one request. Pick a task and move the controls to see how the inputs shift the distributions and the request.");

    var c1 = h("div", "", db);
    h("div", "lbl", c1, "Task");
    var chips = h("div", "chips", c1);
    D.chips = EX.map(function (ex, i) {
      var b = h("button", "chip", chips, ex.name); b.type = "button";
      b.addEventListener("click", function () { S.ex = i; S.size = null; render(true); });
      return b;
    });

    var ctl = h("div", "card ctl", db);
    var szw = h("div", "", ctl);
    D.szLab = h("div", "sz", szw);
    D.range = h("input", "", szw); D.range.type = "range"; D.range.min = 0; D.range.max = 1000; D.range.step = 1;
    D.range.setAttribute("aria-label", "Input size");
    D.range.addEventListener("input", function () { var ex = EX[S.ex]; S.size = fromSlider(ex, +D.range.value); render(false, "size"); });
    var row = h("div", "ctl-row", ctl);
    var seg = h("div", "seg", row); seg.setAttribute("role", "group"); seg.setAttribute("aria-label", "How the pod is submitted");
    D.seg = [["job", "Kubernetes Job"], ["flyte", "Flyte task"]].map(function (p) {
      var b = h("button", "", seg, p[1]); b.type = "button";
      b.addEventListener("click", function () { S.platform = p[0]; render(false, "platform"); });
      b.dataset.v = p[0]; return b;
    });
    var tg = h("label", "tog", row); D.hist = h("input", "", tg); D.hist.type = "checkbox"; h("span", "", tg, "earlier runs in the prompt");
    D.hist.addEventListener("change", function () { S.history = D.hist.checked; render(false, "history"); });
    var tg2 = h("label", "tog", row); D.tmpfs = h("input", "", tg2); D.tmpfs.type = "checkbox"; D.tmpfsLab = h("span", "", tg2, "inputs on a memory-backed volume");
    D.tmpfs.addEventListener("change", function () { S.tmpfs = D.tmpfs.checked; render(false, "tmpfs"); });
    D.tmpfsWrap = tg2;

    var pin = h("div", "", db);
    var pl = h("div", "lbl", pin); h("span", "", pl, "Model input: the prompt"); D.plen = h("span", "", pl);
    D.prompt = h("pre", "prompt", pin);
    D.prompt.setAttribute("tabindex", "0");
    D.prompt.setAttribute("aria-label", "The prompt the model reads");

    var outw = h("div", "", db);
    h("div", "lbl", outw, "Model output: one distribution per axis");
    var card = h("div", "card", outw);
    D.heads = h("div", "heads", card);
    var key = h("div", "mkey", card);
    [["pick", "expected-cost read-out"], ["rule", "rules-sized"], ["best", "cheapest request"], ["label", "label (smallest cell that fits)"]].forEach(function (k) {
      var s = h("span", "", key); s.appendChild(mkIcon(k[0])); h("span", "", s, k[1]);
    });

    var rw = h("div", "", db);
    h("div", "lbl", rw, "Read-out and simulated cost (one nominal hour)");
    var rc = h("div", "card", rw);
    var tbl = h("table", "readout", rc);
    var tr = h("tr", "", h("thead", "", tbl));
    ["", "request", "cost", "regret"].forEach(function (c) { h("th", "", tr, c); });
    D.tbody = h("tbody", "", tbl);
    D.why = h("p", "why", rc);
    h("p", "why", db, "What is real here: the option grids, the prompt's layout, the three pointer heads and the expected-cost read-out's rule, and the cost model's shape (dominant-share price of an m6i.xlarge at $0.192/h, OOM retry at double memory, throttling, the GPU ladder, a retry or an hour late priced at the label request). What is made up: every distribution (a log-normal bump around a hand-set estimate that is sharper with history and worse on the held-out family), the tasks' resource needs, and the widget's rules-sized constants.");

    function open() {
      D.last = document.activeElement;
      dr.classList.add("on"); scrim.classList.add("on");
      document.documentElement.style.overflow = "hidden";
      if (!D.rendered) { render(true); D.rendered = true; }
      setTimeout(function () { x.focus(); }, 30);
      try { history.replaceState(null, "", "#how-the-model-works"); } catch (e) { /* file:// may refuse */ }
    }
    function close() {
      dr.classList.remove("on"); scrim.classList.remove("on");
      document.documentElement.style.overflow = "";
      if (D.last && D.last.focus) D.last.focus();
      try { if (location.hash === "#how-the-model-works") history.replaceState(null, "", location.pathname + location.search); } catch (e) { /* ignore */ }
    }
    x.addEventListener("click", close); scrim.addEventListener("click", close);
    document.addEventListener("keydown", function (e) {
      if (!dr.classList.contains("on")) return;
      if (e.key === "Escape") close();
      if (e.key === "Tab") {  // keep focus inside the dialog
        var f = dr.querySelectorAll("button, input, [tabindex='0']"), a = f[0], z = f[f.length - 1];
        if (e.shiftKey && document.activeElement === a) { e.preventDefault(); z.focus(); }
        else if (!e.shiftKey && document.activeElement === z) { e.preventDefault(); a.focus(); }
      }
    });
    document.querySelectorAll("[data-open-model]").forEach(function (b) { b.addEventListener("click", open); });
    if (location.hash === "#how-the-model-works") open();
    window.rsbOpenModel = open;
  }

  function toSlider(ex, s) { return ex.log || ex.hi / ex.lo > 50 ? 1000 * Math.log(s / ex.lo) / Math.log(ex.hi / ex.lo) : 1000 * (s - ex.lo) / (ex.hi - ex.lo); }
  function fromSlider(ex, v) { var s = ex.log || ex.hi / ex.lo > 50 ? ex.lo * Math.pow(ex.hi / ex.lo, v / 1000) : ex.lo + (ex.hi - ex.lo) * v / 1000; return ex.unit === "tokens" ? Math.round(s) : +s.toFixed(s < 10 ? 2 : 1); }

  function reqText(r, isGpu) { return isGpu ? GPU_L[r.g] + " → " + DEV[deviceFor(GPU[r.g])][0] : MEM_L[r.m] + " · " + CPU[r.c] + " cpu · " + GPU_L[r.g]; }

  function render(full, changed) {
    var ex = EX[S.ex];
    if (S.size == null) S.size = ex.def;
    D.chips.forEach(function (b, i) { b.setAttribute("aria-pressed", i === S.ex ? "true" : "false"); });
    D.seg.forEach(function (b) { b.setAttribute("aria-pressed", b.dataset.v === S.platform ? "true" : "false"); });
    D.hist.checked = S.history; D.tmpfs.checked = S.tmpfs;
    var isGpu = ex.need(S.size).gpu > 0;
    D.tmpfsWrap.style.display = S.platform === "job" && !isGpu ? "" : "none";
    if (full) D.range.value = Math.round(toSlider(ex, S.size));
    D.szLab.textContent = "";
    h("span", "", D.szLab, "Input size (" + ex.what + ")");
    h("b", "", D.szLab, ex.unit === "tokens" ? S.size.toLocaleString("en-US") + " tokens" : S.size + " MiB");

    // prompt
    var L = promptText(ex, S.size);
    D.prompt.innerHTML = L.map(function (l) {
      var body = l[0] === "hd" ? '<span class="hd">' + esc(l[1]) + "</span>" : l[0] === "py" ? hlPy(l[1]) : l[0] === "yaml" ? hlYaml(l[1]) : esc(l[1]);
      var flag = l[2] && (changed === "size" && l[0] === "tx" || changed === "tmpfs" && l[0] === "yaml" || changed === "history" && l[0] === "tx");
      return flag ? '<span class="chg">' + body + "</span>" : body;
    }).join("\n");
    if (changed) setTimeout(function () { D.prompt.querySelectorAll(".chg").forEach(function (e) { e.style.background = "transparent"; }); }, 700);
    D.plen.textContent = (S.platform === "flyte" ? "Flyte pod" : "Job pod") + (ex.unseen ? " · held-out family" : "");

    // heads
    var H = heads(ex, S.size);
    var pick = expectedCost(ex, H), rule = rulesSized(ex, S.size), best = cheapest(H.need), label = best.label.req;
    var am = { m: argmax(H.mem), c: argmax(H.cpu), g: H.gpu[0] >= THETA ? 0 : 1 + argmax(H.gpu.slice(1)) };
    var axes = [
      ["mem", "Memory", MEM_L, H.mem, "m", isGpu ? "not used: a GPU pod comes with its host memory" : "17 options"],
      ["cpu", "CPU", CPU.map(String), H.cpu, "c", isGpu ? "not used: a GPU pod comes with its cores" : "16 options · busiest 15 s"],
      ["gpu", "GPU", GPU_L, H.gpu, "g", "18 options · P(none) " + H.gpu[0].toFixed(3)]
    ];
    if (full || !D.headEls) {
      D.heads.textContent = ""; D.headEls = {};
      axes.forEach(function (a) {
        var w = h("div", "head", D.heads), hn = h("div", "hn", w);
        var nb = h("b", "", hn, a[1]); var ns = h("span", "", hn, a[5]);
        var bars = h("div", "bars", w), marks = h("div", "marks", w), ticks = h("div", "ticks", w);
        var bs = a[2].map(function (lab, j) {
          var b = h("div", "bar", bars); h("i", "", b);
          b.addEventListener("pointerenter", function () { b.title = lab + ": P = " + (D.cur[a[0]][j]).toFixed(3); });
          return b;
        });
        var ms = a[2].map(function () { return h("div", "", marks); });
        var n = a[2].length;
        a[2].forEach(function (lab, j) { h("span", "", ticks, j === 0 || j === n - 1 || (n > 16 ? j % 4 === 0 : j % 3 === 0) && j < n - 2 ? lab : ""); });
        D.headEls[a[0]] = { bars: bs, marks: ms, note: ns, name: nb };
      });
    }
    D.cur = { mem: H.mem, cpu: H.cpu, gpu: H.gpu };
    axes.forEach(function (a) {
      var E = D.headEls[a[0]], p = a[3], mx = Math.max.apply(null, p);
      E.note.textContent = a[5];
      E.bars.forEach(function (b, j) {
        var used = !(isGpu && a[0] !== "gpu");
        b.firstChild.style.height = (100 * p[j] / mx) + "%";
        b.firstChild.style.opacity = used ? "" : ".22";
        b.classList.toggle("pick", used && pick.req[a[4]] === j);
        b.setAttribute("aria-label", a[2][j] + ": " + p[j].toFixed(3));
      });
      E.marks.forEach(function (mEl, j) {
        mEl.textContent = "";
        if (isGpu && a[0] !== "gpu") return;
        if (pick.req[a[4]] === j) mEl.appendChild(mkIcon("pick"));
        if (rule[a[4]] === j) mEl.appendChild(mkIcon("rule"));
        if (best.req[a[4]] === j) mEl.appendChild(mkIcon("best"));
        if (label[a[4]] === j) mEl.appendChild(mkIcon("label"));
      });
    });

    // read-outs
    var rows = [
      ["Expected-cost read-out", "the decision model's request", pick.req, true],
      ["Argmax read-out", "most likely cell on each axis", am, false],
      ["Rules-sized", S.history ? "closest earlier run, scaled by input size" : "a + k·input MiB; declared pool or one core", rule, false],
      ["Cheapest request", "the oracle: regret's denominator", best.req, false]
    ];
    D.tbody.textContent = "";
    var bestTotal = best.total;
    rows.forEach(function (r) {
      var sim = simulate(r[2], H.need, best.label), tr = h("tr", r[3] ? "pick" : "", D.tbody);
      var td = h("td", "", tr, r[0]); h("span", "note", td, r[1]);
      var rq = h("td", "req", tr, reqText(r[2], isGpu)); h("span", "note", rq, sim.ev.join(" → "));
      h("td", "", tr, "$" + sim.total.toFixed(3));
      var rg = (sim.total / bestTotal - 1) * 100;
      h("td", "", tr, (rg < 0.05 ? "0" : rg < 10 ? rg.toFixed(1) : Math.round(rg)) + "%");
    });
    var needTxt = isGpu ? "peak GPU memory " + H.need.gpu.toFixed(1) + " GiB" : "peak memory " + Math.round(H.need.mem) + " MiB (" + (S.platform === "flyte" ? "70 MiB Flyte runtime" : "48 MiB boto3" + (S.tmpfs && ex.unit === "MiB" ? " + " + S.size + " MiB staged in memory" : "")) + "), busiest 15 s " + H.need.cpuPeak + " cores";
    D.why.innerHTML = "";
    var b1 = h("b", "", D.why, "This run needs: "); D.why.appendChild(document.createTextNode(needTxt + ". "));
    D.why.appendChild(document.createTextNode(isGpu
      ? "On a GPU task only the GPU head matters; the read-out picks the GPU memory with the lowest expected cost ratio, weighing a CUDA OOM (a retry one machine up) against a bigger machine."
      : "The read-out weighs each request's cost against every label the heads think likely: an OOM costs a retry at double memory, so it leans toward more memory, while CPU just below the busiest window only throttles briefly."));
    void b1;
  }

  function init() {
    build();
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})();
