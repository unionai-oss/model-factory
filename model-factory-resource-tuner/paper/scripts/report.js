/* RightSize Bench HTML report: theme toggle, interactive charts, diagram motion.
   Inlined by scripts/to_html.py; no network, no libraries. Chart data comes from
   <script type="application/json"> blocks written by scripts/report_data.py. */
(function () {
  "use strict";
  var NS = "http://www.w3.org/2000/svg";
  var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ── theme ──────────────────────────────────────────────
  var root = document.documentElement;
  function storedTheme() { try { return localStorage.getItem("rsb-theme"); } catch (e) { return null; } }
  function effectiveTheme() {
    var t = root.getAttribute("data-theme");
    if (t) return t;
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }
  function paintThemeButton() {
    var b = document.getElementById("theme-btn");
    if (!b) return;
    var dark = effectiveTheme() === "dark";
    b.setAttribute("aria-label", dark ? "Switch to light theme" : "Switch to dark theme");
    b.setAttribute("title", dark ? "Light theme" : "Dark theme");
    b.querySelector(".sun").style.display = dark ? "" : "none";
    b.querySelector(".moon").style.display = dark ? "none" : "";
    b.querySelector(".tl").textContent = dark ? "Light" : "Dark";
  }
  window.rsbToggleTheme = function () {
    var next = effectiveTheme() === "dark" ? "light" : "dark";
    root.setAttribute("data-theme", next);
    try { localStorage.setItem("rsb-theme", next); } catch (e) { /* private mode: the choice lasts this visit */ }
    paintThemeButton();
  };
  if (!storedTheme() && window.matchMedia) {
    var mq = window.matchMedia("(prefers-color-scheme: dark)");
    var onChange = function () { if (!storedTheme()) paintThemeButton(); };
    if (mq.addEventListener) mq.addEventListener("change", onChange);
  }

  // ── helpers ────────────────────────────────────────────
  function el(tag, attrs, parent) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs) if (attrs[k] !== undefined && attrs[k] !== null) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function txt(parent, x, y, s, cls, attrs) {
    var t = el("text", Object.assign({ x: x, y: y, "class": cls || "" }, attrs || {}), parent);
    t.textContent = s;
    return t;
  }
  function h(tag, cls, parent, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  var CLS = {
    base: { color: "var(--rule-c)", name: "baselines" },
    trees: { color: "var(--s1)", name: "trees" },
    lm: { color: "var(--s2)", name: "language models" },
    combo: { color: "var(--s3)", name: "pools and gate" }
  };
  function fmt(v, d) { return v == null ? "–" : v.toFixed(d == null ? 1 : d); }

  /** A marker shape centred on (x, y); r is the half-size (r >= 4 keeps it >= 8px). */
  function marker(g, shape, x, y, r, color, hollow, extraCls) {
    var fill = hollow ? "var(--panel)" : color, e;
    var st = { fill: fill, stroke: hollow ? color : "var(--panel)", "stroke-width": hollow ? 1.6 : 1.5, "class": extraCls || "" };
    if (shape === "circle") e = el("circle", Object.assign({ cx: x, cy: y, r: r }, st), g);
    else if (shape === "square") e = el("rect", Object.assign({ x: x - r * .88, y: y - r * .88, width: r * 1.76, height: r * 1.76, rx: 1.5 }, st), g);
    else if (shape === "triangle") e = el("path", Object.assign({ d: "M" + x + "," + (y - r * 1.1) + "L" + (x + r * 1.05) + "," + (y + r * .75) + "L" + (x - r * 1.05) + "," + (y + r * .75) + "Z" }, st), g);
    else if (shape === "triangle-down") e = el("path", Object.assign({ d: "M" + x + "," + (y + r * 1.1) + "L" + (x + r * 1.05) + "," + (y - r * .75) + "L" + (x - r * 1.05) + "," + (y - r * .75) + "Z" }, st), g);
    else if (shape === "diamond") e = el("path", Object.assign({ d: "M" + x + "," + (y - r * 1.15) + "L" + (x + r) + "," + y + "L" + x + "," + (y + r * 1.15) + "L" + (x - r) + "," + y + "Z" }, st), g);
    else if (shape === "plus") {
      var a = r * 1.05, b = r * .38;
      e = el("path", Object.assign({ d: "M" + (x - b) + "," + (y - a) + "h" + 2 * b + "v" + (a - b) + "h" + (a - b) + "v" + 2 * b + "h" + (b - a) + "v" + (a - b) + "h" + -2 * b + "v" + (b - a) + "h" + (b - a) + "v" + -2 * b + "h" + (a - b) + "Z" }, st), g);
    }
    return e;
  }
  function keySvg(shape, color, hollow, line) {
    var s = el("svg", { viewBox: "-7 -7 14 14", "aria-hidden": "true" });
    if (line) el("line", { x1: -7, x2: 7, y1: 0, y2: 0, stroke: color, "stroke-width": 2, "stroke-dasharray": line === "dash" ? "3 2" : null }, s);
    if (shape) marker(s, shape, 0, 0, 4.2, color, hollow);
    return s;
  }

  // one tooltip for the page
  var tip = h("div", "tip", null);
  tip.setAttribute("role", "status");
  function showTip(evt, title, sub, rows) {
    tip.textContent = "";
    h("div", "t", tip, title);
    if (sub) h("div", "s", tip, sub);
    (rows || []).forEach(function (r) {
      var row = h("div", "r", tip);
      var k = h("span", "k", row);
      k.style.background = r.color || "transparent";
      h("span", "", row, r.label);
      h("b", "", row, r.value);
    });
    tip.classList.add("on");
    placeTip(evt);
  }
  function placeTip(evt) {
    var x, y;
    if (evt && evt.clientX !== undefined && evt.type.indexOf("focus") < 0) { x = evt.clientX; y = evt.clientY; }
    else if (evt && evt.target && evt.target.getBoundingClientRect) { var b = evt.target.getBoundingClientRect(); x = b.left + b.width / 2; y = b.top; }
    else return;
    var w = tip.offsetWidth, hh = tip.offsetHeight, vw = window.innerWidth;
    var left = x + 14, top = y - hh - 12;
    if (left + w > vw - 8) left = Math.max(8, x - w - 14);
    if (top < 8) top = y + 18;
    tip.style.left = left + "px"; tip.style.top = top + "px";
  }
  function hideTip() { tip.classList.remove("on"); }

  function legend(container, items, onToggle, hint) {
    var lg = h("div", "chart-legend", container);
    items.forEach(function (it) {
      if (it.toggle === false) {
        var k = h("span", "key", lg);
        k.appendChild(keySvg(it.shape, it.color, it.hollow, it.line));
        h("span", "", k, it.name);
        return;
      }
      var b = h("button", "", lg);
      b.type = "button";
      b.setAttribute("aria-pressed", it.on === false ? "false" : "true");
      b.appendChild(keySvg(it.shape, it.color, it.hollow, it.line));
      h("span", "", b, it.name);
      b.addEventListener("click", function () {
        var on = b.getAttribute("aria-pressed") !== "true";
        b.setAttribute("aria-pressed", on ? "true" : "false");
        onToggle(it.key, on);
      });
    });
    if (hint) h("span", "hint", lg, hint);
    return lg;
  }
  function dataTable(container, head, rows, summary) {
    var d = h("details", "chart-data", container);
    h("summary", "", d, summary || "Show the numbers");
    var wrap = h("div", "table-wrap", d);
    var t = h("table", "num", wrap);
    var tr = h("tr", "", h("thead", "", t));
    head.forEach(function (c) { h("th", "", tr, c); });
    var tb = h("tbody", "", t);
    rows.forEach(function (r) { var rr = h("tr", "", tb); r.forEach(function (c) { h("td", "", rr, c); }); });
  }
  function logScale(d0, d1, r0, r1) {
    var a = Math.log(d0), b = Math.log(d1);
    return function (v) { return r0 + (Math.log(v) - a) / (b - a) * (r1 - r0); };
  }
  function linScale(d0, d1, r0, r1) { return function (v) { return r0 + (v - d0) / (d1 - d0) * (r1 - r0); }; }
  function hoverRow(g, evt, title, sub, rows) {
    g.classList.add("hover");
    showTip(evt, title, sub, rows);
  }

  /** Mount: build controls once, then (re)draw the SVG at the container's width. */
  function mount(node, build) {
    var fb = node.querySelector(".chart-fallback");
    if (fb) fb.remove();
    var data = JSON.parse(node.querySelector("script[type='application/json']").textContent);
    var state = { hidden: {} };
    var host = h("div", "chart-host", null);
    var api = build(node, data, state, host);
    node.appendChild(host);
    if (api.after) api.after();
    var lastW = 0;
    function draw() {
      var w = Math.round(host.clientWidth || node.clientWidth || 700);
      if (w === lastW && !state.force) return;
      lastW = w; state.force = false;
      host.textContent = "";
      api.draw(host, w);
    }
    state.redraw = function () { state.force = true; draw(); };
    draw();
    if (window.ResizeObserver) new ResizeObserver(function () { draw(); }).observe(node);
    else window.addEventListener("resize", draw);
    if (reduce || !("IntersectionObserver" in window)) node.classList.add("in");
    else {
      var io = new IntersectionObserver(function (es) {
        es.forEach(function (e) { if (e.isIntersecting) { requestAnimationFrame(function () { node.classList.add("in"); }); io.disconnect(); } });
      }, { threshold: 0.25 });
      io.observe(node);
    }
  }

  // ── chart: regret (three panels, rows grouped by read-out) ─────────
  function regretChart(node, data, state) {
    var keys = data.panels.map(function (p) { return p[0]; });
    state.panel = "test";
    var tabs = h("div", "chart-tabs", node);
    tabs.setAttribute("role", "tablist");
    tabs.setAttribute("aria-label", "Split");
    data.panels.forEach(function (p) {
      var b = h("button", "", tabs, p[0] === "test" ? "familiar (test)" : p[0] === "unseen" ? "held-out (unseen)" : "private holdout");
      b.type = "button"; b.setAttribute("role", "tab");
      b.setAttribute("aria-selected", p[0] === state.panel ? "true" : "false");
      b.addEventListener("click", function () {
        state.panel = p[0];
        [].forEach.call(tabs.children, function (c) { c.setAttribute("aria-selected", c === b ? "true" : "false"); });
        state.redraw();
      });
    });
    legend(node, ["base", "trees", "lm", "combo"].map(function (k) {
      return { key: k, name: CLS[k].name, color: CLS[k].color, shape: { base: "square", trees: "circle", lm: "triangle", combo: "diamond" }[k] };
    }), function (k, on) { state.hidden[k] = !on; state.redraw(); }, "hover a row for all three splits");
    return {
      after: function () {
        dataTable(node, ["approach", "read-out", "test", "unseen", "private"], data.rows.map(function (r) {
          return [r.name, r.group].concat(keys.map(function (k) {
            var v = r[k]; if (!v) return "not scored";
            return fmt(v[0]) + (v[1] != null ? " (" + fmt(v[1]) + "–" + fmt(v[2]) + ")" : "");
          }));
        }));
      },
      draw: function (host, W) {
        var narrow = W < 640;
        tabs.style.display = narrow ? "" : "none";
        var panels = narrow ? [state.panel] : keys;
        var labW = narrow ? 128 : 150, gap = 14, rowH = 21, top = 40, valW = 34;
        var pw = (W - labW - gap * (panels.length - 1)) / panels.length;
        // rows with group headers
        var y = top, pos = [], heads = [], prev = null;
        data.rows.forEach(function (r) {
          if (r.group !== prev) { if (prev) y += 8; heads.push([r.group, y + 12]); y += 22; prev = r.group; }
          pos.push(y + rowH / 2); y += rowH;
        });
        var H = y + 34;
        var svg = el("svg", { "class": "chart-svg", viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "Mean per-pod regret by approach" }, host);
        heads.forEach(function (hd, i) {
          txt(svg, 0, hd[1], hd[0], "grp");
          if (i) el("line", { x1: 0, x2: W, y1: hd[1] - 16, y2: hd[1] - 16, "class": "grid" }, svg);
        });
        var bg = el("g", {}, svg);  // grid and reference lines sit under the rows
        var rowsG = [];
        data.rows.forEach(function (r, i) {
          var g = el("g", { "class": "row" + (state.hidden[r.cls] ? " dim" : "") }, svg);
          el("rect", { x: 0, y: pos[i] - rowH / 2, width: W, height: rowH, "class": "row-hl", rx: 3 }, g);
          txt(g, 10, pos[i] + 4, r.name, "lab");
          rowsG.push(g);
        });
        panels.forEach(function (k, pi) {
          var x0 = labW + pi * (pw + gap), x1 = x0 + pw - valW;
          var sx = linScale(0, 150, x0, x1);
          var title = data.panels[keys.indexOf(k)][1];
          var tl = txt(svg, x0, 14, title.split(" (")[0], "panel-title");
          txt(svg, x0, 28, "(" + title.split(" (").slice(1).join(" (").replace(/\)$/, "") + ")", "axis-title");
          if (!tl) return;
          [0, 50, 100, 150].forEach(function (t) {
            el("line", { x1: sx(t), x2: sx(t), y1: top - 4, y2: H - 30, "class": "grid" }, bg);
            txt(svg, sx(t), H - 16, String(t), "tick", { "text-anchor": "middle" });
          });
          txt(svg, (x0 + x1) / 2, H - 2, "regret (%)", "axis-title", { "text-anchor": "middle" });
          var rule = data.rule[k];
          el("line", { x1: sx(rule), x2: sx(rule), y1: top - 4, y2: H - 30, "class": "ref" }, bg);
          txt(svg, sx(rule) + 4, top + 4, "rules-sized", "tick");
          var best = Math.min.apply(null, data.rows.filter(function (r) { return r[k]; }).map(function (r) { return Math.round(r[k][0] * 10) / 10; }));
          data.rows.forEach(function (r, i) {
            var g = rowsG[i], v = r[k], yy = pos[i], col = CLS[r.cls].color;
            if (!v) { txt(g, sx(3), yy + 4, "not scored", "na"); return; }
            if (v[1] != null) el("rect", { x: sx(v[1]), y: yy - 3.5, width: Math.max(2, sx(v[2]) - sx(v[1])), height: 7, rx: 3.5, fill: col, opacity: .35, "class": "anim-barx" }, g);
            var mg = el("g", { "class": "anim-x" }, g);
            if (!reduce && !node.classList.contains("in")) mg.style.transform = "translateX(" + (sx(0) - sx(v[0])) + "px)";
            marker(mg, { base: "square", trees: "circle", lm: "triangle", combo: "diamond" }[r.cls], sx(v[0]), yy, 5.2, col);
            txt(mg, sx(v[2] != null ? v[2] : v[0]) + 8, yy + 4, fmt(v[0]), "val" + (Math.round(v[0] * 10) / 10 === best ? " best" : ""));
          });
        });
        // entrance: drop the start offsets on the next frame after the chart comes into view
        var go = function () { svg.querySelectorAll(".anim-x").forEach(function (m) { m.style.transform = ""; }); };
        if (node.classList.contains("in")) requestAnimationFrame(go);
        else new MutationObserver(function (_, o) { if (node.classList.contains("in")) { o.disconnect(); go(); } }).observe(node, { attributes: true, attributeFilter: ["class"] });
        // hover: the whole row is the hit target
        data.rows.forEach(function (r, i) {
          var g = rowsG[i];
          var hit = el("rect", { x: 0, y: pos[i] - rowH / 2, width: W, height: rowH, "class": "hit", tabindex: 0, "aria-label": r.name + ", " + r.group }, g);
          var rows = keys.map(function (k) {
            var v = r[k];
            return { label: k === "test" ? "familiar (test)" : k === "unseen" ? "held-out (unseen)" : "private holdout", value: v ? fmt(v[0]) + "%" + (v[1] != null ? "  [" + fmt(v[1]) + "–" + fmt(v[2]) + "]" : "") : "not scored", color: CLS[r.cls].color };
          });
          var on = function (e) { hoverRow(g, e, r.name, r.group + " · mean over trainings, [range]", rows); };
          hit.addEventListener("pointermove", on); hit.addEventListener("focus", on);
          var off = function () { g.classList.remove("hover"); hideTip(); };
          hit.addEventListener("pointerleave", off); hit.addEventListener("blur", off);
        });
      }
    };
  }

  // ── chart: tradeoff (log-log scatter) ──────────────────
  function tradeoffChart(node, data, state) {
    legend(node, ["base", "trees", "lm", "combo"].map(function (k) {
      return { key: k, name: CLS[k].name, color: CLS[k].color, shape: { base: "square", trees: "circle", lm: "triangle", combo: "diamond" }[k] };
    }), function (k, on) { state.hidden[k] = !on; state.redraw(); }, "hover a point for its intervals");
    // label offsets (px), as in scripts/figures.py
    var OFF = { "gate": [-9, -7, "end"], "RL, argmax": [-9, 4, "end"], "pool × decision": [-9, 0, "end"], "pool × RL, argmax": [-9, 5, "end"],
      "decision": [9, -5, "start"], "trees": [9, 5, "start"], "rules-sized": [-9, -8, "end"], "rules": [8, 8, "start"],
      "zero-shot 27B": [9, -6, "start"], "static": [9, 0, "start"] };
    return {
      after: function () {
        dataTable(node, ["approach", "test", "95% CI", "unseen", "95% CI", "by family"], data.points.map(function (p) {
          return [p.name, fmt(p.test), "[" + p.testCI.join(", ") + "]", fmt(p.unseen), "[" + p.unseenCI.join(", ") + "]", "[" + p.famCI.join(", ") + "]"];
        }));
      },
      draw: function (host, W) {
        var narrow = W < 520;
        var Hh = Math.max(300, Math.min(420, W * .56));
        var m = { l: 46, r: 12, t: 10, b: 42 };
        var svg = el("svg", { "class": "chart-svg", viewBox: "0 0 " + W + " " + Hh, role: "img", "aria-label": "Regret on familiar against held-out families" }, host);
        var sx = logScale(8, 170, m.l, W - m.r), sy = logScale(15, 175, Hh - m.b, m.t);
        [10, 20, 50, 100].forEach(function (t) {
          el("line", { x1: sx(t), x2: sx(t), y1: m.t, y2: Hh - m.b, "class": "grid" }, svg);
          txt(svg, sx(t), Hh - m.b + 16, String(t), "tick", { "text-anchor": "middle" });
        });
        [20, 50, 100].forEach(function (t) {
          el("line", { x1: m.l, x2: W - m.r, y1: sy(t), y2: sy(t), "class": "grid" }, svg);
          txt(svg, m.l - 6, sy(t) + 4, String(t), "tick", { "text-anchor": "end" });
        });
        txt(svg, (m.l + W - m.r) / 2, Hh - 6, "regret on familiar families (test, Job pods, %)", "axis-title", { "text-anchor": "middle" });
        txt(svg, 12, (m.t + Hh - m.b) / 2, "regret on held-out families (unseen, %)", "axis-title", { "text-anchor": "middle", transform: "rotate(-90 12 " + (m.t + Hh - m.b) / 2 + ")" });
        el("line", { x1: sx(15), y1: sy(15), x2: sx(170), y2: sy(170), "class": "ref" }, svg);
        var ang = Math.atan2(sy(150) - sy(100), sx(150) - sx(100)) * 180 / Math.PI;
        if (!narrow) txt(svg, sx(19), sy(19) - 5, "same regret on both", "tick halo", { "text-anchor": "start", transform: "rotate(" + ang + " " + sx(19) + " " + (sy(19) - 5) + ")" });
        var pts = [];
        data.points.forEach(function (p, i) {
          var col = CLS[p.cls].color, x = sx(p.test), y = sy(p.unseen);
          var g = el("g", { "class": "pt" + (state.hidden[p.cls] ? " dim" : "") }, svg);
          el("rect", { x: x - 3, y: sy(Math.min(175, p.famCI[1])), width: 6, height: sy(Math.max(15, p.famCI[0])) - sy(Math.min(175, p.famCI[1])), fill: col, opacity: .22, rx: 1, "class": "anim-fade" }, g);
          el("line", { x1: sx(p.testCI[0]), x2: sx(Math.min(170, p.testCI[1])), y1: y, y2: y, stroke: col, "stroke-width": 1.2, "class": "anim-fade" }, g);
          el("line", { x1: x, x2: x, y1: sy(p.unseenCI[0]), y2: sy(p.unseenCI[1]), stroke: col, "stroke-width": 1.2, "class": "anim-fade" }, g);
          var mk = marker(g, p.marker, x, y, 5.6, col, p.hollow, "anim-pop");
          mk.style.transitionDelay = (i * 45) + "ms";
          var o = OFF[p.name] || [8, 4, "start"];
          if (!narrow || ["rules-sized", "gate", "trees", "static"].indexOf(p.name) >= 0)
            txt(g, x + o[0], y + o[1] + 4, p.name, "lab anim-fade", { "text-anchor": o[2] });
          pts.push({ p: p, x: x, y: y, g: g });
        });
        txt(svg, W - m.r, Hh - m.b - 20, "bars: 95% interval, clustered by task", "tick", { "text-anchor": "end" });
        txt(svg, W - m.r, Hh - m.b - 6, "shaded: unseen interval, clustered by family", "tick", { "text-anchor": "end" });
        // nearest-point hover over the whole plot
        var cover = el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: Hh - m.t - m.b, fill: "transparent" }, svg);
        var cur = null;
        cover.addEventListener("pointermove", function (e) {
          var r = svg.getBoundingClientRect(), k = W / r.width;
          var px = (e.clientX - r.left) * k, py = (e.clientY - r.top) * k, best = null, bd = 30 * k;
          pts.forEach(function (q) { if (state.hidden[q.p.cls]) return; var d = Math.hypot(q.x - px, q.y - py); if (d < bd) { bd = d; best = q; } });
          if (cur && cur !== best) cur.g.classList.remove("hover");
          cur = best;
          if (!best) { hideTip(); return; }
          var p = best.p;
          showTip(e, p.name, (p.hollow ? "scored on a sample · " : "") + "seed 1, Job pods", [
            { label: "familiar (test)", value: fmt(p.test) + "%  [" + p.testCI.join("–") + "]", color: CLS[p.cls].color },
            { label: "held-out (unseen)", value: fmt(p.unseen) + "%  [" + p.unseenCI.join("–") + "]", color: CLS[p.cls].color },
            { label: "by family", value: "[" + p.famCI.join("–") + "]", color: CLS[p.cls].color }]);
        });
        cover.addEventListener("pointerleave", hideTip);
      }
    };
  }

  // ── chart: penalty (two panels, lines over the retry price) ───────
  function penaltyChart(node, data, state) {
    legend(node, data.series.map(function (s) {
      return { key: s.name, name: s.name, color: CLS[s.cls].color, shape: s.marker, line: s.dashed ? "dash" : "solid" };
    }), function (k, on) { state.hidden[k] = !on; state.redraw(); }, "hover a panel to read every line");
    return {
      after: function () {
        dataTable(node, ["approach"].concat(data.penalties.map(function (p) { return "test, " + p; })).concat(data.penalties.map(function (p) { return "unseen, " + p; })),
          data.series.map(function (s) { return [s.name].concat(s.test.map(function (v) { return fmt(v); })).concat(s.unseen.map(function (v) { return fmt(v); })); }));
      },
      draw: function (host, W) {
        var stack = W < 560, panels = [["test", "familiar families (test)"], ["unseen", "held-out families (unseen)"]];
        var ph = 230, m = { l: 44, r: 14, t: 26, b: 44 }, gap = 22;
        var pw = stack ? W : (W - gap) / 2;
        var Hh = stack ? 2 * ph + 16 : ph;
        var svg = el("svg", { "class": "chart-svg", viewBox: "0 0 " + W + " " + Hh, role: "img", "aria-label": "Regret as an OOM retry gets more expensive" }, host);
        var n = data.penalties.length;
        panels.forEach(function (pn, pi) {
          var ox = stack ? 0 : pi * (pw + gap), oy = stack ? pi * (ph + 16) : 0;
          var x0 = ox + m.l, x1 = ox + pw - m.r, y0 = oy + ph - m.b, y1 = oy + m.t;
          var sx = function (i) { return x0 + 10 + i * (x1 - x0 - 20) / (n - 1); };
          var sy = logScale(5, 700, y0, y1);
          txt(svg, x0, oy + 14, pn[1], "panel-title");
          [5, 10, 20, 50, 100, 200, 500].forEach(function (t) {
            el("line", { x1: x0, x2: x1, y1: sy(t), y2: sy(t), "class": "grid" }, svg);
            txt(svg, x0 - 6, sy(t) + 4, String(t), "tick", { "text-anchor": "end" });
          });
          data.penalties.forEach(function (p, i) { txt(svg, sx(i), y0 + 16, String(p), "tick", { "text-anchor": "middle" }); });
          txt(svg, (x0 + x1) / 2, y0 + 34, "cost of an OOM retry (in cheapest-request costs)", "axis-title", { "text-anchor": "middle" });
          if (pi === 0 || stack) txt(svg, ox + 10, (y0 + y1) / 2, "regret, Job pods (%)", "axis-title", { "text-anchor": "middle", transform: "rotate(-90 " + (ox + 10) + " " + (y0 + y1) / 2 + ")" });
          var groups = [];
          data.series.forEach(function (s) {
            if (state.hidden[s.name]) return;
            var col = CLS[s.cls].color, g = el("g", { "class": "series" }, svg);
            var d = s[pn[0]].map(function (v, i) { return (i ? "L" : "M") + sx(i) + "," + sy(v); }).join("");
            el("path", { d: d, fill: "none", stroke: col, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round", "stroke-dasharray": s.dashed ? "5 3" : "1 1", "pathLength": s.dashed ? null : 1, "class": s.dashed ? "anim-fade" : "anim-line" }, g);
            s[pn[0]].forEach(function (v, i) { var mk = marker(g, s.marker, sx(i), sy(v), 4.8, col, false, "anim-pop"); mk.style.transitionDelay = (300 + i * 220) + "ms"; });
            groups.push({ s: s, g: g });
          });
          var ch = el("line", { x1: 0, x2: 0, y1: y1, y2: y0, "class": "crosshair", opacity: 0 }, svg);
          var cover = el("rect", { x: x0, y: y1, width: x1 - x0, height: y0 - y1, fill: "transparent" }, svg);
          cover.addEventListener("pointermove", function (e) {
            var r = svg.getBoundingClientRect(), k = W / r.width, px = (e.clientX - r.left) * k;
            var i = Math.max(0, Math.min(n - 1, Math.round((px - x0 - 10) / ((x1 - x0 - 20) / (n - 1)))));
            ch.setAttribute("x1", sx(i)); ch.setAttribute("x2", sx(i)); ch.setAttribute("opacity", 1);
            var rows = groups.map(function (q) { return { label: q.s.name, value: fmt(q.s[pn[0]][i]) + "%", color: CLS[q.s.cls].color, v: q.s[pn[0]][i] }; })
              .sort(function (a, b) { return a.v - b.v; });
            showTip(e, "retry costs " + data.penalties[i] + "×" + (data.penalties[i] === 1 ? " (default)" : ""), pn[1], rows);
          });
          cover.addEventListener("pointerleave", function () { ch.setAttribute("opacity", 0); hideTip(); });
        });
      }
    };
  }

  // ── chart: counterfactual (dumbbells) ──────────────────
  function cfChart(node, data, state) {
    legend(node, [
      { key: "moved", name: "label moved: request moved the same way", color: "var(--ink)", shape: "circle", toggle: false },
      { key: "kept", name: "label stayed: request stayed", color: "var(--ink)", shape: "circle", hollow: true, toggle: false }
    ].concat(["base", "trees", "lm", "combo"].filter(function (k) { return k !== "combo" || true; }).map(function (k) {
      return { key: k, name: CLS[k].name, color: CLS[k].color, shape: { base: "square", trees: "circle", lm: "triangle", combo: "diamond" }[k] };
    })), function (k, on) { state.hidden[k] = !on; state.redraw(); });
    return {
      after: function () {
        dataTable(node, ["approach", "test: moved, right", "test: unmoved, kept", "unseen: moved, right", "unseen: unmoved, kept"],
          data.rows.map(function (r) { return [r.name, fmt(r.test.moved), fmt(r.test.kept), fmt(r.unseen.moved), fmt(r.unseen.kept)]; }));
      },
      draw: function (host, W) {
        var stack = W < 560, labW = 138, gap = 18, rowH = 24, top = 30;
        var pw = stack ? W - labW : (W - labW - gap) / 2;
        var nR = data.rows.length, ph = top + nR * rowH + 40;
        var Hh = stack ? ph * 2 + 6 : ph;
        var svg = el("svg", { "class": "chart-svg", viewBox: "0 0 " + W + " " + Hh, role: "img", "aria-label": "Staging counterfactual" }, host);
        [["test", "familiar families (test)"], ["unseen", "held-out families (unseen)"]].forEach(function (pn, pi) {
          var ox = stack ? labW : labW + pi * (pw + gap), oy = stack ? pi * (ph + 6) : 0;
          var sx = linScale(0, 100, ox + 6, ox + pw - 14);
          txt(svg, ox, oy + 14, pn[1], "panel-title");
          [0, 25, 50, 75, 100].forEach(function (t) {
            el("line", { x1: sx(t), x2: sx(t), y1: oy + top - 6, y2: oy + top + nR * rowH, "class": "grid" }, svg);
            txt(svg, sx(t), oy + top + nR * rowH + 16, String(t), "tick", { "text-anchor": "middle" });
          });
          txt(svg, (sx(0) + sx(100)) / 2, oy + top + nR * rowH + 33, "share of first-run pairs (%)", "axis-title", { "text-anchor": "middle" });
          data.rows.forEach(function (r, i) {
            var y = oy + top + i * rowH + rowH / 2, col = CLS[r.cls].color, v = r[pn[0]];
            var g = el("g", { "class": "row" + (state.hidden[r.cls] ? " dim" : "") }, svg);
            el("rect", { x: stack ? 0 : (pi ? ox - gap / 2 : 0), y: y - rowH / 2, width: stack || pi ? pw + labW : pw + labW, height: rowH, "class": "row-hl", rx: 3 }, g);
            if (pi === 0 || stack) txt(g, 8, y + 4, r.name, "lab");
            el("line", { x1: sx(Math.min(v.moved, v.kept)), x2: sx(Math.max(v.moved, v.kept)), y1: y, y2: y, stroke: "var(--rule)", "stroke-width": 2, "class": "anim-fade" }, g);
            [["moved", false], ["kept", true]].forEach(function (mm) {
              var mg = el("g", { "class": "anim-x" }, g);
              if (!reduce && !node.classList.contains("in")) mg.style.transform = "translateX(" + (sx(0) - sx(v[mm[0]])) + "px)";
              marker(mg, r.marker, sx(v[mm[0]]), y, 5.4, col, mm[1]);
            });
            var hit = el("rect", { x: stack ? 0 : ox - (pi ? gap / 2 : labW), y: y - rowH / 2, width: pw + (pi ? gap / 2 : labW), height: rowH, "class": "hit", tabindex: 0, "aria-label": r.name + ", " + pn[1] }, g);
            var on = function (e) {
              hoverRow(g, e, r.name, pn[1] + " · seed 1", [
                { label: "label moved → request moved the same way", value: fmt(v.moved) + "%", color: col },
                { label: "label stayed → request stayed", value: fmt(v.kept) + "%", color: col }]);
            };
            hit.addEventListener("pointermove", on); hit.addEventListener("focus", on);
            var off = function () { g.classList.remove("hover"); hideTip(); };
            hit.addEventListener("pointerleave", off); hit.addEventListener("blur", off);
          });
        });
        var go = function () { svg.querySelectorAll(".anim-x").forEach(function (m) { m.style.transform = ""; }); };
        if (node.classList.contains("in")) requestAnimationFrame(go);
        else new MutationObserver(function (_, o) { if (node.classList.contains("in")) { o.disconnect(); go(); } }).observe(node, { attributes: true, attributeFilter: ["class"] });
      }
    };
  }

  // ── chart: coverage (stacked label histograms) ─────────
  function coverageChart(node, data, state) {
    var SRC = { RightSizeMem: "var(--s1)", RightSizeCPU: "var(--s2)", RightSizeGPU: "var(--s3)" };
    legend(node, data.sources.map(function (s) { return { key: s, name: s, color: SRC[s] }; }).map(function (it) {
      it.shape = "square"; return it;
    }), function (k, on) { state.hidden[k] = !on; state.redraw(); }, "counts read back from the chart (±1)");
    return {
      after: function () {
        var rows = [];
        data.panels.forEach(function (p) {
          p.cells.forEach(function (c) {
            var n = Object.keys(c.counts).reduce(function (a, k) { return a + c.counts[k]; }, 0);
            if (n) rows.push([p.title, c.label].concat(data.sources.map(function (s) { return c.counts[s] ? "≈" + c.counts[s].toLocaleString() : "–"; })));
          });
        });
        dataTable(node, ["panel", "cell"].concat(data.sources), rows);
      },
      draw: function (host, W) {
        var stack = W < 600, gap = 18, ph = 190, m = { l: 40, b: 46, t: 24 };
        var ratios = [17, 16, 11], tot = 44;
        var widths = stack ? [W, W, W] : ratios.map(function (r) { return (W - 2 * gap) * r / tot; });
        var Hh = stack ? 3 * ph + 20 : ph;
        var svg = el("svg", { "class": "chart-svg", viewBox: "0 0 " + W + " " + Hh, role: "img", "aria-label": "Label coverage of the evaluation pods" }, host);
        var ox = 0;
        data.panels.forEach(function (p, pi) {
          var oy = stack ? pi * (ph + 10) : 0, pw = widths[pi];
          var x0 = ox + (pi === 0 || stack ? m.l : 30), x1 = ox + pw - (stack ? 14 : 4), y0 = oy + ph - m.b, y1 = oy + m.t;
          var totals = p.cells.map(function (c) { return data.sources.reduce(function (a, s) { return a + (state.hidden[s] ? 0 : (c.counts[s] || 0)); }, 0); });
          var max = Math.max.apply(null, totals.concat([1]));
          var step = max > 3000 ? 1000 : max > 1200 ? 500 : max > 400 ? 200 : 100;
          var top = Math.ceil(max / step) * step;
          var sy = linScale(0, top, y0, y1);
          txt(svg, x0, oy + 14, p.title, "panel-title");
          for (var t = 0; t <= top; t += step) {
            el("line", { x1: x0, x2: x1, y1: sy(t), y2: sy(t), "class": "grid" }, svg);
            txt(svg, x0 - 5, sy(t) + 4, t >= 1000 ? (t / 1000) + "k" : String(t), "tick", { "text-anchor": "end" });
          }
          var n = p.cells.length, band = (x1 - x0) / n, bw = Math.min(22, band - 2);
          var every = pi === 2 ? 1 : band < 18 ? (n > 16 ? 4 : 3) : band < 30 ? 2 : 1;
          p.cells.forEach(function (c, i) {
            var cx = x0 + band * (i + .5), base = 0;
            var g = el("g", { "class": "anim-bar" }, svg);
            g.style.transitionDelay = (i * 25) + "ms";
            var segs = data.sources.filter(function (s) { return !state.hidden[s] && c.counts[s]; });
            segs.forEach(function (s, si) {
              var v = c.counts[s], ya = sy(base + v), yb = sy(base);
              var hgt = Math.max(0, yb - ya - (si ? 2 : 0));
              if (si === segs.length - 1 && hgt > 4) {
                var r = Math.min(4, bw / 2);
                el("path", { d: "M" + (cx - bw / 2) + "," + (ya + hgt + (si ? 0 : 0)) + "V" + (ya + r) + "q0,-" + r + " " + r + ",-" + r + "H" + (cx + bw / 2 - r) + "q" + r + ",0 " + r + "," + r + "V" + (ya + hgt) + "Z", fill: SRC[s] }, g);
              } else el("rect", { x: cx - bw / 2, y: ya, width: bw, height: hgt, fill: SRC[s] }, g);
              base += v;
            });
            if (i % every === 0 || stack && band > 26) {
              var lab = txt(svg, cx, y0 + 14, c.label, "tick", { "text-anchor": pi === 2 && !stack ? "end" : "middle", transform: pi === 2 && !stack ? "rotate(-40 " + cx + " " + (y0 + 12) + ")" : null });
              if (pi === 2 && !stack) lab.setAttribute("y", y0 + 12);
            }
            var hit = el("rect", { x: cx - band / 2, y: y1, width: band, height: y0 - y1, fill: "transparent", tabindex: totals[i] ? 0 : null, "aria-label": c.label }, svg);
            var on = function (e) {
              var rows = data.sources.filter(function (s) { return c.counts[s] && !state.hidden[s]; }).map(function (s) { return { label: s, value: "≈" + c.counts[s].toLocaleString(), color: SRC[s] }; });
              if (!rows.length) rows = [{ label: "no pods", value: "0" }];
              showTip(e, c.label, p.title + " · " + (totals[i] ? "≈" + totals[i].toLocaleString() + " pods" : "none"), rows);
              g.style.filter = "brightness(1.12)";
            };
            hit.addEventListener("pointermove", on); hit.addEventListener("focus", on);
            var off = function () { hideTip(); g.style.filter = ""; };
            hit.addEventListener("pointerleave", off); hit.addEventListener("blur", off);
          });
          if (pi === 0 || stack) txt(svg, 10, (y0 + y1) / 2, "evaluation pods", "axis-title", { "text-anchor": "middle", transform: "rotate(-90 10 " + (y0 + y1) / 2 + ")" });
          ox += stack ? 0 : pw + gap;
        });
      }
    };
  }

  var BUILDERS = { fig_regret: regretChart, fig_tradeoff: tradeoffChart, fig_penalty: penaltyChart, fig_counterfactual: cfChart, fig_coverage: coverageChart };

  function init() {
    document.body.appendChild(tip);
    paintThemeButton();
    document.querySelectorAll(".chart[data-chart]").forEach(function (node) {
      var b = BUILDERS[node.getAttribute("data-chart")];
      if (!b) return;
      try { mount(node, b); } catch (e) { if (window.console) console.warn("chart", node.getAttribute("data-chart"), e); }
    });
    // diagrams: connectors flow a few times when the figure first comes into view
    var ds = document.querySelectorAll("svg.diagram");
    if (!reduce && "IntersectionObserver" in window) {
      var io = new IntersectionObserver(function (es) {
        es.forEach(function (e) { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } });
      }, { threshold: 0.4 });
      ds.forEach(function (d) { io.observe(d); });
    }
    window.addEventListener("scroll", hideTip, { passive: true });
    // the toolbar folds to icons once the reader is past the header, so it does not sit on the text
    var tb = document.querySelector(".toolbar"), hd = document.querySelector("header");
    if (tb && hd && "IntersectionObserver" in window)
      new IntersectionObserver(function (es) { tb.classList.toggle("compact", !es[0].isIntersecting); }).observe(hd);
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})();
