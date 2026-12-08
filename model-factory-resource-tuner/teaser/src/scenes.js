// Shots for the rightsizer teaser. Each shot has:
//   cam(p)           -> {from, to} camera keyframes ({fx, fy, z, rx, ry, rz}; focus point in screen px from center)
//   plan(p)          -> pure schedule; returns {sfx: [{t, type, ...}]} in the shot's local time (no DOM)
//   build(ctx)       -> creates DOM in ctx.screen / ctx.kin, returns state
//   update(st, ctx)  -> sets every animated property from ctx.lt (deterministic, no wall clock)
// Everything here must be a pure function of time so frames can render in any order.
(function (root) {
  const TLx = (typeof module !== 'undefined' && module.exports) ? require('./timeline.js') : root.TL;
  const BEAT = TLx.BEAT, BAR = TLx.BAR;

  // ---------- math ----------
  const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
  const lerp = (a, b, t) => a + (b - a) * t;
  const seg = (t, a, b) => clamp((t - a) / (b - a));
  const eOutC = (t) => 1 - Math.pow(1 - t, 3);
  const eInOutC = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
  const eOutExpo = (t) => (t >= 1 ? 1 : 1 - Math.pow(2, -10 * t));
  const eOutBack = (t) => { const c1 = 1.70158, c3 = c1 + 1; return 1 + c3 * Math.pow(t - 1, 3) + c1 * Math.pow(t - 1, 2); };
  function rnd(i) { const x = Math.sin(i * 127.1 + 311.7) * 43758.5453; return x - Math.floor(x); }
  const esc = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  const b = (n) => n * BEAT; // beats -> seconds
  const OPT = { shimmer: 1 }; // set per cut by engine.js (0 in steady cuts)

  // ---------- typing ----------
  function typeTimes(text, start, cps, seed = 1) {
    const out = []; let t = start;
    for (let i = 0; i < text.length; i++) {
      t += (1 / cps) * (0.55 + 0.9 * rnd(seed * 97 + i)) * (text[i] === ' ' ? 1.25 : 1);
      out.push(t);
    }
    return out;
  }
  const countLE = (arr, t) => { let n = 0; while (n < arr.length && arr[n] <= t) n++; return n; };
  const cursor = (lt, typing) => (typing || Math.floor(lt / 0.53) % 2 === 0 ? '<span class="cur"></span>' : '<span class="cur" style="opacity:0"></span>');

  // ---------- syntax highlighting (per-char classes) ----------
  function classify(text, lang) {
    const cls = new Array(text.length).fill('');
    const mark = (re, c, group = 0) => {
      re.lastIndex = 0; let m;
      while ((m = re.exec(text))) {
        const s = m.index + (group ? m[0].indexOf(m[group]) : 0), L = group ? m[group].length : m[0].length;
        for (let i = s; i < s + L; i++) if (!cls[i]) cls[i] = c;
        if (m[0].length === 0) re.lastIndex++;
      }
    };
    if (lang === 'py') {
      mark(/#[^\n]*/g, 'k-com');
      mark(/"(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*'/g, 'k-str');
      mark(/@[\w.]+/g, 'k-deco');
      mark(/\b(import|from|as|async|def|await|return|with|for|in|if|else|None|True|False|class|lambda)\b/g, 'k-kw');
      mark(/\b\d+(?:\.\d+)?\b/g, 'k-num');
      mark(/([A-Za-z_]\w*)\(/g, 'k-fn', 1);
      mark(/[()\[\]{},:=.\->*]/g, 'k-p');
    } else if (lang === 'toml') {
      mark(/#[^\n]*/g, 'k-com');
      mark(/^\[[^\]\n]+\]/gm, 'k-sec');
      mark(/"(?:[^"\\\n]|\\.)*"/g, 'k-str');
      mark(/^([\w.-]+)(?=\s*=)/gm, 'k-key', 1);
      mark(/[\[\],=]/g, 'k-p');
    } else if (lang === 'yaml') {
      mark(/#[^\n]*/g, 'k-com');
      mark(/"(?:[^"\\\n]|\\.)*"/g, 'k-str');
      mark(/^\s*-?\s*([\w.\/-]+)(?=:)/gm, 'k-key', 1);
      mark(/[\[\]{},:]/g, 'k-p');
    }
    return cls;
  }
  function renderHL(text, cls, n = text.length) {
    let html = '', cur = null, buf = '';
    for (let i = 0; i < n; i++) {
      const c = cls[i] || '';
      if (c !== cur) { if (buf) html += cur ? `<span class="${cur}">${esc(buf)}</span>` : esc(buf); buf = ''; cur = c; }
      buf += text[i];
    }
    if (buf) html += cur ? `<span class="${cur}">${esc(buf)}</span>` : esc(buf);
    return html;
  }

  // ---------- terminal ----------
  // items: {cmd, at, cps, enter} | {out|html, at, cls, sfx} | {progress, at, end, label} | {prompt, at}
  function termPlan(items) {
    const sfx = [];
    let seed = 3;
    for (const it of items) {
      if (it.cmd !== undefined) {
        it.times = typeTimes(it.cmd, it.at, it.cps || 24, seed++);
        it.enter = it.enter !== undefined ? it.enter : it.times[it.times.length - 1] + 0.12;
        it.times.forEach((t, i) => sfx.push({ t, type: 'key', v: rnd(i + seed * 13) }));
        sfx.push({ t: it.enter, type: 'enter' });
      } else if (it.progress) {
        const n = 16;
        for (let k = 1; k <= n; k++) sfx.push({ t: lerp(it.at, it.end, k / n), type: 'tick', v: k / n });
      } else if (it.at !== undefined && (it.out !== undefined || it.html !== undefined) && it.sfx !== false) {
        sfx.push({ t: it.at, type: it.sfx || 'line' });
      }
    }
    return sfx;
  }
  function termRender(items, lt) {
    const lines = [];
    for (const it of items) {
      if (lt < it.at) break;
      if (it.cmd !== undefined) {
        const n = countLE(it.times, lt);
        const typing = lt < it.enter;
        lines.push(`<span class="ps">$ </span><span class="cmd">${esc(it.cmd.slice(0, n))}</span>${typing ? cursor(lt, n < it.cmd.length) : ''}`);
      } else if (it.progress) {
        const f = eInOutC(seg(lt, it.at, it.end)), W = 40, k = Math.round(f * W);
        const pct = it.label ? `  ${it.label(f)}` : '';
        lines.push(`     <span class="pbar">${'━'.repeat(k)}<span class="rest">${'━'.repeat(W - k)}</span></span><span class="o-mute">${pct}</span>`);
      } else if (it.prompt) {
        lines.push(`<span class="ps">$ </span>${cursor(lt, false)}`);
      } else {
        const op = seg(lt, it.at, it.at + 0.06);
        const inner = it.html !== undefined ? it.html : esc(it.out);
        lines.push(`<span class="${it.cls || ''}" style="opacity:${op.toFixed(3)}">${inner}</span>`);
      }
    }
    return lines.join('\n');
  }
  function termWin(screen, title, fontPx) {
    screen.innerHTML = `<div class="win"><div class="titlebar"><span class="dot"></span><span class="dot"></span><span class="dot"></span><span class="ttl">${title}</span></div><div class="term"${fontPx ? ` style="font-size:${fontPx}px"` : ''}></div></div>`;
    return screen.querySelector('.term');
  }

  // ---------- editor ----------
  function editorWin(screen, tabs, fontPx, extra = '') {
    const t = tabs.map((n, i) => `<span class="tab${i === 0 ? ' on' : ''}">${n}</span>`).join('');
    screen.innerHTML = `<div class="win"><div class="titlebar"><span class="dot"></span><span class="dot"></span><span class="dot"></span>${t}</div><div class="editor" style="font-size:${fontPx}px"><div class="gutter"></div><div class="code"></div></div>${extra}</div>`;
    return { gutter: screen.querySelector('.gutter'), code: screen.querySelector('.code') };
  }
  function codeLines(src, lang) {
    return src.split('\n').map((l) => ({ text: l, cls: classify(l, lang) }));
  }
  // show lines appearing at times[i]; hl: set of 1-based line numbers -> class
  function editorRender(ed, lines, times, lt, hl = {}, typing = null) {
    let g = '', c = '';
    lines.forEach((ln, i) => {
      const t0 = times[i];
      if (lt < t0) return;
      const e = eOutC(seg(lt, t0, t0 + 0.12));
      let body;
      if (typing && typing.line === i) {
        const n = countLE(typing.times, lt);
        body = renderHL(ln.text, ln.cls, n) + (lt < typing.end ? cursor(lt, n < ln.text.length) : '');
      } else body = renderHL(ln.text, ln.cls);
      g += `${i + 1}\n`;
      c += `<span class="ln ${hl[i + 1] || ''}" style="opacity:${e.toFixed(3)};transform:translateX(${(-24 * (1 - e)).toFixed(1)}px)">${body || ' '}</span>`;
    });
    ed.gutter.textContent = g;
    ed.code.innerHTML = c;
  }

  // ---------- kinetic type ----------
  // lines: [{text, at, cls, size, top, stagger, color}] -> words animate in (rise + unblur)
  function kinBuild(kin, lines) {
    const els = lines.map((L) => {
      const d = document.createElement('div');
      d.className = 'kin-line';
      d.style.top = L.top + 'px';
      if (L.size) d.style.fontSize = L.size + 'px';
      if (L.color) d.style.color = L.color;
      if (L.weight) d.style.fontWeight = L.weight;
      if (L.spacing) d.style.letterSpacing = L.spacing;
      if (L.font) d.style.fontFamily = L.font;
      const words = L.text.split(' ');
      d.innerHTML = words.map((w) => `<span class="${L.cls || ''}">${esc(w)}</span>`).join('<span>&nbsp;</span>');
      kin.appendChild(d);
      return { d, spans: [...d.querySelectorAll('span')].filter((_, i) => i % 2 === 0), L };
    });
    return els;
  }
  function kinUpdate(els, lt, out = 1e9) {
    for (const { spans, L } of els) {
      spans.forEach((s, i) => {
        const t0 = L.at + i * (L.stagger !== undefined ? L.stagger : 0.07);
        const e = eOutExpo(seg(lt, t0, t0 + 0.32));
        const o = 1 - eInOutC(seg(lt, out, out + 0.18));
        s.style.opacity = (e * o).toFixed(3);
        s.style.transform = `translateY(${(60 * (1 - e) - 30 * (1 - o)).toFixed(1)}px) scale(${(1.12 - 0.12 * e).toFixed(3)})`;
        s.style.filter = e < 0.999 || o < 1 ? `blur(${(14 * (1 - e) + 10 * (1 - o)).toFixed(1)}px)` : 'none';
      });
    }
  }

  // ---------- distributions (either model's three heads) ----------
  const MEM = ['256Mi', '384Mi', '512Mi', '768Mi', '1Gi', '1.5Gi', '2Gi', '3Gi', '4Gi', '6Gi', '8Gi', '12Gi', '16Gi', '24Gi', '32Gi', '48Gi', '64Gi'];
  const MEM_MI = [256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576, 32768, 49152, 65536];
  const CPU = ['0.25', '0.5', '0.75', '1', '1.25', '1.5', '1.75', '2', '2.5', '3', '3.5', '4', '5', '6', '7', '8'];
  const GPU = ['none', '1GiB', '1.5GiB', '2GiB', '3GiB', '4GiB', '6GiB', '8GiB', '10GiB', '12GiB', '15GiB', '22GiB', '32GiB', '44GiB', '64GiB', '88GiB', '120GiB', '176GiB'];
  // Illustrative calibrated distributions for the paper's example prompt (pandas join; see process/03).
  const P_MEM = norm([0.02, 0.13, 0.38, 0.30, 0.11, 0.04, 0.012, 0.004, 0.002, 0.001, 0.0005, 0.0003, 0.0002, 0.0001, 0.0001, 0.0001, 0.0001]);
  const P_CPU = norm([0.01, 0.04, 0.07, 0.6, 0.12, 0.07, 0.03, 0.03, 0.01, 0.005, 0.003, 0.003, 0.002, 0.002, 0.002, 0.002]);
  const P_GPU = norm([0.96, 0.006, 0.005, 0.005, 0.004, 0.004, 0.003, 0.003, 0.002, 0.002, 0.002, 0.001, 0.001, 0.001, 0.0005, 0.0005, 0.0005, 0.0005]);
  function norm(a) { const s = a.reduce((x, y) => x + y, 0); return a.map((x) => x / s); }
  // Expected memory cost of requesting cell m: a run that needs more is OOM-killed and retried at double.
  function expectedCost(m) {
    let e = 0;
    MEM_MI.forEach((need, j) => {
      let req = MEM_MI[m], c = req;
      while (req < need) { req *= 2; c += req; }
      e += P_MEM[j] * c;
    });
    return e;
  }
  const E_MEM = MEM_MI.map((_, m) => expectedCost(m));
  const PICK = { mem: E_MEM.indexOf(Math.min(...E_MEM)), cpu: 3, gpu: 0 };

  function distBuild(parent, x, y, w, h, name, labels, P, showIdx, withCost) {
    const d = document.createElement('div');
    d.className = 'dist';
    Object.assign(d.style, { left: x + 'px', top: y + 'px', width: w + 'px', height: h + 'px' });
    d.innerHTML = `<div class="lab">${name}</div><div class="pick"></div><div class="bars"></div>${withCost ? '<svg><polyline fill="none" stroke="#ffcf6e" stroke-width="4" stroke-linejoin="round" stroke-linecap="round" style="filter:drop-shadow(0 0 8px rgba(255,207,110,.8))"/><circle r="10" fill="#ffcf6e" style="filter:drop-shadow(0 0 10px #ffcf6e)"/><text style="font-family:var(--mono)" font-size="20" font-weight="600" fill="#ffcf6e"></text></svg>' : ''}`;
    parent.appendChild(d);
    const bars = d.querySelector('.bars');
    const n = labels.length, gap = 6, bw = (w - gap * (n - 1)) / n;
    const els = labels.map((_, i) => {
      const e = document.createElement('div');
      e.className = 'b';
      Object.assign(e.style, { left: i * (bw + gap) + 'px', width: bw + 'px', height: '0px' });
      bars.appendChild(e);
      return e;
    });
    showIdx.forEach((i) => {
      const l = document.createElement('div');
      l.className = 'xl';
      l.style.left = i * (bw + gap) + bw / 2 + 'px';
      l.textContent = labels[i];
      d.appendChild(l);
    });
    return { d, els, P, bw, gap, w, h, labels, pick: d.querySelector('.pick'), svg: d.querySelector('svg') };
  }
  // grow: 0..1, noiseT: time for the "thinking" shimmer, win: index of the picked cell or -1, sweep: 0..1 of the cost curve
  function distUpdate(D, lt, grow, win, sweep, axisSeed) {
    const H = D.h - 96, maxP = Math.max(...D.P);
    D.els.forEach((e, i) => {
      const g = eOutC(clamp(grow * 1.6 - i * 0.035));
      const shimmer = OPT.shimmer * (1 - grow) * 0.22 * Math.abs(Math.sin(lt * 9 + i * 1.7 + axisSeed)) * (0.4 + rnd(i + axisSeed * 31));
      const v = (D.P[i] / maxP) * g + shimmer * (1 - g) * 0.6;
      e.style.height = Math.max(3, v * H * 0.92).toFixed(1) + 'px';
      e.className = 'b' + (i === win ? ' win' : '');
      e.style.opacity = win >= 0 && i !== win ? '0.45' : '1';
    });
    if (D.svg) {
      const pts = [], n = D.labels.length, emax = Math.log(Math.max(...E_MEM)), emin = Math.log(Math.min(...E_MEM));
      const k = Math.floor(sweep * (n - 1) + 1e-6);
      const yOf = (i) => H * 0.62 - ((Math.log(E_MEM[i]) - emin) / (emax - emin)) * H * 0.56;
      for (let i = 0; i <= k && sweep > 0; i++) {
        const x = i * (D.bw + D.gap) + D.bw / 2;
        pts.push(`${x.toFixed(1)},${yOf(i).toFixed(1)}`);
      }
      D.svg.querySelector('polyline').setAttribute('points', pts.join(' '));
      const c = D.svg.querySelector('circle'), tx = D.svg.querySelector('text');
      const done = sweep >= 1;
      const mi = PICK.mem, x = mi * (D.bw + D.gap) + D.bw / 2;
      const y = yOf(mi);
      c.setAttribute('cx', x); c.setAttribute('cy', y); c.style.opacity = done ? 1 : 0;
      tx.setAttribute('x', x + 18); tx.setAttribute('y', y - 18); tx.textContent = done ? 'min E[cost]' : '';
    }
  }

  // ---------- shared screen backgrounds ----------
  const JOB_PY = `import pandas as pd
import json
import os
import sys


def join_orders_catalog(orders_path: str, catalog_path: str) -> dict:
    orders = pd.read_parquet(orders_path)
    catalog = pd.read_parquet(catalog_path)
    catalog = catalog.drop_duplicates("sku", keep="last")
    joined = orders.merge(catalog, on="sku", how="inner")
    joined["revenue"] = joined["qty"] * joined["price"]
    by_brand = joined.groupby("brand", observed=True)["revenue"].sum()
    return {"rows": int(len(joined)), "brands": int(len(by_brand))}


if __name__ == "__main__":
    result = join_orders_catalog(sys.argv[1], sys.argv[2])
    os.makedirs("/data/out", exist_ok=True)
    with open("/data/out/result.json", "w") as f:
        json.dump(result, f)`;

  const FLYTE_PY = `import flyte
import rightsizer as rs

env = rs.flyte.RightsizedEnvironment(  # instead of flyte.TaskEnvironment
    name="train",
    resources=flyte.Resources(cpu=8, memory="64Gi", gpu="A100_80G:1"),
)


@env.task
async def finetune(base_model: str, data: flyte.io.DataFrame) -> flyte.io.Dir: ...


rs.flyte.with_runcontext(rightsize="enforce").run(finetune, "Qwen/Qwen3-1.7B", df)`;

  const TOML = `# rightsizer.toml
[estimator]
chain = ["decision", "rules-sized", "history-peak", "prior"]

[estimator.members.decision]
url = "https://rightsizer-model.internal/v1"  # the 1.7B model, served anywhere`;

  // ---------- shots ----------
  const S = {};

  // 1. kubectl: pods dying of OOM
  const POD_ROWS = [
    ['etl-clean-7d9f4-x2kq8', '0/1', 'OOMKilled', '3', '4m'],
    ['train-finetune-0', '0/1', 'OOMKilled', '2', '11m'],
    ['embed-batch-5c8b7-pp2lw', '1/1', 'Running', '0', '38m'],
    ['feature-join-6f7c9-9wq4z', '0/1', 'OOMKilled', '1', '2m'],
    ['eval-harness-84d2b-lk7tm', '1/1', 'Running', '0', '22m'],
  ];
  const podLine = (r) => r[0].padEnd(28) + r[1].padEnd(8) + r[2].padEnd(12) + r[3].padEnd(11) + r[4];
  S.kubectl = {
    cam: (p) => ({ from: { fx: -250, fy: -230, z: 250, rx: 8, ry: 17, rz: -1 }, to: { fx: -190, fy: -170, z: 360, rx: 5, ry: 12, rz: 0 } }),
    items(p) {
      const k = !!p.kinetic;
      const enter = k ? b(1.25) : b(2);
      const step = k ? 0.07 : BEAT / 4;
      const items = [{ cmd: 'kubectl get pods -n ml', at: 0.06, cps: k ? 40 : 30, enter }];
      items.push({ out: 'NAME'.padEnd(28) + 'READY'.padEnd(8) + 'STATUS'.padEnd(12) + 'RESTARTS'.padEnd(11) + 'AGE', at: enter + 0.05, cls: 'o-dim', sfx: false });
      POD_ROWS.forEach((r, i) => {
        const oom = r[2] === 'OOMKilled';
        const line = podLine(r);
        const html = oom ? `<span class="rowflash">${esc(line).replace('OOMKilled', '<span class="o-red">OOMKilled</span>')}</span>` : esc(line);
        items.push({ html, at: enter + 0.05 + (i + 1) * step, sfx: oom ? 'glitch' : 'line' });
      });
      return items;
    },
    plan(p) {
      const sfx = termPlan(this.items(p));
      if (p.kinetic) sfx.push({ t: b(3), type: 'hit' }, { t: b(3), type: 'glitch' });
      return { sfx };
    },
    build(ctx) {
      const st = { term: termWin(ctx.screen, 'zsh — ml-cluster'), items: this.items(ctx.p) };
      termPlan(st.items);
      if (ctx.p.kinetic) st.kin = kinBuild(ctx.kin, [
        { text: 'Too little memory:', at: b(3) - 0.05, size: 64, top: 600, weight: 700, stagger: 0.03 },
        { text: 'OOMKilled.', at: b(3), size: 190, top: 680, color: '#ff4d5e', stagger: 0 },
      ]);
      return st;
    },
    update(st, ctx) {
      st.term.innerHTML = termRender(st.items, ctx.lt);
      if (st.kin) {
        kinUpdate(st.kin, ctx.lt);
        glitchText(st.kin[1].d, ctx.lt, b(3));
        ctx.dim = 0.55 * eOutC(seg(ctx.lt, b(3) - 0.1, b(3) + 0.1));
      }
    },
  };
  function glitchText(d, lt, t0) {
    const g = lt - t0;
    const amt = g >= 0 ? Math.exp(-g * 5) + 0.25 * (Math.sin(lt * 37) > 0.93 ? 1 : 0) : 0;
    const dx = (rnd(Math.floor(lt * 30)) - 0.5) * 24 * amt;
    d.style.transform = `translateX(${dx.toFixed(1)}px)`;
    d.style.textShadow = `${(-8 * amt).toFixed(1)}px 0 rgba(0,220,255,.75), ${(8 * amt).toFixed(1)}px 0 rgba(255,0,80,.8), 0 0 40px rgba(255,77,94,.6)`;
  }

  // 2. oomTitle (60 s): kubectl frozen behind, red glitch type
  S.oomTitle = {
    cam: () => ({ from: { fx: -100, fy: -60, z: 120, rx: 4, ry: -10, rz: 1 }, to: { fx: -60, fy: -40, z: 40, rx: 3, ry: -6, rz: 0 } }),
    plan: () => ({ sfx: [{ t: 0.02, type: 'glitch' }, { t: b(1), type: 'hit' }, { t: b(1), type: 'glitch' }, { t: b(2.5), type: 'glitch' }, { t: b(3.25), type: 'glitch' }] }),
    build(ctx) {
      const st = S.kubectl.build({ ...ctx, p: {} });
      st.k = kinBuild(ctx.kin, [
        { text: 'Too little memory:', at: 0.0, size: 72, top: 330, weight: 700, stagger: 0.04 },
        { text: 'OOMKilled.', at: b(1), size: 230, top: 430, color: '#ff4d5e', stagger: 0 },
      ]);
      return st;
    },
    update(st, ctx) {
      st.term.innerHTML = termRender(st.items, 10);
      kinUpdate(st.k, ctx.lt);
      glitchText(st.k[1].d, ctx.lt, b(1));
      ctx.dim = 0.62; ctx.tint = 'rgba(255,40,70,.18)'; ctx.stageBlur = 5;
      if ([b(2.5), b(3.25)].some((t) => ctx.lt >= t && ctx.lt < t + 0.08)) ctx.shake = 14;
    },
  };

  // 3. idle: a request that is never used
  S.idle = {
    cam: () => ({ from: { fx: 80, fy: -40, z: 170, rx: -5, ry: -14, rz: 0 }, to: { fx: 20, fy: -20, z: 250, rx: -3, ry: -9, rz: 0 } }),
    kinAt: (p) => (p.slow ? b(3.5) : b(2)),
    plan(p) { const k = this.kinAt(p); return { sfx: [{ t: 0.05, type: 'blip', v: 0.3 }, { t: k, type: 'hit' }, { t: k, type: 'whooshUp' }] }; },
    build(ctx) {
      const W = 1500, H = 640, T = this.kinAt(ctx.p);
      // deterministic usage trace, 1.5–5.5 GiB on a 64 GiB axis
      const pts = [];
      for (let i = 0; i <= 120; i++) {
        const v = 2.4 + 1.1 * Math.sin(i * 0.21) + 0.8 * Math.sin(i * 0.67 + 1) + 1.2 * rnd(i) + (i % 37 === 12 ? 1.6 : 0);
        pts.push([(i / 120) * W, H - (v / 64) * H]);
      }
      const yReq = 0;
      const poly = pts.map((q) => q.map((x) => x.toFixed(1)).join(',')).join(' ');
      const grid = [0, 16, 32, 48, 64].map((g) => `<line x1="0" x2="${W}" y1="${H - (g / 64) * H}" y2="${H - (g / 64) * H}" stroke="rgba(255,255,255,.07)"/><text x="-18" y="${H - (g / 64) * H + 8}" text-anchor="end" font-size="24" fill="#6d6888" style="font-family:var(--mono)">${g ? g + 'Gi' : '0'}</text>`).join('');
      ctx.screen.innerHTML = `<div class="win"><div class="titlebar"><span class="dot"></span><span class="dot"></span><span class="dot"></span><span class="ttl">memory · train-finetune-0 · last 6 h</span></div>
        <svg width="1648" height="900" style="position:absolute;left:0;top:70px">
          <defs><pattern id="hatch" width="16" height="16" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="16" height="16" fill="rgba(138,79,211,.06)"/><line x1="0" y1="0" x2="0" y2="16" stroke="rgba(180,140,255,.35)" stroke-width="5"/></pattern>
          <clipPath id="clipx"><rect id="clipr" x="0" y="-20" width="0" height="${H + 40}"/></clipPath></defs>
          <g transform="translate(110,60)">${grid}
            <polygon id="waste" points="0,${yReq} ${W},${yReq} ${pts.slice().reverse().map((q) => q.map((x) => x.toFixed(1)).join(',')).join(' ')}" fill="url(#hatch)" opacity="0"/>
            <line x1="0" x2="${W}" y1="${yReq + 2}" y2="${yReq + 2}" stroke="#b48cff" stroke-width="5" stroke-dasharray="18 10" style="filter:drop-shadow(0 0 8px #8A4FD3)"/>
            <text x="${W - 4}" y="${yReq + 44}" text-anchor="end" font-size="30" font-weight="700" fill="#c9adff" style="font-family:var(--mono)">request: 64Gi</text>
            <g clip-path="url(#clipx)"><polyline points="${poly}" fill="none" stroke="#3ddc97" stroke-width="5" style="filter:drop-shadow(0 0 8px #3ddc97)"/></g>
            <text id="usedl" x="20" y="${H - 120}" font-size="30" font-weight="700" fill="#3ddc97" style="font-family:var(--mono)" opacity="0">used: 2–6Gi</text>
            <text id="wastel" x="${W / 2}" y="${H / 2}" text-anchor="middle" font-size="44" font-weight="800" fill="#e2d6ff" font-family="-apple-system, system-ui" opacity="0">requested, never used</text>
          </g></svg></div>`;
      const st = { clip: ctx.screen.querySelector('#clipr'), waste: ctx.screen.querySelector('#waste'), wl: ctx.screen.querySelector('#wastel'), ul: ctx.screen.querySelector('#usedl'), W };
      st.k = kinBuild(ctx.kin, [
        { text: 'Too much:', at: T - 0.05, size: 64, top: 640, weight: 700, stagger: 0.03 },
        { text: 'paid for, never used.', at: T, size: 150, top: 720, cls: 'grad', stagger: 0.06 },
      ]);
      return st;
    },
    update(st, ctx) {
      const lt = ctx.lt, sl = !!ctx.p.slow, T = this.kinAt(ctx.p);
      st.clip.setAttribute('width', (st.W * eInOutC(seg(lt, 0.0, b(sl ? 3 : 2)))).toFixed(1));
      st.ul.setAttribute('opacity', seg(lt, b(sl ? 1.5 : 1), b(sl ? 1.8 : 1.3)).toFixed(2));
      const w = eOutC(seg(lt, b(sl ? 2.4 : 1.6), b(sl ? 3 : 2.2)));
      st.waste.setAttribute('opacity', w.toFixed(2));
      st.wl.setAttribute('opacity', w.toFixed(2));
      kinUpdate(st.k, lt);
      ctx.dim = 0.35 * seg(lt, T - b(0.1), T + b(0.1));
    },
  };

  // 4. title
  S.title = {
    cam: () => ({ from: { fx: -200, fy: 0, z: -300, rx: 4, ry: 22, rz: -2 }, to: { fx: -120, fy: 0, z: -200, rx: 2, ry: 16, rz: 0 } }),
    plan: () => ({ sfx: [{ t: 0, type: 'hit' }, { t: b(1), type: 'blip', v: 0.6 }, { t: b(2), type: 'hit' }, { t: b(2), type: 'whooshUp' }] }),
    build(ctx) {
      const ed = editorWin(ctx.screen, ['job.py'], 28);
      const L = codeLines(JOB_PY, 'py');
      editorRender(ed, L, L.map(() => -1), 1);
      return {
        k: kinBuild(ctx.kin, [
          { text: 'Size it from the code.', at: 0.0, size: 150, top: 340, stagger: BEAT / 2 },
          { text: 'Before it runs.', at: b(2), size: 150, top: 520, cls: 'grad', stagger: BEAT / 2 },
        ]),
      };
    },
    update(st, ctx) { kinUpdate(st.k, ctx.lt); ctx.stageBlur = 9; ctx.dim = 0.55; },
  };

  // 5. pip install
  S.pip = {
    cam: (p) => ({ from: { fx: -300, fy: -330, z: 380, rx: 5, ry: 14, rz: 0 }, to: { fx: -170, fy: -230, z: 400, rx: 3, ry: 9, rz: 0 } }),
    items(p) {
      const mb = (f) => `${(6.2 * f).toFixed(1)}/6.2 MB  48.1 MB/s`;
      if (p.fast) return [
        { cmd: 'pip install rightsizer', at: 0.05, cps: 36, enter: b(1.75) },
        { out: 'Collecting rightsizer', at: b(1.9), sfx: false },
        { out: '  Downloading rightsizer-0.1.0-cp310-abi3-macosx_11_0_arm64.whl (6.2 MB)', at: b(2), cls: 'o-mute', sfx: false },
        { progress: true, at: b(2.05), end: b(2.9), label: mb },
        { out: 'Successfully installed rightsizer-0.1.0 rightsizer-runtime-0.1.0', at: b(3), cls: 'o-ok', sfx: 'chime' },
        { prompt: true, at: b(3.3) },
      ];
      return [
        { cmd: 'pip install rightsizer', at: 0.15, cps: 22, enter: b(3) },
        { out: 'Collecting rightsizer', at: b(3.25), sfx: false },
        { out: '  Downloading rightsizer-0.1.0-cp310-abi3-macosx_11_0_arm64.whl (6.2 MB)', at: b(3.5), cls: 'o-mute', sfx: false },
        { progress: true, at: b(4), end: b(5.5), label: mb },
        { out: 'Collecting rightsizer-runtime', at: b(5.6), sfx: false },
        { out: '  Downloading rightsizer_runtime-0.1.0-py3-none-any.whl (84 kB)', at: b(5.75), cls: 'o-mute', sfx: false },
        { out: 'Installing collected packages: rightsizer-runtime, rightsizer', at: b(6), cls: 'o-mute', sfx: 'line' },
        { out: 'Successfully installed rightsizer-0.1.0 rightsizer-runtime-0.1.0', at: b(7), cls: 'o-ok', sfx: 'chime' },
        { prompt: true, at: b(7.3) },
      ];
    },
    plan(p) { return { sfx: termPlan(this.items(p)) }; },
    build(ctx) { const st = { term: termWin(ctx.screen, 'zsh — ~/pipelines'), items: this.items(ctx.p) }; termPlan(st.items); return st; },
    update(st, ctx) { st.term.innerHTML = termRender(st.items, ctx.lt); },
  };

  // 6. code + context chips (what the model reads)
  const CHIPS = [
    { at: b(2), t: 'CODE', body: 'job.py · pandas\nread_parquet → merge → groupby', x: 1110, y: 90, hl: [7, 14] },
    { at: b(3), t: 'INPUTS', body: 'orders   15.48 MiB · 632,510 rows\ncatalog   9.43 MiB ·  80,000 rows', x: 1110, y: 270, hl: [8, 9] },
    { at: b(4), t: 'PLATFORM', body: 'Kubernetes Job\nemptyDir medium: Memory', x: 1110, y: 450, hl: [] },
    { at: b(5), t: 'HISTORY', body: 'orders 49.05 MiB\n→ peak 668 MiB · 0.99 cores', x: 1110, y: 630, hl: [] },
    { at: b(6), t: 'OPTIONS', body: 'memory 17 · cpu 16 · gpu 18 cells', x: 1110, y: 810, hl: [] },
  ];
  const chipAt = (p, i) => (p.slow ? b(2 + 2.5 * i) : CHIPS[i].at);
  S.code = {
    cam: (p) => p.slow ? { from: { fx: -330, fy: -100, z: 220, rx: 5, ry: 14, rz: 0 }, to: { fx: 430, fy: 150, z: 240, rx: 3, ry: -13, rz: 0 } }
      : { from: { fx: -330, fy: -120, z: 230, rx: 5, ry: 14, rz: 0 }, to: { fx: 430, fy: 60, z: 270, rx: 3, ry: -13, rz: 0 } },
    plan: (p) => ({ sfx: CHIPS.map((c, i) => ({ t: chipAt(p, i), type: 'blip', v: i / 5 })).concat([{ t: 0.05, type: 'line' }]) }),
    build(ctx) {
      const ed = editorWin(ctx.screen, ['job.py', 'job.yaml'], 24);
      const lines = codeLines(JOB_PY, 'py');
      const chips = CHIPS.map((c) => {
        const d = document.createElement('div');
        d.className = 'chip';
        Object.assign(d.style, { left: c.x + 'px', top: c.y + 'px', width: '500px' });
        d.innerHTML = `<b>${c.t}</b>${esc(c.body)}`;
        ctx.screen.appendChild(d);
        return d;
      });
      return { ed, lines, chips };
    },
    update(st, ctx) {
      const lt = ctx.lt;
      const times = st.lines.map((_, i) => 0.02 + i * 0.035);
      const hl = {};
      const hold = ctx.p.slow ? b(2.4) : b(1.6);
      CHIPS.forEach((c, i) => { const at = chipAt(ctx.p, i); if (lt >= at && lt < at + hold && c.hl.length) for (let l = c.hl[0]; l <= c.hl[1]; l++) hl[l] = 'hl'; });
      editorRender(st.ed, st.lines, times, lt, hl);
      st.chips.forEach((d, i) => {
        const e = eOutBack(seg(lt, chipAt(ctx.p, i), chipAt(ctx.p, i) + 0.3));
        d.style.opacity = clamp(e).toFixed(3);
        d.style.transform = `translateX(${(80 * (1 - e)).toFixed(1)}px) scale(${(0.92 + 0.08 * e).toFixed(3)})`;
      });
    },
  };

  // 7. model: from_pretrained, probabilities -> three distributions
  const MODEL_CELL = `from rightsize_pointer import RightSizePointer

model = RightSizePointer.from_pretrained("unionai/rightsize-decision-qwen3-1.7b")
probs = model.probabilities(messages)`;
  function modelScreen(ctx, extraLines) {
    ctx.screen.innerHTML = `<div class="win"><div class="titlebar"><span class="dot"></span><span class="dot"></span><span class="dot"></span><span class="ttl">size_job.ipynb</span></div></div>`;
    const cell = document.createElement('div');
    cell.style.cssText = 'position:absolute;left:40px;right:40px;top:84px;height:300px;border-radius:14px;background:rgba(255,255,255,.035);border:1px solid rgba(255,255,255,.07);padding:22px 28px;font:400 26px/1.55 var(--mono);white-space:pre;color:#e6e3f2';
    ctx.screen.appendChild(cell);
    const status = document.createElement('div');
    status.style.cssText = 'position:absolute;left:44px;top:404px;font:600 21px var(--mono);letter-spacing:.06em;color:#b48cff';
    ctx.screen.appendChild(status);
    const W = 1648, top = 470, h = 490;
    const dm = distBuild(ctx.screen, 60, top, 560, h, 'MEMORY', MEM, P_MEM, [0, 2, 4, 6, 10, 16], true);
    const dc = distBuild(ctx.screen, 690, top, 450, h, 'CPU', CPU, P_CPU, [0, 3, 7, 11, 15], false);
    const dg = distBuild(ctx.screen, 1210, top, 380, h, 'GPU', GPU, P_GPU, [0, 11, 17], false);
    const src = MODEL_CELL + (extraLines || '');
    return { cell, status, dm, dc, dg, lines: codeLines(src, 'py'), W };
  }
  function cellRender(st, lt, typedLine, typing) {
    st.cell.innerHTML = st.lines.map((ln, i) => {
      if (typing && i === typedLine) {
        if (lt < typing.at) return '';
        const n = countLE(typing.times, lt);
        return renderHL(ln.text, ln.cls, n) + (lt < typing.end ? cursor(lt, n < ln.text.length) : '');
      }
      if (typing && i > typedLine) return '';
      return renderHL(ln.text, ln.cls);
    }).join('\n');
  }
  S.model = {
    cam: (p) => ({ from: { fx: -260, fy: -330, z: 240, rx: 9, ry: 13, rz: 0 }, to: { fx: 20, fy: 160, z: 110, rx: -2, ry: -6, rz: 0 } }),
    sched(p) {
      if (p.slow) {
        const typeAt = 0.4, times = typeTimes('probs = model.probabilities(messages)', typeAt, 24, 11);
        return { typeAt, times, enter: b(4), g0: b(5), g1: b(9), s0: b(9.5), s1: b(13) };
      }
      const typeAt = p.compact ? 0.05 : 0.2, cps = p.compact ? 40 : 30;
      const times = typeTimes('probs = model.probabilities(messages)', typeAt, cps, 11);
      const enter = p.compact ? b(1.5) : b(3);
      const g0 = p.compact ? b(2) : b(4), g1 = p.compact ? b(5) : b(6.25), s0 = p.compact ? b(5) : b(6), s1 = b(7.4);
      return { typeAt, times, enter, g0, g1, s0, s1 };
    },
    plan(p) {
      const s = this.sched(p);
      const sfx = s.times.map((t, i) => ({ t, type: 'key', v: rnd(i) }));
      sfx.push({ t: s.enter, type: 'enter' });
      for (let k = 0; k < 17; k++) sfx.push({ t: lerp(s.g0, s.g1, k / 17), type: 'tick', v: 0.3 + k / 30 });
      sfx.push({ t: s.s0, type: 'sweep', d: s.s1 - s.s0 });
      return { sfx };
    },
    build(ctx) { const st = modelScreen(ctx); st.s = this.sched(ctx.p); return st; },
    update(st, ctx) {
      const lt = ctx.lt, s = st.s;
      cellRender(st, lt, 3, { at: s.typeAt, times: s.times, end: s.enter });
      const spin = '⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏'[Math.floor(lt * 14) % 10];
      st.status.textContent = lt < s.enter ? '' : lt < s.g1 ? `${spin}  Qwen3-1.7B · LoRA · 3 pointer heads · one forward pass` : '✓  calibrated P(cell) on every axis';
      const g = seg(lt, s.g0, s.g1);
      const grow = lt < s.g0 ? 0 : g;
      [st.dm, st.dc, st.dg].forEach((D, i) => { D.d.style.opacity = eOutC(seg(lt, s.enter, s.enter + 0.3)).toFixed(3); distUpdate(D, lt, grow, -1, i === 0 ? seg(lt, s.s0, s.s1) : 0, i * 7 + 1); D.pick.textContent = ''; });
    },
  };

  // 8. lock: the request locks in (the drop)
  S.lock = {
    cam: (p) => p.montage ? { from: { fx: 0, fy: 230, z: 190, rx: -3, ry: 10, rz: 0 }, to: { fx: 0, fy: 230, z: 250, rx: -2, ry: 6, rz: 0 } }
      : p.cap ? { from: { fx: 0, fy: 200, z: 210, rx: -3, ry: -9, rz: 0 }, to: { fx: 0, fy: 110, z: -120, rx: 1, ry: -11, rz: 0 } }
      : p.own ? { from: { fx: 0, fy: 160, z: 120, rx: -2, ry: -6, rz: 0 }, to: { fx: 0, fy: 80, z: -260, rx: 2, ry: -12, rz: 0 } }
        : { from: { fx: 0, fy: 200, z: 210, rx: -3, ry: -9, rz: 0 }, to: { fx: 0, fy: 170, z: 150, rx: -2, ry: -5, rz: 0 } },
    plan(p) {
      const sfx = [{ t: 0, type: 'impact' }, { t: b(1), type: 'slam' }, { t: b(2), type: 'slam' }, { t: b(3), type: 'chime' }];
      if (p.cap) sfx.push({ t: p.two ? b(6) : b(8), type: 'hit' }, { t: p.two ? b(7) : b(10), type: 'blip', v: 0.7 });
      else sfx.push({ t: BAR, type: 'whooshUp' });
      return { sfx };
    },
    build(ctx) {
      const st = modelScreen(ctx, `\n\nmodel.request(messages)\n{'memory': '768Mi', 'cpu': '1', 'gpu': 'none'}`);
      st.cell.style.height = '340px';
      st.status.style.top = '440px';
      [st.dm, st.dc, st.dg].forEach((D) => (D.d.style.top = '500px'));
      st.chips = [['MEMORY', MEM[PICK.mem], 330], ['CPU', '1', 830], ['GPU', 'none', 1210]].map(([l, v, x], i) => {
        const d = document.createElement('div');
        d.className = 'bigchip';
        d.style.left = x + 'px';
        d.innerHTML = `<small>${l}</small>${v}`;
        ctx.kin.appendChild(d);
        return d;
      });
      if (ctx.p.two) {
        st.cell.style.display = 'none';
        st.strip = sourcesStrip(ctx, 84);
        st.status.style.top = '410px';
      }
      if (ctx.p.cap && ctx.p.two) st.k = kinBuild(ctx.kin, [
        { text: 'Read out by expected cost.', at: b(6) + 0.02, size: 124, top: 150, stagger: 0.08 },
        { text: 'the same read-out for the trees, the 1.7B model, or their pool', at: b(7), size: 38, top: 320, weight: 600, color: '#cfc6ee', stagger: 0.02, font: 'var(--mono)' },
        { text: 'an OOM kill retries at double the memory, so the pick leans one cell up', at: b(9), size: 30, top: 380, weight: 500, color: '#a7a1c2', stagger: 0.015, font: 'var(--mono)' },
      ]);
      else if (ctx.p.cap) st.k = kinBuild(ctx.kin, [
        { text: 'Read out by expected cost.', at: b(8) + 0.02, size: 124, top: 150, stagger: 0.08 },
        { text: 'an OOM kill retries at double the memory, so the pick leans one cell up', at: b(10), size: 36, top: 320, weight: 600, color: '#cfc6ee', stagger: 0.02, font: 'var(--mono)' },
      ]);
      if (ctx.p.own) st.k = kinBuild(ctx.kin, [
        { text: 'On its own.', at: BAR + 0.02, size: 150, top: 150, stagger: 0.08 },
        { text: 'one 1.7B model · one file · transformers + peft', at: BAR + b(1), size: 40, top: 330, weight: 600, color: '#cfc6ee', stagger: 0.03, font: 'var(--mono)' },
      ]);
      return st;
    },
    update(st, ctx) {
      const lt = ctx.lt;
      st.cell.innerHTML = st.lines.map((ln, i) => {
        if (i === 6) return `<span class="o-ok" style="opacity:${seg(lt, 0, 0.05)}">${esc(ln.text)}</span>`;
        return renderHL(ln.text, ln.cls);
      }).join('\n');
      st.status.textContent = '✓  read out by expected cost';
      if (st.strip) stripUpdate(st.strip, 10, [0, 0, 0, 0]);
      const picks = [PICK.mem, PICK.cpu, PICK.gpu];
      [st.dm, st.dc, st.dg].forEach((D, i) => {
        distUpdate(D, lt, 1, lt >= b(i) ? picks[i] : -1, i === 0 ? 1 : 0, i * 7 + 1);
        D.pick.textContent = lt >= b(i) ? D.labels[picks[i]] : '';
        const e = eOutBack(seg(lt, b(i), b(i) + 0.25));
        D.pick.style.transform = `scale(${(1.6 - 0.6 * e).toFixed(3)})`;
      });
      st.chips.forEach((d, i) => {
        const e = eOutBack(seg(lt, b(i), b(i) + 0.28));
        const out = st.k ? 1 : 1 - eInOutC(seg(lt, b(3.6), b(4)));
        d.style.opacity = (clamp(e * 1.5) * out).toFixed(3);
        d.style.transform = `translateY(${(60 * (1 - e)).toFixed(1)}px) scale(${(1.5 - 0.5 * e).toFixed(3)})`;
        const capT = ctx.p.cap ? (ctx.p.two ? b(6) : b(8)) : BAR;
        if (st.k) d.style.top = (760 + 40 * eInOutC(seg(lt, capT, capT + 0.5))) + 'px';
      });
      if (st.k) { const capT = ctx.p.cap ? (ctx.p.two ? b(6) : b(8)) : BAR; kinUpdate(st.k, lt); ctx.dim = 0.62 * seg(lt, capT, capT + 0.3); ctx.stageBlur = 3 * seg(lt, capT, capT + 0.3); }
      if (!ctx.p.own && !ctx.p.montage && lt < 0.12) ctx.shake = 18 * (1 - lt / 0.12);
    },
  };

  // 9. toml: the same model as a rightsizer estimator
  S.toml = {
    cam: () => ({ from: { fx: -200, fy: 40, z: 180, rx: -6, ry: 14, rz: 0 }, to: { fx: -120, fy: 60, z: 250, rx: -4, ry: 9, rz: 0 } }),
    plan: () => ({ sfx: [{ t: 0, type: 'hit' }, { t: b(2), type: 'blip', v: 0.8 }] }),
    build(ctx) {
      const ed = editorWin(ctx.screen, ['rightsizer.toml'], 30);
      ed.code.parentElement.style.paddingTop = '330px';
      return {
        ed, lines: codeLines(TOML, 'toml'),
        k: kinBuild(ctx.kin, [{ text: 'Or inside rightsizer.', at: 0.0, size: 140, top: 110, cls: 'grad', stagger: 0.09 }]),
      };
    },
    update(st, ctx) {
      const lt = ctx.lt;
      const hl = lt >= b(2) ? { 5: 'hl', 6: 'hl' } : {};
      editorRender(st.ed, st.lines, st.lines.map((_, i) => 0.1 + i * 0.07), lt, hl);
      kinUpdate(st.k, lt);
    },
  };

  // 10. rsz apply --diff
  S.apply = {
    cam: (p) => p.montage ? { from: { fx: -100, fy: -80, z: 300, rx: 4, ry: -12, rz: 0 }, to: { fx: -60, fy: -60, z: 360, rx: 3, ry: -10, rz: 0 } }
      : { from: { fx: -220, fy: -170, z: 240, rx: 6, ry: 15, rz: 0 }, to: { fx: -120, fy: -60, z: 320, rx: 4, ry: 10, rz: 0 } },
    items(p) {
      const enter = p.fast ? b(1.5) : b(2), step = p.fast ? 0.06 : BEAT / 4;
      const L = [
        ['--- job.yaml', 'o-dim'], ['+++ job.yaml', 'o-dim'], ['@@ spec.template.spec.containers[main] @@', 'o-blue'],
        ['-          resources: {}  # to be decided', 'o-del'],
        ['+          resources:', 'o-add'],
        ['+            requests: {cpu: "1", memory: 768Mi}', 'o-add'],
        ['+            limits: {memory: 768Mi}', 'o-add'],
      ];
      const items = [{ cmd: 'rsz apply job.yaml --diff', at: 0.06, cps: p.fast ? 40 : 30, enter }];
      L.forEach(([t, c], i) => items.push({ out: t, cls: c, at: enter + 0.06 + i * step, sfx: i >= 3 ? 'line' : false }));
      items.push({ out: 'decision 3c91d07 · estimator: decision · mode: enforce', cls: 'o-mute', at: enter + 0.1 + 7 * step + 0.1, sfx: false });
      return items;
    },
    plan(p) { return { sfx: termPlan(this.items(p)) }; },
    build(ctx) { const st = { term: termWin(ctx.screen, 'zsh — ~/pipelines'), items: this.items(ctx.p) }; termPlan(st.items); return st; },
    update(st, ctx) { st.term.innerHTML = termRender(st.items, ctx.lt); },
  };

  // 11. Flyte
  S.flyte = {
    cam: (p) => p.montage ? { from: { fx: -100, fy: -180, z: 300, rx: 5, ry: 12, rz: 0 }, to: { fx: -60, fy: -160, z: 360, rx: 4, ry: 9, rz: 0 } }
      : { from: { fx: -300, fy: -230, z: 230, rx: 8, ry: 16, rz: 0 }, to: { fx: -100, fy: -40, z: 260, rx: 3, ry: 8, rz: 0 } },
    sched(p) {
      if (p.slow) return { li: BEAT / 4, t1: 1e9, t2: b(4.5) };
      return p.fast ? { li: 0.045, t1: b(1.75), t2: b(2.75) } : { li: BEAT / 4, t1: b(4), t2: b(6) };
    },
    plan(p) {
      const s = this.sched(p);
      const sfx = [];
      for (let i = 0; i < 14; i++) sfx.push({ t: 0.05 + i * s.li, type: 'line' });
      if (s.t1 < 1e8) sfx.push({ t: s.t1, type: 'blip', v: 0.5 });
      sfx.push({ t: s.t2, type: 'blip', v: 0.9 });
      return { sfx };
    },
    build(ctx) {
      const ed = editorWin(ctx.screen, ['train.py', 'rightsizer.toml'], 28);
      const mk = (html, x, y) => { const d = document.createElement('div'); d.className = 'toast'; d.innerHTML = html; Object.assign(d.style, { left: x + 'px', top: y + 'px' }); ctx.screen.appendChild(d); return d; };
      return {
        ed, lines: codeLines(FLYTE_PY, 'py'), s: this.sched(ctx.p),
        t1: mk('<b>●</b>&nbsp; default mode <b>recommend</b>: nothing changes until you enforce', 140, 560),
        t2: mk('<b>●</b>&nbsp; <b>enforce</b>: each task is sized in the caller, before it runs', 140, 800),
      };
    },
    update(st, ctx) {
      const lt = ctx.lt, s = st.s;
      const hl = {};
      if (lt >= s.t1) [4, 5, 6, 7].forEach((l) => (hl[l] = 'hl'));
      if (lt >= s.t2) hl[14] = 'add';
      editorRender(st.ed, st.lines, st.lines.map((_, i) => 0.05 + i * s.li), lt, hl);
      [[st.t1, s.t1], [st.t2, s.t2]].forEach(([d, t]) => {
        const e = eOutBack(seg(lt, t, t + 0.3));
        d.style.opacity = clamp(e).toFixed(3);
        d.style.transform = `translateY(${(30 * (1 - e)).toFixed(1)}px)`;
      });
    },
  };

  // 12. rsz audit
  const AUDIT = [
    ['job/etl-clean/main', '412', '16Gi', '3Gi', '0 / 412', 'ready'],
    ['job/feature-join/main', '128', '8Gi', '1.5Gi', '0 / 128', 'ready'],
    ['job/embed-batch/main', '9,870', '8Gi', '4Gi', '0 / 9,870', 'ready'],
    ['pytorchjob/finetune/Worker/main', '38', '64Gi', '48Gi', '1 / 38 (?)', 'ladder-only'],
    ['job/eval-harness/main', '3', '4Gi', '-', '-', 'not-ready'],
  ];
  S.audit = {
    cam: (p) => ({ from: { fx: -240, fy: -300, z: 300, rx: 3, ry: 10, rz: 0 }, to: { fx: -170, fy: -210, z: 390, rx: 2, ry: 6, rz: 0 } }),
    items(p) {
      const f = !!p.fast;
      const enter = f ? b(1) : b(2), step = f ? 0.06 : BEAT / 2;
      const pad = (r) => r[0].padEnd(33) + r[1].padStart(6) + '  ' + r[2].padEnd(7) + r[3].padEnd(13) + r[4].padEnd(12);
      const items = [{ cmd: 'rsz audit k8s --since 30d', at: 0.06, cps: f ? 40 : 30, enter }];
      items.push({ out: 'importing 30 days of history (read-only) · replaying decisions as of each run', at: enter + 0.05, cls: 'o-mute', sfx: false });
      items.push({ out: 'KEY'.padEnd(33) + 'RUNS'.padStart(6) + '  ' + 'PRIOR'.padEnd(7) + 'DECIDED p50'.padEnd(13) + 'WOULD FAIL'.padEnd(12) + 'READINESS', at: enter + (f ? 0.15 : b(1)), cls: 'o-hd', sfx: false });
      AUDIT.forEach((r, i) => {
        const c = r[5] === 'ready' ? 'o-ok' : r[5] === 'ladder-only' ? 'o-amb' : 'o-dim';
        items.push({ html: esc(pad(r)) + `<span class="${c}">${r[5]}</span>`, at: enter + (f ? 0.22 : b(1.5)) + i * step, sfx: 'line' });
      });
      items.push({ out: 'held: eval-harness needs more measured runs · no data leaves this machine', cls: 'o-mute', at: enter + (f ? 0.22 : b(1.5)) + 5 * step + 0.05, sfx: false });
      return items;
    },
    plan(p) { return { sfx: termPlan(this.items(p)) }; },
    build(ctx) { const st = { term: termWin(ctx.screen, 'zsh — ml-cluster', 25), items: this.items(ctx.p) }; termPlan(st.items); return st; },
    update(st, ctx) { st.term.innerHTML = termRender(st.items, ctx.lt); },
  };

  // 13. rsz suggest --pr
  S.suggest = {
    cam: (p) => p.montage ? { from: { fx: 320, fy: 90, z: 260, rx: -3, ry: -12, rz: 0 }, to: { fx: 300, fy: 90, z: 320, rx: -2, ry: -9, rz: 0 } }
      : p.fast ? { from: { fx: -200, fy: -250, z: 240, rx: 4, ry: 12, rz: 0 }, to: { fx: 60, fy: -40, z: 170, rx: 1, ry: -6, rz: 0 } }
        : { from: { fx: -260, fy: -330, z: 330, rx: 4, ry: 11, rz: 0 }, to: { fx: 100, fy: -60, z: 250, rx: -1, ry: -8, rz: 0 } },
    items(p) {
      const f = !!p.fast, enter = f ? b(1.25) : b(2);
      return [
        { cmd: 'rsz suggest pipelines/ --pr', at: 0.06, cps: f ? 40 : 30, enter },
        { out: 'found 3 literal resource sites in 2 files · 1 non-literal value left as a comment', at: enter + 0.08, cls: 'o-mute', sfx: 'line' },
        { out: 'opened pull request: rightsizer: resource edits (2 sites)', at: enter + (f ? 0.2 : b(1)), cls: 'o-ok', sfx: 'chime' },
      ];
    },
    plan(p) { const sfx = termPlan(this.items(p)); sfx.push({ t: p.fast ? b(2) : b(4), type: 'whooshUp' }); return { sfx }; },
    build(ctx) {
      const st = { term: termWin(ctx.screen, 'zsh — ~/pipelines', 25), items: this.items(ctx.p) };
      termPlan(st.items);
      const pr = document.createElement('div');
      pr.className = 'pr';
      Object.assign(pr.style, { left: '250px', top: '300px', width: '1340px' });
      pr.innerHTML = `<div class="hd"><div class="t"><span class="badge">Open</span>rightsizer: resource edits (2 sites)</div><div class="m">opened by rsz suggest · each edit marked with its origin prior and decision id</div></div>
        <div class="file">pipelines/etl.py</div><div class="df"><span class="o-del">-    resources=flyte.Resources(cpu=4, memory="16Gi"),</span><span class="o-add">+    resources=flyte.Resources(cpu=4, memory="3Gi"),  # rightsizer: prior 16Gi · 7f3a2c</span></div>
        <div class="file">k8s/feature-join.yaml</div><div class="df"><span class="o-del">-              memory: 8Gi</span><span class="o-add">+              memory: 1536Mi  # rightsizer: prior 8Gi · 91be04</span></div>`;
      ctx.screen.appendChild(pr);
      st.pr = pr;
      st.prAt = ctx.p.fast ? b(2) : b(4);
      return st;
    },
    update(st, ctx) {
      const lt = ctx.lt;
      st.term.innerHTML = termRender(st.items, lt);
      const e = eOutExpo(seg(lt, st.prAt, st.prAt + 0.45));
      st.pr.style.opacity = clamp(e * 1.4).toFixed(3);
      st.pr.style.transform = `translateX(${(700 * (1 - e)).toFixed(1)}px) rotate(${(4 * (1 - e)).toFixed(2)}deg)`;
    },
  };

  // 14. stats
  const STATS = [
    { n: 41877, fmt: (v) => Math.round(v).toLocaleString('en-US'), l: 'measured runs', x: 170, y: 220, cls: 'grad' },
    { n: 66, fmt: (v) => String(Math.round(v)), l: 'generated task families', x: 1010, y: 220, cls: 'grad' },
    { n: null, txt: 'Job + Flyte', l: 'every run, both ways', x: 170, y: 590, cls: 'grad-mint' },
    { n: null, txt: '1.7B', l: 'decision model, one forward pass', x: 1010, y: 590, cls: 'grad-mint' },
  ];
  S.stats = {
    cam: () => ({ from: { fx: 0, fy: 0, z: -420, rx: 6, ry: -18, rz: 2 }, to: { fx: 0, fy: 0, z: -330, rx: 4, ry: -10, rz: 0 } }),
    at: (p, i) => (p.fast ? b(i / 2) : b(2 * i)),
    plan(p) {
      const sfx = [];
      STATS.forEach((s, i) => { const t = this.at(p, i); sfx.push({ t, type: i === 0 ? 'hit' : 'slam' }); if (s.n) for (let k = 0; k < 10; k++) sfx.push({ t: t + k * 0.05, type: 'tick', v: 0.5 + k / 20 }); });
      return { sfx };
    },
    build(ctx) {
      // the screen: a field of dots, one per ~50 runs
      let dots = '';
      for (let i = 0; i < 60 * 34; i++) dots += `<i style="left:${40 + (i % 60) * 26.5}px;top:${80 + Math.floor(i / 60) * 26}px"></i>`;
      ctx.screen.innerHTML = `<div class="win"><div class="titlebar"><span class="dot"></span><span class="dot"></span><span class="dot"></span><span class="ttl">RightSize Bench · measured runs</span></div></div><div class="dots">${dots}</div>
        <style>.dots i{position:absolute;width:12px;height:12px;border-radius:3px;background:#8A4FD3;opacity:.15}</style>`;
      const el = STATS.map((s) => {
        const d = document.createElement('div');
        d.className = 'stat';
        Object.assign(d.style, { left: s.x + 'px', top: s.y + 'px' });
        d.innerHTML = `<div class="n ${s.cls}">${s.txt || ''}</div><div class="l">${s.l}</div>`;
        ctx.kin.appendChild(d);
        return d;
      });
      const foot = document.createElement('div');
      foot.style.cssText = 'position:absolute;left:0;right:0;top:940px;text-align:center;font:500 26px var(--sans);color:#8f8aa8;letter-spacing:.04em';
      foot.textContent = 'RightSize Bench · measured on Amazon EKS · every run as a Kubernetes Job and as a Flyte task';
      ctx.kin.appendChild(foot);
      return { el, foot, dots: [...ctx.screen.querySelectorAll('.dots i')] };
    },
    update(st, ctx) {
      const lt = ctx.lt, p = ctx.p;
      st.el.forEach((d, i) => {
        const t = this.at(p, i), e = eOutExpo(seg(lt, t, t + 0.35));
        d.style.opacity = e.toFixed(3);
        d.style.transform = `translateY(${(50 * (1 - e)).toFixed(1)}px) scale(${(1.15 - 0.15 * e).toFixed(3)})`;
        d.style.filter = e < 1 ? `blur(${(12 * (1 - e)).toFixed(1)}px)` : 'none';
        const s = STATS[i];
        if (s.n) d.querySelector('.n').textContent = s.fmt(s.n * eOutC(seg(lt, t, t + 0.55)));
      });
      st.foot.style.opacity = seg(lt, this.at(p, 1), this.at(p, 1) + 0.3).toFixed(2);
      const f = seg(lt, 0, p.fast ? BAR : 2 * BAR);
      st.dots.forEach((d, i) => { d.style.opacity = rnd(i * 3.1) < f * 1.05 ? (0.35 + 0.5 * rnd(i)).toFixed(2) : '0.12'; d.style.background = rnd(i * 7.7) < 0.3 ? '#326CE5' : '#8A4FD3'; });
      ctx.dim = 0.5; ctx.stageBlur = 3;
    },
  };

  // 15–17. results charts (60 s)
  const CHARTS = {
    chart1: {
      h2: 'Familiar code, new input sizes', h3: 'mean per-pod regret · lower is better', max: 50,
      rows: [
        { nm: 'Rule: scale earlier runs by input size', v: 44.6, c: 'linear-gradient(90deg,#4b4560,#7a7194)', vc: '#cfc9e6' },
        { nm: 'Trained models, read out by expected cost', v: 12.8, lo: 6.7, label: '6.7–12.8%', c: 'linear-gradient(90deg,#1fae6e,#8ff7c7)', vc: '#3ddc97' },
      ],
      foot: 'regret = cost above the cheapest request that would have run the pod · RightSize Bench k8s-2 test split, simulated',
    },
    chart2: {
      h2: '33 new families, held out from training', h3: 'mean per-pod regret, Job pods · each family scored by a model that never saw it', max: 70,
      rows: [
        { nm: 'Rule: scale earlier runs by input size', v: 67.8, c: 'linear-gradient(90deg,#4b4560,#7a7194)', vc: '#cfc9e6' },
        { nm: 'Earlier 1.7B decision model (k8s-2)', v: 21.5, c: 'linear-gradient(90deg,#5a2fb0,#a77bff)', vc: '#c7a6ff' },
        { nm: '1.7B decision model, trained on the new families too (k8s-3)', v: 12.4, c: 'linear-gradient(90deg,#1fae6e,#8ff7c7)', vc: '#3ddc97' },
      ],
      side: ['first-attempt failures', '4.0% → 0.9%'],
      foot: 'k8s-3 addendum: 9,795 new measured runs · agentic, RL, data and systems code · pre-registered three-fold test',
    },
    chart3: {
      h2: 'Private holdout: 7 new families', h3: 'pre-registered, scored once · mean per-pod regret, Job pods', max: 30,
      rows: [
        { nm: 'Rule: scale earlier runs by input size', v: 24.6, c: 'linear-gradient(90deg,#4b4560,#7a7194)', vc: '#cfc9e6' },
        { nm: 'Residual trees, read out by expected cost', v: 12.6, c: 'linear-gradient(90deg,#1fae6e,#8ff7c7)', vc: '#3ddc97' },
      ],
      side: ['beat the rule on', '7 of 7 families'],
      foot: 'sign-flip p = 0.016 · about half the gain survives a simulator recalibrated in real pods',
    },
  };
  // the bench cut's results (slower: one row every 3 beats)
  CHARTS.res1 = {
    h2: 'Familiar programs, new input sizes', h3: 'mean per-pod regret against the cheapest request · lower is better', max: 50,
    rowAt: (i) => b(2 + 3 * i), rowTop: 360, rowGap: 200, valW: 300, footStyle: 'font-size:23px;color:#8f8aa8',
    rows: [
      { nm: 'Rule: scale earlier runs by input size', v: 44.6, c: 'linear-gradient(90deg,#4b4560,#7a7194)', vc: '#cfc9e6' },
      { nm: 'Trained models (quantile trees, 1.7B decision model, pools), read out by expected cost', v: 12.8, lo: 6.7, label: '6.7–12.8%', c: 'linear-gradient(90deg,#1fae6e,#8ff7c7)', vc: '#3ddc97' },
    ],
    foot: 'RightSize Bench k8s-2 test split · simulated against the measured runs · the range spans the trained models',
  };
  CHARTS.res3 = {
    h2: 'Seven new families. Pre-registered. Scored once.', h3: 'families written after the approaches were frozen · mean per-pod regret, Job pods', max: 30,
    rowAt: (i) => b(2 + 3 * i), sideAt: b(8.5), sideStyle: 'left:90px;right:auto;top:700px;text-align:left',
    rowTop: 330, rowGap: 190, h2Style: 'font-size:46px', footStyle: 'font-size:23px;color:#a49dbf',
    rows: [
      { nm: 'Rule: scale earlier runs by input size', v: 24.6, c: 'linear-gradient(90deg,#4b4560,#7a7194)', vc: '#cfc9e6' },
      { nm: 'Residual quantile trees (a correction to the rule), read out by expected cost', v: 12.6, c: 'linear-gradient(90deg,#1fae6e,#8ff7c7)', vc: '#3ddc97' },
    ],
    side: ['beat the rule on', '7 of 7 families · p = 0.016'],
    foot: 'about half the gain survives a simulator recalibrated in real pods · the 1.7B decision model was level with the rule here',
  };
  // round 13: dollars first (total simulated dollars over the cheapest requests), regret second; same comparison per shot
  const USD_FOOT = 'simulated cost at on-demand AWS prices, retries and throttling included · not a cloud bill';
  CHARTS.res1usd = {
    h2: 'Familiar programs, new input sizes', h3: 'total simulated dollars above the cheapest requests · lower is better', max: 70,
    rowAt: (i) => b(2 + 3 * i), rowTop: 330, rowGap: 215, valW: 300, footStyle: 'font-size:22px;color:#8f8aa8;line-height:1.5',
    rows: [
      { nm: 'Rule: scale earlier runs by input size', v: 62.5, sub: 'mean per-pod regret 44.6%', c: 'linear-gradient(90deg,#4b4560,#7a7194)', vc: '#cfc9e6' },
      { nm: 'Best trained models', v: 40.5, lo: 17.8, label: '18–41%', sub: 'mean per-pod regret 12–15%', c: 'linear-gradient(90deg,#1fae6e,#8ff7c7)', vc: '#3ddc97' },
    ],
    foot: USD_FOOT + '<br>k8s-2 test split, Job pods, three-training means · dollars and per-pod regret rank the trained models differently',
  };
  CHARTS.res3usd = {
    h2: 'Seven new families. Pre-registered. Scored once.', h3: 'total simulated dollars above the cheapest requests · Job pods', max: 30,
    rowAt: (i) => b(2 + 3 * i), sideAt: b(8.5), sideStyle: 'left:90px;right:auto;top:700px;text-align:left',
    rowTop: 300, rowGap: 205, h2Style: 'font-size:46px', footStyle: 'font-size:22px;color:#a49dbf;line-height:1.5',
    rows: [
      { nm: 'Rule: scale earlier runs by input size', v: 21.8, sub: 'regret 24.6% · first attempt fails on 1.3% of pods', c: 'linear-gradient(90deg,#4b4560,#7a7194)', vc: '#cfc9e6' },
      { nm: 'Residual quantile trees (a correction to the rule), read out by expected cost', v: 13.4, sub: 'regret 12.6% · first attempt fails on 0.03% of pods', c: 'linear-gradient(90deg,#1fae6e,#8ff7c7)', vc: '#3ddc97' },
    ],
    side: ['in regret, beat the rule on', '7 of 7 families · p = 0.016'],
    foot: USD_FOOT + '<br>about half the regret gain survives a simulator recalibrated in real pods · the 1.7B decision model was level with the rule here',
  };
  for (const [name, C] of Object.entries(CHARTS)) {
    const ry = name === 'chart2' ? -9 : 9;
    S[name] = {
      cam: () => ({ from: { fx: 0, fy: -20, z: 110, rx: 4, ry, rz: 0 }, to: { fx: 0, fy: 20, z: 170, rx: 2, ry: ry * 0.5, rz: 0 } }),
      rowAt: (i) => (C.rowAt ? C.rowAt(i) : b(1 + i * 1.5)),
      sideAt: () => (C.sideAt !== undefined ? C.sideAt : b(6)),
      plan() {
        const sfx = [{ t: 0.05, type: 'blip', v: 0.2 }];
        C.rows.forEach((r, i) => { sfx.push({ t: this.rowAt(i), type: i === C.rows.length - 1 ? 'slam' : 'whooshUp' }); for (let k = 0; k < 8; k++) sfx.push({ t: this.rowAt(i) + k * 0.05, type: 'tick', v: 0.4 + k / 16 }); });
        if (C.side) sfx.push({ t: this.sideAt(), type: 'chime' });
        return { sfx };
      },
      build(ctx) {
        const vw = C.valW ? `;width:${C.valW}px;white-space:nowrap` : '', tr = C.valW ? ` style="right:${C.valW + 20}px"` : '';
        ctx.screen.innerHTML = `<div class="res"><h2${C.h2Style ? ` style="${C.h2Style}"` : ''}>${C.h2}</h2><h3>${C.h3}</h3>${C.rows.map((r, i) => `<div class="row" style="top:${(C.rowTop || 300) + i * (C.rowGap || 165)}px"><div class="nm">${r.nm}</div><div class="track"${tr}><div class="fill" style="background:${r.c}"></div>${r.lo ? '<div class="lo" style="position:absolute;top:-8px;bottom:-8px;width:4px;background:#fff;border-radius:2px;box-shadow:0 0 12px #fff"></div>' : ''}</div><div class="val" style="color:${r.vc}${vw}"></div>${r.sub ? `<div class="sub">${r.sub}</div>` : ''}</div>`).join('')}
          ${C.side ? `<div class="side"${C.sideStyle ? ` style="${C.sideStyle}"` : ''}><div style="font:600 26px var(--sans);color:#8f8aa8">${C.side[0]}</div><div style="font:800 64px var(--sans);color:#3ddc97;letter-spacing:-.02em;text-shadow:0 0 24px rgba(61,220,151,.5)">${C.side[1]}</div></div>` : ''}
          <div class="foot"${C.footStyle ? ` style="${C.footStyle}"` : ''}>${C.foot}</div></div>`;
        return { rows: [...ctx.screen.querySelectorAll('.row')], side: ctx.screen.querySelector('.side'), foot: ctx.screen.querySelector('.foot') };
      },
      update(st, ctx) {
        const lt = ctx.lt;
        st.rows.forEach((el, i) => {
          const r = C.rows[i], t = this.rowAt(i);
          const e = eOutExpo(seg(lt, t, t + 0.6));
          el.style.opacity = seg(lt, t - 0.25, t).toFixed(2);
          el.querySelector('.fill').style.width = ((r.v / C.max) * 100 * e).toFixed(2) + '%';
          const lo = el.querySelector('.lo');
          if (lo) { lo.style.left = ((r.lo / C.max) * 100).toFixed(2) + '%'; lo.style.opacity = seg(lt, t + 0.5, t + 0.7).toFixed(2); }
          el.querySelector('.val').textContent = r.label && e > 0.98 ? r.label : `${(r.v * e).toFixed(1)}%`;
          const sub = el.querySelector('.sub');
          if (sub) sub.style.opacity = seg(lt, t + 0.9, t + 1.2).toFixed(2);
        });
        if (st.side) { const sa = this.sideAt(), e = eOutBack(seg(lt, sa, sa + 0.3)); st.side.style.opacity = clamp(e).toFixed(2); st.side.style.transform = `scale(${(0.8 + 0.2 * e).toFixed(3)})`; }
        st.foot.style.opacity = seg(lt, b(1), b(2)).toFixed(2);
      },
    };
  }

  // 18. swap (30 s): one number becomes another
  const SWAPS = {
    1: { top: 'FAMILIAR CODE, NEW INPUT SIZES', a: '44.6%', bb: '6.7–12.8%', cap: 'mean per-pod regret: scaling rule → trained models, read out by expected cost' },
    2: { top: '33 NEW FAMILIES, HELD OUT', a: '21.5%', bb: '12.4%', cap: 'regret: earlier → new 1.7B decision model · first-attempt failures 4.0% → 0.9%' },
  };
  S.swap = {
    cam: (p) => ({ from: { fx: 0, fy: 0, z: -380, rx: 5, ry: p.which === 1 ? 16 : -16, rz: 0 }, to: { fx: 0, fy: 0, z: -300, rx: 3, ry: p.which === 1 ? 10 : -10, rz: 0 } }),
    plan: () => ({ sfx: [{ t: 0.02, type: 'hit' }, { t: b(1.5), type: 'glitch' }, { t: b(2), type: 'slam' }] }),
    build(ctx) {
      const W = SWAPS[ctx.p.which];
      const cb = S.chart1.build({ ...ctx, kin: document.createElement('div') });
      S.chart1.update(cb, { ...ctx, lt: 10 });
      ctx.kin.innerHTML = `<div style="position:absolute;left:0;right:0;top:250px;text-align:center;font:700 34px var(--sans);letter-spacing:.3em;color:#b48cff">${W.top}</div>
        <div class="sa" style="position:absolute;left:0;right:0;top:330px;text-align:center;font:800 260px/1 var(--sans);letter-spacing:-.05em;color:#9d96b8">${W.a}</div>
        <div class="sb grad-mint" style="position:absolute;left:0;right:0;top:330px;text-align:center;font:800 260px/1 var(--sans);letter-spacing:-.05em">${W.bb}</div>
        <div class="sc" style="position:absolute;left:0;right:0;top:660px;text-align:center;font:500 34px var(--sans);color:#d9d2f0">${W.cap}</div>
        <div class="sd" style="position:absolute;left:0;right:0;top:730px;text-align:center;font:500 24px var(--sans);color:#6d6888">regret = cost above the cheapest request that would have run the pod · RightSize Bench, simulated</div>`;
      return { a: ctx.kin.querySelector('.sa'), b2: ctx.kin.querySelector('.sb'), c: ctx.kin.querySelector('.sc'), d: ctx.kin.querySelector('.sd') };
    },
    update(st, ctx) {
      const lt = ctx.lt;
      const ea = eOutExpo(seg(lt, 0, 0.3)), out = eInOutC(seg(lt, b(1.5), b(2)));
      st.a.style.opacity = (ea * (1 - out)).toFixed(3);
      st.a.style.transform = `translateY(${(-80 * out).toFixed(1)}px) scale(${(1.1 - 0.1 * ea).toFixed(3)})`;
      st.a.style.filter = `blur(${(14 * out).toFixed(1)}px)`;
      st.a.style.textDecoration = lt > b(1) ? 'line-through' : 'none';
      st.a.style.textDecorationColor = '#ff4d5e';
      const eb = eOutBack(seg(lt, b(2), b(2) + 0.3));
      st.b2.style.opacity = clamp(eb * 1.4).toFixed(3);
      st.b2.style.transform = `translateY(${(80 * (1 - eb)).toFixed(1)}px) scale(${(1.3 - 0.3 * eb).toFixed(3)})`;
      st.c.style.opacity = seg(lt, 0.1, 0.4).toFixed(2);
      st.d.style.opacity = seg(lt, 0.3, 0.6).toFixed(2);
      ctx.dim = 0.7; ctx.stageBlur = 8;
    },
  };

  // 19. end card
  const LOGO = `<svg width="150" height="150" viewBox="0 0 150 150"><defs><linearGradient id="lg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#c7a6ff"/><stop offset=".5" stop-color="#8A4FD3"/><stop offset="1" stop-color="#326CE5"/></linearGradient><linearGradient id="lm" x1="0" y1="1" x2="0" y2="0"><stop offset="0" stop-color="#1fae6e"/><stop offset="1" stop-color="#9dffd2"/></linearGradient></defs>
    <rect x="6" y="6" width="138" height="138" rx="34" fill="none" stroke="url(#lg)" stroke-width="10"/>
    <rect class="lb" x="38" y="66" width="18" height="52" rx="5" fill="url(#lm)"/><rect class="lb" x="66" y="46" width="18" height="72" rx="5" fill="url(#lm)"/><rect class="lb" x="94" y="80" width="18" height="38" rx="5" fill="url(#lm)"/>
    <line class="ll" x1="30" x2="120" y1="38" y2="38" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-dasharray="10 8"/></svg>`;
  S.end = {
    cam: () => ({ from: { fx: 0, fy: 0, z: -900, rx: 10, ry: -24, rz: 0 }, to: { fx: 0, fy: 0, z: -800, rx: 8, ry: -20, rz: 0 } }),
    plan: () => ({ sfx: [{ t: 0, type: 'impactBig' }, { t: b(2), type: 'blip', v: 0.9 }, { t: b(3), type: 'blip', v: 1 }] }),
    build(ctx) {
      const tb = S.toml.build({ ...ctx, kin: document.createElement('div') });
      editorRender(tb.ed, tb.lines, tb.lines.map(() => -1), 1);
      ctx.kin.innerHTML = `<div class="endwrap"><div class="logo"><div class="mk">${LOGO}</div><div class="word grad">rightsizer</div></div>
        <div class="tag">Right-size AI workloads before they run.</div>
        <div class="pills"><div class="pill"><span class="ps">$ </span>pip install rightsizer</div><div class="pill">github.com/unionai-oss/rightsizer</div></div>
        <div class="fine">the RightSize decision model · on its own, or inside rightsizer · design preview</div></div>`;
      return { mk: ctx.kin.querySelector('.mk'), word: ctx.kin.querySelector('.word'), tag: ctx.kin.querySelector('.tag'), pills: ctx.kin.querySelector('.pills'), fine: ctx.kin.querySelector('.fine'), lb: [...ctx.kin.querySelectorAll('.lb')], ll: ctx.kin.querySelector('.ll') };
    },
    update(st, ctx) {
      const lt = ctx.lt;
      const e = eOutExpo(seg(lt, 0, 0.6));
      st.word.style.opacity = e.toFixed(3);
      st.word.style.filter = `blur(${(18 * (1 - e)).toFixed(1)}px)`;
      st.word.style.letterSpacing = `${(-0.05 + 0.12 * (1 - e)).toFixed(3)}em`;
      const sweep = seg(lt, 0.3, 1.3);
      st.word.style.backgroundImage = `linear-gradient(100deg, rgba(255,255,255,0) ${(sweep * 140 - 30).toFixed(1)}%, rgba(255,255,255,.95) ${(sweep * 140 - 15).toFixed(1)}%, rgba(255,255,255,0) ${(sweep * 140).toFixed(1)}%), linear-gradient(90deg, #c7a6ff 0%, #8A4FD3 40%, #326CE5 100%)`;
      const m = eOutBack(seg(lt, 0.05, 0.5));
      st.mk.style.transform = `scale(${(0.6 + 0.4 * m).toFixed(3)}) rotate(${(-40 * (1 - m)).toFixed(1)}deg)`;
      st.mk.style.opacity = clamp(m * 1.5).toFixed(3);
      st.lb.forEach((r, i) => { const g = eOutBack(seg(lt, 0.25 + i * 0.12, 0.6 + i * 0.12)); r.style.transform = `scaleY(${g.toFixed(3)})`; r.style.transformOrigin = '50% 118px'; });
      st.ll.style.opacity = seg(lt, 0.7, 0.9).toFixed(2);
      [[st.tag, b(1.5)], [st.pills, b(2)], [st.fine, b(3)]].forEach(([el, t]) => {
        const k = eOutExpo(seg(lt, t, t + 0.4));
        el.style.opacity = k.toFixed(3);
        el.style.transform = `translateY(${(30 * (1 - k)).toFixed(1)}px)`;
      });
      ctx.dim = 0.82; ctx.stageBlur = 10;
      ctx.fadeOut = seg(lt, ctx.dur - 0.7, ctx.dur);
    },
  };

  // ======================= the RightSize Bench cut ('110') =======================
  // Pod manifest from the paper's example (figures/ex_manifest.yaml), trimmed to fit the screen.
  const JOB_YAML = `apiVersion: batch/v1
kind: Job
metadata:
  generateName: pandas-join-
spec:
  backoffLimit: 0
  template:
    spec:
      restartPolicy: Never
      containers:
        - name: main
          image: registry.internal/batch/pandas-join
          command: [python, /app/job.py]
          resources: {}  # to be decided
          volumeMounts: [{name: data, mountPath: /data}]
      volumes:
        - name: data
          emptyDir: {medium: Memory}`;
  // The same task as a Flyte task (figures/ex_flyte.py), trimmed.
  const FLYTE_TASK = `import flyte
from flyte.io import File
import pandas as pd

env = flyte.TaskEnvironment(name="pandas-join")


@env.task
async def join_orders_catalog(
        orders: File, catalog: File) -> dict:
    orders_path = await orders.download()
    catalog_path = await catalog.download()
    orders = pd.read_parquet(orders_path)
    catalog = pd.read_parquet(catalog_path)
    joined = orders.merge(catalog, on="sku")
    ...`;

  function dotsScreen(ctx, title) {
    let dots = '';
    for (let i = 0; i < 60 * 34; i++) dots += `<i style="left:${40 + (i % 60) * 26.5}px;top:${80 + Math.floor(i / 60) * 26}px"></i>`;
    ctx.screen.innerHTML = `<div class="win"><div class="titlebar"><span class="dot"></span><span class="dot"></span><span class="dot"></span><span class="ttl">${title}</span></div></div><div class="dots">${dots}</div>
      <style>.dots i{position:absolute;width:12px;height:12px;border-radius:3px;background:#8A4FD3;opacity:.15}</style>`;
    return [...ctx.screen.querySelectorAll('.dots i')];
  }
  function dotsUpdate(dots, f) {
    dots.forEach((d, i) => { d.style.opacity = rnd(i * 3.1) < f * 1.05 ? (0.35 + 0.5 * rnd(i)).toFixed(2) : '0.12'; d.style.background = rnd(i * 7.7) < 0.3 ? '#326CE5' : '#8A4FD3'; });
  }
  function fadeUp(el, lt, t, dy = 30) {
    const k = eOutExpo(seg(lt, t, t + 0.4));
    el.style.opacity = k.toFixed(3);
    el.style.transform = `translateY(${(dy * (1 - k)).toFixed(1)}px)`;
    return k;
  }

  // brand card (title and end card of the bench cut): same motion as S.end
  function brandBuild(ctx, o) {
    ctx.kin.innerHTML = `<div class="endwrap"><div class="logo"><div class="mk">${LOGO}</div><div class="word grad" style="font-size:${o.size || 150}px">${o.word}</div></div>
      <div class="tag">${o.tag}</div>${o.extra || ''}${o.fine ? `<div class="fine">${o.fine}</div>` : ''}</div>`;
    const q = (sel) => ctx.kin.querySelector(sel);
    return { mk: q('.mk'), word: q('.word'), tag: q('.tag'), extra: q('.epills'), fine: q('.fine'), lb: [...ctx.kin.querySelectorAll('.lb')], ll: q('.ll') };
  }
  function brandUpdate(st, lt, times) {
    const e = eOutExpo(seg(lt, 0, 0.6));
    st.word.style.opacity = e.toFixed(3);
    st.word.style.filter = `blur(${(18 * (1 - e)).toFixed(1)}px)`;
    st.word.style.letterSpacing = `${(-0.05 + 0.12 * (1 - e)).toFixed(3)}em`;
    const sweep = seg(lt, 0.3, 1.3);
    st.word.style.backgroundImage = `linear-gradient(100deg, rgba(255,255,255,0) ${(sweep * 140 - 30).toFixed(1)}%, rgba(255,255,255,.95) ${(sweep * 140 - 15).toFixed(1)}%, rgba(255,255,255,0) ${(sweep * 140).toFixed(1)}%), linear-gradient(90deg, #c7a6ff 0%, #8A4FD3 40%, #326CE5 100%)`;
    const m = eOutBack(seg(lt, 0.05, 0.5));
    st.mk.style.transform = `scale(${(0.6 + 0.4 * m).toFixed(3)}) rotate(${(-40 * (1 - m)).toFixed(1)}deg)`;
    st.mk.style.opacity = clamp(m * 1.5).toFixed(3);
    st.lb.forEach((r, i) => { const g = eOutBack(seg(lt, 0.25 + i * 0.12, 0.6 + i * 0.12)); r.style.transform = `scaleY(${g.toFixed(3)})`; r.style.transformOrigin = '50% 118px'; });
    st.ll.style.opacity = seg(lt, 0.7, 0.9).toFixed(2);
    [[st.tag, times.tag], [st.extra, times.extra], [st.fine, times.fine]].forEach(([el, t]) => { if (el) fadeUp(el, lt, t); });
  }

  // asks: the manifest's empty resources block
  S.asks = {
    cam: () => ({ from: { fx: -330, fy: 90, z: 240, rx: 3, ry: 15, rz: -1 }, to: { fx: -260, fy: 110, z: 290, rx: 2, ry: 10, rz: 0 } }),
    plan: () => ({ sfx: [{ t: 0.05, type: 'line' }, { t: b(1.5), type: 'hit' }, { t: b(2.5), type: 'blip', v: 0.5 }, { t: b(4), type: 'hit' }, { t: b(4), type: 'whooshUp' }] }),
    build(ctx) {
      const ed = editorWin(ctx.screen, ['job.yaml'], 26);
      return {
        ed, L: codeLines(JOB_YAML, 'yaml'),
        k: kinBuild(ctx.kin, [
          { text: 'Every pod asks for resources', at: b(1.5), size: 104, top: 250, stagger: 0.07 },
          { text: 'memory · CPU · GPU', at: b(2.5), size: 46, top: 400, weight: 600, color: '#ffcf6e', stagger: 0.05, font: 'var(--mono)' },
          { text: 'before it runs.', at: b(4), size: 150, top: 500, cls: 'grad', stagger: 0.09 },
        ]),
      };
    },
    update(st, ctx) {
      const lt = ctx.lt;
      editorRender(st.ed, st.L, st.L.map((_, i) => 0.02 + i * 0.03), lt, lt > 0.3 ? { 14: 'hl' } : {});
      kinUpdate(st.k, lt);
      const d = seg(lt, b(1.3), b(1.55));
      ctx.dim = 0.6 * d; ctx.stageBlur = 5 * d;
    },
  };

  // benchTitle
  S.benchTitle = {
    cam: () => ({ from: { fx: 0, fy: 0, z: -700, rx: 8, ry: 20, rz: 0 }, to: { fx: 0, fy: 0, z: -600, rx: 6, ry: 15, rz: 0 } }),
    plan: () => ({ sfx: [{ t: 0, type: 'impactBig' }, { t: b(2), type: 'blip', v: 0.7 }, { t: b(4.5), type: 'blip', v: 0.9 }] }),
    build(ctx) {
      const dots = dotsScreen(ctx, 'RightSize Bench');
      const st = brandBuild(ctx, { word: 'RightSize Bench', size: 150, tag: 'Learning Kubernetes resource requests from code', fine: '<span style="font-size:32px;color:#c3bcdc">a benchmark, and the models trained on it</span>' });
      st.dots = dots;
      return st;
    },
    update(st, ctx) {
      brandUpdate(st, ctx.lt, { tag: b(2), fine: b(4.5) });
      dotsUpdate(st.dots, seg(ctx.lt, 0, ctx.dur));
      ctx.dim = 0.8; ctx.stageBlur = 9;
    },
  };

  // families: k8s-2's 33 generated families (paper, tab:vocab) and k8s-3's 33 new ones (by mechanism, sec:res-k8s3)
  const FAM2 = [
    ...['csv_chunked', 'jsonl_records', 'numpy_linalg', 'pandas_groupby', 'pandas_join', 'polars_pipeline', 'python_grouping', 'sklearn_fit', 'tfidf_text', 'torch_train', 'duckdb_sql', 'image_batch'].map((n) => ['m', n]),
    ...['io_bound', 'mixed_phases', 'numpy_blas', 'pandas_serial', 'polars_groupby', 'process_pool', 'python_threadpool', 'sklearn_ensemble', 'torch_cpu', 'duckdb_sql', 'pyarrow_csv'].map((n) => ['c', n]),
    ...['blocked_gemm', 'cnn_train', 'encoder_infer', 'gpt_train', 'lm_finetune', 'loader_bound', 'mlp_tabular', 'knn_search', 'llm_generate', 'recsys_train'].map((n) => ['g', n]),
  ];
  const FAM3 = ['growing agent context', 'tool fan-out', 'sandboxed subprocesses', 'agent memory store', 'evaluation harness', 'local inference', 'synthetic-data pipeline',
    'replay buffer', 'PPO rollouts', 'MCTS self-play', 'evolution strategies', 'XGBoost histograms', 'LightGBM histograms', 'malloc arenas', 'fork copy-on-write',
    'BLAS oversubscription', 'one-hot expansion', 'record linkage', 'MinHash dedup', 'XML parsing', 'partitioned writes', 'sequence alignment', 'k-mer counting',
    'hash pipelines', 'per-series fits', 'Monte Carlo risk', 'k-d tree pair counts', 'GRPO on a small LM', 'league self-play', 'allocator fragmentation',
    'diffusion inference', 'GNN neighbour sampling', 'XGBoost on CUDA'];
  S.families = {
    cam: () => ({ from: { fx: -260, fy: -290, z: 170, rx: 5, ry: 11, rz: 0 }, to: { fx: -60, fy: 170, z: 150, rx: 2, ry: 6, rz: 0 } }),
    T: { g2: b(1), h3: b(7), g3: b(7.5) },
    plan() {
      const T = this.T, sfx = [{ t: 0.05, type: 'blip', v: 0.3 }];
      for (let i = 0; i < 33; i += 3) sfx.push({ t: T.g2 + i * 0.035, type: 'tick', v: 0.3 + i / 66 });
      sfx.push({ t: T.h3, type: 'slam' });
      for (let i = 0; i < 33; i += 3) sfx.push({ t: T.g3 + i * 0.035, type: 'tick', v: 0.5 + i / 66 });
      return { sfx };
    },
    build(ctx) {
      ctx.screen.innerHTML = `<div class="win"><div class="titlebar"><span class="dot"></span><span class="dot"></span><span class="dot"></span><span class="ttl">RightSize Bench · task families</span></div></div>
        <div class="hd2" style="top:84px">33 families of generated Python tasks</div>
        <div class="hd3" style="top:150px">k8s-2 · from dataframes and SQL to PyTorch training and sharded language models</div>
        <div class="legend" style="top:96px"><span><i style="background:#8A4FD3"></i>memory</span><span><i style="background:#326CE5"></i>CPU</span><span><i style="background:#ffb547"></i>GPU</span></div>
        <div class="fam f2" style="top:208px">${FAM2.map(([c, n]) => `<span class="${c}">${n}</span>`).join('')}</div>
        <div class="hd2 h3b" style="top:520px">+ 33 new families <span style="color:#3ddc97">· k8s-3</span></div>
        <div class="hd3 h3c" style="top:586px">agentic workflows · reinforcement learning · data and systems code</div>
        <div class="fam f3" style="top:640px">${FAM3.map((n) => `<span class="n">${n}</span>`).join('')}</div>`;
      const q = (s) => ctx.screen.querySelector(s);
      return { c2: [...q('.f2').children], c3: [...q('.f3').children], h3b: q('.h3b'), h3c: q('.h3c') };
    },
    update(st, ctx) {
      const lt = ctx.lt, T = this.T;
      const pop = (el, t) => { const e = eOutBack(seg(lt, t, t + 0.3)); el.style.opacity = clamp(e * 1.4).toFixed(3); el.style.transform = `scale(${(0.7 + 0.3 * e).toFixed(3)})`; };
      st.c2.forEach((el, i) => pop(el, T.g2 + i * 0.035));
      st.c3.forEach((el, i) => pop(el, T.g3 + i * 0.035));
      fadeUp(st.h3b, lt, T.h3); fadeUp(st.h3c, lt, T.h3 + 0.15);
    },
  };

  // twins: the same run as a raw Job and as a Flyte task
  S.twins = {
    cam: () => ({ from: { fx: -420, fy: 20, z: 170, rx: 4, ry: 14, rz: 0 }, to: { fx: 380, fy: 30, z: 160, rx: 2, ry: -12, rz: 0 } }),
    T: { r: b(2), hl: b(4.5) },
    plan() { return { sfx: [{ t: 0.05, type: 'line' }, { t: this.T.r, type: 'whooshUp' }, { t: this.T.r, type: 'blip', v: 0.6 }, { t: this.T.hl, type: 'blip', v: 0.9 }] }; },
    build(ctx) {
      ctx.screen.innerHTML = `<div class="win"><div class="titlebar"><span class="dot"></span><span class="dot"></span><span class="dot"></span><span class="ttl">RightSize Bench · one run, two pods</span></div></div>
        <div class="hd2" style="top:76px">Every run, two ways</div>
        <div class="hd3" style="top:140px">the same task code, as a raw Kubernetes Job and as a Flyte task</div>
        <div class="pane pl" style="left:44px;width:766px"><div class="ph" style="color:#6ea8ff">KUBERNETES JOB <small>job.yaml + job.py</small></div><div class="pc"></div></div>
        <div class="pane pr2" style="left:838px;width:766px"><div class="ph" style="color:#c39bff">FLYTE TASK <small>task.py</small></div><div class="pc"></div></div>
        <div class="hd3 ft" style="top:930px;color:#a7a1c2">32,082 measured runs · each as a Job (one of four input stagings) and as a Flyte task · 64,164 pods</div>`;
      const q = (s) => ctx.screen.querySelector(s);
      return { pl: q('.pl .pc'), pr: q('.pr2 .pc'), paneR: q('.pr2'), ft: q('.ft'), Ly: codeLines(JOB_YAML, 'yaml'), Lf: codeLines(FLYTE_TASK, 'py') };
    },
    update(st, ctx) {
      const lt = ctx.lt, T = this.T, on = lt >= T.hl;
      const render = (el, L, t0, hl) => {
        el.innerHTML = L.map((ln, i) => {
          const e = eOutC(seg(lt, t0 + i * 0.03, t0 + i * 0.03 + 0.12));
          return `<span class="ln ${hl[i + 1] || ''}" style="opacity:${e.toFixed(3)}">${renderHL(ln.text, ln.cls) || ' '}</span>`;
        }).join('');
      };
      render(st.pl, st.Ly, 0.05, on ? { 14: 'hl', 18: 'hl' } : {});
      render(st.pr, st.Lf, T.r, on ? { 8: 'hl', 11: 'hl', 12: 'hl' } : {});
      st.paneR.style.opacity = seg(lt, T.r - 0.1, T.r + 0.15).toFixed(3);
      fadeUp(st.ft, lt, b(1), 16);
    },
  };

  // measure: runs counter (32,082 -> 41,877) and the real-pod checks
  S.measure = {
    cam: () => ({ from: { fx: 0, fy: 0, z: -420, rx: 6, ry: 18, rz: -2 }, to: { fx: 0, fy: 0, z: -330, rx: 4, ry: 10, rz: 0 } }),
    T: { a: 0.05, plus: b(3), b2: b(5) },
    plan() {
      const T = this.T, sfx = [{ t: T.a, type: 'hit' }];
      for (let k = 0; k < 12; k++) sfx.push({ t: T.a + k * 0.07, type: 'tick', v: 0.4 + k / 24 });
      sfx.push({ t: T.plus, type: 'slam' });
      for (let k = 0; k < 8; k++) sfx.push({ t: T.plus + 0.2 + k * 0.06, type: 'tick', v: 0.6 + k / 20 });
      sfx.push({ t: T.b2, type: 'slam' });
      return { sfx };
    },
    build(ctx) {
      const dots = dotsScreen(ctx, 'RightSize Bench · measured runs');
      ctx.kin.innerHTML = `<div class="stat sa" style="left:150px;top:290px"><div class="n grad">0</div><div class="l">measured runs</div>
          <div style="margin-top:22px;font:500 30px/1.55 var(--mono);color:#cfc9e6">32,082 · k8s-2, 33 families<br><span class="pl" style="color:#3ddc97">+ 9,795 · k8s-3, 33 new families</span></div></div>
        <div class="stat sb" style="left:1040px;top:290px"><div class="n grad-mint">~1,800</div><div class="l">real pods checked the labels and the simulator</div></div>
        ${ctx.p.trained ? '<div class="ft" style="position:absolute;left:0;right:0;top:900px;text-align:center;font:700 38px var(--sans);color:#f1ecff;letter-spacing:-.005em">Trained and measured on Kubernetes Jobs and Flyte tasks.</div>'
          : '<div class="ft" style="position:absolute;left:0;right:0;top:930px;text-align:center;font:500 26px var(--sans);color:#8f8aa8;letter-spacing:.04em">measured on Amazon EKS · peak memory, CPU and GPU memory of every run</div>'}`;
      const q = (s) => ctx.kin.querySelector(s);
      return { dots, a: q('.sa'), n: q('.sa .n'), pl: q('.sa .pl'), b2: q('.sb'), ft: q('.ft') };
    },
    update(st, ctx) {
      const lt = ctx.lt, T = this.T;
      const e = fadeUp(st.a, lt, T.a, 50);
      st.a.style.filter = e < 1 ? `blur(${(12 * (1 - e)).toFixed(1)}px)` : 'none';
      const v = lt < T.plus + 0.2 ? 32082 * eOutC(seg(lt, T.a, T.a + 0.9)) : 32082 + 9795 * eOutC(seg(lt, T.plus + 0.2, T.plus + 0.75));
      st.n.textContent = Math.round(v).toLocaleString('en-US');
      const p = eOutBack(seg(lt, T.plus, T.plus + 0.3));
      st.pl.style.opacity = clamp(p * 1.4).toFixed(3);
      const k = fadeUp(st.b2, lt, T.b2, 50);
      st.b2.style.filter = k < 1 ? `blur(${(12 * (1 - k)).toFixed(1)}px)` : 'none';
      fadeUp(st.ft, lt, b(1.5), 16);
      dotsUpdate(st.dots, seg(lt, 0, ctx.dur));
      ctx.dim = 0.5; ctx.stageBlur = 3;
    },
  };

  // score: how the benchmark prices a request (illustrative run and requests; see README "Content notes")
  const SC_W = 780, SC_H = 540;
  const scY = (mi) => SC_H - (Math.log2(mi / 256) / 6) * SC_H; // 256Mi .. 16Gi, log scale
  const scMem = (u) => 280 + 400 * Math.exp(-Math.pow((u - 0.68) / 0.22, 2)) + 18 * Math.sin(u * 37) * (0.4 + rnd(Math.floor(u * 80)));
  const SC_OOM_U = 0.518; // where the trace first reaches 512Mi
  S.score = {
    cam: () => ({ from: { fx: -250, fy: -40, z: 150, rx: 4, ry: 12, rz: 0 }, to: { fx: 150, fy: 30, z: 150, rx: 2, ry: -8, rz: 0 } }),
    T: { a: b(2.5), x: b(3), bb: b(5.5), c: b(8.5), f: b(10.5) },
    plan() {
      const T = this.T;
      return { sfx: [{ t: 0.05, type: 'blip', v: 0.2 }, { t: b(0.3), type: 'sweep', d: b(1.7) }, { t: T.a, type: 'line' }, { t: T.x, type: 'glitch' }, { t: T.x, type: 'hit' },
        { t: T.bb, type: 'whooshUp' }, { t: T.bb, type: 'blip', v: 0.4 }, { t: T.c, type: 'chime' }, { t: T.f, type: 'slam' }] };
    },
    build(ctx) {
      const pts = [];
      for (let i = 0; i <= 100; i++) { const u = i / 100; pts.push([u * SC_W, scY(scMem(u))]); }
      const poly = pts.map((q) => q.map((x) => x.toFixed(1)).join(',')).join(' ');
      const grid = [[256, '256Mi'], [512, '512Mi'], [1024, '1Gi'], [2048, '2Gi'], [4096, '4Gi'], [8192, '8Gi'], [16384, '16Gi']].map(([m, l]) => `<line x1="0" x2="${SC_W}" y1="${scY(m)}" y2="${scY(m)}" stroke="rgba(255,255,255,.07)"/><text x="-16" y="${scY(m) + 7}" text-anchor="end" font-size="20" fill="#6d6888" style="font-family:var(--mono)">${l}</text>`).join('');
      const ol = 'paint-order:stroke;stroke:#0b0916;stroke-width:8px;stroke-linejoin:round;font-family:var(--mono)';
      const xo = SC_OOM_U * SC_W, yo = scY(512), usd = !!ctx.p.usd;
      ctx.screen.innerHTML = `<div class="win"><div class="titlebar"><span class="dot"></span><span class="dot"></span><span class="dot"></span><span class="ttl">RightSize Bench · scoring one pod</span></div></div>
        <div class="hd2" style="top:76px">How a request is scored</div>
        <div class="hd3" style="top:140px">replayed against the measured run: failed attempts and throttling priced in</div>
        <svg width="1000" height="760" style="position:absolute;left:0;top:200px;overflow:visible">
          <defs><pattern id="schatch" width="14" height="14" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="14" stroke="rgba(180,140,255,.28)" stroke-width="4"/></pattern>
          <clipPath id="scclip"><rect id="scclipr" x="-10" y="-40" width="0" height="${SC_H + 80}"/></clipPath></defs>
          <g transform="translate(140,40)">${grid}
            <text x="${SC_W}" y="${SC_H + 40}" text-anchor="end" font-size="20" fill="#6d6888" style="font-family:var(--mono)">time →</text>
            <g id="scB" opacity="0"><polygon points="0,${scY(8192)} ${SC_W},${scY(8192)} ${pts.slice().reverse().map((q) => q.map((x) => x.toFixed(1)).join(',')).join(' ')}" fill="url(#schatch)"/>
              <line x1="0" x2="${SC_W}" y1="${scY(8192)}" y2="${scY(8192)}" stroke="#b48cff" stroke-width="4" stroke-dasharray="16 10"/>
              <text x="${SC_W - 6}" y="${scY(8192) - 14}" text-anchor="end" font-size="24" font-weight="700" fill="#c9adff" style="${ol}">8Gi · paid for, never used</text></g>
            <g clip-path="url(#scclip)"><polyline points="${poly}" fill="none" stroke="#e6e3f2" stroke-width="4" style="filter:drop-shadow(0 0 6px rgba(230,227,242,.6))"/></g>
            <text id="scml" x="${0.2 * SC_W}" y="${scY(400)}" text-anchor="start" font-size="20" fill="#e6e3f2" style="${ol}" opacity="0">measured memory</text>
            <g id="scA" opacity="0"><line x1="0" x2="${SC_W}" y1="${yo}" y2="${yo}" stroke="#ff4d5e" stroke-width="4" stroke-dasharray="16 10"/>
              <text x="8" y="${yo + 30}" font-size="24" font-weight="700" fill="#ff8a95" style="${ol}">512Mi</text></g>
            <g id="scX" opacity="0"><circle cx="${xo}" cy="${yo}" r="20" fill="#2a0a12" stroke="#ff4d5e" stroke-width="4" style="filter:drop-shadow(0 0 10px #ff4d5e)"/>
              <path d="M${xo - 8},${yo - 8} L${xo + 8},${yo + 8} M${xo + 8},${yo - 8} L${xo - 8},${yo + 8}" stroke="#ff4d5e" stroke-width="4" stroke-linecap="round"/>
              <text x="${xo + 10}" y="${yo + 72}" text-anchor="middle" font-size="23" font-weight="700" fill="#ff8a95" style="${ol}">OOMKilled → retried at 1Gi</text></g>
            <g id="scC" opacity="0"><line x1="0" x2="${SC_W}" y1="${scY(768)}" y2="${scY(768)}" stroke="#3ddc97" stroke-width="5" style="filter:drop-shadow(0 0 8px #3ddc97)"/>
              <text x="${SC_W - 6}" y="${scY(768) - 16}" text-anchor="end" font-size="24" font-weight="700" fill="#3ddc97" style="${ol}">768Mi</text></g>
          </g></svg>
        <div style="position:absolute;left:1010px;top:214px;font:700 18px var(--sans);letter-spacing:.24em;color:#8f8aa8">SIMULATED COST${usd ? ' · PER 1,000 RUNS' : ''}</div>
        <div class="costrow cA" style="top:260px"><div class="nm" style="color:#ff8a95">512Mi</div>${usd ? '<div class="usd" style="color:#ff8a95">$124<span class="rg"> · regret 153%</span></div>' : ''}<div class="ds">OOMKilled at the peak · retried at 1Gi · retry delay</div><div class="bar"></div></div>
        <div class="costrow cB" style="top:405px"><div class="nm" style="color:#c9adff">8Gi</div>${usd ? '<div class="usd" style="color:#c9adff">$98<span class="rg"> · regret 100%</span></div>' : ''}<div class="ds">fits, but pays for memory it never uses</div><div class="bar"></div></div>
        <div class="costrow cC" style="top:550px"><div class="nm" style="color:#3ddc97">768Mi</div>${usd ? '<div class="usd" style="color:#3ddc97">$49<span class="rg"> · regret 0%</span></div>' : ''}<div class="ds">the cheapest request that would have run it</div><div class="bar"></div></div>
        <div class="formula"><div class="f">regret = cost ÷ <b>cheapest</b> − 1</div><div class="s">averaged over pods · 0% means the cheapest request</div></div>
        ${usd ? '<div class="scfoot">illustrative run · one-hour runs priced as a share of an m6i.xlarge at on-demand $0.192/h · failed attempt and retry delay included · not a cloud bill</div>' : ''}`;
      const q = (s) => ctx.screen.querySelector(s);
      const U = 190; // px per unit of cost (illustrative proportions: see README)
      const segs = {
        cA: [[usd ? 0.53 : 0.6, 'rgba(255,77,94,.9)'], [1.0, '#8A4FD3'], [1.0, 'repeating-linear-gradient(45deg, rgba(180,140,255,.55) 0 6px, rgba(180,140,255,.12) 6px 12px)']],
        cB: [[2.0, 'linear-gradient(90deg,#5a2fb0,#a77bff)']],
        cC: [[1.0, 'linear-gradient(90deg,#1fae6e,#8ff7c7)']],
      };
      const rows = {};
      for (const [k, sg] of Object.entries(segs)) {
        const bar = q(`.${k} .bar`);
        rows[k] = { el: q(`.${k}`), parts: sg.map(([w, c]) => { const d = document.createElement('div'); d.style.background = c; d.dataset.w = w * U; bar.appendChild(d); return d; }) };
      }
      return { clip: q('#scclipr'), ml: q('#scml'), A: q('#scA'), X: q('#scX'), B: q('#scB'), C: q('#scC'), rows, f: q('.formula'), rg: [...ctx.screen.querySelectorAll('.rg')], usd: [...ctx.screen.querySelectorAll('.usd')], foot: q('.scfoot') };
    },
    update(st, ctx) {
      const lt = ctx.lt, T = this.T;
      st.clip.setAttribute('width', (SC_W * eInOutC(seg(lt, b(0.3), b(2))) + 10).toFixed(1));
      st.ml.setAttribute('opacity', seg(lt, b(1.6), b(2)).toFixed(2));
      st.A.setAttribute('opacity', seg(lt, T.a, T.a + 0.2).toFixed(2));
      const xe = eOutBack(seg(lt, T.x, T.x + 0.3));
      st.X.setAttribute('opacity', clamp(xe * 1.5).toFixed(2));
      st.B.setAttribute('opacity', seg(lt, T.bb, T.bb + 0.3).toFixed(2));
      st.C.setAttribute('opacity', seg(lt, T.c, T.c + 0.2).toFixed(2));
      [['cA', T.x], ['cB', T.bb], ['cC', T.c]].forEach(([k, t]) => {
        const r = st.rows[k];
        fadeUp(r.el, lt, t - 0.1, 20);
        const e = eOutExpo(seg(lt, t + 0.1, t + 0.8));
        r.parts.forEach((d) => (d.style.width = (d.dataset.w * e).toFixed(1) + 'px'));
      });
      const fe = eOutBack(seg(lt, T.f, T.f + 0.35));
      st.f.style.opacity = clamp(fe * 1.4).toFixed(3);
      st.f.style.transform = `scale(${(0.85 + 0.15 * fe).toFixed(3)})`;
      [T.x, T.bb, T.c].forEach((t, i) => { if (st.usd[i]) st.usd[i].style.opacity = seg(lt, t + 0.5, t + 0.8).toFixed(2); });
      st.rg.forEach((el, i) => (el.style.opacity = seg(lt, T.f + 0.4 + i * 0.12, T.f + 0.6 + i * 0.12).toFixed(2)));
      if (st.foot) st.foot.style.opacity = seg(lt, b(1), b(2)).toFixed(2);
      if (lt >= T.x && lt < T.x + 0.08) ctx.shake = 8;
    },
  };

  // k8s3: training on more families (abstract; sec:res-k8s3)
  const DELTAS = [
    { nm: 'Quantile trees', ds: 'read out by expected cost', v: 28 },
    { nm: '1.7B decision model', ds: 'read out by expected cost · same row budget: more families, not more rows', v: 11 },
  ];
  S.k8s3 = {
    cam: () => ({ from: { fx: 0, fy: -20, z: 110, rx: 4, ry: -9, rz: 0 }, to: { fx: 0, fy: 20, z: 170, rx: 2, ry: -4.5, rz: 0 } }),
    rowAt: (i) => b(2 + 3 * i),
    plan() {
      const sfx = [{ t: 0.05, type: 'blip', v: 0.2 }];
      DELTAS.forEach((_, i) => { const t = this.rowAt(i); sfx.push({ t, type: i ? 'slam' : 'whooshUp' }); for (let k = 0; k < 8; k++) sfx.push({ t: t + k * 0.05, type: 'tick', v: 0.6 - k / 20 }); });
      return { sfx };
    },
    build(ctx) {
      ctx.screen.innerHTML = `<div class="res"><h2>Train on 33 more families</h2><h3>regret on new families held out from training: trained with them (k8s-3) vs without (k8s-2)</h3>
        ${DELTAS.map((d, i) => `<div class="delta" style="top:${300 + i * 230}px"><div class="nm">${d.nm}</div><div class="ds">${d.ds}</div><div class="v"><span class="num">−0</span><small>points</small></div></div>`).join('')}
        <div class="foot">pre-registered three-fold test · every new family scored by models that never saw it · agentic, RL, data and systems code</div></div>`;
      return { rows: [...ctx.screen.querySelectorAll('.delta')], foot: ctx.screen.querySelector('.foot') };
    },
    update(st, ctx) {
      const lt = ctx.lt;
      st.rows.forEach((el, i) => {
        const t = this.rowAt(i);
        el.style.opacity = seg(lt, t - 0.25, t).toFixed(2);
        const e = eOutExpo(seg(lt, t, t + 0.6));
        el.querySelector('.num').textContent = '−' + Math.round(DELTAS[i].v * e);
      });
      st.foot.style.opacity = seg(lt, b(1), b(2)).toFixed(2);
    },
  };

  // iface: rightsizer as the interface (spec commands only)
  S.iface = {
    cam: () => ({ from: { fx: -260, fy: -170, z: 230, rx: 4, ry: 12, rz: 0 }, to: { fx: -170, fy: -120, z: 260, rx: 3, ry: 8, rz: 0 } }),
    items() {
      const items = [
        { cmd: 'pip install rightsizer', at: 0.1, cps: 28, enter: b(2) },
        { out: 'Successfully installed rightsizer-0.1.0 rightsizer-runtime-0.1.0', at: b(2.3), cls: 'o-ok', sfx: 'line' },
        { cmd: 'rsz apply job.yaml --diff', at: b(3), cps: 26, enter: b(5) },
      ];
      const L = [
        ['--- job.yaml', 'o-dim'], ['+++ job.yaml', 'o-dim'], ['@@ spec.template.spec.containers[main] @@', 'o-blue'],
        ['-          resources: {}  # to be decided', 'o-del'],
        ['+          resources:', 'o-add'],
        ['+            requests: {cpu: "1", memory: 768Mi}', 'o-add'],
        ['+            limits: {memory: 768Mi}', 'o-add'],
      ];
      L.forEach(([t, c], i) => items.push({ out: t, cls: c, at: b(5) + 0.06 + i * BEAT / 4, sfx: i >= 3 ? 'line' : false }));
      items.push({ out: 'decision 3c91d07 · estimator: decision · mode: enforce', cls: 'o-mute', at: b(7.2), sfx: false });
      return items;
    },
    plan() { const sfx = termPlan(this.items()); sfx.push({ t: b(0.5), type: 'hit' }); return { sfx }; },
    build(ctx) {
      const st = { term: termWin(ctx.screen, 'zsh — ~/pipelines', 27), items: this.items() };
      termPlan(st.items);
      const band = document.createElement('div');
      band.className = 'lower';
      band.style.height = '380px';
      band.innerHTML = '<div class="band"></div>';
      ctx.kin.appendChild(band);
      st.band = band;
      st.k = kinBuild(ctx.kin, [
        { text: 'Use it through rightsizer.', at: b(0.5), size: 96, top: 800, cls: '', stagger: 0.07 },
        { text: 'CLI · Kubernetes manifests · Flyte · design preview', at: b(1.5), size: 32, top: 922, weight: 600, color: '#cfc6ee', stagger: 0.02, font: 'var(--mono)' },
      ]);
      return st;
    },
    update(st, ctx) {
      st.term.innerHTML = termRender(st.items, ctx.lt);
      st.band.style.opacity = seg(ctx.lt, 0.2, 0.6).toFixed(2);
      kinUpdate(st.k, ctx.lt);
    },
  };

  // benchEnd: the end card
  S.benchEnd = {
    cam: () => ({ from: { fx: 0, fy: 0, z: -900, rx: 10, ry: -24, rz: 0 }, to: { fx: 0, fy: 0, z: -800, rx: 8, ry: -20, rz: 0 } }),
    plan: () => ({ sfx: [{ t: 0, type: 'impactBig' }, { t: b(1.5), type: 'blip', v: 0.7 }, { t: b(3), type: 'blip', v: 0.9 }, { t: b(5), type: 'blip', v: 1 }] }),
    build(ctx) {
      const dots = dotsScreen(ctx, 'RightSize Bench');
      const pills = `<div class="epills"><div class="epill"><small>PAPER</small><span>RightSize Bench</span></div><div class="epill"><small>DATASET</small><span>unionai/rightsize-bench</span></div><div class="epill"><small>MODELS</small><span>unionai/rightsize-trees<br>unionai/rightsize-decision-qwen3-1.7b</span></div></div>`;
      const st = brandBuild(ctx, { word: 'RightSize Bench', size: 140, tag: 'Learning Kubernetes resource requests from code', extra: pills,
        fine: 'Hugging Face Hub release staged · use them through <span style="color:#d9d2f0">rightsizer</span> (design preview)' });
      st.dots = dots;
      return st;
    },
    update(st, ctx) {
      brandUpdate(st, ctx.lt, { tag: b(1.5), extra: b(3), fine: b(5) });
      dotsUpdate(st.dots, 1);
      ctx.dim = 0.82; ctx.stageBlur = 10;
      ctx.fadeOut = seg(ctx.lt, ctx.dur - 0.9, ctx.dur);
    },
  };

  // ---------- two kinds of model (bench cut, round 12) ----------
  // Feature names are illustrative; the counts (27 + 173 + 4 + 5 = 209) are the paper's (sec. "Gradient-boosted quantile trees").
  const TREE_FEATS = [
    ['# 27 input and history features', 'c'],
    ['input_bytes            24.91 MiB', ''],
    ['visible_rows           712,510', ''],
    ['columns                5 · 14', ''],
    ['earlier_runs           1', ''],
    ['earlier_peak           668 MiB', ''],
    ['size_ratio_closest     0.43', ''],
    ['# 173 code-token features', 'c'],
    ['tok_read_parquet       1', ''],
    ['tok_merge              1', ''],
    ['tok_groupby            1', ''],
    ['tok_ProcessPoolExecutor 0', ''],
    ['# 4 CUDA + 5 pod-spec flags', 'c'],
    ['uses_cuda              0', ''],
    ['spec_kind_Job          1', ''],
    ['spec_medium_Memory     1', ''],
  ];
  // Excerpt of the paper's example prompt (paper/figures/prompt_user.txt).
  const LM_PROMPT = [
    ['### Job code (job.py)', 'h'],
    ['def join_orders_catalog(orders_path, ...):', ''],
    ['    orders = pd.read_parquet(orders_path)', ''],
    ['    joined = orders.merge(catalog, on="sku")', ''],
    ['    by_brand = joined.groupby("brand") ...', ''],
    ['### Job manifest', 'h'],
    ['          resources: {}  # to be decided', ''],
    ['          emptyDir: {medium: Memory}', ''],
    ["### This run's inputs", 'h'],
    ['orders: parquet, 15.48 MiB, 632,510 rows', ''],
    ['### Earlier runs of this job', 'h'],
    ['orders 49.05 MiB -> peak memory 668 MiB', ''],
    ['### Options', 'h'],
    ['memory: 256Mi, 384Mi, 512Mi, 768Mi, 1Gi, ...', ''],
  ];
  const lineSpan = (t, c, op) => `<span class="ln" style="opacity:${op.toFixed(3)};${c === 'c' ? 'color:#6f6a8c;font-style:italic' : c === 'h' ? 'color:#c39bff;font-weight:700' : ''}">${esc(t)}</span>`;
  S.readers = {
    cam: () => ({ from: { fx: -420, fy: -40, z: 170, rx: 4, ry: 14, rz: 0 }, to: { fx: 380, fy: 0, z: 160, rx: 2, ry: -12, rz: 0 } }),
    T: { l: 0.4, r: b(5) },
    plan() {
      const T = this.T, sfx = [{ t: 0.05, type: 'line' }, { t: T.l, type: 'blip', v: 0.3 }];
      for (let i = 0; i < TREE_FEATS.length; i += 2) sfx.push({ t: T.l + 0.2 + i * 0.09, type: 'tick', v: 0.4 + i / 40 });
      sfx.push({ t: T.r, type: 'whooshUp' }, { t: T.r, type: 'blip', v: 0.7 });
      for (let i = 0; i < LM_PROMPT.length; i += 2) sfx.push({ t: T.r + 0.2 + i * 0.09, type: 'line' });
      return { sfx };
    },
    build(ctx) {
      ctx.screen.innerHTML = `<div class="win"><div class="titlebar"><span class="dot"></span><span class="dot"></span><span class="dot"></span><span class="ttl">RightSize Bench · what the models read</span></div></div>
        <div class="hd2" style="top:76px">Two kinds of model</div>
        <div class="hd3" style="top:140px">trained on the benchmark, reading the same pod before it starts</div>
        <div class="pane pl" style="left:44px;width:766px"><div class="ph" style="color:#c39bff">QUANTILE TREES <small>gradient-boosted · 209 numeric features</small></div><div class="pc" style="font-size:20px"></div></div>
        <div class="pane pr2" style="left:838px;width:766px"><div class="ph" style="color:#6ea8ff">1.7B DECISION MODEL <small>Qwen3-1.7B · reads the code as text</small></div><div class="pc" style="font-size:20px"></div></div>`;
      const q = (s) => ctx.screen.querySelector(s);
      return { pl: q('.pl .pc'), pr: q('.pr2 .pc'), paneR: q('.pr2') };
    },
    update(st, ctx) {
      const lt = ctx.lt, T = this.T;
      st.pl.innerHTML = TREE_FEATS.map(([t, c], i) => lineSpan(t, c, eOutC(seg(lt, T.l + 0.2 + i * 0.09, T.l + 0.35 + i * 0.09)))).join('');
      st.pr.innerHTML = LM_PROMPT.map(([t, c], i) => lineSpan(t, c, eOutC(seg(lt, T.r + 0.2 + i * 0.09, T.r + 0.35 + i * 0.09)))).join('');
      st.paneR.style.opacity = (0.25 + 0.75 * seg(lt, T.r - 0.15, T.r + 0.1)).toFixed(3);
    },
  };

  // the two sources, as a strip over the distributions (dists and lock in the bench cut)
  function sourcesStrip(ctx, top) {
    const d = document.createElement('div');
    d.style.cssText = `position:absolute;left:40px;right:40px;top:${top}px;height:300px`;
    const card = (x, w, col, t, s) => `<div class="src" style="position:absolute;left:${x}px;top:0;width:${w}px;height:150px;border-radius:14px;padding:22px 26px;background:rgba(255,255,255,.04);border:1px solid ${col}"><div style="font:700 21px var(--sans);letter-spacing:.2em;color:${col}">${t}</div><div style="margin-top:12px;font:500 24px/1.4 var(--mono);color:#e6e3f2">${s}</div></div>`;
    d.innerHTML = card(0, 690, 'rgba(195,155,255,.8)', 'QUANTILE TREES', '209 numeric features<br><span style="color:#8f8aa8">19 quantiles per axis → a CDF</span>')
      + card(878, 690, 'rgba(110,168,255,.8)', '1.7B DECISION MODEL', 'the code, the spec, the history<br><span style="color:#8f8aa8">3 pointer heads · one forward pass</span>')
      + `<div class="plus" style="position:absolute;left:690px;width:188px;top:44px;text-align:center;font:800 48px var(--sans);color:#8f8aa8">or</div>`
      + `<div class="out" style="position:absolute;left:0;right:0;top:172px;text-align:center;font:600 25px var(--mono);color:#3ddc97">↓  the same calibrated P(cell) on every axis  ↓</div>`
      + `<div class="pool" style="position:absolute;left:0;right:0;top:218px;text-align:center;font:500 22px var(--mono);color:#a7a1c2">or pool them: p ∝ p_trees^w · p_LM^(1−w)</div>`;
    ctx.screen.appendChild(d);
    const q = (s) => d.querySelectorAll(s);
    return { srcs: [...q('.src')], plus: d.querySelector('.plus'), out: d.querySelector('.out'), pool: d.querySelector('.pool') };
  }
  function stripUpdate(S2, lt, t) {
    S2.srcs.forEach((el, i) => { const e = eOutBack(seg(lt, t[i], t[i] + 0.3)); el.style.opacity = clamp(e * 1.4).toFixed(3); el.style.transform = `translateY(${(30 * (1 - e)).toFixed(1)}px)`; });
    S2.plus.style.opacity = seg(lt, t[1], t[1] + 0.2).toFixed(2);
    S2.out.style.opacity = seg(lt, t[2], t[2] + 0.3).toFixed(2);
    S2.pool.style.opacity = seg(lt, t[3], t[3] + 0.3).toFixed(2);
  }
  S.dists = {
    cam: () => ({ from: { fx: -100, fy: -300, z: 200, rx: 8, ry: 10, rz: 0 }, to: { fx: 20, fy: 140, z: 110, rx: -2, ry: -6, rz: 0 } }),
    T: { a: 0.2, bb: b(1.2), out: b(2.5), g0: b(4), g1: b(8), s0: b(8.5), s1: b(12.5), pool: b(9) },
    plan() {
      const T = this.T, sfx = [{ t: T.a, type: 'blip', v: 0.4 }, { t: T.bb, type: 'blip', v: 0.7 }, { t: T.out, type: 'line' }];
      for (let k = 0; k < 17; k++) sfx.push({ t: lerp(T.g0, T.g1, k / 17), type: 'tick', v: 0.3 + k / 30 });
      sfx.push({ t: T.s0, type: 'sweep', d: T.s1 - T.s0 });
      return { sfx };
    },
    build(ctx) {
      ctx.screen.innerHTML = `<div class="win"><div class="titlebar"><span class="dot"></span><span class="dot"></span><span class="dot"></span><span class="ttl">RightSize Bench · one pod, three axes</span></div></div>`;
      const st = sourcesStrip(ctx, 84);
      st.dm = distBuild(ctx.screen, 60, 470, 560, 490, 'MEMORY', MEM, P_MEM, [0, 2, 4, 6, 10, 16], true);
      st.dc = distBuild(ctx.screen, 690, 470, 450, 490, 'CPU', CPU, P_CPU, [0, 3, 7, 11, 15], false);
      st.dg = distBuild(ctx.screen, 1210, 470, 380, 490, 'GPU', GPU, P_GPU, [0, 11, 17], false);
      return st;
    },
    update(st, ctx) {
      const lt = ctx.lt, T = this.T;
      stripUpdate(st, lt, [T.a, T.bb, T.out, T.pool]);
      const grow = lt < T.g0 ? 0 : seg(lt, T.g0, T.g1);
      [st.dm, st.dc, st.dg].forEach((D, i) => { D.d.style.opacity = eOutC(seg(lt, T.out, T.out + 0.3)).toFixed(3); distUpdate(D, lt, grow, -1, i === 0 ? seg(lt, T.s0, T.s1) : 0, i * 7 + 1); D.pick.textContent = ''; });
    },
  };

  // ======================= round 13: rightsizer beyond Jobs and Flyte (design preview) =======================
  // Every command, API and field name below is quoted from the rightsizer spec (docs/spec/*.md);
  // process/13-platforms-and-dollars.md maps each to its doc and line.
  const PLAT = [
    // [wordmark, category, state] state: m = trained and measured, p = design preview, x = planned (M7)
    ['Kubernetes', 'CLUSTER SCHEDULER', 'm'], ['Slurm', 'CLUSTER SCHEDULER', 'p'], ['Ray', 'AI RUNTIME', 'p'],
    ['Flyte', 'ORCHESTRATOR', 'm'], ['Metaflow', 'ORCHESTRATOR', 'p'], ['Airflow', 'ORCHESTRATOR', 'p'],
    ['SkyPilot', 'GPU LAUNCHER', 'p'], ['dstack', 'GPU LAUNCHER', 'p'],
    ['SageMaker AI', 'MANAGED SERVICE', 'p'], ['AWS Batch', 'MANAGED SERVICE', 'p'], ['Modal', 'MANAGED SERVICE', 'p'],
    ['Vertex AI', 'PLANNED', 'x'], ['Azure ML', 'PLANNED', 'x'], ['Databricks', 'PLANNED', 'x'],
  ];
  const PL_CX = 824, PL_CY = 575, PL_RX = 640, PL_RY = 272;
  const plPos = (i) => { const a = -Math.PI / 2 + (i / PLAT.length) * Math.PI * 2; return [PL_CX + PL_RX * Math.cos(a), PL_CY + PL_RY * Math.sin(a)]; };
  S.platforms = {
    cam: () => ({ from: { fx: 0, fy: 0, z: 120, rx: 4, ry: -6, rz: 0 }, to: { fx: 0, fy: 10, z: 170, rx: 2, ry: -3, rz: 0 } }),
    litAt(i) {
      const st = PLAT[i][2];
      if (st === 'm') return b(1.5);
      if (st === 'x') return b(11);
      const k = PLAT.slice(0, i).filter((q) => q[2] === 'p').length;
      return b(3 + 0.75 * k);
    },
    plan() {
      const sfx = [{ t: 0.05, type: 'hit' }, { t: b(0.5), type: 'blip', v: 0.5 }, { t: b(1.5), type: 'chime' }];
      PLAT.forEach((q, i) => { if (q[2] === 'p') { sfx.push({ t: this.litAt(i), type: 'blip', v: 0.35 + 0.05 * i }); sfx.push({ t: this.litAt(i), type: 'tick', v: 0.7 }); } });
      sfx.push({ t: b(11), type: 'line' }, { t: b(13), type: 'whooshUp' });
      return { sfx };
    },
    build(ctx) {
      const lines = PLAT.map((q, i) => { const [x, y] = plPos(i); return `<line x1="${PL_CX}" y1="${PL_CY}" x2="${x.toFixed(1)}" y2="${y.toFixed(1)}" stroke-width="3" ${q[2] === 'x' ? 'stroke-dasharray="10 10"' : ''}/>`; }).join('');
      const nodes = PLAT.map((q, i) => { const [x, y] = plPos(i); return `<div class="pnode s-${q[2]}" style="left:${x.toFixed(1)}px;top:${y.toFixed(1)}px"><div class="c">${q[1]}</div><div class="w">${q[0]}</div>${q[2] === 'm' ? '<div class="t">trained · measured</div>' : q[2] === 'x' ? '<div class="t">planned</div>' : ''}</div>`; }).join('');
      ctx.screen.innerHTML = `<div class="win"><div class="titlebar"><span class="dot"></span><span class="dot"></span><span class="dot"></span><span class="ttl">rightsizer · platforms (design preview)</span></div></div>
        <div class="hd2" style="top:76px">Beyond Kubernetes Jobs and Flyte tasks</div>
        <div class="hd3" style="top:140px">rightsizer (design preview) brings the same models to …</div>
        <svg class="plines" width="1648" height="1008" style="position:absolute;left:0;top:0">${lines}</svg>
        <div class="phub" style="left:${PL_CX}px;top:${PL_CY}px"><div class="a">the same models</div><div class="b2">quantile trees · 1.7B decision model</div></div>
        ${nodes}
        <div class="plegend"><span><i class="m"></i>trained and measured</span><span><i class="p"></i>rightsizer design preview · no measured results</span><span><i class="x"></i>planned</span></div>`;
      const q = (s) => ctx.screen.querySelector(s);
      return { hub: q('.phub'), nodes: [...ctx.screen.querySelectorAll('.pnode')], lines: [...ctx.screen.querySelectorAll('.plines line')], leg: q('.plegend'), h2: q('.hd2'), h3: q('.hd3') };
    },
    update(st, ctx) {
      const lt = ctx.lt;
      fadeUp(st.h2, lt, 0.05, 16);
      fadeUp(st.h3, lt, b(0.75), 16);
      const he = eOutBack(seg(lt, b(0.5), b(0.5) + 0.35));
      st.hub.style.opacity = clamp(he * 1.4).toFixed(3);
      st.hub.style.transform = `translate(-50%,-50%) scale(${(0.8 + 0.2 * he).toFixed(3)})`;
      const COL = { m: '#3ddc97', p: '#a77bff', x: '#6d6888' };
      st.nodes.forEach((el, i) => {
        const t = this.litAt(i), e = eOutBack(seg(lt, t, t + 0.3)), s = PLAT[i][2];
        el.style.opacity = (s === 'x' ? 0.75 : 1) * clamp(e * 1.3);
        el.style.transform = `translate(-50%,-50%) scale(${(0.7 + 0.3 * e).toFixed(3)})`;
        const ln = st.lines[i];
        ln.setAttribute('stroke', COL[s]);
        ln.setAttribute('opacity', (seg(lt, t - 0.15, t + 0.1) * (s === 'm' ? 0.8 : 0.45)).toFixed(2));
      });
      fadeUp(st.leg, lt, b(13), 16);
    },
  };

  // montage: five integrations, each landing on the platform's own resource fields (all quoted from the spec)
  const CARDS = [
    { w: 'Slurm', fs: 38, cat: 'cluster scheduler · sbatch wrapper, cli_filter Lua', lang: 'sh',
      code: ['$ rsz slurm sbatch train.sh', '# prints the diff and explanation, submits unchanged'],
      f: ['--mem', '--cpus-per-task', '--gres=gpu'], on: 'Slurm' },
    { w: 'Ray', fs: 32, cat: 'AI runtime · RemoteFunction subclass', lang: 'py',
      code: ['@rs.ray.remote(num_cpus=4, memory=16 * 2**30)   # replaces @ray.remote', 'def embed(shard_uri: str) -> str: ...'],
      f: ['memory', 'num_cpus', 'num_gpus'], on: 'Ray' },
    { w: 'SkyPilot · dstack', fs: 32, cat: 'GPU launchers · server-side policy hooks', lang: 'yaml',
      code: ['# ~/.sky/config.yaml on the SkyPilot API server', 'admin_policy: rightsizer.skypilot.Policy', '# ~/.dstack/server/config.yml', 'plugins: ["rightsizer"]'],
      f: ['memory', 'cpus', 'accelerators'], on: 'SkyPilot' },
    { w: 'Metaflow · Airflow', fs: 28, cat: 'orchestrators · step decorator, pod_mutation_hook', lang: 'py',
      code: ['@rightsize', '@retry(times=2)', '@kubernetes(memory=65536, cpu=8, gpu=1)', '@step', 'def train(self): ...', '', '# airflow_local_settings.py', 'from rightsizer.airflow import pod_mutation_hook'],
      f: ['memory', 'cpu', 'gpu'], on: 'Metaflow' },
    { w: 'Modal · SageMaker AI · AWS Batch', fs: 28, cat: 'managed services · enforced in the client: SDK wrapper, botocore hook', lang: 'py',
      code: ['sized = rs.modal.sized(embed)   # prints what it would choose, runs as declared', 'list(sized.map(shard_uris))', '', 'rs.aws.install()   # botocore hook for SageMaker and Batch in this process'],
      f: ['memory', 'cpu', 'gpu'], on: 'Modal' },
  ];
  const CARD_AT = [0, 6, 13, 19, 26].map((x) => b(x));
  S.montage = {
    cam: () => ({ from: { fx: 0, fy: -10, z: 130, rx: 3, ry: -5, rz: 0 }, to: { fx: 0, fy: 10, z: 160, rx: 2, ry: -3, rz: 0 } }),
    plan() {
      const sfx = [];
      CARD_AT.forEach((t, i) => {
        if (i) sfx.push({ t, type: 'whoosh' });
        sfx.push({ t: t + 0.05, type: 'blip', v: 0.45 });
        CARDS[i].code.forEach((_, k) => sfx.push({ t: t + 0.2 + k * 0.07, type: 'line' }));
        for (let k = 0; k < 3; k++) sfx.push({ t: t + b(3) + k * 0.09, type: 'tick', v: 0.6 + 0.15 * k });
        sfx.push({ t: t + b(3) + 0.3, type: 'blip', v: 0.9 });
      });
      return { sfx };
    },
    build(ctx) {
      ctx.screen.innerHTML = `<div class="win"><div class="titlebar"><span class="dot"></span><span class="dot"></span><span class="dot"></span><span class="ttl">rightsizer · one set of models, every platform (design preview)</span></div></div>
        ${CARDS.map((c) => `<div class="mcard"><div class="mw">${c.w}</div><div class="mc">${c.cat}</div><div class="mcode" style="font-size:${c.fs}px"></div>
          <div class="mland"><div class="ml">same models · same read-out → written to ${c.on}'s own fields</div>
          ${['MEMORY', 'CPU', 'GPU'].map((a, k) => `<div class="mchip"><small>${a}</small><span>${esc(c.f[k])}</span></div>`).join('')}</div></div>`).join('')}
        <div class="mfine">design preview: no measured results on these platforms · the models were trained and measured on Kubernetes Jobs and Flyte tasks</div>`;
      const cards = [...ctx.screen.querySelectorAll('.mcard')].map((el, i) => {
        const c = CARDS[i];
        const L = c.code.map((t) => ({ text: t, cls: classify(t, c.lang === 'sh' ? 'yaml' : c.lang) }));
        el.querySelector('.mcode').innerHTML = L.map((ln, k) => `<span class="ln" data-k="${k}">${c.lang === 'sh' && ln.text.startsWith('$ ') ? `<span class="ps">$ </span><span class="cmd">${esc(ln.text.slice(2))}</span>` : renderHL(ln.text, ln.cls) || ' '}</span>`).join('');
        return { el, lns: [...el.querySelectorAll('.mcode .ln')], chips: [...el.querySelectorAll('.mchip')], ml: el.querySelector('.ml') };
      });
      return { cards, fine: ctx.screen.querySelector('.mfine') };
    },
    update(st, ctx) {
      const lt = ctx.lt;
      st.cards.forEach((c, i) => {
        const t0 = CARD_AT[i], t1 = i + 1 < CARD_AT.length ? CARD_AT[i + 1] : ctx.dur + 1;
        const ein = eOutExpo(seg(lt, t0, t0 + 0.35)), eout = eInOutC(seg(lt, t1 - 0.22, t1));
        c.el.style.opacity = (i === 0 ? 1 : ein) * (1 - eout);
        c.el.style.transform = `translateX(${((i === 0 ? 0 : 120 * (1 - ein)) - 120 * eout).toFixed(1)}px)`;
        c.el.style.visibility = lt < t0 - 0.01 || lt > t1 ? 'hidden' : 'visible';
        c.lns.forEach((ln, k) => { const e = eOutC(seg(lt, t0 + 0.15 + k * 0.07, t0 + 0.3 + k * 0.07)); ln.style.opacity = e.toFixed(3); });
        const tl = t0 + b(3);
        c.ml.style.opacity = seg(lt, tl - 0.2, tl).toFixed(2);
        c.chips.forEach((ch, k) => {
          const e = eOutBack(seg(lt, tl + k * 0.09, tl + 0.3 + k * 0.09));
          ch.style.opacity = clamp(e * 1.4).toFixed(3);
          ch.style.transform = `scale(${(0.8 + 0.2 * e).toFixed(3)})`;
          ch.classList.toggle('on', lt >= tl + 0.3 + k * 0.09);
        });
      });
      st.fine.style.opacity = seg(lt, 0, 0.3).toFixed(2);
    },
  };

  // auditAll: start read-only, on any platform with an importer (rsz audit, SPEC §12.3)
  S.auditAll = {
    cam: () => ({ from: { fx: -200, fy: -170, z: 230, rx: 4, ry: 10, rz: 0 }, to: { fx: -140, fy: -130, z: 260, rx: 3, ry: 7, rz: 0 } }),
    items() {
      return [
        { cmd: 'rsz audit aws --since 30d', at: b(0.4), cps: 26 },
        { out: '# read job history + CloudWatch, print waste and advisories; changes nothing', at: b(2.2), cls: 'o-mute' },
        { cmd: 'rsz audit modal --since 14d', at: b(3.6), cps: 26 },
        { out: "# per-function waste and GPU advisories from Modal's stats and billing APIs", at: b(5.4), cls: 'o-mute' },
        { out: '# any platform with an importer: k8s · slurm · flyte · ray · aws · modal · dstack', at: b(6.6), cls: 'o-mute' },
      ];
    },
    plan() { const sfx = termPlan(this.items()); sfx.push({ t: b(0.5), type: 'hit' }); return { sfx }; },
    build(ctx) {
      const st = { term: termWin(ctx.screen, 'zsh — read-only credentials', 27), items: this.items() };
      termPlan(st.items);
      const band = document.createElement('div');
      band.className = 'lower';
      band.style.height = '380px';
      band.innerHTML = '<div class="band"></div>';
      ctx.kin.appendChild(band);
      st.band = band;
      st.k = kinBuild(ctx.kin, [
        { text: 'Start read-only, on any of them.', at: b(0.5), size: 88, top: 806, stagger: 0.07 },
        { text: "rsz audit: waste and risk from a platform's own history, nothing installed", at: b(1.5), size: 30, top: 922, weight: 600, color: '#cfc6ee', stagger: 0.02, font: 'var(--mono)' },
      ]);
      return st;
    },
    update(st, ctx) {
      st.term.innerHTML = termRender(st.items, ctx.lt);
      st.band.style.opacity = seg(ctx.lt, 0.2, 0.6).toFixed(2);
      kinUpdate(st.k, ctx.lt);
    },
  };

  // plugin: the three-part plugin interface (plugins.md §1-2) and the Estimator Protocol (SPEC §6.3)
  const PARTS = [
    ['Adapter', 'native submission ⇄ units and patches', 'extract · render · validate'],
    ['PlatformModel', 'shapes, prices, quota', 'reference · state'],
    ['OutcomeSource', 'where run records come from', 'fetch(since, keys)'],
  ];
  S.plugin = {
    cam: () => ({ from: { fx: 0, fy: -70, z: 90, rx: 3, ry: 6, rz: 0 }, to: { fx: 0, fy: -40, z: 125, rx: 2, ry: 3, rz: 0 } }),
    partAt: (i) => b(1.5 + 1.25 * i),
    T: { none: b(5.5), est: b(9) },
    plan() {
      const sfx = [{ t: 0.05, type: 'line' }];
      PARTS.forEach((_, i) => sfx.push({ t: this.partAt(i), type: 'blip', v: 0.5 + 0.2 * i }));
      sfx.push({ t: this.T.none, type: 'chime' }, { t: this.T.est, type: 'whooshUp' }, { t: this.T.est, type: 'blip', v: 0.9 });
      return { sfx };
    },
    build(ctx) {
      ctx.screen.innerHTML = `<div class="win"><div class="titlebar"><span class="dot"></span><span class="dot"></span><span class="dot"></span><span class="ttl">rightsizer-plugin · platform plugin interface</span></div></div>
        <div class="hd2" style="top:84px">Write a plugin for your scheduler.</div>
        ${PARTS.map((q, i) => `<div class="ppart" style="left:${70 + i * 512}px"><div class="n">${q[0]}</div><div class="d">${q[1]}</div><div class="m">${q[2]}</div></div>`).join('')}
        <div class="pnone">none of them touch the estimators or the decision rule</div>
        <div class="pest"><div class="l">Or host the models anywhere: the Estimator Protocol</div><div class="c"><span class="k">POST</span> /v1/estimate   { context, axes } → { estimate }</div></div>`;
      const q = (s) => ctx.screen.querySelector(s);
      return { h2: q('.hd2'), parts: [...ctx.screen.querySelectorAll('.ppart')], none: q('.pnone'), est: q('.pest') };
    },
    update(st, ctx) {
      const lt = ctx.lt;
      fadeUp(st.h2, lt, 0.05, 16);
      st.parts.forEach((el, i) => fadeUp(el, lt, this.partAt(i), 40));
      fadeUp(st.none, lt, this.T.none, 16);
      fadeUp(st.est, lt, this.T.est, 30);
    },
  };

  const API = { OPT, SHOTS: S, BEAT, BAR, seg, clamp, lerp, eOutC, eInOutC, eOutExpo, rnd, kinBuild, kinUpdate, PICK, E_MEM, MEM };
  if (typeof module !== 'undefined' && module.exports) module.exports = API;
  else root.SC = API;
})(typeof window !== 'undefined' ? window : globalThis);
