// Frame engine: window.setup(cut) once, then window.renderFrame(t) per frame (t in seconds).
(function () {
  const $ = (id) => document.getElementById(id);
  const frame = $('frame'), stage = $('stage'), rig = $('rig'), screen = $('screen'), glare = $('glare');
  const kin = $('kin'), cap = $('cap'), hud = $('hud'), leak = $('leak'), flash = $('flash'), dof = $('dof'), grain = $('grain'), bg = $('bg');
  const { SHOTS, seg, clamp, lerp, eInOutC, eOutExpo, rnd, kinBuild, kinUpdate } = SC;

  const tint = document.createElement('div');
  tint.style.cssText = 'position:absolute;inset:0;pointer-events:none;mix-blend-mode:screen';
  frame.insertBefore(tint, $('dof'));
  const fade = document.createElement('div');
  fade.style.cssText = 'position:absolute;inset:0;background:#000;opacity:0;pointer-events:none';
  frame.appendChild(fade);

  // bokeh: out-of-focus room lights
  const COLORS = ['rgba(138,79,211,.9)', 'rgba(50,108,229,.9)', 'rgba(255,170,90,.6)', 'rgba(61,220,151,.45)'];
  const bok = [];
  for (let i = 0; i < 16; i++) {
    const d = document.createElement('div');
    d.className = 'bokeh';
    const s = 60 + rnd(i * 3) * 220;
    Object.assign(d.style, { width: s + 'px', height: s + 'px', left: rnd(i * 5) * 2000 + 'px', top: rnd(i * 7) * 1150 + 'px', background: `radial-gradient(circle, ${COLORS[i % 4]} 0%, transparent 68%)` });
    bg.appendChild(d);
    bok.push({ d, depth: 0.3 + rnd(i * 11) });
  }

  // film grain tiles
  const tiles = [];
  for (let k = 0; k < 8; k++) {
    const c = document.createElement('canvas'); c.width = c.height = 256;
    const g = c.getContext('2d'), im = g.createImageData(256, 256);
    for (let i = 0; i < 256 * 256; i++) { const v = Math.floor(rnd(i * 1.37 + k * 9173.1) * 255); im.data.set([v, v, v, 255], i * 4); }
    g.putImageData(im, 0, 0);
    tiles.push(c.toDataURL());
  }

  let TLc = null, kicks = [], cur = { idx: -1, st: null }, capEls = [];

  window.setup = (cutName) => {
    TLc = TL.cut(cutName);
    // steady cuts: no kick pulse (camera scale bump, leak flicker) and no looping bar shimmer
    kicks = TLc.steady ? [] : TL.kickTimes(TLc);
    SC.OPT.shimmer = TLc.steady ? 0 : 1;
    // per-cut monospace font (the bench cut uses Menlo instead of SF Mono)
    if (TLc.mono) document.documentElement.style.setProperty('--mono', TLc.mono);
    cap.innerHTML = '';
    capEls = TLc.captions.map((c) => {
      const lines = c.text.split('|');
      const band = document.createElement('div');
      band.style.cssText = 'position:absolute;left:0;right:0;top:300px;height:480px;background:linear-gradient(180deg,transparent,rgba(5,3,12,.75) 30%,rgba(5,3,12,.75) 70%,transparent)';
      cap.appendChild(band);
      const els = kinBuild(cap, lines.map((text, i) => ({ text, at: c.start + i * 0.25, size: 150, top: 370 + i * 170, cls: i === 1 ? 'grad' : '', stagger: 0.07 })));
      return { c, band, els };
    });
    return { duration: TLc.duration, fps: TL.FPS, frames: Math.round(TLc.duration * TL.FPS) };
  };

  function pulseAt(t) {
    let p = 0;
    for (const k of kicks) if (k <= t && t - k < 0.5) p += Math.exp(-(t - k) / 0.11);
    return p;
  }

  window.renderFrame = (t) => {
    const shots = TLc.shots;
    let i = shots.findIndex((s) => t >= s.start - 1e-6 && t < s.end - 1e-6);
    if (i < 0) i = shots.length - 1;
    const sh = shots[i], def = SHOTS[sh.shot], p = sh.p;
    const t0 = p.t0 || 0, lt0 = t - sh.start, lt = t0 + lt0;
    const ctx = { screen, kin, p, lt, dur: t0 + sh.dur, dim: 0, stageBlur: 0, shake: 0, tint: null, fadeOut: 0 };
    if (cur.idx !== i) {
      screen.innerHTML = ''; kin.innerHTML = '';
      cur = { idx: i, st: def.build(ctx), lower: null };
      if (p.lower) {
        const d = document.createElement('div');
        d.className = 'lower';
        d.innerHTML = `<div class="band"></div><div class="txt">${p.lower}</div>`;
        kin.appendChild(d);
        cur.lower = d;
      }
    }
    def.update(cur.st, ctx);

    // camera
    const cam = def.cam(p), u = clamp(lt0 / sh.dur);
    const ue = 1 - Math.pow(1 - u, 1.7);
    const c = {};
    for (const k of ['fx', 'fy', 'z', 'rx', 'ry', 'rz']) c[k] = lerp(cam.from[k] || 0, cam.to[k] || 0, ue);
    let whip = 0;
    if (!p.noWhoosh && i > 0) {
      whip = 1 - eOutExpo(seg(lt0, 0, p.montage ? 0.2 : 0.34));
      const dir = i % 2 ? 1 : -1;
      c.fx += dir * 460 * whip; c.ry += dir * 10 * whip; c.z -= 160 * whip; c.rz += dir * 2 * whip;
    }
    const pulse = pulseAt(t);
    const zoom = 1 + 0.01 * pulse;
    let sx = 0, sy = 0;
    if (ctx.shake) { sx = (rnd(Math.floor(t * 60)) - 0.5) * 2 * ctx.shake; sy = (rnd(Math.floor(t * 60) + 7) - 0.5) * 2 * ctx.shake; }
    // slow handheld drift
    sx += Math.sin(t * 0.9) * 6; sy += Math.sin(t * 1.3 + 1) * 4;
    rig.style.transform = `translate3d(${sx.toFixed(1)}px, ${sy.toFixed(1)}px, ${c.z.toFixed(1)}px) scale(${zoom.toFixed(4)}) rotateZ(${c.rz.toFixed(2)}deg) rotateX(${c.rx.toFixed(2)}deg) rotateY(${c.ry.toFixed(2)}deg) translate3d(${(-c.fx).toFixed(1)}px, ${(-c.fy).toFixed(1)}px, 0)`;
    const blur = ctx.stageBlur + 14 * whip;
    stage.style.filter = `blur(${blur.toFixed(2)}px) brightness(${(1 - ctx.dim).toFixed(3)}) saturate(1.1)`;
    glare.style.backgroundPosition = `${(50 + c.ry * 4 + lt0 * 6).toFixed(1)}% 0`;
    bok.forEach(({ d, depth }) => { d.style.transform = `translate(${(-c.fx * 0.06 * depth - c.ry * 9 * depth).toFixed(1)}px, ${(-c.fy * 0.05 * depth + c.rx * 6 * depth).toFixed(1)}px)`; });

    // depth of field: blur the far side of the monitor
    const amt = clamp(Math.abs(c.ry) * 0.42, 0, 6.5) * (ctx.stageBlur > 2 ? 0 : 1);
    const dir = c.ry > 0 ? 'right' : 'left';
    const mask = `linear-gradient(to ${dir}, transparent 0%, transparent 52%, #000 96%)`;
    dof.style.backdropFilter = amt > 0.2 ? `blur(${amt.toFixed(2)}px)` : 'none';
    dof.style.webkitBackdropFilter = dof.style.backdropFilter;
    dof.style.maskImage = mask; dof.style.webkitMaskImage = mask;

    tint.style.background = ctx.tint || 'transparent';

    // light leaks + cut spike + kick pulse
    const spike = !p.noWhoosh && i > 0 ? Math.exp(-lt0 / 0.13) : 0;
    const lx = 20 + 60 * (0.5 + 0.5 * Math.sin(t * 0.37)), ly = 10 + 30 * (0.5 + 0.5 * Math.sin(t * 0.23 + 2));
    leak.style.background = `radial-gradient(900px 600px at ${lx.toFixed(1)}% ${ly.toFixed(1)}%, rgba(255,140,60,.55), transparent 70%), radial-gradient(1100px 800px at ${(100 - lx).toFixed(1)}% ${(100 - ly).toFixed(1)}%, rgba(138,79,211,.6), transparent 70%)`;
    leak.style.opacity = (0.16 + 0.4 * spike + 0.07 * pulse).toFixed(3);

    let fl = 0;
    if ((sh.shot === 'lock' && !p.own && !p.montage) || sh.shot === 'end' || sh.shot === 'benchEnd' || sh.shot === 'benchTitle') fl = 0.8 * Math.exp(-lt0 / 0.05);
    else if (p.montage) fl = 0.35 * Math.exp(-lt0 / 0.04);
    flash.style.opacity = fl.toFixed(3);

    // lower third: fades in after the whip, out just before the cut
    if (cur.lower) {
      const le = p.lowerEnd !== undefined ? p.lowerEnd : sh.dur;
      const e = eOutExpo(seg(lt0, 0.35, 0.85)), o = 1 - seg(lt0, le - 0.25, le);
      cur.lower.style.opacity = (e * o).toFixed(3);
      cur.lower.querySelector('.txt').style.transform = `translateY(${(24 * (1 - e)).toFixed(1)}px)`;
    }

    // HUD
    if (p.hud) { hud.style.display = 'flex'; hud.querySelector('span').textContent = p.hud; hud.style.opacity = (1 - whip * 0.8).toFixed(2); }
    else hud.style.display = 'none';

    // captions
    capEls.forEach(({ c, band, els }) => {
      const on = t >= c.start && t < c.end;
      band.style.opacity = on ? seg(t, c.start, c.start + 0.2).toFixed(2) : 0;
      kinUpdate(els, on ? t : -1);
    });

    // grain + fade
    const f = Math.round(t * TL.FPS);
    grain.style.backgroundImage = `url(${tiles[f % tiles.length]})`;
    grain.style.backgroundPosition = `${Math.floor(rnd(f) * 256)}px ${Math.floor(rnd(f + 0.5) * 256)}px`;
    fade.style.opacity = Math.max(ctx.fadeOut, 1 - seg(t, 0, 0.25)).toFixed(3);
  };
})();
