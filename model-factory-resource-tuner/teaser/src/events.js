// Dump the cut's timeline (music sections + SFX events, absolute seconds) as JSON for audio.py.
//   node events.js 60 > ../out/events-60.json
const TL = require('./timeline.js');
const SC = require('./scenes.js');

const tl = TL.cut(process.argv[2]);
const sfx = [];
tl.shots.forEach((sh, i) => {
  const def = SC.SHOTS[sh.shot];
  const t0 = sh.p.t0 || 0;
  if (i > 0 && !sh.p.noWhoosh) sfx.push({ t: sh.start - 0.18, type: sh.p.montage ? 'hit' : 'whoosh' });
  for (const e of def.plan(sh.p).sfx) {
    if (e.t < t0 - 1e-6 || e.t >= t0 + sh.dur - 1e-6) continue;
    sfx.push({ ...e, t: +(sh.start + e.t - t0).toFixed(4) });
  }
});
for (const c of tl.captions) sfx.push({ t: c.start, type: 'hit' });
sfx.sort((a, b) => a.t - b.t);
process.stdout.write(JSON.stringify({
  cut: tl.name, duration: tl.duration, bpm: TL.BPM, beat: TL.BEAT, bar: TL.BAR,
  music: tl.music, sfx: sfx.filter((e) => e.t >= 0 && e.t < tl.duration),
}, null, 1));
