// Shared timeline for the renderer (browser) and the audio synth (via events.js / node).
// 128 BPM: one bar = 1.875 s, so 30 s = 16 bars and 60 s = 32 bars.
(function (root) {
  const BPM = 128;
  const BEAT = 60 / BPM;
  const BAR = 4 * BEAT;
  const FPS = 30;

  // [shot, startBar, lengthBars, params]
  const CUTS = {
    // The RightSize Bench cut: the benchmark and the models trained on it lead; rightsizer is the way to use them,
    // on Kubernetes and Flyte (where the models were trained and measured) and, as a design preview, on the other
    // platforms its spec covers (round 13). Results lead with simulated dollars, then regret (round 13).
    // 80 bars = 150.0 s. Built to out/rightsize-bench-teaser.mp4 (see build.sh).
    '150': {
      bars: 80,
      mono: 'Menlo, monospace', // system font; no SF Mono from Terminal.app in this cut
      steady: true, // no kick-synced camera/leak pulse, no looping shimmer on the distributions
      shots: [
        ['kubectl', 0, 2, {}],
        ['oomTitle', 2, 1.5, {}],
        ['idle', 3.5, 2.5, { slow: true }],
        ['asks', 6, 2, {}],
        ['benchTitle', 8, 3, {}],
        ['families', 11, 4, { hud: 'RIGHTSIZE BENCH' }],
        ['twins', 15, 2.5, { hud: 'RIGHTSIZE BENCH' }],
        ['measure', 17.5, 2.5, { hud: 'RIGHTSIZE BENCH', trained: true }],
        ['score', 20, 4, { hud: 'RIGHTSIZE BENCH · SCORING', usd: true }],
        ['readers', 24, 4, { hud: 'MODELS', lower: 'Both read what a scheduler sees, before the pod starts.' }],
        ['dists', 28, 4, { hud: 'MODELS', lower: 'Each gives a distribution over every memory, CPU and GPU option.', lowerEnd: 3.9 }],
        ['lock', 32, 4, { hud: 'MODELS · READ-OUT', cap: true, two: true }],
        ['res1usd', 36, 4, { hud: 'RESULTS' }],
        ['k8s3', 40, 4, { hud: 'RESULTS · K8S-3' }],
        ['res3usd', 44, 4, { hud: 'RESULTS · PRIVATE HOLDOUT' }],
        ['iface', 48, 3, { hud: 'VIA RIGHTSIZER' }],
        ['flyte', 51, 3, { hud: 'VIA RIGHTSIZER · FLYTE', slow: true }],
        ['platforms', 54, 6, { hud: 'RIGHTSIZER · DESIGN PREVIEW' }],
        ['montage', 60, 8, { hud: 'RIGHTSIZER · DESIGN PREVIEW' }],
        ['auditAll', 68, 3, { hud: 'RIGHTSIZER · DESIGN PREVIEW' }],
        ['plugin', 71, 5, { hud: 'RIGHTSIZER · DESIGN PREVIEW' }],
        ['benchEnd', 76, 4, {}],
      ],
      captions: [],
      music: [
        [0, 4, 'intro'], [4, 2, 'half'], [6, 2, 'build'], [8, 4, 'break'], [12, 12, 'verse'],
        [24, 4, 'half'], [28, 4, 'riser'], [32, 8, 'drop'], [40, 2, 'break'], [42, 2, 'riser'],
        [44, 4, 'drop'], [48, 6, 'groove'], [54, 2, 'break'], [56, 2, 'build'], [58, 2, 'riser'],
        [60, 8, 'drop'], [68, 4, 'groove'], [72, 4, 'verse'], [76, 4, 'coda'],
      ],
    },
    '60': {
      bars: 32,
      shots: [
        ['kubectl', 0, 1, {}],
        ['oomTitle', 1, 1, {}],
        ['idle', 2, 1, {}],
        ['title', 3, 1, {}],
        ['pip', 4, 2, {}],
        ['code', 6, 2, { hud: 'STANDALONE MODEL' }],
        ['model', 8, 2, { hud: 'STANDALONE MODEL' }],
        ['lock', 10, 1, { hud: 'STANDALONE MODEL' }],
        ['lock', 11, 1, { hud: 'STANDALONE MODEL', t0: 1.875, own: true, noWhoosh: true }],
        ['toml', 12, 1, { hud: 'VIA RIGHTSIZER' }],
        ['apply', 13, 1, { hud: 'VIA RIGHTSIZER' }],
        ['flyte', 14, 2, { hud: 'VIA RIGHTSIZER · FLYTE' }],
        ['audit', 16, 2, { hud: 'VIA RIGHTSIZER · KUBERNETES' }],
        ['suggest', 18, 2, { hud: 'VIA RIGHTSIZER · PULL REQUESTS' }],
        ['stats', 20, 2, {}],
        ['chart1', 22, 2, {}],
        ['chart2', 24, 2, {}],
        ['chart3', 26, 2, {}],
        // drop 2: a half-bar recap montage (frozen late states of earlier shots)
        ['lock', 28, 0.5, { t0: 1.2, montage: true }],
        ['apply', 28.5, 0.5, { t0: 1.6, montage: true }],
        ['flyte', 29, 0.5, { t0: 3.4, montage: true }],
        ['suggest', 29.5, 0.5, { t0: 3.2, montage: true }],
        ['end', 30, 2, {}],
      ],
      captions: [
        { text: 'Right-size it|before it runs.', start: 28, end: 30, style: 'montage' },
      ],
      // music sections: [startBar, lengthBars, kind]
      music: [
        [0, 2, 'intro'], [2, 1, 'half'], [3, 1, 'build'], [4, 4, 'groove'],
        [8, 2, 'riser'], [10, 10, 'drop'], [20, 2, 'break'], [22, 4, 'groove'],
        [26, 2, 'riser'], [28, 2, 'drop'], [30, 2, 'outro'],
      ],
    },
    '30': {
      bars: 16,
      shots: [
        ['kubectl', 0, 1, { kinetic: true }],
        ['idle', 1, 1, {}],
        ['title', 2, 1, {}],
        ['pip', 3, 1, { fast: true }],
        ['model', 4, 2, { hud: 'STANDALONE MODEL', compact: true }],
        ['lock', 6, 1, { hud: 'STANDALONE MODEL' }],
        ['apply', 7, 1, { hud: 'OR VIA RIGHTSIZER', fast: true }],
        ['flyte', 8, 1, { hud: 'VIA RIGHTSIZER · FLYTE', fast: true }],
        ['audit', 9, 1, { hud: 'VIA RIGHTSIZER · KUBERNETES', fast: true }],
        ['suggest', 10, 1, { hud: 'VIA RIGHTSIZER · PULL REQUESTS', fast: true }],
        ['swap', 11, 1, { which: 1 }],
        ['swap', 12, 1, { which: 2 }],
        ['stats', 13, 1, { fast: true }],
        ['end', 14, 2, {}],
      ],
      captions: [],
      music: [
        [0, 2, 'intro'], [2, 1, 'build'], [3, 1, 'groove'], [4, 2, 'riser'],
        [6, 7, 'drop'], [13, 1, 'fill'], [14, 2, 'outro'],
      ],
    },
  };

  function cut(name) {
    const c = CUTS[name];
    const shots = c.shots.map(([shot, b, n, p], i) => ({
      i, shot, start: b * BAR, dur: n * BAR, end: (b + n) * BAR, p: p || {},
    }));
    const captions = (c.captions || []).map((k) => ({ ...k, start: k.start * BAR, end: k.end * BAR }));
    const music = c.music.map(([b, n, kind]) => ({ start: b * BAR, end: (b + n) * BAR, bar0: b, bars: n, kind }));
    return { name, duration: c.bars * BAR, bars: c.bars, shots, captions, music, mono: c.mono || null, steady: !!c.steady };
  }

  // kick-driven pulse for visuals: 1 on each kick, decaying
  function kickTimes(tl) {
    const out = [];
    for (const s of tl.music) {
      for (let b = 0; b < s.bars; b++) {
        const t0 = s.start + b * BAR;
        if (s.kind === 'drop' || s.kind === 'groove' || s.kind === 'verse') for (let k = 0; k < 4; k++) out.push(t0 + k * BEAT);
        if (s.kind === 'half') out.push(t0, t0 + 2 * BEAT);
        if (s.kind === 'build') out.push(t0, t0 + 2 * BEAT);
        if (s.kind === 'riser' && b < s.bars - 1) for (let k = 0; k < 4; k++) out.push(t0 + k * BEAT);
        if (s.kind === 'fill') out.push(t0, t0 + BEAT);
        if ((s.kind === 'outro' || s.kind === 'coda') && b === 0) out.push(t0);
      }
    }
    return out;
  }

  const TL = { BPM, BEAT, BAR, FPS, CUTS, cut, kickTimes };
  if (typeof module !== 'undefined' && module.exports) module.exports = TL;
  else root.TL = TL;
})(typeof window !== 'undefined' ? window : globalThis);
