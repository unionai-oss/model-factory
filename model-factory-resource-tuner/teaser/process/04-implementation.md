# Round 4: implementation notes

- `src/timeline.js`: one source of truth for both cuts at 128 BPM (shots in
  bars, music sections, captions); loaded by the page and by node.
- `src/scenes.js`: every shot is `cam` + `plan` (pure SFX schedule) +
  `build`/`update` (DOM as a pure function of local time). Typing times come
  from a seeded generator, so the page and the audio agree on every keystroke.
- `src/engine.js`: camera rig (CSS 3D: focus point, dolly, whip-in on cuts,
  kick pulse, handheld drift), depth of field (`backdrop-filter` blur masked
  toward the far edge), bokeh, light leaks, flash, vignette, grain, captions.
- `src/render.js`: headless Chromium (Playwright) renders frame `f` at
  `t = f/30` in 6 parallel pages; ~75 ms/frame.
- `src/events.js` -> `src/audio.py`: SFX placed on the same events; music
  synthesized from the section list; mixed to -14 LUFS with a lookahead limiter.

Bugs found while building, before the critique rounds:

- `kinUpdate`'s default "out" time was `Infinity`; `seg(t, Inf, Inf)` is NaN, an
  invalid opacity, so every kinetic word ignored its fade and the montage
  caption showed over every shot. Fixed (finite sentinel).
- The first memory distribution's expected-cost minimum fell on 512Mi
  (1308 vs 1321) because a long tail of tiny probabilities inflated big cells.
  Retuned the illustrative distribution so argmax is 512Mi and the
  expected-cost pick is 768Mi (1176 vs 1212): it shows the read-out leaning
  one cell up, which is what the paper says an OOM retry cost does.
- The first limiter left true peak at -0.5 dBTP; ceiling lowered to -2.8 dBFS
  sample peak, giving about -1.5 dBTP at -14.0 LUFS.
