# RightSize Bench and rightsizer teasers

Three generated teaser cuts:

- **`out/rightsize-bench-teaser.mp4`** (cut `110`, 110.6 s): about RightSize Bench and
  the 1.7B decision model. The problem, the benchmark (families, Job/Flyte twins,
  measured runs, how a request is scored), the model (what it reads, its three
  distributions, the expected-cost read-out), three results, then `rightsizer` as the
  interface to use it, and an end card. Poster: `out/rightsize-bench-teaser-poster.png`.
- `out/rightsizer-teaser-30s.mp4`, `out/rightsizer-teaser-60s.mp4` (cuts `30`, `60`):
  the earlier cuts about the model used on its own or through `rightsizer`.

All are 1080p30, H.264 + AAC, about -14 LUFS, with a poster PNG each. `process/` has
the ideation, storyboards, critiques and checks (09–11 are the bench cut).

Everything is generated: the scenes are HTML/CSS rendered frame by frame in
headless Chromium, and the music and SFX are synthesized in numpy. There are
no samples or stock assets.

## Re-render

Needs node 22, ffmpeg, uv, and a Playwright Chromium headless shell in
`~/Library/Caches/ms-playwright` (or set `CHROME=/path/to/headless_shell`).
The bench cut sets the page's monospace font to Menlo (a macOS system font); the 30 s
and 60 s cuts use macOS's SF Mono (from Terminal.app) and fall back to Menlo. The sans
face is the system UI font (`-apple-system`) in every cut.

```bash
cd src
npm install            # playwright-core
./build.sh 110         # the bench cut (about 6 min) -> out/rightsize-bench-teaser.mp4
./build.sh             # the 30 s and 60 s cuts; or ./build.sh 30
node render.js 110 --stills 12,20.5   # check stills -> out/stills/110/
```

`build.sh` runs `events.js` (timeline -> SFX events), `audio.py` (music + SFX,
loudness-normalized), `render.js` (frames), then ffmpeg (encode, mux, poster).

## Layout

- `src/timeline.js`: the cuts at 128 BPM (shots and music sections in bars). A cut can
  set its monospace font (`mono`), and a shot can carry a lower-third line (`lower`).
- `src/scenes.js`: the shots; each one's DOM is a pure function of time.
- `src/engine.js`: camera, depth of field, light leaks, grain, captions, lower thirds.
- `src/scene.html`: layers and styles.
- `src/audio.py`: the darksynth track (A harmonic minor, Am–Fmaj7–Dm7–E7) and SFX.
  Section kinds: intro, half, build, verse, groove, riser, drop, break, fill, outro, coda.

## Content notes

- Every result number on screen comes from `paper/paper.md`; the bench cut's numbers
  and their source lines are tabled in `process/11-bench-cut-final.md`. 41,877 measured
  runs is the sum of the paper's 32,082 (k8s-2) and 9,795 (k8s-3).
- The k8s-3 families appear by mechanism (as the paper describes them), not by their
  neutral task names. The k8s-2 family names are the paper's.
- On the private holdout the winner is the residual quantile trees; the screen says
  the 1.7B decision model was level with the rule there.
- `rightsizer` is a **design spec**, not a released package: the commands and APIs on
  screen (`pip install rightsizer`, `rsz apply --diff`, `rsz audit`, `rsz suggest --pr`,
  `rs.flyte.RightsizedEnvironment`, `with_runcontext(rightsize=...)`, the
  `[estimator.members]` config) come from its spec, and the end cards say "design
  preview". The Hugging Face Hub repos (`unionai/rightsize-bench`,
  `unionai/rightsize-decision-qwen3-1.7b`) are staged, not yet public; the bench end card
  says so.
- Illustrative, not results: the `kubectl` pod table, the 64Gi-vs-2–6Gi memory chart,
  the model's three distributions and its 768Mi / 1 CPU / no GPU pick (the pick is
  computed from the shown distribution by expected cost, with an OOM retried at double),
  the scoring shot (one measured trace; 512Mi fails at the peak, 8Gi idles, 768Mi is
  the cheapest; the cost bars are proportions chosen to be consistent with the paper's
  pricing, with no numbers on them), and the `rsz` outputs (version, decision id, audit
  rows, PR). The model shots' inputs (15.48 MiB / 9.43 MiB, an earlier run at 49.05 MiB
  peaking at 668 MiB) are the paper's example prompt.
