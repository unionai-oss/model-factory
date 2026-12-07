# rightsizer teaser

Two teaser cuts for the RightSize decision model, used on its own or through
`rightsizer`:

- `out/rightsizer-teaser-30s.mp4`, `out/rightsizer-teaser-60s.mp4` (1080p30,
  H.264 + AAC, -14 LUFS), plus a poster PNG for each.
- `process/`: ideation, storyboard, storyboard review, implementation notes,
  two critiques of the rendered video, and the final check.

Everything is generated: the scenes are HTML/CSS rendered frame by frame in
headless Chromium, and the music and SFX are synthesized in numpy. There are
no samples or stock assets.

## Re-render

Needs node 22, ffmpeg, uv, and a Playwright Chromium headless shell in
`~/Library/Caches/ms-playwright` (or set `CHROME=/path/to/headless_shell`).
The page uses macOS's SF Mono (from Terminal.app) and falls back to Menlo.

```bash
cd src
npm install            # playwright-core
./build.sh             # both cuts (about 4 min); or ./build.sh 30
node render.js 60 --stills 12,20.5   # check stills -> out/stills/60/
```

`build.sh` runs `events.js` (timeline -> SFX events), `audio.py` (music + SFX,
loudness-normalized), `render.js` (frames), then ffmpeg (encode, mux, poster).

## Layout

- `src/timeline.js`: the cuts at 128 BPM (shots and music sections in bars).
- `src/scenes.js`: the shots; each one's DOM is a pure function of time.
- `src/engine.js`: camera, depth of field, light leaks, grain, captions.
- `src/scene.html`: layers and styles.

## Content notes

- Commands and APIs on screen come from the rightsizer spec (`rsz apply
  --diff`, `rsz audit`, `rsz suggest --pr`, `rs.flyte.RightsizedEnvironment`,
  `with_runcontext(rightsize=...)`, the `[estimator.members]` config) and from
  the published inference file (`RightSizePointer`). rightsizer is a design
  spec, and the Hub repos are staged, not yet public. The end card says
  "design preview".
- Results numbers come from `paper/paper.md` and the k8s-3 results log.
- The demo's distributions, the audit and suggest outputs, the pod table and
  the memory chart are illustrative. The memory pick (768Mi) is computed from
  the shown distribution by expected cost (an OOM retries at double).
