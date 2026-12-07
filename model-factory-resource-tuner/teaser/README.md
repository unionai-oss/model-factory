# RightSize Bench and rightsizer teasers

Three generated teaser cuts:

- **`out/rightsize-bench-teaser.mp4`** (cut `150`, 150.0 s): about RightSize Bench and
  the models trained on it. The problem, the benchmark (families, Job/Flyte twins,
  measured runs, how a request is scored in simulated dollars and then regret), the two
  kinds of model side by side (quantile trees reading 209 numeric features, the 1.7B
  decision model reading the code), the calibrated per-axis distributions either one
  gives, the one expected-cost read-out that turns either (or their pool) into a request,
  three results (dollars first, regret second), then `rightsizer` as the way to use
  them: on Kubernetes and Flyte, then as a design preview on the other platforms its
  spec covers (Slurm, Ray, Metaflow, Airflow, SkyPilot, dstack, SageMaker AI, AWS Batch,
  Modal; Vertex AI, Azure ML, Databricks planned), read-only audits, and the plugin
  interface. Ends on an end card. Poster: `out/rightsize-bench-teaser-poster.png`.
- `out/rightsizer-teaser-30s.mp4`, `out/rightsizer-teaser-60s.mp4` (cuts `30`, `60`):
  the earlier cuts about the model used on its own or through `rightsizer`.

All are 1080p30, H.264 + AAC, about -14 LUFS, with a poster PNG each. `process/` has
the ideation, storyboards, critiques and checks (09–13 are the bench cut; 12 is the two-models revision, 13 the platforms act and dollars-first results).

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
./build.sh 150         # the bench cut (about 8 min) -> out/rightsize-bench-teaser.mp4
./build.sh             # the 30 s and 60 s cuts; or ./build.sh 30
node render.js 150 --stills 12,20.5   # check stills -> out/stills/150/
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
  and their source lines are tabled in `process/11-bench-cut-final.md`, with the
  dollar figures and the round-13 changes in `process/13-platforms-and-dollars.md`.
- Dollars are the paper's simulated cost (on-demand AWS prices, failed attempts, retry
  delay and throttling included; "not a cloud bill", paper l.748–749), and each shot pairs
  dollars and regret from the same comparison. The k8s-3 shot has no dollar figure in the
  paper, so it shows regret only.
- The models were trained and measured only on Kubernetes Job pods and Flyte-task pods,
  and the screen says so in the benchmark act and on every platform shot. The other
  platforms are rightsizer's design (no measured results); Vertex AI, Azure ML and
  Databricks are marked planned. 41,877 measured
  runs is the sum of the paper's 32,082 (k8s-2) and 9,795 (k8s-3).
- The k8s-3 families appear by mechanism (as the paper describes them), not by their
  neutral task names. The k8s-2 family names are the paper's.
- On the private holdout the winner is the residual quantile trees; the screen says
  the 1.7B decision model was level with the rule there.
- `rightsizer` is a **design spec**, not a released package: the commands and APIs on
  screen (`pip install rightsizer`, `rsz apply --diff`, `rsz audit`, `rsz suggest --pr`,
  `rs.flyte.RightsizedEnvironment`, `with_runcontext(rightsize=...)`, the
  `[estimator.members]` config, and in the bench cut `rsz slurm sbatch`,
  `@rs.ray.remote`, the SkyPilot/dstack policy config, `@rightsize`,
  `rightsizer.airflow.pod_mutation_hook`, `rs.modal.sized`, `rs.aws.install()`,
  `rsz audit aws|modal`, the `Adapter`/`PlatformModel`/`OutcomeSource` plugin interface
  and `POST /v1/estimate`) come from its spec (github.com/unionai-oss/rightsizer,
  `docs/spec/`; doc and line for each in process/13), and the screens say "design
  preview". The Hugging Face Hub repos (`unionai/rightsize-bench`,
  `unionai/rightsize-trees`, `unionai/rightsize-decision-qwen3-1.7b`) are staged, not yet public; the bench end card
  says so.
- Illustrative, not results: the `kubectl` pod table, the 64Gi-vs-2–6Gi memory chart,
  the three per-axis distributions and the 768Mi / 1 CPU / no GPU pick (the pick is
  computed from the shown distribution by expected cost, with an OOM retried at double),
  the scoring shot (one measured trace; 512Mi fails at the peak, 8Gi idles, 768Mi is
  the cheapest; in the bench cut the $124 / $98 / $49 per 1,000 one-hour runs and their
  regrets 153% / 100% / 0% are computed with the paper's pricing for that made-up trace,
  and the 30/60 cuts' bars carry no numbers), and the `rsz` outputs (version, decision id, audit
  rows, PR). The model shots' inputs (15.48 MiB / 9.43 MiB, an earlier run at 49.05 MiB
  peaking at 668 MiB) are the paper's example prompt. The trees pane's feature names and
  values are illustrative too: the group counts (27 inputs/history, 173 code tokens,
  4 CUDA + 5 pod-spec flags) are the paper's, the values are derived from the same
  example prompt (24.91 MiB = 15.48 + 9.43, 712,510 rows = 632,510 + 80,000), and the
  names are written for the shot, not read from the feature table.
