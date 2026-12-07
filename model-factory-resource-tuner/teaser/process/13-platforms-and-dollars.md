# Round 13: beyond Jobs and Flyte, and dollars first

## Requests

1. Show that the models are not limited to Kubernetes Jobs and Flyte tasks. Bring in the
   other first-party platforms rightsizer's spec covers and its plugin extensibility. The cut
   may run 2:00–2:30 (64–80 bars). The benchmark and the models still lead; most of the
   extra time goes to a "use it everywhere" act. Every command and API on screen is quoted
   from the rightsizer spec (shallow clone of github.com/unionai-oss/rightsizer, status
   "design"). Honesty: the models were trained and measured only on Kubernetes Job pods and
   Flyte-task pods, so other platforms carry no results and Vertex AI, Azure ML and
   Databricks are marked planned.
2. Frame results in dollars first (the relatable metric) and regret second (the technical
   one), in the scoring shot and every results shot. Each dollar figure must come from the
   same comparison as the regret beside it, sourced to `paper/paper.md`.

The camera stays steady (no pulse). Reading budget as in 09: at least 1 s per 3 words of
required text, plus 1 s.

## Storyboard

Spine: problem → benchmark → models → results → **use it** (Kubernetes, Flyte) →
**everywhere** (constellation, montage, audit, plugin) → end card. Acts 1–3 keep their bars,
so the chord loop and the first two drops are unchanged. The new act opens with a third
build, riser and drop.

Ideas considered for the platforms act:

- **A. Constellation** (kept). The same models as a hub. Fourteen wordmarks (text only, no
  logos) light up around it: Kubernetes and Flyte first in mint ("trained · measured"),
  the nine design-preview platforms in violet, the three planned ones dashed. A legend
  states the distinction.
- **B. Montage of integration snippets** (kept, cut from 6 cards to 5). Each card shows
  verbatim spec code. It lands on three MEMORY / CPU / GPU chips that name the fields the
  adapter writes on that platform (`--mem` / `--cpus-per-task` / `--gres=gpu` on Slurm, and
  so on). The decision is not shown as values. A shared 768Mi / 1 CPU landing would have
  put one made-up decision on an A100 Modal function and a 16 GiB Ray task, and implied
  results. Field names are what the spec actually says the adapter changes.
- **C. Audit** (kept). `rsz audit aws` / `rsz audit modal`: "Start read-only, on any of them."
- **D. Plugin interface** (kept). Adapter / PlatformModel / OutcomeSource, "none of them
  touch the estimators or the decision rule", then the Estimator Protocol.
- **E. MCP server, `rsz suggest`, Kubernetes webhook card** (dropped). The reading budget
  doesn't fit them. The webhook is covered by the Kubernetes node and the earlier `iface`
  shot (`rsz apply`).

## Self-critique (storyboard, before building)

- **Montage pace.** Six cards in 9 bars is 2.8 s per card, under budget even for the
  header and two code lines. Merged Modal with SageMaker AI and AWS Batch (all managed
  services, all enforced in the client) for five cards in 8 bars (6–7 beats, ~3.0 s each).
  The landing chips repeat the same three labels on every card, so after the first card
  they cost almost no reading.
- **Plugin text** was ~39 words for 4 bars. Dropped the method lists from the
  required text (they stay as small mono fine print) and gave the shot 5 bars. Its last
  element (the Estimator Protocol) arrives at 4.2 s and holds 5.2 s.
- **Length.** 80 bars = 150.0 s, the top of the allowed range. Acts 1–3 were not given
  more air: they passed 10–12's checks, and every extra bar there would have come out of the
  platforms act.
- **Honesty placement.** "Trained and measured on Kubernetes Jobs and Flyte tasks." replaces
  the measure shot's footer. It is shown large, since that is where the benchmark says what it
  measured. The platforms shot carries a legend with "no measured results". Every montage card
  carries the same fine print, and the HUD reads RIGHTSIZER · DESIGN PREVIEW through the act.
- **Dollars.** The familiar-programs shot used 6.7–12.8% (expected-cost read-out, l.36).
  That comparison has no dollar figure in the paper, so the shot was reframed around
  tab:metrics, the same split, where l.135–136 gives both: rule $62.5% / regret 44.6%, best
  trained models $18–41% / regret 12–15%. The footer says the two rank the models
  differently (l.1790–1794), so the regret leader is not implied to lead in dollars. The
  k8s-3 shot keeps regret only: neither the paper nor `research_log/2026-12-04-round-26-k8s3`
  gives a dollar figure for the pre-registered −28 / −11 test.

## Stills critique (after building) and fixes

| still (s) | issue | fix |
|---|---|---|
| 114.9, 117.8 | short montage cards left a large empty gap between code and chips | chips flow under the code; card content centered vertically; per-card code size (38/32/32/28/28 px) |
| 127.1 | long wordmark "Modal · SageMaker AI · AWS Batch" ran under the HUD | resolved by the vertical centering |
| 142 | plugin headline collided with the HUD; the window's title bar cropped at the top | shorter headline ("Write a plugin for your scheduler."); camera framed 50 px higher |
| 149 | end card said "use it through rightsizer" with two model repos above | "use them through rightsizer" |

Reviewed with no change needed: 36.5 (measure, honesty line), 41 and 44.5 (score, dollars
then regret), 74.5 (res1), 89.5 (res3), 104, 108 and 112 (platforms), 121.0 and 123.9
(montage), 132.8 (audit), 136 (plugin mid-build).

## Shot list (as built, cut `150`)

| # | shot | time (s) | music |
|---|---|---|---|
| 1 | kubectl: OOMKilled pods | 0.00–3.75 | intro |
| 2 | "Too little memory: OOMKilled." | 3.75–6.56 | intro |
| 3 | idle memory chart | 6.56–11.25 | half from 7.50 |
| 4 | manifest `resources: {}` | 11.25–15.00 | build |
| 5 | RightSize Bench title | 15.00–20.63 | break |
| 6 | 33 + 33 families | 20.63–28.13 | verse from 22.50 |
| 7 | every run as a Job and a Flyte task | 28.13–32.81 | verse |
| 8 | 41,877 measured runs; ~1,800 real pods; **"Trained and measured on Kubernetes Jobs and Flyte tasks."** | 32.81–37.50 | verse |
| 9 | how a request is scored: **$124 / $98 / $49 per 1,000 runs**, then regret 153% / 100% / 0% | 37.50–45.00 | verse |
| 10 | two kinds of model (trees, 1.7B) | 45.00–52.50 | half |
| 11 | the same calibrated P(cell) → three distributions | 52.50–60.00 | riser |
| 12 | lock-in 768Mi / 1 / none; read out by expected cost | 60.00–67.50 | **drop 1** |
| 13 | familiar programs: **$ 62.5% vs 18–41%**, then regret 44.6% vs 12–15% | 67.50–75.00 | drop |
| 14 | train on 33 more families: −28 / −11 points (regret only) | 75.00–82.50 | break, riser from 78.75 |
| 15 | seven new families: **$ 21.8% vs 13.4%**, then regret 24.6% vs 12.6%, first-attempt failures 1.3% vs 0.03%, 7 of 7, p = 0.016 | 82.50–90.00 | **drop 2** |
| 16 | `pip install rightsizer`, `rsz apply --diff` | 90.00–95.63 | groove |
| 17 | `rs.flyte.RightsizedEnvironment` | 95.63–101.25 | groove |
| 18 | **platforms**: the same models, 14 wordmarks, legend | 101.25–112.50 | break, build 105.00, riser 108.75 |
| 19 | **montage**: Slurm 112.50 · Ray 115.31 · SkyPilot/dstack 118.59 · Metaflow/Airflow 121.41 · Modal/SageMaker AI/AWS Batch 124.69 | 112.50–127.50 | **drop 3** |
| 20 | **audit**: `rsz audit aws`, `rsz audit modal`; "Start read-only, on any of them." | 127.50–133.13 | groove |
| 21 | **plugin**: Adapter / PlatformModel / OutcomeSource; Estimator Protocol | 133.13–142.50 | groove, verse from 135.00 |
| 22 | end card | 142.50–150.00 | coda |

## Music map (cut `150`, bars at 128 BPM)

`[0,4,intro] [4,2,half] [6,2,build] [8,4,break] [12,12,verse] [24,4,half] [28,4,riser]
[32,8,drop] [40,2,break] [42,2,riser] [44,4,drop] [48,6,groove] [54,2,break] [56,2,build]
[58,2,riser] [60,8,drop] [68,4,groove] [72,4,verse] [76,4,coda]`

The three drops start on bars 32, 44 and 60, all ≡ 0 mod 4, so each starts on the Am of the
Am–Fmaj7–Dm7–E7 loop. Bars 0–54 are unchanged from cut `110`.

## Every dollar and regret figure on screen

| shot | on screen | source |
|---|---|---|
| 9 score | $124 (512Mi), $98 (8Gi), $49 (768Mi) per 1,000 one-hour runs; regret 153% / 100% / 0% | **illustrative**, computed for the shot's made-up trace with the paper's pricing: p = 0.192 · max(c/4, GiB/16) per hour, +0.02 h start-up per attempt (l.719–721); OOM at the peak, retried at double (l.705–708); each retry adds the label request's cost (l.738–742); regret = cost ÷ cheapest − 1 (l.767–769). At 1 CPU: 768Mi = 1.02 h × $0.048 = $0.049; 8Gi = 1.02 × $0.096 = $0.098; 512Mi = 0.538 × $0.048 (to the peak at 51.8% of the run) + $0.049 (retry at 1Gi) + $0.049 (retry penalty) = $0.124 |
| 9 score | "not a cloud bill", m6i.xlarge on-demand $0.192/h | l.719, l.748–749 |
| 13 res1 | rule 62.5% more dollars than the cheapest requests; mean regret 44.6% | tab:metrics (l.1819–1830, `generated/tab_o4_metrics.tex`, rules-sized, test Job pods); 44.6% also l.36 |
| 13 res1 | best trained models 18–41% more dollars; mean regret 12–15% | l.135–136; tab:metrics rows pool×decision 11.9 / $31.1, RL argmax 13.4 / $40.5, pool×RL argmax 14.0 / $17.8, gate 15.0 / $23.0 |
| 13 res1 | "dollars and per-pod regret rank the trained models differently" | l.771–772, l.1790–1794 |
| 14 k8s3 | −28 / −11 points regret (no dollars) | l.43–44, l.1421–1423 |
| 15 res3 | 21.8% vs 13.4% total dollars above the cheapest | l.1347–1348 |
| 15 res3 | regret 24.6% vs 12.6% | l.41, l.1345 |
| 15 res3 | first attempt fails on 1.3% vs 0.03% of pods | l.1348 |
| 15 res3 | 7 of 7 families, p = 0.016 | l.1345–1346 |
| 15 res3 | about half the regret gain survives the recalibrated simulator; 1.7B level with the rule | l.42, l.1348–1349; l.1360 |
| 13, 15 | "simulated cost at on-demand AWS prices, retries and throttling included · not a cloud bill" | l.705–749 |

## Every rightsizer command, API and claim on screen

Docs are under `docs/spec/` in the rightsizer repo; README is the repo root.

| shot | on screen | doc:line |
|---|---|---|
| 18 | platform names and categories (cluster schedulers, AI runtimes, orchestrators, GPU launchers, managed services) | plugins.md:13–19; README:8–15 |
| 18 | Vertex AI, Azure ML, Databricks "planned" | plugins.md:19 (M7); README:14–15; managed-ml.md:1–3 |
| 18 | "the same models" (one model, one history across platforms) | SPEC.md:74–78 |
| 19 | Slurm: "sbatch wrapper, cli_filter Lua" | plugins.md:297 |
| 19 | `$ rsz slurm sbatch train.sh` / `# prints the diff and explanation, submits unchanged` | slurm.md:13 |
| 19 | `--mem` · `--cpus-per-task` · `--gres=gpu` | slurm.md:75–77 |
| 19 | Ray: "RemoteFunction subclass" | plugins.md:298 |
| 19 | `@rs.ray.remote(num_cpus=4, memory=16 * 2**30)   # replaces @ray.remote` / `def embed(shard_uri: str) -> str: ...` (comment shortened: the doc adds `; default mode "recommend"`) | ray.md:12–13 |
| 19 | `memory` · `num_cpus` · `num_gpus` | ray.md:24 |
| 19 | SkyPilot / dstack: "server-side policy hooks" | plugins.md:60, 327–328 |
| 19 | `# ~/.sky/config.yaml on the SkyPilot API server` / `admin_policy: rightsizer.skypilot.Policy` | launchers.md:16–17 |
| 19 | `# ~/.dstack/server/config.yml` / `plugins: ["rightsizer"]` | launchers.md:21–22 |
| 19 | `memory` · `cpus` · `accelerators` | launchers.md:85 |
| 19 | Metaflow / Airflow: "step decorator, pod_mutation_hook" | plugins.md:314–315 |
| 19 | `@rightsize` `@retry(times=2)` `@kubernetes(memory=65536, cpu=8, gpu=1)` `@step` `def train(self): ...` (comment after `@rightsize` dropped) | orchestrators.md:62–66 |
| 19 | `# airflow_local_settings.py` / `from rightsizer.airflow import pod_mutation_hook` | orchestrators.md:175, 179 |
| 19 | Metaflow `memory` · `cpu` · `gpu` | orchestrators.md:64 |
| 19 | managed services "enforced in the client: SDK wrapper, botocore hook" | SPEC.md:59–63; plugins.md:62, 332 |
| 19 | `sized = rs.modal.sized(embed)   # prints what it would choose, runs as declared` / `list(sized.map(shard_uris))` (comment shortened from `# default mode "recommend": prints …`) | modal.md:26–27 |
| 19 | `rs.aws.install()   # botocore hook for SageMaker and Batch in this process` (doc: `# tier R/E: … (mode from policy)`) | aws.md:23 |
| 19 | Modal `memory` · `cpu` · `gpu` | modal.md:20 |
| 19 | "same models · same read-out → written to <platform>'s own fields" | plugins.md:5–9, 31–34 (the plugin renders; estimators and the decision rule are the core's) |
| 20 | `$ rsz audit aws --since 30d` / `# read job history + CloudWatch, print waste and advisories; changes nothing` ("tier A:" dropped) | aws.md:17; SPEC.md:1170 |
| 20 | `$ rsz audit modal --since 14d` / `# per-function waste and GPU advisories from Modal's stats and billing APIs` ("tier A:" dropped) | modal.md:12 |
| 20 | `# any platform with an importer: k8s · slurm · flyte · ray · aws · modal · dstack` | SPEC.md:1169 (importer list, M7 ones left out), 1253 |
| 20 | "rsz audit: waste and risk from a platform's own history, nothing installed" | README:16–17; SPEC.md:1230–1231 |
| 21 | "Write a plugin for your scheduler" | README:19; plugins.md:378–380 |
| 21 | `Adapter` "native submission ⇄ units and patches", `extract · render · validate` | plugins.md:34, 106–108 |
| 21 | `PlatformModel` "shapes, prices, quota", `reference · state` | plugins.md:35–37, 120–121, 125–128 |
| 21 | `OutcomeSource` "where run records come from", `fetch(since, keys)` | plugins.md:38, 134 |
| 21 | "none of them touch the estimators or the decision rule" | plugins.md:31–32 |
| 21 | "host the models anywhere: the Estimator Protocol", `POST /v1/estimate   { context, axes } → { estimate }` | SPEC.md:41, 611, 618; README:19–20 |

Not contradicted: SPEC §1.1 (managed services enforce only on the client; reductions are
earned). The montage says "enforced in the client" for the managed services and shows no
decision values or savings.

## Build

`./build.sh 150` → `out/rightsize-bench-teaser.mp4`: **150.000 s** (80 bars), H.264
1920×1080 30 fps + AAC 48 kHz, 85 MB. Loudness (ffmpeg `ebur128` on the mp4): **−14.2 LUFS**
integrated, **true peak −2.1 dBFS**, LRA 2.4 LU. Poster at 62.8 s (the lock-in, unchanged).
A 4 s contact sheet of the encoded act 4 (100–148 s) was checked. `events.js 30` and
`events.js 60` are byte-identical to the stored `out/events-30.json` and `out/events-60.json`.
Cut `110` is gone from `timeline.js`. Its old `out/events-110.json`, `audio-110.wav` and
`frames/110` are leftovers.

## Left rough

- Montage cards hold about 3 s each: the header, the first code line and the chips read;
  the comments and the Metaflow/Airflow card's last lines are a glance.
- The plugin shot's method names and the platforms shot's category labels are fine print
  below the reading budget.
- The sans face is still the macOS system font; only the monospace is Menlo.
