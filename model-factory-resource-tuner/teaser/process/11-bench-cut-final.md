# Round 11: the bench cut, final check

> Round 13 replaced cut `110` with cut `150` (150 s): same shots 1–17 except the measure footer, the scoring and the
> results shots, which now lead with dollars, then the platforms act. See
> `13-platforms-and-dollars.md` for its shot list, music map and sources; this note is the
> 110 s record.

- `out/rightsize-bench-teaser.mp4`: 110.625 s (59 bars at 128 BPM), H.264 1920x1080 30 fps,
  AAC 48 kHz, 59 MB. Poster `out/rightsize-bench-teaser-poster.png` at 62.8 s (the lock-in).
- Loudness (ffmpeg `ebur128` on the mp4): **−13.9 LUFS** integrated, **true peak −1.8 dBFS** (after the round-12 rebuild; −14.0 / −2.0 before),
  LRA 2.8 LU.
- Checked: a 1-frame-per-4-s contact sheet of the encoded mp4 and the poster; the stills of
  rounds 10's two passes.
- The 30 s and 60 s cuts were not re-rendered; `node events.js 60` is byte-identical to the
  earlier `out/events-60.json`.

## Shot list (as built)

| # | shot | time (s) | music |
|---|---|---|---|
| 1 | kubectl: OOMKilled pods | 0.00–3.75 | intro |
| 2 | "Too little memory: OOMKilled." | 3.75–6.56 | intro |
| 3 | idle memory chart, "Too much: paid for, never used." | 6.56–11.25 | half from 7.50 |
| 4 | manifest `resources: {}`; "Every pod asks for resources / before it runs." | 11.25–15.00 | build |
| 5 | RightSize Bench title | 15.00–20.63 | break (impact at 15.00) |
| 6 | 33 + 33 families | 20.63–28.13 | verse from 22.50 |
| 7 | every run as a Job and a Flyte task | 28.13–32.81 | verse |
| 8 | 32,082 -> 41,877 measured runs; ~1,800 real pods | 32.81–37.50 | verse |
| 9 | how a request is scored; regret | 37.50–45.00 | verse |
| 10 | two kinds of model: quantile trees (209 numeric features) beside the 1.7B decision model (the code as text) | 45.00–52.50 | half |
| 11 | trees *or* 1.7B -> the same calibrated P(cell) per axis (or their pool) -> three distributions -> cost curve | 52.50–60.00 | riser |
| 12 | **lock-in** 768Mi / 1 / none; "Read out by expected cost." — the same read-out for the trees, the 1.7B model, or their pool | 60.00–67.50 | **drop 1** |
| 13 | familiar programs: 44.6% vs 6.7–12.8% | 67.50–75.00 | drop |
| 14 | train on 33 more families: −28 / −11 points | 75.00–82.50 | break, riser from 78.75 |
| 15 | private holdout: 24.6% vs 12.6%, 7 of 7, p = 0.016 | 82.50–90.00 | **drop 2** |
| 16 | `pip install rightsizer`, `rsz apply --diff`; "Use it through rightsizer." | 90.00–95.63 | groove |
| 17 | `rs.flyte.RightsizedEnvironment` | 95.63–101.25 | groove |
| 18 | end card | 101.25–110.63 | coda |

## Every on-screen number and its source (`paper/paper.md` line)

| on screen | source |
|---|---|
| 33 families of generated Python tasks; "from dataframes ... to sharded language models" | l.30–31, l.102–104 |
| k8s-2 family names | tab:vocab, l.2496–2537 |
| + 33 new families (k8s-3); agentic workflows · RL · data and systems code | l.42–43, l.1397–1403 |
| k8s-3 mechanisms on the chips (tool fan-out, replay buffer, MinHash, GRPO, ...) | l.1398–1405 |
| same task as a raw Kubernetes Job and a Flyte task | l.31, l.105–107 |
| one of four input stagings; 64,164 pods | l.106–107 |
| 32,082 measured runs | l.30 |
| + 9,795 (k8s-3) | l.43, l.1407 |
| 41,877 measured runs | derived: 32,082 + 9,795 |
| ~1,800 real pods checked the labels and the simulator | l.32–33 |
| measured on Amazon EKS | l.2333 |
| replayed against the measured run, failed attempts and throttling priced in | l.28–29 |
| OOMKilled -> retried at double (512Mi -> 1Gi) | l.706–708 |
| regret = cost ÷ cheapest − 1, averaged over pods | l.767–769 |
| 1.7B decision model; Qwen3-1.7B · LoRA · 3 pointer heads · one forward pass | l.34, l.122–123, l.840, l.866 |
| inputs 15.48 MiB / 632,510 rows, 9.43 MiB / 80,000 rows; history 49.05 MiB -> 668 MiB, 0.99 cores; 17 / 16 / 18 options | the paper's example prompt, `paper/figures/prompt_user.txt` |
| "an OOM kill retries at double the memory, so the pick leans one cell up" | l.706–708, l.887–888 |
| 44.6% (rule scaling earlier runs by input size) | l.36 |
| 6.7–12.8% (trained models read out by expected cost) | l.36–37 |
| −28 points (trees), −11 points (decision model), pre-registered three-fold test | l.43–45 |
| every new family scored by models that never saw it | l.1415 |
| same row budget: more families, not more rows | l.1416–1417 |
| families written after the approaches were frozen | l.1327, l.1331–1332 |
| 24.6% vs 12.6% (residual trees), Job pods | l.41, l.1345 |
| 7 of 7 families | l.41, l.1345 |
| p = 0.016 | l.42, l.1346 |
| about half the gain survives a simulator recalibrated in real pods | l.42 |
| the 1.7B decision model was level with the rule here | l.1360 |
| unionai/rightsize-bench, unionai/rightsize-trees, unionai/rightsize-decision-qwen3-1.7b; staged | l.2293, l.2297, l.2308, l.2309 |
| quantile trees over 209 scheduler-visible features | l.121, l.817 |
| 27 inputs/history, 173 code tokens, 4 CUDA + 5 pod-spec flags (trees pane group headers) | l.817–822 |
| 19 quantiles per axis | l.824 |
| 1.7B: the code, the spec, the history; 3 pointer heads, one forward pass | l.840–842 |
| pool: p ∝ p_trees^w · p_LM^(1−w) | l.944–949 |
| title "Learning Kubernetes resource requests from code" | `paper/main.tex` l.89 |

Illustrative (not results; see README): the kubectl table, the 64Gi / 2–6Gi chart, the
scoring shot's trace and its 512Mi / 8Gi / 768Mi requests and cost-bar proportions, the
per-axis distributions and 768Mi / 1 / none pick, the trees pane's feature names and values (round 12), and the `rsz` outputs (0.1.0, `3c91d07`).

## Left rough

- The sans face is still the macOS system font (`-apple-system`, SF Pro); only the
  monospace switched to Menlo.
- Results charts carry fine-print footers that need a pause to read in full; the required
  text (headline, row labels, values) fits the reading budget.
- The HUD pill covers one k8s-2 chip at the end of the families dolly.
