# Round 12: two kinds of model, not one

## Request

The 110 s cut implied a single model: the title's fine line, shots 10–12 showed only the 1.7B decision model, and the end card linked one repo.
The paper trains two kinds of baseline (quantile trees and the 1.7B decision model) that
produce the same kind of output. Asked for: title subtitle "a benchmark, and the models
trained on it"; shots 10–12 show both kinds side by side, the same calibrated per-axis
distributions, and one expected-cost read-out for either; HUD "DECISION MODEL" -> "MODELS";
timings and music unchanged; camera stays steady (no pulse).

## What changed, per shot

| shot | before | after |
|---|---|---|
| 5 benchTitle | fine line about one model | "a benchmark, and the models trained on it" |
| 10 readers (was `code`) | job.py + context chips, "what the model reads" | headline "Two kinds of model / trained on the benchmark, reading the same pod before it starts"; left pane QUANTILE TREES (gradient-boosted · 209 numeric features) with a feature listing grouped 27 / 173 / 4+5; right pane 1.7B DECISION MODEL (Qwen3-1.7B · reads the code as text) with the example prompt; lower third "Both read what a scheduler sees, before the pod starts." |
| 11 dists (was `model`) | `from_pretrained` -> three distributions | two source cards (trees: 209 numeric features, 19 quantiles per axis -> a CDF; 1.7B: the code, the spec, the history, 3 pointer heads · one forward pass) joined by "or", then "the same calibrated P(cell) on every axis" and "or pool them: p ∝ p_trees^w · p_LM^(1−w)", then the three distributions and the cost sweep |
| 12 lock (`two`) | notebook cell + lock-in | source strip instead of the cell; after "Read out by expected cost.": "the same read-out for the trees, the 1.7B model, or their pool", then the OOM-doubling line |
| HUD 10–12 | DECISION MODEL | MODELS / MODELS · READ-OUT |
| 18 benchEnd | one model repo | MODELS pill: `unionai/rightsize-trees`, `unionai/rightsize-decision-qwen3-1.7b` |

Shot boundaries, the music map and `out/events-110.json` timing are unchanged; the 30/60
cuts were not touched (`events-60.json` byte-identical).

Checked for single-model framing elsewhere: results shots already name each model
("Trained models (quantile trees, 1.7B decision model, pools)", "−28 points trees / −11
points 1.7B", "the 1.7B decision model was level with the rule here") and stay as is;
README and process/11 updated; the old 30/60-cut shots (`suggest`, `end`) keep their
wording since those cuts are about the model on its own.

## Numbers added (all `paper/paper.md`)

| on screen | line |
|---|---|
| quantile trees over 209 scheduler-visible features | l.121, l.817 |
| 27 inputs/history, 173 code tokens, 4 CUDA + 5 pod-spec flags | l.817–822 |
| 19 quantile regressors per axis | l.824 |
| 3 pointer heads, one forward pass | l.840–842 |
| log opinion pool p ∝ p_trees^w · p_LM^(1−w), on calibrated distributions | l.944–949 |
| `unionai/rightsize-trees` (staged) | l.2308 |

Illustrative, not read from the dataset: the trees pane's feature names and values.
24.91 MiB = 15.48 + 9.43 MiB and 712,510 rows = 632,510 + 80,000 come from the paper's
example prompt; columns 5 · 14 from that prompt's schemas; size_ratio 0.43 = 24.91 / 58.48;
the token-flag names are written for the shot.

## Stills reviewed

19.5 (title), 45.6, 48.75, 52.38 (readers), 53.1, 56.25, 59.88 (dists), 60.6, 63.75, 67.38
(lock), 108 (end card); then 45.9 after a fix. One fix: the readers headline clipped
under the top edge at the shot's start, so the camera's start framing moved from fy 30 to
−40 (end 60 -> 0). A 2 s contact sheet of the encoded mp4 from 44 s confirmed the section.

## Build

`./build.sh 110`: 110.625 s, **−13.9 LUFS** integrated, **true peak −1.8 dBFS**.
