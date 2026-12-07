# Round 3: storyboard review and critique

Read the draft as a viewer who has never heard of the model, then as the
paper's author checking every claim.

## Pacing

1. **The product shows up at 11.25 s in the 60 s cut**: almost a fifth of the
   runtime on the problem and a generic "what if" card. Teasers earn
   attention in the first 5 s. → Problem shrinks to 3 bars (OOMKilled, then
   idle), the title becomes one bar of assertive type ("Size it from the
   code. / Before it runs."), and `pip install` starts at 7.5 s.
2. **The drop arrives at 22.5 s (60 s)**, after three build-up shots. With
   the cut above it moves to **18.75 s** (bar 11), leaving room for a second,
   shorter drop at the end.
3. **Three results charts back to back** read as a slide deck. Put the
   benchmark's scale first (stats: what the numbers are measured on), then
   the charts, then a second drop that recaps the product shots in half-bar
   cuts before the end card.
4. **30 s cut: one-bar bar charts are unreadable.** A chart needs axis,
   labels, two bars, and the eye needs ~1.5 s to find the comparison.
   → In the 30 s cut, replace charts with two kinetic "number swaps"
   (44.6% → 6.7–12.8%; 21.5% → 12.4%), each one bar, one number per screen.

## Honesty

5. **"6.7–12.8%" is a range over trained models** (trees, decision, RL,
   pools) read by expected cost, not the 1.7B model alone. Label it "trained
   models, expected-cost read-out".
6. **The private holdout result is the residual trees**, not the 1.7B model.
   Show it only in the 60 s cut and label the bar "residual trees" (the
   decision model was level with the rule there, so it must not be implied).
7. **Regret needs a definition on screen** at least once (footnote on the
   first results shot): "regret = cost above the cheapest request that would
   have run the pod · RightSize Bench, simulated".
8. **No dollars.** The spec's `rsz shadow` sample prints dollar savings;
   our audit table shows runs, prior vs decided memory, would-fail and
   readiness only.
9. **The model's output on the demo prompt is illustrative.** The demo uses
   the paper's example prompt (`pandas` join; inputs 15.48 MiB / 9.43 MiB;
   an earlier run at 49.05 MiB peaked at 668 MiB). The distribution and the
   pick (768Mi, 1 CPU, no GPU) are hand-set to be plausible, and the
   expected-cost curve is computed from them, so the pick is consistent with
   the read-out rule (an OOM costs a doubled retry, so it leans up one cell).
   Stated in the README.
10. **rightsizer is a spec.** Only spec-defined commands/APIs are shown;
   the end card says "design preview".

## Legibility

11. Angle ≤ 20°, code at ≥ 26 px on the screen and the camera close enough
   that a glyph is ≥ 22 px tall in the frame; DOF blur only on the far third.
12. Each code shot holds ≥ 0.9 s after typing ends.
13. Kinetic type: 2–5 words per card, ≥ 110 px.

## Sound

14. Keystrokes under a full mix are masked: typing happens in sparse
   sections (intro, groove), and clicks are bright (2–6 kHz) and short.
15. The riser must end exactly on the drop downbeat, with a 1/8-note gap of
   silence before the impact ("the breath").

## Revised shot list (implemented)

### 60 s

| # | bars | time (s) | shot | HUD | music |
|---|---|---|---|---|---|
| 1 | 1 | 0.00–1.88 | `kubectl get pods -n ml`, OOMKilled rows | — | intro, glitch |
| 2 | 2 | 1.88–3.75 | kinetic "OOMKilled." over red | — | glitch hits |
| 3 | 3 | 3.75–5.63 | memory chart, "Or idle." | — | half-time kick |
| 4 | 4 | 5.63–7.50 | "Size it from the code. Before it runs." | — | snare build |
| 5 | 5–6 | 7.50–11.25 | `pip install rightsizer` | — | groove in |
| 6 | 7–8 | 11.25–15.00 | `job.py` + context chips | STANDALONE MODEL | groove + arp |
| 7 | 9–10 | 15.00–18.75 | `from_pretrained`, distributions grow, cost curve | STANDALONE MODEL | riser |
| 8 | 11–12 | 18.75–22.50 | **DROP**: lock-in 768Mi / 1 / none, then `rsz apply job.yaml --diff` | VIA RIGHTSIZER | drop |
| 9 | 13–14 | 22.50–26.25 | "On its own. Or inside rightsizer." + `rightsizer.toml` | VIA RIGHTSIZER | drop |
| 10 | 15–16 | 26.25–30.00 | Flyte `RightsizedEnvironment` | VIA RIGHTSIZER | drop |
| 11 | 17–18 | 30.00–33.75 | `rsz audit k8s --since 30d` | VIA RIGHTSIZER | drop |
| 12 | 19–20 | 33.75–37.50 | `rsz suggest pipelines/ --pr` | VIA RIGHTSIZER | drop, fill |
| 13 | 21–22 | 37.50–41.25 | stats: 41,877 runs / 66 families / Job + Flyte | — | breakdown |
| 14 | 23–24 | 41.25–45.00 | chart: familiar code | — | groove |
| 15 | 25–26 | 45.00–48.75 | chart: 33 new families | — | groove |
| 16 | 27–28 | 48.75–52.50 | chart: private holdout (residual trees) | — | build, riser |
| 17 | 29–30 | 52.50–56.25 | drop 2: half-bar recap montage + "Right-size before it runs." | — | drop 2 |
| 18 | 31–32 | 56.25–60.00 | end card | — | impact, tail, fade |

### 30 s

| # | bars | time (s) | shot | music |
|---|---|---|---|---|
| 1 | 1 | 0.00–1.88 | kubectl OOMKilled + "OOMKilled." | intro, glitch |
| 2 | 2 | 1.88–3.75 | memory chart, "Or idle." | |
| 3 | 3 | 3.75–5.63 | "Size it from the code. Before it runs." | kick in |
| 4 | 4 | 5.63–7.50 | `pip install rightsizer` | groove |
| 5 | 5–6 | 7.50–11.25 | model shot: code + distributions + cost curve | riser |
| 6 | 7–8 | 11.25–15.00 | **DROP**: lock-in, `rsz apply --diff` | drop |
| 7 | 9 | 15.00–16.88 | Flyte env | drop |
| 8 | 10 | 16.88–18.75 | `rsz audit` | drop |
| 9 | 11 | 18.75–20.63 | `rsz suggest --pr` | drop |
| 10 | 12 | 20.63–22.50 | number swap 44.6% → 6.7–12.8% | drop |
| 11 | 13 | 22.50–24.38 | number swap 21.5% → 12.4% (33 new families) | drop |
| 12 | 14 | 24.38–26.25 | stats burst | fill, short riser |
| 13 | 15–16 | 26.25–30.00 | end card | impact, tail, fade |
