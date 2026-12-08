# Round 9: the RightSize Bench cut, ideation and storyboard (2026-12-07)

Feedback on the 30 s / 60 s cuts: "redo the video to make it more about RightSize
Bench and the model as opposed to the rightsizer package. rightsizer should still be
mentioned, but it's more just the interface to use it. Make the video 1min 30seconds -
2 minutes, it feels a little rushed."

What that changes:

- **Subject.** The 60 s cut spent 22.5 s (bars 12–24) on rightsizer surfaces (toml,
  `rsz apply`, Flyte, `rsz audit`, `rsz suggest`) and 3.75 s on the benchmark (one stats
  card). The new cut inverts that: the benchmark gets its own act (how it is built, how
  it scores), the model gets the longest act, rightsizer gets ~11 s near the end.
- **Pace.** The 60 s cut cut every 1–2 bars. Reading budget for this cut:
  >= 1 s per 3 words on screen + 1 s; most shots 3–4 bars; drops reserved for two
  moments only.
- **Music.** Same darksynth track (08-music-v2.md), but a longer arrangement with real
  dynamics instead of one long drop.

## Ideation: three spines

A. **"The paper, narrated"**: problem -> benchmark -> methods -> results -> release.
   + every claim in order, easy to source. - reads like a slide deck; the model (the
   most visual thing we have: three distributions and an expected-cost lock-in) shows
   up late and small.

B. **"Bench, then model, then proof"** (chosen): the problem in four quick-but-readable
   beats; a title; the benchmark as a *machine* (families -> Job/Flyte twins -> measured
   runs -> how a request is priced); the model as the centrepiece (what it reads ->
   distributions -> lock-in on the drop); three results, climaxing on the
   pre-registered test on a second drop; rightsizer as "the interface"; end card.
   + the benchmark's scoring explanation sets up why "read out by expected cost" is the
   right read-out, so the drop has meaning. + the results climax is the strongest,
   least tunable result (pre-registered, scored once).

C. **"One pod's journey"**: follow `pandas_join` from manifest to measured run to the
   model's request. + intimate. - cannot carry 66 families, the Job/Flyte twins, or
   the held-out results without breaking the conceit.

## Storyboard v0 (first draft)

128 BPM, bar = 1.875 s. 58 bars.

| # | shot | bars | content |
|---|---|---|---|
| 1 | kubectl | 0–2 | `kubectl get pods`, OOMKilled rows |
| 2 | oomTitle | 2–4 | "Too little memory: OOMKilled." |
| 3 | idle | 4–6 | memory chart, "Too much: paid for, never used." |
| 4 | asks | 6–8 | "Every pod picks memory, CPU and GPU before it runs." |
| 5 | benchTitle | 8–10 | RightSize Bench / Learning Kubernetes resource requests from code |
| 6 | families | 10–13 | 33 k8s-2 families + 33 k8s-3 families |
| 7 | twins | 13–16 | the same run as a Job and as a Flyte task |
| 8 | measure | 16–19 | run counter, ~1,800 real pods |
| 9 | score | 19–23 | replay a request against a measured run; regret |
| 10 | code | 23–26 | job.py + what the model reads |
| 11 | model | 26–30 | distributions grow; riser |
| 12 | lock | 30–34 | DROP: request locks |
| 13 | chart1 | 34–38 | familiar programs at new sizes |
| 14 | chart3 | 38–42 | private holdout |
| 15 | k8s3 | 42–46 | more families |
| 16 | apply + flyte | 46–50 | rightsizer |
| 17 | end | 50–58 | end card |

## Self-critique of v0

Read as (1) a viewer who has never heard of the project, (2) the paper's author
checking every claim, (3) an editor checking the music.

Pacing / reading:

1. **"asks" (11 words) in 2 bars = 3.75 s; needs 4.7 s.** Rewritten to 8 words in
   two lines ("Every pod asks for resources / before it runs.") plus a 5-word mono
   line, the manifest's own `resources: {}  # to be decided` line on screen behind it.
2. **Title in 2 bars is too short** for 2 + 6 words plus a logo animation (needs ~3.7 s
   *after* the logo settles). -> 3 bars.
3. **families: ~20 words of headers** (plus 66 chips that are texture, not text to
   read) need ~7.7 s. -> 4 bars, k8s-3 block revealed at beat 7.
4. **score is the densest shot** (title, three request labels, a formula: ~30 words).
   Rather than give it 6 bars, everything *accumulates* and stays on screen, one
   element per ~3 beats, formula 5.5 beats before the cut.
5. **The idle shot's kinetic line appeared 2 beats before the cut** in the 60 s cut
   design. In a 2.5-bar version with the trace drawn more slowly, the line lands at beat
   3.5 and holds 6.5 beats (3.0 s for 6 words).
6. **Results charts carry ~45 words each** with footers. Footers are fine print (not
   required reading); the required part (header + two row labels + values) is ~22 words,
   ~8 s. With rows staged every 3 beats from beat 2 that fits in 4 bars, borderline.
   Kept at 4 bars, row labels shortened.

Music:

7. **v0 drops at bar 30 and 34 fall on Dm7** (the loop is Am–Fmaj7–Dm7–E7 by absolute
   bar). A drop has to land on Am: bar = 0 mod 4. -> The model reveal (lock) moves to
   **bar 32**, drop 2 to **bar 44**.
8. **v0's results were all one drop**: 12 bars of the same energy. -> Drop 1 (lock +
   chart1) 8 bars, then a **break** under the k8s-3 card (the most text, the most
   nuance), a 2-bar riser, **drop 2** on the pre-registered result.
9. **Order of results.** v0 had k8s-3 last, which ends the results on a nuance. ->
   familiar code (drop 1) -> more families (break) -> pre-registered holdout (drop 2).
10. **The end card needs a tail, not 2 bars of nothing.** The old `outro` kind plays one
    pad bar and silence; a 5-bar end card needs a sustained, decaying coda -> new music
    kind `coda` (pads + drone + rain + sparse arp, decaying).

Honesty (author's read):

11. The trees appear in results but nowhere in the model act. -> chart1 names them
    ("quantile trees, 1.7B decision model"); chart3 labels the winner "residual
    quantile trees" and its footer says **the 1.7B decision model was level with the rule
    there** (paper l.1361), so the drop does not imply the model won it.
12. Don't show or contradict "on the reused held-out families no trained approach
    reliably beats the rule" (abstract l.37–39). The cut shows familiar programs, the
    k8s-3 delta and the private holdout only; no "beats the rule everywhere" line.
13. The scoring shot's numbers are illustrative (one request too low, one too high, the
    cheapest). No % on its bars, so nothing illustrative reads as a result. Request
    sizes chosen so the paper's pricing actually orders them that way: with 1 CPU a
    4Gi request costs the same as 768Mi under dominant-share pricing (paper l.719), so
    "too much" is 8Gi.
14. k8s-3: the abstract's "28 points / 11 points" are paired differences on the
    pre-registered test; the table's all-33-family regrets (37.9 -> 14.7 for trees) differ
    from 28. Showing both would confuse; the card shows the abstract's two deltas only,
    labelled as such.
15. rightsizer: only spec commands (`pip install rightsizer`, `rsz apply job.yaml
    --diff`, `rs.flyte.RightsizedEnvironment`); "design preview" on screen in the
    interface shot and on the end card; Hub repos "staged".
16. Font: the cut switches `--mono` to Menlo (system font, no SF Mono file from
    Terminal.app); the 30/60 cuts are untouched.

## Storyboard v1 (implemented as cut `110`)

59 bars = 110.625 s. HUD tag top right.

| # | shot | bars | time (s) | on screen | HUD | music |
|---|---|---|---|---|---|---|
| 1 | kubectl | 0–2 | 0.00–3.75 | `kubectl get pods -n ml`, OOMKilled rows | — | intro |
| 2 | oomTitle | 2–3.5 | 3.75–6.56 | "Too little memory: OOMKilled." | — | intro |
| 3 | idle (slow) | 3.5–6 | 6.56–11.25 | 64Gi request vs 2–6Gi use; "Too much: paid for, never used." | — | half (bar 4) |
| 4 | asks | 6–8 | 11.25–15.00 | manifest, `resources: {}  # to be decided`; "Every pod asks for resources / before it runs." | — | build |
| 5 | benchTitle | 8–11 | 15.00–20.63 | RightSize Bench / Learning Kubernetes resource requests from code / a benchmark and a 1.7B decision model | — | break (impact) |
| 6 | families | 11–15 | 20.63–28.13 | 33 families (k8s-2 names) + 33 new families (k8s-3 mechanisms) | RIGHTSIZE BENCH | break -> groove (bar 12) |
| 7 | twins | 15–17.5 | 28.13–32.81 | the same task as a raw Job and a Flyte task; 32,082 runs -> 64,164 pods | RIGHTSIZE BENCH | groove |
| 8 | measure | 17.5–20 | 32.81–37.50 | 32,082 -> 41,877 measured runs; ~1,800 real pods | RIGHTSIZE BENCH | groove |
| 9 | score | 20–24 | 37.50–45.00 | replay requests (512Mi OOM, 8Gi idle, 768Mi cheapest); regret = cost ÷ cheapest − 1 | RIGHTSIZE BENCH · SCORING | groove |
| 10 | code (slow) | 24–28 | 45.00–52.50 | job.py + CODE / INPUTS / PLATFORM / HISTORY / OPTIONS; lower third | DECISION MODEL | half |
| 11 | model (slow) | 28–32 | 52.50–60.00 | `from_pretrained`, three distributions, cost curve | DECISION MODEL | riser (4 bars) |
| 12 | lock (cap) | 32–36 | 60.00–67.50 | **DROP**: 768Mi / 1 / none lock; then "Read out by expected cost." | DECISION MODEL | drop |
| 13 | res1 | 36–40 | 67.50–75.00 | familiar programs: rule 44.6% -> trained 6.7–12.8% | RESULTS | drop |
| 14 | k8s3 | 40–44 | 75.00–82.50 | train on 33 more families: −28 points (trees), −11 (decision model) | RESULTS · K8S-3 | break -> riser (bar 42) |
| 15 | res3 | 44–48 | 82.50–90.00 | **DROP 2**: 7 new families, pre-registered: rule 24.6% vs residual trees 12.6%, 7 of 7, p = 0.016 | RESULTS · PRIVATE HOLDOUT | drop |
| 16 | iface | 48–51 | 90.00–95.63 | `pip install rightsizer`, `rsz apply job.yaml --diff`; "Use it through rightsizer." | VIA RIGHTSIZER | groove |
| 17 | flyte (slow) | 51–54 | 95.63–101.25 | `rs.flyte.RightsizedEnvironment(...)` | VIA RIGHTSIZER · FLYTE | groove |
| 18 | benchEnd | 54–59 | 101.25–110.63 | RightSize Bench · paper · dataset · model · rightsizer (design preview) | — | coda |

Music map: `[0,4,intro] [4,2,half] [6,2,build] [8,4,break] [12,12,groove] [24,4,half]
[28,4,riser] [32,8,drop] [40,2,break] [42,2,riser] [44,4,drop] [48,6,groove] [54,5,coda]`.
Both drops land on bar = 0 mod 4 (Am).
