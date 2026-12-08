# Round 10: the bench cut, stills critique and fixes

Method: `node render.js 110 --stills ...` at the start (+0.6 s), middle and end (−0.12 s) of
every shot (54 stills), viewed as 3-per-row contact sheets, plus full-resolution reads
of the scoring shot (44.88 s). The fixed shots were then re-rendered (11.9, 12.6, 20.0,
26.0, 36.5, 44.88, 51.5, 59.9, 69.0, 74.8, 89.8 s) and checked again.

## What was weak, and the fix

1. **asks**: the manifest's `resources: {}  # to be decided` line was dimmed 0.4 s into
   the shot, mostly during the whip, so the hook never read. -> Dim and first line moved
   half a beat later (b 1.3–1.5); the clean manifest holds ~0.65 s.
2. **benchTitle**: the line "a benchmark, and a 1.7B decision model trained on it" was
   26 px grey, barely readable. -> 32 px, brighter.
3. **measure**: both stats sat in the top third over empty blurred dots. -> Moved down
   100 px; the block is now centred.
4. **score**: the "measured memory" label sat on the 768Mi line and collided with its
   label; the "OOMKilled → retried at 1Gi" label crossed the trace. -> "measured
   memory" moved to the lower left under the 512Mi line; the OOM label dropped 14 px.
5. **code / model**: the lower third covered the OPTIONS chip (code) and the bottom of
   the distributions and their axis labels (model). -> code's camera ends lower on the
   screen (fy 40 -> 150); the model's lower third fades out at 4.45 s, before the
   expected-cost curve sweeps (new `lowerEnd` option).
6. **res1**: "6.7–12.8%" wrapped onto two lines in the 220 px value column; the two
   rows sat in the top half with an empty bottom. -> 300 px nowrap value column, rows
   moved down and spread (top 360, gap 200), footer 23 px.
7. **res3**: the 50 px headline "Seven new families. Pre-registered. Scored once." ran
   under the HUD pill (camera angled so the right side was near). -> 46 px headline,
   camera angle flipped (far side right), "7 of 7 families · p = 0.016" lower, and the
   footer that says the 1.7B decision model was level with the rule here 23 px and
   brighter, since it is the honesty note.
8. **iface**: the sub-line called rightsizer "a CLI and a Flyte plugin around the
   model", which the spec doesn't quite say. -> "CLI · Kubernetes manifests · Flyte ·
   design preview".
9. **twins**: the footer (32,082 runs -> 64,164 pods) was cut by the bottom edge at the
   start of the move. -> Camera framed 40–60 px lower.

Kept: the HUD pill overlaps one k8s-2 chip (`python_grouping`) at the end of the families
dolly. The chips are texture there, not text to read.

## Music, measured

Per-section RMS of `out/audio-110.wav` was flat (−13.1 dB groove vs −12.8 dB drop): kick
and sub dominate RMS. Fix: a new `verse` kind for the 12-bar benchmark act (softer
clap 0.3, hats ×0.55, reese 0.2 with the closed filter, arp 0.11, pad/arp lowpass
1 kHz). Energy above 2 kHz, the band where drops read as drops:

| section | bars | > 2 kHz (dB) | < 150 Hz (dB) |
|---|---|---|---|
| intro | 0–4 | −37.7 | −16.7 |
| half | 4–6 | −36.2 | −13.4 |
| build | 6–8 | −35.2 | −13.8 |
| break (title) | 8–12 | −37.2 | −14.8 |
| verse (benchmark) | 12–24 | −37.6 | −13.5 |
| half (what the model reads) | 24–28 | −36.2 | −13.7 |
| riser (distributions grow) | 28–32 | −28.7 | −13.9 |
| **drop 1** (lock-in, familiar code) | 32–40 | −30.2 | −13.3 |
| break (k8s-3) | 40–42 | −38.3 | −15.4 |
| riser | 42–44 | −29.0 | −14.6 |
| **drop 2** (private holdout) | 44–48 | −28.8 | −13.4 |
| groove (rightsizer) | 48–54 | −34.1 | −13.4 |
| coda (end card) | 54–59 | −31.1 | −19.2 |

The "breath" before each drop: RMS −26.3 dB in the 200 ms before 60.0 s, −10.6 dB after;
−27.3 / −11.7 dB around 82.5 s.

## Late change: no pulsing (user request)

Removed from this cut (gated by `steady: true` on cut `110`, so the 30/60 sources still
match their rendered files): the kick-synced camera scale bump (`zoom = 1 + 0.01 *
pulse`), the kick-synced light-leak flicker (`0.07 * pulse`), and the looping
sin-driven "thinking" shimmer on the distribution bars before they grow. Kept: the slow
handheld drift, the slow light-leak drift, whip transitions, cut flashes, the one-off
glitch jitter on "OOMKilled", the cursor blink.
