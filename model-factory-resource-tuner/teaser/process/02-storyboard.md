# Round 2: storyboard (first draft)

Music (v1; replaced by a darker track, see 08-music-v2.md): original track, **128 BPM, A minor** (i–VI–III–VII: Am–F–C–G, one
chord per bar). One beat = 0.469 s, one bar = 1.875 s, so **30 s = 16 bars
and 60 s = 32 bars exactly**: every cut lands on a bar or beat line.

Look (both cuts): a monitor seen close and at an angle (rotateY 12–22°,
rotateX 3–8°), the camera dollying slowly across it within each shot and
whipping between shots; depth of field blurs the far edge; screen glow,
moving reflection, vignette, grain, light leaks on cuts. Palette: near-black
`#07060d`, Union purple `#8A4FD3`, Kubernetes blue `#326CE5`, a mint
`#3ddc97` for "fits", red `#ff4d5e` for OOM. HUD tag in the corner of each
product shot: `STANDALONE MODEL` or `VIA RIGHTSIZER`.

## 60 s draft

| # | bars | time (s) | shot | audio |
|---|---|---|---|---|
| 1 | 1 | 0.00–1.88 | black; cursor; `kubectl get pods -n ml` types | filtered pad, keys |
| 2 | 2 | 1.88–3.75 | pod table, OOMKilled rows flash red; kinetic "Too little: OOMKilled." | glitch hits |
| 3 | 3–4 | 3.75–7.50 | memory chart: request flat at 64Gi, usage ~3Gi; "Too much: idle." | half-time kick |
| 4 | 5–6 | 7.50–11.25 | title: "What if the code told you what it needs?" | build |
| 5 | 7–8 | 11.25–15.00 | terminal `pip install rightsizer`, progress bar | groove, typing, ticks |
| 6 | 9–10 | 15.00–18.75 | editor `job.py` + context chips (code, inputs, platform, history) | arp |
| 7 | 11–12 | 18.75–22.50 | `RightSizePointer.from_pretrained(...)`; three distributions grow | riser |
| 8 | 13–14 | 22.50–26.25 | **DROP**: request locks (768Mi / 1 / none); `rsz apply job.yaml --diff` | drop, impact |
| 9 | 15–16 | 26.25–30.00 | "On its own. Or inside rightsizer." + `rightsizer.toml` | drop |
| 10 | 17–18 | 30.00–33.75 | Flyte `RightsizedEnvironment` | drop |
| 11 | 19–20 | 33.75–37.50 | `rsz audit k8s --since 30d` | drop |
| 12 | 21–22 | 37.50–41.25 | `rsz suggest pipelines/ --pr` | drop, fill |
| 13 | 23–24 | 41.25–45.00 | chart: familiar code 44.6% → 6.7–12.8% | breakdown |
| 14 | 25–26 | 45.00–48.75 | chart: 33 new families 21.5% → 12.4%, fails 4.0% → 0.9% | build |
| 15 | 27–28 | 48.75–52.50 | chart: private holdout 24.6% → 12.6% | riser |
| 16 | 29–30 | 52.50–56.25 | stats: 41,877 runs, 66 families, Job + Flyte | drop 2 |
| 17 | 31–32 | 56.25–60.00 | end card | impact, tail, fade |

## 30 s draft

| # | bars | time (s) | shot |
|---|---|---|---|
| 1 | 1–2 | 0.00–3.75 | kubectl OOMKilled, then idle chart |
| 2 | 3–4 | 3.75–7.50 | title + `pip install rightsizer` |
| 3 | 5–6 | 7.50–11.25 | model shot (distributions grow) — riser |
| 4 | 7–8 | 11.25–15.00 | **DROP**: lock-in, `rsz apply --diff` |
| 5 | 9–11 | 15.00–20.63 | Flyte, audit, suggest (one bar each) |
| 6 | 12–13 | 20.63–24.38 | results charts 1 and 2 (one bar each) |
| 7 | 14 | 24.38–26.25 | stats |
| 8 | 15–16 | 26.25–30.00 | end card |

## Beat map (both cuts)

- Cuts on bar lines; inside a shot, reveals on beats (table rows, chips,
  bars) and typing at ~28 chars/s, each keystroke a click SFX.
- Enter keys on beats; progress ticks on 1/16 notes.
- The lock-in of the request is the drop's downbeat; impact + white flash.
- End card logo on a downbeat with the final impact; 2 bars of tail.
