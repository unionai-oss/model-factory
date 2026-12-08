# Round 6: critique of render 2 (both cuts)

Method: 1 fps contact sheets of the 60 s MP4 (0.5–29.5 s and 30.5–59.5 s),
eight consecutive frames across the drop cut (18.70–18.93 s), re-rendered
check stills of the changed shots, plus loudness again
(both cuts: -14.0 LUFS, -1.4/-1.5 dBTP). Sizes after round 5: 18 MB (30 s),
36 MB (60 s).

## Round-5 fixes, verified

HUD now top right and clear of code; memory axis labels no longer collide;
the audit key column stays in frame; the 30 s stats land all four tiles and
hold; files under the 40 MB budget.

## What is weak (and the fix)

1. **The drop's flash is milky.** Frames 0.1–0.26 s after the lock-in are
   washed grey (white flash τ = 110 ms plus a light-leak spike in screen
   blend). The drop should *punch*, not fog. → Flash τ 50 ms, leak spike
   0.55 → 0.4 with τ 130 ms; the montage cuts get a shorter, smaller flash.
2. **Terminal shots in the 60 s cut float in empty space.** `pip install`
   (7.5–11 s), `rsz audit` and `rsz suggest` framed the whole upper screen
   with the text block small and the lower half black. → Cameras pushed in
   (z 380–400 on pip, 300→390 on audit) and centred on the text block; the
   suggest dolly ends on the pull-request card.
3. **Pre-growth "thinking" shimmer** on the distributions read as random
   noise bars in the 60 s cut (it shows for ~1.5 s there). → Amplitude
   0.5 → 0.22.
4. **Copy error**: the audit footer said "no dollars leave this laptop", which
   is meaningless (and the trailer deliberately shows no dollars). The spec
   says audit runs in-process estimators and no data leaves the machine
   unless a remote estimator is configured. → "no data leaves this machine".

## Checked and kept

- Every number on screen against the sources once more: 44.6 and 6.7–12.8
  (abstract), 67.8 / 21.5 / 12.4 and 4.0 → 0.9 first-attempt failures
  (k8s-3 table + `research_log/.../rt3-train-2.md`, new-heldout/job),
  24.6 / 12.6, 7 of 7, p = 0.016 (private holdout), 32,082 + 9,795 = 41,877
  runs, 33 + 33 = 66 families.
- Code on screen: `job.py` is the paper's prompt verbatim; the Flyte snippet
  is flyte.md §0 (split over lines, a concrete `.run(...)` call); the toml
  uses SPEC §6.5's chain/member syntax; the notebook cell uses the published
  inference file's API (`RightSizePointer.from_pretrained`, `.probabilities`,
  `.request`).
- The 30 s audit table holds only ~0.8 s before the cut; it reads as "a real
  report" rather than something to study, which is the 30 s cut's job.
