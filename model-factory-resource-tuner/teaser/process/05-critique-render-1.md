# Round 5: critique of render 1 (30 s cut)

Method: `ffmpeg -vf fps=1,tile=5x6` contact sheet of the encoded MP4, two
full-resolution frames (9.6 s model shot, 17.8 s audit), `ebur128` loudness,
and an RMS envelope (50 ms windows) around the drop and the end impact.

## What works

- The arc reads at a glance: red OOMKilled -> idle chart -> title -> install
  -> distributions -> lock-in -> rightsizer surfaces -> numbers -> brand.
- Drop sync: RMS falls to -27 dB in the 1/8-note "breath" (11.0–11.2 s), then
  jumps to -9 dB exactly at 11.25 s, the frame the request locks in. The end
  impact lands at 26.25 s with the logo; the tail fades to -88 dB by 29.9 s.
- Loudness: -14.0 LUFS integrated, -1.5 dBTP, LRA 5.3 LU; per-bar RMS
  climbs from -20 dB (intro) to -12/-13 dB (drop), so there is an arc.

## What is weak (and the fix)

1. **HUD pill sits on the terminal/editor text** at top left (covers `from`
   on the model shot, the titlebar on audit). → HUD moved to top right, where
   left-aligned code never reaches.
2. **Memory axis labels collide** ("512Mi768Mi") because neighbouring cells
   were both labelled. → Label every other cell: 256Mi, 512Mi, 1Gi, 2Gi, 8Gi, 64Gi.
3. **`rsz audit` and `rsz suggest` pan too far right**, so the first
   characters of each row are cut off (the key column is the point of the
   audit). The audit's rx+ry combination also slopes lines ~4° — too steep for
   a table. → Flatter camera (rx 2–3°), focus kept on the left/top; rows
   start earlier in the fast cut so the table fills the frame before the cut.
4. **30 s stats shot**: tiles arrive one per beat, so the fourth lands 0.4 s
   before the cut and is unreadable. → Half-beat spacing; all four land in the
   first beat and a half and hold.
5. **"On its own." over the code cell** competes with the code behind it.
   → Darker, slightly blurred stage under that card.
6. **File size**: 48 MB for 30 s at CRF 18 (film grain is expensive to
   encode). → `-maxrate 4800k -bufsize 9600k`, grain opacity 9% -> 6.5%.
7. End-card fine print ("design preview") at 22 px grey was barely
   readable. → 26 px, brighter.

Not changed (considered): the shimmer of tiny bars before the distributions
grow reads as "thinking" in motion, though it looks like noise in a still.
