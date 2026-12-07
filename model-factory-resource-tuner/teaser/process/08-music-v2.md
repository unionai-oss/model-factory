# Music v2: darker, cyberpunk (2026-12-07)

Feedback on v1: "a little too cheery; make it more cyberpunk."

What made v1 cheery, and what replaced it (`src/audio.py`; the picture and the beat grid are unchanged, so
only the audio is re-synthesized and remuxed):

| v1 (cheery) | v2 (darksynth) |
|---|---|
| Am–F–C–G (i–VI–III–VII, the pop loop) | Am(add9)–Fmaj7–Dm7–E7: i–VI–iv–V in A harmonic minor; the G# leading tone gives the noir tension |
| Bright 7-voice trance supersaw pads | 5-voice saws, narrower detune, plus a slow-PWM sub square; pad/arp filter ceilings cut ~40% |
| Off-beat 8th-note bass | Rolling 16th reese bass (detuned saws + square, plucky filter envelope, driven), octave-jump pattern |
| Sweet saw/square plucks | Narrow-pulse arp over harmonic-minor tones with a dotted-8th ping-pong delay |
| Major-sounding stabs on the drop | Gritty detuned-saw lead riff with delayed vibrato (E–D–C / C–B–A / A–C–D / B–G#–E) |
| Clean clap, white-noise hats | Gated-reverb snare/clap backbeat, ring-modulated metallic hats and crash, industrial "clank" accents |
| Bright major-ish chime on lock-in | Inharmonic FM bell (A3 + E4) with a sub thump |
| — | Low detuned drone and "rain" hiss/crackle under the intro, half-time and break |

Spectral centroid of the 60 s mix: 378 Hz -> 258 Hz. Loudness still ~-14 LUFS, true peak <= -1 dBFS.
