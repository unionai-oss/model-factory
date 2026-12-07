# Round 7: final check

- `ffprobe`: 30s cut 30.000 s, 60s cut 60.000 s; H.264 1920x1080 30 fps,
  yuv420p; AAC 48 kHz stereo; 18.1 MB and 36.1 MB (about 4.8 Mbps).
- Loudness (ffmpeg `ebur128`): both cuts -14.0 LUFS integrated, true peak
  -1.4 / -1.5 dBTP, no clipping; the end fades to silence.
- Stills: 1 fps contact sheet of the final 30 s cut, eight frames across the
  60 s drop cut (one white frame on the downbeat, clear by the next frame),
  and both posters.
- Poster fix found at this stage: the build had grabbed the 60 s poster
  mid-animation ("On its own." still unblurring), and the 30 s poster at a
  time that falls in the next shot. Both posters are now taken from the
  settled lock-in (12.8 s and 20.3 s).
