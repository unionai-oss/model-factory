#!/usr/bin/env bash
# Render one or both cuts end to end: events -> audio -> frames -> mp4 (+ poster).
#   ./build.sh            # both cuts
#   ./build.sh 30         # one cut
set -euo pipefail
cd "$(dirname "$0")"
OUT=../out
WORKERS=${WORKERS:-6}
for CUT in "${@:-30 60}"; do
  for C in $CUT; do
    node events.js "$C" > "$OUT/events-$C.json"
    uv run --with numpy --with scipy python audio.py "$C"
    rm -rf "$OUT/frames/$C"
    node render.js "$C" --workers "$WORKERS"
    ffmpeg -y -loglevel error -framerate 30 -i "$OUT/frames/$C/f_%05d.jpg" -i "$OUT/audio-$C.wav" \
      -c:v libx264 -preset slow -crf 18 -maxrate 4800k -bufsize 9600k -pix_fmt yuv420p -profile:v high -tune film \
      -c:a aac -b:a 256k -ar 48000 -movflags +faststart -shortest "$OUT/rightsizer-teaser-${C}s.mp4"
    # poster: the request locking in (drop), a frame where everything has landed
    POSTER_T=$([ "$C" = 30 ] && echo 12.8 || echo 20.3)
    ffmpeg -y -loglevel error -ss "$POSTER_T" -i "$OUT/rightsizer-teaser-${C}s.mp4" -frames:v 1 "$OUT/rightsizer-teaser-${C}s-poster.png"
    ls -la "$OUT/rightsizer-teaser-${C}s.mp4"
  done
done
