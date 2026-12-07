#!/usr/bin/env bash
# Render cuts end to end: events -> audio -> frames -> mp4 (+ poster).
#   ./build.sh            # the 30 s and 60 s rightsizer cuts
#   ./build.sh 30         # one cut
#   ./build.sh 150        # the RightSize Bench cut (80 bars, 150 s) -> out/rightsize-bench-teaser.mp4
set -euo pipefail
cd "$(dirname "$0")"
OUT=../out
WORKERS=${WORKERS:-6}

# output name and poster time (s) per cut
name_for() { case "$1" in 150) echo "rightsize-bench-teaser" ;; *) echo "rightsizer-teaser-${1}s" ;; esac; }
poster_for() {
  case "$1" in
    30) echo 12.8 ;;    # the request locking in (drop), settled
    60) echo 20.3 ;;
    150) echo 62.8 ;;   # the lock-in on the first drop, all three picks landed
    *) echo 1 ;;
  esac
}

for CUT in "${@:-30 60}"; do
  for C in $CUT; do
    NAME=$(name_for "$C")
    node events.js "$C" > "$OUT/events-$C.json"
    uv run --with numpy --with scipy python audio.py "$C"
    rm -rf "$OUT/frames/$C"
    node render.js "$C" --workers "$WORKERS"
    ffmpeg -y -loglevel error -framerate 30 -i "$OUT/frames/$C/f_%05d.jpg" -i "$OUT/audio-$C.wav" \
      -c:v libx264 -preset slow -crf 18 -maxrate 4800k -bufsize 9600k -pix_fmt yuv420p -profile:v high -tune film \
      -c:a aac -b:a 256k -ar 48000 -movflags +faststart -shortest "$OUT/$NAME.mp4"
    ffmpeg -y -loglevel error -ss "$(poster_for "$C")" -i "$OUT/$NAME.mp4" -frames:v 1 "$OUT/$NAME-poster.png"
    ls -la "$OUT/$NAME.mp4"
  done
done
