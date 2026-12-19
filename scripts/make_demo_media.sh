#!/usr/bin/env bash
# Build media/demo.mp4 (H.264, 1280x720) and media/demo.gif from the two annotated Jetson runs
# (runs/demo/highway_uk/annotated.mp4 and runs/demo/junction_london/annotated.mp4). Runs inside the
# trafficeye image (ffmpeg). Only re-encodes/cuts the real Jetson output; nothing is redrawn.
set -euo pipefail
cd "$(dirname "$0")/.."
HW=runs/demo/highway_uk/annotated.mp4
LD=runs/demo/junction_london/annotated.mp4
mkdir -p media
ffmpeg -y -loglevel error -i "$HW" -i "$LD" -filter_complex \
  "[0:v]trim=0:${HW_SECONDS:-36},setpts=PTS-STARTPTS,scale=1280:720:flags=area,fps=30,format=yuv420p[a]; \
   [1:v]scale=1280:720:flags=area,fps=30,format=yuv420p[b]; [a][b]concat=n=2:v=1:a=0[v]" \
  -map "[v]" -c:v libx264 -preset slow -crf "${CRF:-24}" -movflags +faststart media/demo.mp4
ffmpeg -y -loglevel error -ss "${GIF_START:-4}" -t "${GIF_SECONDS:-8}" -i "$HW" -vf \
  "fps=10,scale=640:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer:bayer_scale=4" \
  media/demo.gif
ls -la media/demo.mp4 media/demo.gif
ffprobe -v error -show_entries format=duration:stream=codec_name,width,height -of compact media/demo.mp4 2>/dev/null || ffmpeg -hide_banner -i media/demo.mp4 2>&1 | grep -E "Duration|Video:" || true
