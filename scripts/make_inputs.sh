#!/usr/bin/env bash
# Transcode the downloaded Pexels clips (media_in/raw, see media/SOURCES.md) to the 1920x1080 H.264
# "camera" inputs used by the configs. Runs inside the trafficeye image (has ffmpeg).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p media_in
ffmpeg -y -loglevel error -i media_in/raw/pexels_2103099.mp4 -vf scale=1920:1080:flags=area -an \
  -c:v libx264 -preset slow -crf 18 -pix_fmt yuv420p media_in/highway_uk_1080p.mp4
ffmpeg -y -loglevel error -i media_in/raw/pexels_5030848.mp4 -vf scale=1920:1080:flags=area -an \
  -c:v libx264 -preset slow -crf 18 -pix_fmt yuv420p media_in/junction_london_1080p.mp4
ls -la media_in
