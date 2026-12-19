#!/usr/bin/env bash
# Download the two Pexels clips (Pexels License, see media/SOURCES.md) into media_in/raw (not committed).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p media_in/raw
curl -fL -o media_in/raw/pexels_2103099.mp4 https://videos.pexels.com/video-files/2103099/2103099-uhd_2560_1440_30fps.mp4
curl -fL -o media_in/raw/pexels_5030848.mp4 https://videos.pexels.com/video-files/5030848/5030848-uhd_2560_1440_30fps.mp4
