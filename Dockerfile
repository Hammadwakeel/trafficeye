# TrafficEye for NVIDIA Jetson (JetPack 6.0 / L4T R36.3). Tested on Jetson Orin Nano 8 GB.
#
# Base image pinned by tag AND digest. 8.3.51 is built on l4t-jetpack r36.3 (CUDA 12.2, TensorRT 8.6.2,
# torch 2.3.0) and matches an L4T R36.3 host; newer ultralytics *-jetson-jetpack6 tags are built on r36.4
# and fail on R36.3 with "CUDA error: device kernel image is invalid". On a JetPack 6.1/6.2 device,
# pass --build-arg BASE=ultralytics/ultralytics:<newer>-jetson-jetpack6 and rebuild the engines.
ARG BASE=ultralytics/ultralytics:8.3.51-jetson-jetpack6@sha256:915c3dffbadde2cff183c125a9cad53dff31f3c3c9f6af1cf2cf8f9217c505d8
FROM ${BASE}

# ffmpeg: H.264 encoding of the annotated video (the base image has none).
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir fastapi==0.115.6 uvicorn==0.32.1 pydantic==2.10.3 lap==0.5.12 onnxslim==0.1.42
# Never let Ultralytics pip-install packages at run time (it would replace onnxruntime-gpu with the CPU build).
ENV YOLO_AUTOINSTALL=false \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY trafficeye ./trafficeye
RUN pip install --no-cache-dir --no-deps .
COPY scripts ./scripts
COPY configs ./configs

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python3 -c "import urllib.request,sys; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=4)" || exit 1
ENTRYPOINT ["trafficeye"]
CMD ["--help"]
