# hydroid-stonefish:1.6 — headless Stonefish 1.6.0 (GPL-3.0) for the T2 truth tier. Built and used locally 2026-12-01.
# Build: docker build --cpuset-cpus=0,1 --memory=3g -t hydroid-stonefish:1.6 .   (~8 min on 2 cores)
# No GPU/display needed: sfdrive uses ConsoleSimulationApp (no GL context); GL/SDL libs are link-time only.
FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake git libglm-dev libsdl2-dev \
    libfreetype6-dev libgl1-mesa-dev pkg-config ca-certificates && rm -rf /var/lib/apt/lists/*
RUN git clone https://github.com/patrykcieslak/stonefish.git /opt/stonefish && cd /opt/stonefish \
    && git checkout e296941d93939f5a37bea6d7483da18b38f5be30 \
    && mkdir build && cd build && cmake .. -DCMAKE_BUILD_TYPE=Release && make -j2 && make install && ldconfig
