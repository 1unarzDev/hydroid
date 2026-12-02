#!/bin/sh
# Image: see Dockerfile (pinned Stonefish commit e296941d). Build sfdrive inside the hydroid-stonefish:1.6 image (Dockerfile alongside). Output: ./sfdrive (runs in the image).
set -e
cd "$(dirname "$0")"
docker run --rm --cpus=2 --memory=3g -u "$(id -u):$(id -g)" -v "$PWD:/w" -w /w hydroid-stonefish:1.6 \
  g++ -O2 -std=c++17 -DBT_EULER_DEFAULT_ZYX -DBT_USE_DOUBLE_PRECISION -I/usr/local/include/Stonefish \
  -I/usr/include/SDL2 -I/usr/include/freetype2 sfdrive.cpp -o sfdrive -lStonefish -lSDL2 -lfreetype -lOpenGL -lGLX
