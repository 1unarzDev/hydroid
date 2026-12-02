#!/bin/sh
# usage: ./render.sh <round>   -> renders/r<round>_150.png, r<round>_print.png (100 dpi = 7.16 in print), r<round>_gray.png
set -e
cd "$(dirname "$0")"
~/.cache/hydroid-venv/bin/python make_fig_method.py
pdftoppm -r 150 -png -singlefile fig_method.pdf renders/r$1_150
pdftoppm -r 100 -png -singlefile fig_method.pdf renders/r$1_print
magick renders/r$1_150.png -colorspace Gray renders/r$1_gray.png
