#!/usr/bin/env bash
# One command: regenerate figures/tables/macros from a results directory and compile.
#   paper/build.sh                         # repo results/ (legacy names, dev)
#   paper/build.sh <final-run>/results     # bench/final.py output (warns if not a final, full, clean run)
#   FINAL=1 paper/build.sh <dir>           # also switch off the red TODO-FINAL colouring (\finalnumstrue)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; root="$(dirname "$here")"
if [ $# -ge 1 ]; then export PAPER_RESULTS="$(cd "$1" && pwd)"; fi
"$root/.venv/bin/python" "$here/make_figs.py"
cd "$here"
tex="${TECTONIC:-$HOME/.local/bin/tectonic}"
if [ "${FINAL:-0}" = 1 ]; then
  left=$(grep -c '\\TODO{' main.tex || true)
  [ "$left" -gt 0 ] && echo "WARNING: $left \\TODO notes left in main.tex (hidden in the final build)"
  printf '\\finalnumstrue\n' > finalflag.tex
  trap 'rm -f finalflag.tex' EXIT
  "$tex" --keep-intermediates --keep-logs main.tex 2>&1 | grep -v Fontconfig | grep -v Underfull || true
  rm -f finalflag.tex
else
  "$tex" --keep-intermediates --keep-logs main.tex 2>&1 | grep -v Fontconfig | grep -v Underfull || true
fi
grep -n 'Overfull\|Undefined control\|undefined references' main.log 2>/dev/null || true
pdfinfo main.pdf | grep Pages
