#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p tmp/pdfs/pages
gs -q -dNOPAUSE -dBATCH -sDEVICE=png16m -r110 \
  -sOutputFile=tmp/pdfs/pages/page-%02d.png \
  output/HPC_LLM_Inference_Report.pdf
