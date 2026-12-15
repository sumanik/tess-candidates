#!/bin/sh
# Rebuild the paper PDF, checksums and zip archive from this folder (needs pdflatex with AASTeX 6.31).
set -e
cd "$(dirname "$0")"
B=$(mktemp -d)
cp paper/paper.tex figures/fig_*.pdf "$B"/
(cd "$B" && pdflatex -interaction=nonstopmode paper.tex >/dev/null && pdflatex -interaction=nonstopmode paper.tex >/dev/null)
cp "$B"/paper.pdf paper/paper.pdf && cp "$B"/paper.pdf TESS_candidates_paper.pdf
find . -type f ! -name SHA256SUMS ! -name '*.zip' ! -path './.git/*' | sort | xargs sha256sum > SHA256SUMS
cd .. && rm -f tess-candidates-release.zip && zip -qr tess-candidates-release.zip release -x 'release/.git/*'
