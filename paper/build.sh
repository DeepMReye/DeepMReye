#!/usr/bin/env bash
# Build the COSYNE abstract (now three pages) and verify the page count.
set -euo pipefail
cd "$(dirname "$0")"

echo "== pdflatex (pass 1) =="
pdflatex -interaction=nonstopmode main.tex > /dev/null

echo "== bibtex =="
bibtex main > /dev/null 2>&1 || true

echo "== pdflatex (pass 2) =="
pdflatex -interaction=nonstopmode main.tex > /dev/null

echo "== pdflatex (pass 3) =="
pdflatex -interaction=nonstopmode main.tex > /dev/null

PAGES=$(pdfinfo main.pdf 2>/dev/null | awk '/Pages:/ {print $2}')
if [ -z "$PAGES" ]; then
  PAGES=$(python3 -c "import pypdf; print(len(pypdf.PdfReader('main.pdf').pages))" 2>/dev/null || echo "0")
fi

echo "Output: paper/main.pdf ($PAGES pages)"

if [ "$PAGES" -gt 3 ]; then
  echo "ERROR: Abstract exceeds three pages ($PAGES pages)!" >&2
  exit 1
elif [ "$PAGES" -lt 3 ]; then
  echo "NOTE: Abstract is $PAGES page(s); up to 3 are allowed."
else
  echo "SUCCESS: 3 pages."
fi
