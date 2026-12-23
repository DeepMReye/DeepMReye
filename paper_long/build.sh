#!/bin/sh
# Build the long report: pdflatex, bibtex, then two more passes for references.
set -e
cd "$(dirname "$0")"
pdflatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null
bibtex main > /dev/null
pdflatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null
pdflatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null
pages=$(pdfinfo main.pdf 2>/dev/null | awk '/^Pages/ {print $2}')
echo "built main.pdf (${pages:-?} pages)"
grep -E "LaTeX Warning: (Reference|Citation).*undefined" main.log || true
