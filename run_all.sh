#!/usr/bin/env bash
set -euo pipefail

python3 src/pta_noise_budget.py
python3 src/metric_transforms.py
python3 src/planetary_projection.py
python3 tests/verify_all.py

if command -v pdflatex >/dev/null 2>&1; then
  (
    cd paper
    pdflatex -interaction=nonstopmode physicist_universal_calendar_en.tex
    pdflatex -interaction=nonstopmode physicist_universal_calendar_en.tex
    rm -f *.aux *.log *.out
  )
fi

echo "Build & verification complete. Outputs updated in data/, figures/, and paper/."
