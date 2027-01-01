# Paper Draft (`paper/`)

This directory contains an Overleaf- and arXiv-ready LaTeX draft (`main.tex` and `refs.bib`) summarizing experiments `01`–`08`.

## Compiling

No local TeX compiler was required to generate the draft. To compile locally or on Overleaf:

```bash
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

Before submitting publicly:
1. Replace `\author{Anonymous Submission}` in `main.tex` with final author details (or keep anonymous for double-blind review).
2. Optionally convert SVGs from `../results/figures/` to PDF (e.g., `rsvg-convert -f pdf` or Inkscape) and embed them via `\includegraphics`.
3. Double-check `refs.bib` entries for any conference camera-ready updates.
