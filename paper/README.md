# Paper Draft (`paper/`)

This directory contains an Overleaf- and arXiv-ready LaTeX draft (`main.tex` and `refs.bib`) summarizing experiments `01`–`08`.

## Compiling

Pre-exported vector PDFs live in `paper/figures/` (regenerated from `../results/figures/` via `python paper/export_pdfs.py`). To compile locally or on Overleaf:

```bash
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

Before submitting publicly:
1. Confirm the `\author{Yahia KEMARI}` line in `main.tex` (and add affiliation/email if required by the venue, or anonymize for double-blind review).
2. Double-check `refs.bib` entries for any conference camera-ready updates.
