Temporal Gaussian Splatting (TGS) - Paper scaffold

Files:
- `TGS_CVPR2026_Paper.tex` : LaTeX source for the TGS paper
- `egbib.bib` : minimal bibliography used by the paper

Build (requires TeX Live / latexmk):

# Quick (recommended during editing)
latexmk -pdf TGS_CVPR2026_Paper.tex

# Manual sequence (pdflatex + bibtex)
pdflatex -interaction=nonstopmode TGS_CVPR2026_Paper.tex
bibtex TGS_CVPR2026_Paper
pdflatex -interaction=nonstopmode TGS_CVPR2026_Paper.tex
pdflatex -interaction=nonstopmode TGS_CVPR2026_Paper.tex

Notes:
- Place figures under `figures/` relative to this directory (e.g. `figures/teaser.pdf`).
- The bibliography file `egbib.bib` contains stub entries; update with full citations before submission.
