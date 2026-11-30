# arXiv manuscript source

The manuscript source is `paper.tex`, with its BibTeX references in `references.bib` and all figures in `figures/`. `reproducibility/` contains the experiment code, dependency list, and aggregate ten-seed results. To compile where a TeX Live installation is available:

```text
pdflatex paper.tex
bibtex paper
pdflatex paper.tex
pdflatex paper.tex
```

Before submitting, add a public code/data-availability URL if one is created and select the appropriate arXiv category. The paper reports synthetic results only. The source figures are copied from seed 23 outputs; the aggregate ten-seed comparison is in `reproducibility/repeated_seed_comparison.json` and `.csv`.

The manuscript makes no claim that the simulated experiment establishes real-world recommendation quality. For a reproducible arXiv source bundle, include `paper.tex`, `references.bib`, `README.md`, and the complete `figures/` and `reproducibility/` directories.
