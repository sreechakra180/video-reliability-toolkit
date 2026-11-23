# Submission Package: IETE Journal of Research (Taylor & Francis)

## Paper Details
- **Title**: *Signal-Integrity Analysis and Task-Aware Evidence Verification for Resilient Video Intelligence Systems*
- **ECE Alternative Target**: IETE Journal of Research (Taylor & Francis)
- **First Author**: O. Sree Chakra Reddy (IIIT RK Valley & IIT Madras Dual Degree)
- **Faculty Advisor / Guide**: Dr. D. Venkatesulu (Assistant Professor, Department of ECE, IIIT RK Valley)

## Submission Checklist
1. **Manuscript Format**: Engineering and signal processing standard article (`main.tex`).
2. **Bibliography**: Unified BibTeX file located at `../references.bib`.
3. **Figures**: High-contrast monochrome vector PDF figures in `../figures/`.
4. **Key Scientific Contribution**:
   - 26-dimensional spatio-temporal signal intelligence descriptor.
   - Farnebäck dense optical flow quadratic polynomial motion analysis.
   - High-frequency spatial attenuation (Laplacian variance) and discrete cosine transform (DCT) macroblock blocking metrics.
   - Video sensor transmission distortion and temporal decimation modeling.

## Compilation Instructions
```bash
cd papers/03_IETE
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```
