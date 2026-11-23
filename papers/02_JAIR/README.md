# Submission Package: Journal of Artificial Intelligence Research (JAIR)

## Paper Details
- **Title**: *A Decision-Theoretic Framework for Predicting and Mitigating Multimodal Video Large Language Model Failures*
- **Alternative Target**: Journal of Artificial Intelligence Research (JAIR)
- **First Author**: O. Sree Chakra Reddy (IIIT RK Valley & IIT Madras Dual Degree)
- **Faculty Advisor / Guide**: Dr. D. Venkatesulu (Assistant Professor, Department of ECE, IIIT RK Valley)

## Submission Checklist
1. **Manuscript Format**: Comprehensive AI methodology paper (`main.tex`).
2. **Bibliography**: Unified BibTeX file located at `../references.bib`.
3. **Figures**: Monochrome vector PDF figures in `../figures/`.
4. **Key Scientific Contribution**:
   - Formal decision-theoretic framework for multimodal selective classification under physical video degradation.
   - Distinction between aleatoric physical signal deficit and epistemic model reasoning error.
   - Multi-objective utility optimization balancing selective accuracy, latency, and token economic costs.
   - Bounded rationality and cost-sensitive principled reject options.

## Compilation Instructions
```bash
cd papers/02_JAIR
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```
