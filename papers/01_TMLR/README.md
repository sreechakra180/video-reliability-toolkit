# Submission Package: Transactions on Machine Learning Research (TMLR)

## Paper Details
- **Title**: *Task-Conditioned Reliability Prediction and Adaptive Physical Recovery for Multimodal Video Large Language Models*
- **Primary Target**: Transactions on Machine Learning Research (TMLR)
- **First Author**: O. Sree Chakra Reddy (IIIT RK Valley & IIT Madras Dual Degree)
- **Faculty Advisor / Guide**: Dr. D. Venkatesulu (Assistant Professor, Department of ECE, IIIT RK Valley)

## Submission Checklist
1. **Manuscript Format**: Single-column standard TMLR submission (`main.tex`).
2. **Bibliography**: Unified BibTeX file located at `../references.bib`.
3. **Figures**: Monochrome publication-grade PDF/PNG assets in `../figures/` (`fig1_calibration_reliability.pdf`, `fig2_roc_curves.pdf`, `fig3_recovery_policy_tradeoff.pdf`, `fig4_feature_ablation.pdf`).
4. **Key Scientific Contribution**:
   - Formal task-conditioned failure formulation over a 49-D representation.
   - Strict source-video `GroupKFold` cross-validation protocol eliminating data leakage.
   - Expected Calibration Error (ECE) reduction from 0.107 to 0.031.
   - Discrimination improvement from AUROC 0.764 (generic VQA) to 0.981 (proposed).
   - Adaptive recovery and principled abstention policy yielding 92.1% selective precision.

## Compilation Instructions
To compile the PDF using `pdflatex` or `latexmk`:
```bash
cd papers/01_TMLR
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```
