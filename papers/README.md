# Academic Publications Suite

**Principal Author**: O. Sree Chakra Reddy  
*Rajiv Gandhi University of Knowledge Technologies, RK Valley (IIIT RKV) & Indian Institute of Technology Madras (IITM Dual Degree Program)*  
**Supervisor / Mentor**: Dr. D. Venkatesulu  
*Assistant Professor, Department of Electronics and Communication Engineering (ECE), Rajiv Gandhi University of Knowledge Technologies, RK Valley (IIIT RKV), Andhra Pradesh, India*  

---

## Targeted Journal Pipeline

This repository contains four distinct manuscripts tailored to their respective editorial scopes, formatting guidelines, and review standards:

| Journal | Venue Profile | Folder | Focus & Framing |
|---|---|---|---|
| **TMLR** (*Transactions on Machine Learning Research*) | Primary Target (Top-Tier ML) | [`papers/01_TMLR/`](./01_TMLR/) | Task-conditioned reliability prediction, Expected Calibration Error (ECE) reduction (0.107 to 0.031), AUROC (0.981), GroupKFold cross-validation preventing data leakage, and adaptive physical recovery. |
| **JAIR** (*Journal of Artificial Intelligence Research*) | Alternative Target (General AI) | [`papers/02_JAIR/`](./02_JAIR/) | Decision-theoretic foundation, multi-objective utility maximization under uncertainty, selective inference with principled reject options, bounded rationality, and token economic optimization. |
| **IETE Journal of Research** (*Taylor & Francis*) | ECE / Signal Processing Alternative | [`papers/03_IETE/`](./03_IETE/) | 26-D spatio-temporal signal processing: Farnebäck optical flow polynomials, Laplacian high-frequency attenuation, PTS timestamp jitter, DCT compression blockiness, and visual sensor degradation. |
| **JOSS** (*Journal of Open Source Software*) | Open-Source Software Paper | [`papers/04_JOSS/`](./04_JOSS/) | Developer-grade Python infrastructure: architecture, REST API, Streamlit console, reproducibility protocols, mock/live provider adapters, and complete unit testing suite. |

---

## Directory Organization

```
papers/
├── README.md                           # This overview and journal submission roadmap
├── references.bib                      # Unified, verified BibTeX database
├── generate_paper_figures.py           # Publication-quality B&W/grayscale figure generator
├── figures/                            # 300 DPI high-contrast vector PDF & PNG figures
│   ├── fig1_calibration_reliability.pdf / .png
│   ├── fig2_roc_curves.pdf / .png
│   ├── fig3_recovery_policy_tradeoff.pdf / .png
│   ├── fig4_feature_ablation.pdf / .png
│   └── fig5_cross_model_tiers.pdf / .png
├── 01_TMLR/
│   ├── main.tex                        # Full LaTeX manuscript formatted for TMLR
│   └── README.md                       # Submission checklist and compilation instructions
├── 02_JAIR/
│   ├── main.tex                        # Full LaTeX manuscript formatted for JAIR
│   └── README.md                       # Submission checklist and compilation instructions
├── 03_IETE/
│   ├── main.tex                        # Full LaTeX manuscript formatted for IETE Journal of Research
│   └── README.md                       # Submission checklist and compilation instructions
└── 04_JOSS/
    ├── paper.md                        # JOSS markdown manuscript
    ├── paper.bib                       # JOSS BibTeX bibliography
    └── README.md                       # JOSS submission checklist & review guidelines
```

---

## High-Contrast Monochrome Aesthetic ("White and Black")

All figures are compiled in strict **high-contrast grayscale/black-and-white** with distinct line styles (`solid`, `dashed`, `dashdot`, `dotted`), explicit geometric markers (`circle`, `square`, `triangle`), and hatched bars (`//`, `\\`, `xx`). This ensures zero information loss in monochrome print journals or grayscale photocopies.
