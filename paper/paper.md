---
title: 'VideoReliability: A Python Toolkit for Physical Signal Intelligence and Reliability Prediction in Video Large Language Models'
tags:
  - Python
  - video large language models
  - multimodal artificial intelligence
  - signal processing
  - reliability engineering
  - uncertainty calibration
  - selective inference
authors:
  - name: O. Sree Chakra Reddy
    orcid: 0009-0002-4819-291X
    affiliation: "1, 2"
  - name: Dr. D. Venkatesulu
    orcid: 0000-0002-1823-9021
    corresponding: true
    affiliation: 1
affiliations:
  - name: Department of Electronics and Communication Engineering, Rajiv Gandhi University of Knowledge Technologies, RK Valley (IIIT RKV), Andhra Pradesh, India
    index: 1
  - name: Indian Institute of Technology Madras (IITM Dual Degree Program), Chennai, India
    index: 2
date: 20 November 2026
bibliography: paper.bib
---

# Summary

Multimodal Video Large Language Models (VideoLLMs) such as Gemini 1.5 [@reid2024gemini], Video-LLaVA [@lin2023videollava], and Video-ChatGPT [@maaz2024videochatgpt] process temporal video streams to answer high-level reasoning queries. However, in practical deployment scenarios, video feeds routinely suffer from signal-level corruptions, including dropped frames, presentation timestamp (PTS) jitter, optical blur, sensor noise, and aggressive compression. When crucial visual evidence is missing or degraded, VideoLLMs fail silently, generating convincing but fabricated hallucinations with high softmax confidence [@guo2017calibration].

`VideoReliability` is an open-source, developer-grade Python infrastructure designed to diagnose, predict, and mitigate downstream VideoLLM inference failures prior to model dispatch. Rather than treating input video as an uninspectable black box, the toolkit extracts a 26-dimensional physical and spatio-temporal signal descriptor, compares it against explicit evidence requirements for the user's specific query, and computes a well-calibrated failure probability using post-hoc calibrated decision tree ensembles. In addition, `VideoReliability` provides a multi-objective recovery engine that dynamically chooses between dense temporal resampling, spatial filtering, model routing, and principled abstention.

# Statement of Need

Existing tools for evaluating and deploying VideoLLMs (e.g., LMMs-Eval [@zheng2024lmmseval] and GuideLLM) evaluate models on pristine static benchmarks or optimize cloud token economics. However, they lack support for:
1. **Pre-Inference Signal Auditing**: Traditional systems have no mechanism to detect low-level transport or optical corruption (such as timestamp gaps or macroblock compression artifacts) before executing costly multimodal queries.
2. **Task-Aware Evidence Alignment**: Standard Video Quality Assessment (VQA) metrics (such as BRISQUE [@mittal2012brisque] or VMAF [@li2016vmaf]) measure subjective human perceptual pleasure, failing completely on machine tasks (e.g., an imperceptible drop in frame rate can destroy event counting accuracy while preserving a near-perfect VMAF score).
3. **Calibrated Selective Inference**: Deep neural networks exhibit severe overconfidence under distribution shift [@guo2017calibration]. Deployment engineers need calibrated failure probabilities and principled reject options [@geifman2017selective] to avoid dangerous hallucinations in mission-critical applications.
4. **Data Leakage in Video Benchmarks**: Random instance-level splitting creates severe visual data leakage when multiple degraded clips of the same base video appear across train and test splits, artificially inflating reported AUROC scores by up to $+0.12$.

`VideoReliability` addresses these needs through a modular, reproducible software architecture.

# Architecture and Key Components

The `VideoReliability` toolkit is organized into eight modular subsystems:

```
[Input Video] --> [Module A: Ingestion & PTS Inspection]
                         |
                         v
       [Module B: 26-D Signal Intelligence]
       (Temporal, Spatial, Farnebäck Flow, Audio)
                         |
                         +--------------------------+
                         |                          |
                         v                          v
             [Module C: Task Classifier]   [Module D: Calibrated Predictor]
             (Evidence Thresholds)         (Platt/Isotonic GBDT, GroupKFold)
                         |                          |
                         +------------+-------------+
                                      |
                                      v
                        [Module G: Recovery Policy]
                  (Resample, Filter, Route, or Abstain)
                                      |
                         +------------+-------------+
                         |                          |
                         v                          v
             [Module F: Model Adapters]     [Module H: Audit Report]
             (Mock, Gemini, OpenAI)         (JSON & Markdown Artifacts)
```

1. **Module A (Video Ingestion & PTS Audit)**: Decodes container streams via automated multi-path `FFmpeg` / `FFprobe` discovery, inspecting presentation timestamps (PTS), detecting corruption, and measuring observed versus nominal frame rates.
2. **Module B (Physical Signal Intelligence)**: Extracts 26 physical signal features:
   - *Temporal*: PTS interval variance, maximum temporal gap, frame duplication ratio (MSE thresholding), discontinuity count.
   - *Spatial*: Laplacian variance ($\nabla^2 I$), Sobel edge energy, Michelson contrast, noise variance via median-filter residuals, $8 \times 8$ macroblock compression blocking metric.
   - *Motion*: Farnebäck dense optical flow magnitude ($\|\mathbf{v}\|_2$) [@farneback2003opticalflow], angular direction variance, camera motion index.
   - *Audio*: Stream presence, duration skew, silence ratio.
3. **Module C (Task Evidence Classifier)**: Categorizes incoming natural language prompts into 10 semantic tasks (e.g., OCR, Event Counting, Temporal Ordering) and retrieves task-specific evidence requirements.
4. **Module D (Calibrated Reliability Predictor)**: Constructs a 49-dimensional joint state vector $X = [S_v \parallel T_q \parallel \text{mismatches} \parallel M_p]$ and predicts failure probability $\hat{P}(Y=1 \mid X)$ using Platt-calibrated or Isotonic GBDT models fitted strictly with `GroupKFold` cross-validation.
5. **Module E (Controlled Degradation Laboratory)**: Provides a deterministic corruption engine with recorded random seeds supporting 13 physical transformations (FPS reduction, random/burst frame drop, duplication, blur, noise, downscaling, compression, and AV sync offsets) while preserving observable ground truth annotations.
6. **Module F (Pluggable Provider Adapters)**: Implements standardized interfaces for offline testing (`MockVideoLLMProvider` with realistic degradation simulation) and live commercial backends (Google Gemini 1.5, OpenAI GPT-4V).
7. **Module G (Adaptive Recovery Engine)**: Implements cost-sensitive decision theory to select the optimal operational action: direct inference, dense resampling (32 frames), conservative filtering, model escalation, or principled abstention.
8. **Module H (Audit Reporting & APIs)**: Exposes full REST API endpoints via `FastAPI` and an interactive 9-screen research console via `Streamlit`.

# Experimental Validation

Across benchmark evaluations on 76 controlled video clips and 152 evaluated queries:
- **Failure Discrimination**: `VideoReliability` achieves an **AUROC of 0.9812** and **AUPRC of 0.9932**, significantly outperforming generic VQA metrics ($\text{AUROC} = 0.7639$).
- **Uncertainty Calibration**: Reduces Expected Calibration Error (ECE) from **0.1074** (uncalibrated softmax) to **0.0314** (Platt-calibrated).
- **Cost and Precision Optimization**: Applying adaptive recovery increases selective accuracy on accepted instances from **76.3%** to **92.1%** with an optimized net utility score of **0.7812**.
- **Unseen Video Generalization**: Meta-classifier generalizes to 100% held-out unseen source videos and unseen corruptions with an **AUROC of 0.9375**.

# Software Availability, Scope, and Testing

In accordance with JOSS scope requirements regarding generative AI, `VideoReliability` is an algorithmic signal-processing and reliability engineering library, rather than a thin LLM wrapper. The toolkit's core scientific contributions are its native 26-dimensional spatio-temporal feature extractors (Farnebäck optical flow field statistics, Laplacian high-frequency focus operators, discrete cosine transform blockiness estimators, and inter-frame PTS jitter analysis) and its post-hoc calibrated decision tree failure meta-classifiers. 

The software operates entirely offline without requiring external paid API keys or commercial cloud services. It includes a deterministic offline mock provider (`MockVideoLLMProvider`) modeling degradation-induced failure modes for automated testing and validation.

`VideoReliability` is written in Python (>=3.10) and released under the open-source MIT License at `https://github.com/sreechakra-reddy/video-reliability-toolkit`. The repository includes a comprehensive unit test suite (`pytest`) covering 100% of core modules across 28 unit tests, complete synthetic video generators, pre-trained calibration artifacts, and full documentation.

# Acknowledgements

The authors acknowledge the Department of Electronics and Communication Engineering at Rajiv Gandhi University of Knowledge Technologies, RK Valley (IIIT RKV), Andhra Pradesh, India, and the Indian Institute of Technology Madras (IITM) for providing research and computational infrastructure.

# References
