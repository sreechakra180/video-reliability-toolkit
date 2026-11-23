# Novelty Audit: Video Intelligence Reliability Infrastructure

## Purpose of this Audit
In accordance with Rule 6 ("Do not claim novelty until you complete a prior-art audit") and Phase 0 guidelines, this document formally demarcates:
1. What has already been solved in the literature and industry.
2. What components we adopt as baselines or established engineering practices.
3. What is genuinely novel, unaddressed, or unsolved.
4. The falsifiable scientific hypotheses governing our contributions.

---

## 1. What Has Already Been Solved (Prior Art Boundaries)

We explicitly **do not** claim novelty for the following components:

### A. Low-Level Physical Video Feature Extraction
- **Solved Problem**: Extracting spatial sharpness (Laplacian variance), contrast/exposure histograms, dense/sparse optical flow (Farneback, Lucas-Kanade), natural scene statistics (BRISQUE/NIQE), and container metadata (nominal FPS, codecs, bitrates).
- **Established Tooling**: OpenCV, FFmpeg/libavformat, scikit-image.
- **Our Position**: These are foundational sensor and signal-processing primitives. We adopt them as deterministic feature extractors, not novel discoveries.

### B. Perceptual Video Quality Assessment (VQA)
- **Solved Problem**: Predicting human visual quality ratings (MOS) under compression artifacts, scaling, and noise (e.g., PSNR, SSIM, VMAF, CP-LLM).
- **Our Position**: Perceptual quality assessment predicts human satisfaction. We show empirically that generic perceptual VQA scores correlate poorly with downstream machine task success (e.g., a video can have low perceptual quality but sufficient high-contrast text for OCR, or high perceptual quality with dropped critical action frames). Generic VQA is used purely as a **comparative baseline**.

### C. Large Multimodal Model Evaluation Frameworks
- **Solved Problem**: Evaluating VideoLLMs across standardized QA datasets with fixed prompts and token scoring (e.g., LMMs-Eval, Video-ChatGPT, Video-MMLU).
- **Our Position**: Standardized benchmarking is established. We use existing benchmark task taxonomy as a baseline for task categorization.

### D. Multi-Pass Sampling Perturbations for Uncertainty
- **Solved Problem**: Probing frozen models multiple times with shifted frame sampling offsets to detect instability (PhaseGuard+).
- **Our Position**: PhaseGuard+ established that temporal sampling phase impacts answer consistency. However, PhaseGuard+ requires multiple model inference calls per video query. We treat PhaseGuard+'s stability metric as a **competitive baseline** to compare against our pre-inference signal predictor.

### E. Model Routing and Serving Infrastructure
- **Solved Problem**: Latency and throughput benchmarking of LLM/VLM servers (GuideLLM) and cost-based model tiering.
- **Our Position**: Serving optimization is established systems engineering. We integrate with these concepts to provide cost-aware decision thresholds.

---

## 2. What Remains Unsolved (The Genuine Research Gap)

Based on our empirical literature audit, the following specific capabilities remain absent from both academic literature and commercial developer tools:

### Gap 1: Pre-Inference Task-Conditioned Failure Prediction
- **Deficiency in Existing Work**: Current systems discover failure *after* running expensive multimodal inference—either via post-hoc verification, self-consistency polling, or prompt-based reflection. Generic VQA models do not take the user's specific prompt or task type into account.
- **Unaddressed Problem**: Given a video $V$, a task $T$ (e.g., action ordering, fine-grained object interaction, small-text OCR), and a model profile $M$, can we predict the probability of inference failure $P(\text{failure} \mid V, T, M)$ *strictly prior to sending frames to the multimodal API*, using low-overhead physical and temporal signal features?

### Gap 2: Physical Temporal Integrity vs. Abstract Token Sequences
- **Deficiency in Existing Work**: Current VideoLLM literature assumes frames are an ideal temporal sequence $\{f_1, f_2, \dots, f_k\}$. In real-world video pipelines, streams exhibit frame duplication, burst packet loss, variable frame intervals (VFR jitter), dropped motion phases, and optical flow discontinuities.
- **Unaddressed Problem**: How do specific physical temporal defects (e.g., duplication ratio, inter-frame interval variance, flow acceleration spikes) quantitatively propagate through attention mechanisms to cause specific failure modes (e.g., hallucinated sequence reversals or counting errors)?

### Gap 3: Task-Specific Signal Affordances vs. Uniform Quality
- **Deficiency in Existing Work**: Existing pipelines either feed a fixed uniform frame rate (e.g. 1 FPS) or apply uniform super-resolution/enhancement.
- **Unaddressed Problem**: Different video understanding tasks exhibit orthogonal signal requirements:
  - Small-text OCR requires high spatial resolution and contrast, but is invariant to frame rate and temporal order.
  - Action ordering requires high temporal continuity and low timestamp jitter, but is robust to moderate downscaling and spatial blur.
  - Event counting requires low frame duplication and dense optical flow coverage.
  Prior art lacks a unified, task-conditioned formulation that maps task requirements to physical signal tolerances.

### Gap 4: Principled, Cost-Calibrated Recovery Actions
- **Deficiency in Existing Work**: Systems typically resort to blind brute-force retries (e.g., sampling 32 frames instead of 8, or routing directly to an expensive flagship model like Gemini 1.5 Pro / GPT-4o).
- **Unaddressed Problem**: When a video signal is diagnosed as high risk for a specific task, what is the minimal-cost physical recovery action that restores confidence above a required reliability threshold $\tau$? (e.g., dense local re-extraction from original stream vs. selective crop vs. abstention).

---

## 3. Our Specific Novel Contributions

1. **Task-Conditioned Signal Integrity Representation ($X = [S_{video}, T_{task}, M_{model}]$)**:
   A lightweight, computationally efficient feature vector combining low-level physical signal metrics (temporal interval distribution, duplication ratio, flow consistency, blur, noise) with task evidence requirements and model-specific sensitivity profiles.

2. **Calibrated Pre-Inference Reliability Predictor**:
   A calibrated probabilistic model producing $P(\text{correct} \mid S, T, M)$, evaluated with proper source-video-level cross-validation, Expected Calibration Error (ECE), Brier score, AUROC, and risk-coverage curves.

3. **Controlled Video Degradation Laboratory with Observable Ground Truth**:
   A deterministic, reproducible corruption engine with 13 orthogonal physical transformations, preserving the distinction between real-world truth and observable evidence (preventing false negative labeling when events are destroyed by degradation).

4. **Task-Conditioned Cost-Aware Recovery and Routing Policy**:
   A decision-theoretic policy that selects the Pareto-optimal action (original re-sampling, spatial cropping, enhancement, model upgrading, or principled abstention) to guarantee target reliability at minimal token/API expenditure.

---

## 4. Falsifiable Hypotheses to Test Experimentally

- **Hypothesis 1 (Signal Predictability)**:
  Physical signal features (temporal interval variance, duplication ratio, Laplacian variance, flow magnitude) carry statistically significant predictive power ($p < 0.01$) for VideoLLM error classification over random guessing.
- **Hypothesis 2 (Task-Conditioning Superiority)**:
  A task-conditioned reliability model ($X = [S, T]$) achieves higher AUROC and lower Brier score than generic perceptual quality metrics (BRISQUE, NIQE) and model-reported softmax confidence when predicting inference failure across diverse task families.
- **Hypothesis 3 (Cost-Reliability Pareto Improvement)**:
  Routing and recovery guided by the calibrated reliability predictor achieves a higher coverage-reliability frontier at lower total token cost compared to uniform dense sampling or indiscriminate flagship model escalation.
