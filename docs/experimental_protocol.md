# Experimental Protocol: Verification and Validation

## 1. Experimental Overview

To validate the central research hypothesis without data fabrication or uncalibrated claims, we establish an 8-experiment empirical evaluation framework.

```mermaid
flowchart LR
    Exp1["Exp 1: Degradation Sensitivity Curves"] --> Exp2["Exp 2: Feature Importance & Error Correlation"]
    Exp2 --> Exp3["Exp 3: Predictor vs. Baselines (AUROC/ECE)"]
    Exp3 --> Exp4["Exp 4: Cross-Model Sensitivity"]
    Exp4 --> Exp5["Exp 5: Recovery Policy Evaluation"]
    Exp5 --> Exp6["Exp 6: Cost-Reliability Pareto Frontier"]
    Exp6 --> Exp7["Exp 7: Unseen Source & Backbone Generalization"]
    Exp7 --> Exp8["Exp 8: Systematic Ablation Study"]
```

---

## 2. Dataset Strategy

### 2.1 Controlled Synthetic Video Laboratory Suite (`datasets/synthetic/`)
To ensure 100% reproducible ground-truth verification of temporal order, frame rates, optical flow, and text resolution, we generate an algorithmic synthetic video suite:
- **Suite A: Temporal Action Ordering & Counting**
  - High-precision visual clock with moving geometric tokens, directional transitions, and strictly timestamped state changes.
  - Verifiable ground truth for: "Did event A happen before event B?", "How many times did the token bounce?", "What was the final resting position?"
- **Suite B: High-Precision Dynamic Text & Small-Object Suite**
  - Moving alphanumeric license-style plates and structured strings undergoing controlled scale, blur, and contrast changes.
  - Verifiable ground truth for exact string character match (Character Error Rate, Exact Match).

### 2.2 Public Benchmark Source Videos (`datasets/raw/`)
- Public action recognition and temporal reasoning benchmarks (UCF101 / ActivityNet subset / Charades) with open permissive research licensing.
- Strict train/validation/test splitting performed strictly at the **source video ID level**. Degraded variants of video $V_i$ can never appear in both train and test splits (preventing visual leakage).

---

## 3. Protocol for Experiments 1 through 8

### Experiment 1: VideoLLM Performance Under Controlled Degradation
- **Independent Variables**:
  - FPS downsampling ($30 \to 15 \to 10 \to 5 \to 2 \to 1$).
  - Frame dropping (random $p \in [0.1, 0.5]$, burst length $k \in [2, 10]$).
  - Spatial blur ($\sigma \in [1, 7]$).
  - Additive Gaussian noise ($\sigma_n \in [0.01, 0.2]$).
  - Compression CRF ($18 \to 28 \to 38 \to 48$).
- **Dependent Variables**: Downstream task accuracy (Exact Match, Accuracy).
- **Measurement**: Plot degradation sensitivity curves across all 10 task categories.

### Experiment 2: Signal Predictability of Inference Errors
- **Protocol**: Compute Pearson and Spearman rank correlation between individual signal metrics ($S_v$) and inference error residuals.
- **Statistical Significance**: Compute two-tailed p-values with Bonferroni correction for multiple hypothesis testing ($\alpha = 0.01$).

### Experiment 3: Task-Conditioned Predictor vs. Generic Baselines
- **Models Compared**:
  1. Generic BRISQUE score alone.
  2. Generic NIQE score alone.
  3. VideoLLM softmax confidence score.
  4. PhaseGuard+ temporal perturbation stability.
  5. Ours (Signal Intelligence $S_v$ alone).
  6. Ours (Task-Conditioned $X = [S_v, T_q]$).
  7. Ours Full ($X = [S_v, T_q, M_p]$).
- **Metrics**: AUROC, AUPRC, Brier Score, Expected Calibration Error (ECE), Negative Log-Likelihood (NLL).

### Experiment 4: Cross-Model Sensitivity
- Evaluate identical degraded video suites across distinct model backbones (Lightweight vs. Mid vs. Flagship).
- Measure model-specific degradation resistance thresholds.

### Experiment 5: Recovery Action Efficacy
- Test recovery operators:
  - Source stream high-density re-extraction.
  - Spatial region cropping.
  - Bilateral denoising.
  - Model escalation.
- Measure error rectification rate: $\Delta \text{Acc} = P(\hat{y}_{rec} = y^* \mid \hat{y}_{deg} \ne y^*)$.

### Experiment 6: Cost-Reliability Pareto Frontier
- Benchmark latency (TTFT), token consumption, and compute cost against achieved reliability.
- Construct Pareto optimal curve of accuracy vs. cost.

### Experiment 7: Unseen Source and Backbone Generalization
- Evaluate trained reliability predictor on 100% held-out source video IDs and a previously unseen model family.

### Experiment 8: Systematic Component Ablations
- Ablate temporal signal features, spatial features, motion features, and task encoding.
- Measure $\Delta \text{AUROC}$ and $\Delta \text{ECE}$ degradation per ablation.
