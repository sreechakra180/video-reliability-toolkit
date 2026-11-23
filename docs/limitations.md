# System Limitations, Assumptions, and Boundary Conditions

## 1. Physical Signal Processing Limitations

1. **Information-Theoretic Loss Is Irreversible**:
   No recovery algorithm (including super-resolution, optical flow interpolation, or frame generation) can recover real-world historical information destroyed during initial sensor capture. If a camera shutter is closed during a critical sub-second transition, frame interpolation generates plausible synthetic hallucinations, not factual evidence. Our system strictly refuses to treat generative video infilling as ground-truth evidence.

2. **Optical Flow Failures Under Extreme Blur or Aliasing**:
   Differential optical flow formulations (Farneback, Horn-Schunck, Lucas-Kanade) rely on the brightness constancy assumption:
   $$I(x + \Delta x, y + \Delta y, t + \Delta t) \approx I(x, y, t)$$
   When video signals suffer from extreme motion blur, stroboscopic aliasing, or violent camera shake, computed flow vectors become noisy. The signal intelligence module explicitly tags low-confidence flow regimes rather than producing false certainty.

3. **Audio Channel Independence**:
   While audio-visual synchronization diagnostics detect timestamp offsets and silence gaps, audio feature extraction does not replace dedicated speech-to-text or acoustic event classifiers. The initial MVP treats audio presence and timing offset as modular signals.

---

## 2. Machine Learning and Calibration Limitations

1. **Source Dataset Bias**:
   A reliability predictor trained predominantly on synthetic laboratory videos or specific action recognition datasets may suffer distribution shift when deployed on unconstrained webcam or security camera footage. Source-video-level cross-validation mitigates leakage within the distribution, but out-of-distribution (OOD) covariate shift remains an active research frontier.

2. **Post-Hoc Calibration Sample Size**:
   Evaluating Expected Calibration Error (ECE) reliably requires a minimum number of samples per confidence bin (typically $N \ge 100$ per evaluation fold). On very small evaluation datasets, binning noise can skew ECE estimates. We report Brier score alongside ECE to maintain continuous evaluation validity.

3. **Model API Drift**:
   Proprietary VideoLLMs served over cloud APIs (e.g. Gemini, GPT-4o) undergo silent upstream prompt rewrites, quantization, and model updates. A reliability predictor calibrated against a specific model revision (e.g. `gemini-1.5-flash-001`) may experience calibration drift if the underlying model is upgraded upstream without notification.

---

## 3. Operational and Systems Constraints

1. **Decoupled Client-Side Compute Overhead**:
   Extracting dense optical flow and spatial blur across thousands of 4K frames introduces local CPU/GPU compute overhead. For real-time streaming, downsampled frame inspection (e.g. analyzing keyframes or 480p proxies) is required to ensure feature extraction latency remains an order of magnitude smaller than VideoLLM inference latency.

2. **Non-Standard Video Codecs**:
   Videos encoded with proprietary or exotic codecs not supported by the local FFmpeg/OpenCV build will fail at the ingestion boundary with a structured corruption error, requiring transcoding prior to analysis.
