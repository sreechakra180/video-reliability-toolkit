# System Architecture: Video Intelligence Reliability Infrastructure

## 1. High-Level System Architecture

The Video Intelligence Reliability Infrastructure is an end-to-end developer platform and research system designed to inspect, predict, and mitigate VideoLLM inference failures before multimodal inference occurs.

```mermaid
flowchart TD
    subgraph Ingestion["Module A: Ingestion & Stream Inspection"]
        V[Raw Video: MP4, MOV, MKV, AVI] --> FF[FFmpeg / FFprobe & OpenCV Stream Analyzer]
        FF --> Meta[Container & Stream Metadata]
        FF --> Frames[Decoded Frame Sequence & Observed Timestamps]
        FF --> Audio[Extracted Audio Track & Timestamps]
    end

    subgraph SignalIntel["Module B: Signal Intelligence Engine"]
        Frames --> TempFeat[Temporal Features: VFR Jitter, Drops, Dups, Flow Accel]
        Frames --> SpatFeat[Spatial Features: Blur, Contrast, Noise, Blockiness]
        Frames --> MotFeat[Motion Features: Farneback Flow, Motion Energy]
        Audio --> AVFeat[AV Sync & Offset Diagnostics]
        TempFeat & SpatFeat & MotFeat & AVFeat --> SignalVector["Signal Feature Vector: S_v ∈ ℝ^d"]
    end

    subgraph TaskEngine["Module C: Query & Task Classifier"]
        Prompt[User Natural Language Prompt] --> Classifier[Rule-Based / Lightweight Embedding Classifier]
        Classifier --> TaskClass[Task Category: e.g., Action Ordering, Small OCR]
        TaskClass --> TaskReqs["Task Evidence Requirements Vector: T_q ∈ ℝ^m"]
    end

    subgraph Predictor["Module D: Task-Conditioned Reliability Predictor"]
        SignalVector & TaskReqs --> FeatConcat["State Vector: X = [S_v, T_q, M_p]"]
        FeatConcat --> BaselineLR[Logistic Regression / Calibrated Ridge]
        FeatConcat --> BaselineRF[Random Forest Classifier]
        FeatConcat --> CalibratedGBDT[Calibrated Gradient Boosted Trees]
        CalibratedGBDT --> CalibEngine[Platt Scaling / Isotonic Calibrator]
        CalibEngine --> ProbOutput["P(Correct | Video, Task, Model) ∈ [0, 1]"]
        ProbOutput --> RiskCat[Risk Tier: Low, Moderate, High, Critical]
    end

    subgraph DecisionEngine["Module G: Recovery & Adaptive Routing Engine"]
        ProbOutput & TaskClass --> Policy[Cost-Calibrated Decision Policy]
        Policy --> ActionDirect[Direct Inference: Pass to VideoLLM]
        Policy --> ActionDense[Temporal Re-Extraction from Source Stream]
        Policy --> ActionCrop[High-Resolution Spatial Cropping]
        Policy --> ActionDenoise[Conservative Signal Enhancement]
        Policy --> ActionRoute[Route to Flagship / Multimodal Backbone]
        Policy --> ActionAbstain[Principled Abstention with Evidence Diagnosis]
    end

    subgraph ProviderAdapters["Module F: VideoLLM Provider Adapters"]
        ActionDirect & ActionDense & ActionCrop & ActionRoute --> ProviderIntf[Unified Provider Interface]
        ProviderIntf --> MockProv[Mock Local Provider: Deterministic Testing]
        ProviderIntf --> GeminiProv[Google Gemini 1.5/2.0 Multimodal API]
        ProviderIntf --> OpenAIProv[OpenAI GPT-4o / Multimodal API]
        ProviderIntf --> OpenSourceProv[vLLM / SGLang Local VideoLLM]
    end

    subgraph Reporting["Module H: Evidence & Audit Reporting"]
        ProviderIntf --> Resp[Response & Token Logs]
        Resp & ProbOutput & SignalVector --> ReportGen[Structured Audit Report Generator]
        ReportGen --> JSONRep[JSON Machine-Readable Audit Report]
        ReportGen --> UIView[Streamlit Research Dashboard]
    end
```

---

## 2. Component Specifications

### 2.1 Module A: Video Ingestion & Stream Inspection (`app/ingestion/`)
- **Inputs**: Video stream path or file buffer (MP4, MOV, MKV, AVI).
- **Core Operations**:
  - Probes container for nominal frame rate, duration, stream count, codecs, time base.
  - Decodes frame timestamps (PTS/DTS) to compute real inter-frame arrival times $\Delta t_i = t_{i+1} - t_i$.
  - Detects container-level corruption, missing headers, truncated files.
  - Extracts audio streams when present for AV desynchronization analysis.
- **Fail-safe Design**: If FFmpeg system binary is temporarily unavailable, gracefully falls back to bundled imageio-ffmpeg / OpenCV decoders.

### 2.2 Module B: Video Signal Intelligence (`app/signal_processing/`)
Computes an interpretable, deterministic feature vector $S_v$:
- **Temporal Features**:
  - `observed_fps`: Actual decoded frame count divided by duration.
  - `fps_ratio`: Ratio of observed FPS to container nominal FPS.
  - `interval_variance`: Variance of inter-frame delta times $\text{Var}(\Delta t)$.
  - `interval_max_gap`: Maximum duration between consecutive frames (dropped frame detector).
  - `duplication_ratio`: Percentage of consecutive frames with MSE $< \epsilon_{dup}$.
  - `frame_difference_mean` & `std`: Mean and variance of absolute frame-to-frame pixel differences.
- **Spatial Features**:
  - `laplacian_variance`: Focus/blur estimator $\frac{1}{N}\sum (\nabla^2 I - \mu)^2$.
  - `brightness_mean` & `brightness_std`: Luminance distribution.
  - `contrast_michelson`: Contrast metric $(I_{max} - I_{min}) / (I_{max} + I_{min})$.
  - `noise_estimate`: Standard deviation of high-frequency spatial wavelet or median filter residuals.
  - `compression_blocking`: Block boundary gradient discontinuity ratio (JPEG/H.264 blockiness).
- **Motion Features**:
  - Dense optical flow via Farneback algorithm: average motion magnitude $\mu_{mag}$, direction variance $\sigma_{dir}$.
  - Motion acceleration spikes: $\max_t |\vec{v}_{t+1} - \vec{v}_t|$.
- **Audio-Video Features**:
  - Audio presence flag.
  - Video and audio track duration discrepancy $|\Delta D| = |D_v - D_a|$.

### 2.3 Module C: Task Classifier & Requirement Profiler (`app/task_classifier/`)
Maps a user prompt $q$ to a categorical task $T_k \in \{1, \dots, 10\}$:
1. `scene_understanding`
2. `object_identification`
3. `small_object_recognition`
4. `ocr_text_extraction`
5. `temporal_event_detection`
6. `event_counting`
7. `action_ordering`
8. `action_verification`
9. `motion_understanding`
10. `audiovisual_reasoning`

Each task has an explicit **Evidence Affordance Requirement Profile**:
- $R_{spatial}(T_k)$: minimum resolution, minimum sharpness, maximum noise tolerance.
- $R_{temporal}(T_k)$: minimum effective FPS, maximum duplication ratio, maximum interval jitter.
- $R_{motion}(T_k)$: minimum optical flow magnitude, maximum motion blur tolerance.
- $R_{audio}(T_k)$: audio presence requirement.

### 2.4 Module D: Task-Conditioned Reliability Predictor (`app/reliability/`)
Given representation $X = [S_v, T_q, M_p]$, predicts calibrated probability of correct inference:
$$\hat{p} = P(Y = 1 \mid X)$$
- **Algorithms**: Calibrated Logistic Regression, Random Forest, Gradient Boosted Decision Trees (CatBoost/HistGradientBoosting).
- **Calibration**: Temperature scaling / Platt scaling evaluated via Expected Calibration Error (ECE) on held-out source videos:
  $$\text{ECE} = \sum_{m=1}^M \frac{|B_m|}{N} |\text{acc}(B_m) - \text{conf}(B_m)|$$
- **Metrics**: AUROC, AUPRC, Brier Score, ECE, Risk-Coverage Curves.

### 2.5 Module E: Controlled Degradation Laboratory (`app/degradation/`)
Parameterized, deterministic corruption engine implementing 13 transformations:
1. `fps_reduction`: Target FPS down to 1.0.
2. `frame_dropping_random`: Uniform random frame drop probability.
3. `frame_dropping_burst`: Consecutive frame drop blocks.
4. `frame_duplication`: Artificially repeated frames.
5. `timestamp_jitter`: Temporal perturbation of PTS timestamps.
6. `motion_blur`: Directional linear convolution filter.
7. `gaussian_blur`: Isotropic Gaussian kernel filter.
8. `compression`: H.264 CRF / bitrate degradation.
9. `downscaling`: Bilinear/bicubic resolution downscaling.
10. `brightness_shift`: Additive/multiplicative luminance shift.
11. `contrast_scaling`: Histogram dynamic range compression.
12. `gaussian_noise`: Additive Gaussian white noise.
13. `camera_shake`: Random affine translation and rotation.

Each transformation outputs reproducible metadata with seeds and ground-truth observability tags.

### 2.6 Module F: Model Provider Adapters (`app/providers/`)
Standardized abstract interface `BaseVideoLLMProvider`:
- `MockVideoLLMProvider`: Deterministic offline provider for unit tests, pipeline validation, and offline synthetic benchmark evaluations.
- `GeminiVideoLLMProvider`: Google Gemini multimodal API client with token, latency, and cost telemetry.
- `OpenAIVideoLLMProvider`: OpenAI GPT-4o multimodal client.
- Secure credential management via environment variables (`GEMINI_API_KEY`, `OPENAI_API_KEY`). Gracefully degrades to mock mode if keys are absent.

### 2.7 Module G: Recovery & Routing Policy Engine (`app/recovery/`)
Decision-theoretic optimizer:
$$\max_{a \in \mathcal{A}} \mathbb{E}[R(a)] - \lambda \cdot \text{Cost}(a)$$
Available actions $\mathcal{A}$:
1. $a_0$: Direct inference (no processing).
2. $a_{dense}$: Source stream high-density re-extraction (when raw video contains high FPS).
3. $a_{crop}$: Spatial bounding box / center crop extraction (for small-object/OCR tasks).
4. $a_{denoise}$: Bilateral / non-local means spatial filtering.
5. $a_{route}$: Model tier escalation (e.g. routing from lightweight to flagship model).
6. $a_{abstain}$: Rejection with diagnostic error report (when evidence is physically absent).

### 2.8 Module H: Evidence & Audit Reporting (`app/reporting/`)
Generates comprehensive JSON and Markdown audit reports containing:
- Complete input video signal diagnostics.
- Classified task and required evidence tolerances.
- Predicted calibrated reliability and confidence interval.
- Transformation lineage and recovery history.
- Model response and token/latency telemetry.
- Grounded temporal timestamp citations.

---

## 3. Data Storage and Schema Architecture
- **SQLite Database** (`video_reliability.db`):
  - `videos`: Storage of original and degraded video metadata.
  - `signal_features`: Extracted numerical feature records.
  - `tasks`: Task catalog and evidence requirement profiles.
  - `inferences`: Model predictions, tokens, latency, cost, and ground truth.
  - `reliability_evaluations`: Out-of-fold calibration and metric logs.
  - `recovery_actions`: History of mitigation interventions and outcome delta.
