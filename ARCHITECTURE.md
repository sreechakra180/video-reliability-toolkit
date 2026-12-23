# Architecture: Video Quality Gate for AI

## Overview

AI models answer questions about video even when frames are missing or blurred, and they still sound confident. Predicts when a video is too damaged for an AI model to answer correctly.

## Diagram

```mermaid
flowchart LR
  n0["Video<br/><small>Upload</small>"]
  n1["Signal check<br/><small>26 measurements</small>"]
  n2["Task type<br/><small>From the question</small>"]
  n3["Reliability model<br/><small>Chance of success</small>"]
  n4["Decision<br/><small>Answer, repair or refuse</small>"]
  n0 --> n1
  n1 --> n2
  n2 --> n3
  n3 --> n4
```

## Components

| Component | Location | Responsibility |
|---|---|---|
| Dashboard | `app/ui/streamlit_app.py` | Nine screens |
| API | `app/api/endpoints.py` | Web service |
| Signals | `app/signal_processing` | Measurements |
| Predictor | `app/reliability` | Reliability model |
| Results | `experiments/results` | Saved experiments |
| Tests | `tests` | 28 tests |

## Data flow

1. Upload a video
2. Measure the signal
3. Classify the question
4. Predict reliability
5. Answer, repair or refuse

## Key design decisions

- The check runs before the expensive model call

## Limitations and current status

**Status:** Prototype - live tested with a simulated model

- All results use a simulated video model
- Calibration error on new videos is 0.24, not below 0.05 as the dashboard says
- Only a small set of source videos
