# Video Quality Gate for AI

<!-- demo:start -->
[![Watch the demo of Video Quality Gate for AI](https://sreechakra180.github.io/project-videos/video-reliability-toolkit/thumb.jpg)](https://sreechakra180.github.io/project-videos/video-reliability-toolkit/)

**[Watch the video](https://sreechakra180.github.io/project-videos/video-reliability-toolkit/)** (3:14, AI voice) · [Google Drive](https://drive.google.com/file/d/1_vPcR5KqeD-g-FaPA_ihqLaKDOdW5jd_/view) · **[MP4 file](https://sreechakra180.github.io/project-videos/video-reliability-toolkit/video.mp4)** · [Architecture](./ARCHITECTURE.md) · [Narration script](./DEMO_SCRIPT.md)

**Status:** Prototype - live tested with a simulated model

**Known limits**

- All results use a simulated video model
- Calibration error on new videos is 0.24, not below 0.05 as the dashboard says
- Only a small set of source videos
<!-- demo:end -->


<!-- demo-kit:generated -->

Predicts when a video is too damaged for an AI model to answer correctly.

## Why it exists

AI models answer questions about video even when frames are missing or blurred, and they still sound confident.

## Features

- Measures blur, noise and missing frames
- Predicts the chance of a wrong answer
- Suggests a repair or a refusal
- Lab for damaging videos on purpose

## Tech stack

Python, FastAPI, Streamlit, OpenCV, scikit-learn

## Project structure

| Path | Purpose |
|---|---|
| `app/ui/streamlit_app.py` | Nine screens |
| `app/api/endpoints.py` | Web service |
| `app/signal_processing` | Measurements |
| `app/reliability` | Reliability model |
| `experiments/results` | Saved experiments |
| `tests` | 28 tests |

## Setup and run

```
pip install -r requirements.txt
streamlit run app/ui/streamlit_app.py
```
