# Demo script: Video Quality Gate for AI

Video: [watch the video](https://sreechakra180.github.io/project-videos/video-reliability-toolkit/) (3:14, 1080p)

| Time | On screen | Narration |
|---|---|---|
| 0:00 | Claimed: below 0.05. On new videos: 0.24 | This is the calibration error, the gap between how sure a system is and how often it is right. My claim failed. |
| 0:07 | The problem, on the live dashboard | Ask an AI about a damaged video, and it still answers with confidence. |
| 0:12 | The problem, on the live dashboard | This research checks the video first. I pick a sample, and it measures frames, sharpness, motion and sound. |
| 0:20 | The problem, on the live dashboard | The benchmark screen compares the methods on seventy six damaged videos. |
| 0:31 | What it can do | These are the main features. Measures blur, noise and missing frames. Predicts the chance of a wrong answer. |
| 0:39 | What it can do | Also: suggests a repair or a refusal. Lab for damaging videos on purpose. |
| 0:45 | Architecture | A video comes in, and its signal is measured. |
| 0:49 | Architecture | Then the question is sorted by type, because reading a sign needs sharper frames than counting people. |
| 0:55 | Architecture | A small model predicts if the answer will be right. |
| 0:58 | Architecture | The decision can be: answer, repair the video, or refuse. |
| 1:03 | One run, step by step | Here is one run, step by step. Upload a video. Measure the signal. Classify the question. |
| 1:11 | One run, step by step | Then: predict reliability. Answer, repair or refuse. |
| 1:17 | How the code is organised | The code has 6 main parts: dashboard, API, signals, predictor, results and tests. |
| 1:24 | How the code is organised | The best place to start reading is the first one. Its job: nine screens. |
| 1:30 | Rules you can read | The first score uses simple rules. Under five frames per second adds a big penalty, and a clear reason. |
| 1:37 | Rules you can read | So the user learns what is wrong with the video, not just a number. |
| 1:42 | Comparing video and question | Next, the video is compared with what the question needs, for example the frame rate or the sound. |
| 1:48 | The learned part | A trained model gives a probability, and a second step corrects it, so that eighty percent should mean eighty percent. |
| 1:55 | The learned part | If no model is trained, the simple rules take over, and the result says so. |
| 2:00 | Not a real interval | Here is a weak point. The ninety five percent interval is always plus or minus ten points. It is not calculated from data. |
| 2:10 | Tests | The project has 28 tests. Here, I run the ones for the signal, the task types and the predictor. They pass. |
| 2:19 | Design choices | Why is it built this way? The check runs before the expensive model call. |
| 2:25 | Size and tools | It is built with Python, FastAPI, Streamlit, OpenCV and scikit-learn. |
| 2:31 | Size and tools | In total, it has about 6,803 lines of code in 95 files, and 28 automated tests. |
| 2:39 | What a reviewer should know | The biggest limit: the AI that watches the video is simulated. No real model was tested. |
| 2:45 | What a reviewer should know | Even its own confidence did slightly better than the new method. |
| 2:50 | What a reviewer should know | On new videos, the calibration error is zero point two four. The dashboard says less than zero point zero five. |
| 2:58 | Run it yourself | To run it yourself, there are two commands. You find them in the README. |
| 3:03 | Run it yourself | Its status today: prototype, live tested with a simulated model. |
| 3:08 | Closing card | Next: test it with one real video model and many more videos. |

<!-- detailed-video:end -->
