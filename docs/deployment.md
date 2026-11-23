# Deployment and Operational Guide

## 1. System Requirements

### Hardware
- **CPU**: x86_64 or ARM64 multi-core processor (4+ cores recommended for parallel optical flow computation).
- **RAM**: 8 GB minimum (16 GB recommended for high-resolution video frame decoding).
- **GPU**: Optional. Accelerated inference with CUDA/DirectML supported when available; CPU fallback fully implemented.
- **Disk**: 5 GB free disk space for temporary frames and degradation artifacts.

### Software Environment
- **Operating System**: Windows 10/11, Ubuntu 20.04+, or macOS 12+.
- **Python**: 3.10, 3.11, or 3.12.
- **FFmpeg / FFprobe**: 6.0+ (Auto-detected from WinGet packages, system PATH, or bundled imageio-ffmpeg).

---

## 2. Environment Configuration

Copy the template configuration:
```bash
cp .env.example .env
```

Configuration variables in `.env`:
```ini
# Environment
ENV=development
LOG_LEVEL=INFO

# Application Server
API_HOST=127.0.0.1
API_PORT=8000
UI_PORT=8501

# Storage Paths
WORKSPACE_ROOT="d:/all projects/VIDEO LLM RESEARCH"
DATASETS_DIR="d:/all projects/VIDEO LLM RESEARCH/datasets"
TEMP_DIR="d:/all projects/VIDEO LLM RESEARCH/temp"
DATABASE_PATH="d:/all projects/VIDEO LLM RESEARCH/video_reliability.db"

# Model Providers (Optional: system runs in offline Mock mode if absent)
GEMINI_API_KEY=""
OPENAI_API_KEY=""
DEFAULT_PROVIDER="mock"
```

---

## 3. Installation and Startup

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Run Unit and Integration Tests
```bash
python -m pytest tests/ -v
```

### Step 3: Start the Backend FastAPI Service
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### Step 4: Start the Streamlit Research Console
```bash
streamlit run app/ui/streamlit_app.py --server.port 8501
```

---

## 4. Production Hardening and Security
- **No Unconsented External Uploads**: All video signal analysis, frame decoding, and feature extraction run strictly locally on the deployment host. Videos are never uploaded to third-party endpoints unless explicitly requested by the user configuring an external model provider.
- **Data Retention & Ephemeral Storage**: Temporary extracted frames and degradation caches are scrubbed automatically via `app.core.cleanup` handlers.
- **API Key Protection**: API keys are loaded strictly through process environment variables and are never persisted in databases, logs, or reports.
