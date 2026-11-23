"""
Audio signal intelligence and AV synchronization feature extraction.
"""
from pathlib import Path
from typing import Optional
import numpy as np
import scipy.io.wavfile as wavfile
from app.signal_processing.models import AudioSignalFeatures

def compute_audio_features(
    has_audio: bool,
    video_duration: float,
    audio_wav_path: Optional[str] = None
) -> AudioSignalFeatures:
    """
    Extract audio diagnostics including duration mismatch and silence ratio.
    """
    if not has_audio or not audio_wav_path or not Path(audio_wav_path).exists():
        return AudioSignalFeatures(
            has_audio=False,
            video_duration_sec=round(float(video_duration), 3),
            audio_duration_sec=None,
            duration_offset_sec=None,
            silence_ratio=None
        )

    try:
        sr, data = wavfile.read(audio_wav_path)
        if len(data) == 0 or sr <= 0:
            return AudioSignalFeatures(
                has_audio=True,
                video_duration_sec=round(float(video_duration), 3),
                audio_duration_sec=0.0,
                duration_offset_sec=round(float(video_duration), 3),
                silence_ratio=1.0
            )

        # Convert to mono float in [-1, 1]
        if data.ndim > 1:
            data = data.mean(axis=1)
        data = data.astype(np.float32)
        max_val = np.max(np.abs(data)) or 1.0
        norm_data = data / max_val

        audio_dur = len(norm_data) / float(sr)
        offset = abs(video_duration - audio_dur)

        # Calculate silence ratio (samples with energy < 0.01)
        silence_samples = np.sum(np.abs(norm_data) < 0.01)
        silence_ratio = float(silence_samples / len(norm_data))

        return AudioSignalFeatures(
            has_audio=True,
            video_duration_sec=round(float(video_duration), 3),
            audio_duration_sec=round(float(audio_dur), 3),
            duration_offset_sec=round(float(offset), 4),
            silence_ratio=round(float(silence_ratio), 4)
        )
    except Exception:
        return AudioSignalFeatures(
            has_audio=True,
            video_duration_sec=round(float(video_duration), 3),
            audio_duration_sec=None,
            duration_offset_sec=None,
            silence_ratio=None
        )
