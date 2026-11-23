"""
Configuration management and binary discovery for Video Reliability Infrastructure.
"""
import os
import shutil
from pathlib import Path
from typing import Optional
from pydantic import BaseModel, Field

class Settings(BaseModel):
    # Base paths
    WORKSPACE_ROOT: Path = Field(default_factory=lambda: Path(os.getenv("WORKSPACE_ROOT", "d:/all projects/VIDEO LLM RESEARCH")).resolve())
    DATASETS_DIR: Path = Field(default_factory=lambda: Path(os.getenv("DATASETS_DIR", "d:/all projects/VIDEO LLM RESEARCH/datasets")).resolve())
    TEMP_DIR: Path = Field(default_factory=lambda: Path(os.getenv("TEMP_DIR", "d:/all projects/VIDEO LLM RESEARCH/temp")).resolve())
    DATABASE_PATH: Path = Field(default_factory=lambda: Path(os.getenv("DATABASE_PATH", "d:/all projects/VIDEO LLM RESEARCH/video_reliability.db")).resolve())
    
    # Server settings
    API_HOST: str = os.getenv("API_HOST", "127.0.0.1")
    API_PORT: int = int(os.getenv("API_PORT", "8000"))
    UI_PORT: int = int(os.getenv("UI_PORT", "8501"))
    ENV: str = os.getenv("ENV", "development")
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    
    # Model Provider Keys
    GEMINI_API_KEY: Optional[str] = os.getenv("GEMINI_API_KEY")
    OPENAI_API_KEY: Optional[str] = os.getenv("OPENAI_API_KEY")
    DEFAULT_PROVIDER: str = os.getenv("DEFAULT_PROVIDER", "mock")

    def ensure_directories(self):
        self.DATASETS_DIR.mkdir(parents=True, exist_ok=True)
        self.TEMP_DIR.mkdir(parents=True, exist_ok=True)
        (self.DATASETS_DIR / "raw").mkdir(parents=True, exist_ok=True)
        (self.DATASETS_DIR / "processed").mkdir(parents=True, exist_ok=True)
        (self.DATASETS_DIR / "synthetic").mkdir(parents=True, exist_ok=True)


def get_ffmpeg_path() -> str:
    """Find a functional ffmpeg binary across system PATH, WinGet, or imageio_ffmpeg."""
    # 1. System PATH
    found = shutil.which("ffmpeg")
    if found:
        return found
        
    # 2. WinGet package directory on Windows
    local_app_data = os.getenv("LOCALAPPDATA")
    if local_app_data:
        winget_path = Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
        if winget_path.exists():
            matches = list(winget_path.glob("**/ffmpeg.exe"))
            if matches:
                return str(matches[0])
                
    # 3. imageio_ffmpeg package
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
        
    return "ffmpeg"


def get_ffprobe_path() -> Optional[str]:
    """Find a functional ffprobe binary."""
    # 1. System PATH
    found = shutil.which("ffprobe")
    if found:
        return found
        
    # 2. WinGet package directory
    local_app_data = os.getenv("LOCALAPPDATA")
    if local_app_data:
        winget_path = Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
        if winget_path.exists():
            matches = list(winget_path.glob("**/ffprobe.exe"))
            if matches:
                return str(matches[0])
                
    # 3. Alongside ffmpeg if found
    ffmpeg_exe = get_ffmpeg_path()
    if ffmpeg_exe and Path(ffmpeg_exe).is_file():
        sibling = Path(ffmpeg_exe).parent / ("ffprobe.exe" if os.name == "nt" else "ffprobe")
        if sibling.exists():
            return str(sibling)
            
    return None

settings = Settings()
settings.ensure_directories()
