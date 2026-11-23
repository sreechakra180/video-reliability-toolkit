import sys
import shutil

print("=== Python Info ===", flush=True)
print("Executable:", sys.executable, flush=True)

for tool in ["ffmpeg", "ffprobe", "git"]:
    path = shutil.which(tool)
    print(f"Tool {tool}: {path}", flush=True)

packages = ["numpy", "scipy", "cv2", "sklearn", "fastapi", "pydantic", "streamlit", "torch"]
for pkg in packages:
    try:
        mod = __import__(pkg)
        print(f"Pkg {pkg}: OK", flush=True)
    except Exception as e:
        print(f"Pkg {pkg}: {e}", flush=True)
