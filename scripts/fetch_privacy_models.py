"""Download the face detector (OpenCV YuNet, MIT licence) into models/privacy/.

    python scripts/fetch_privacy_models.py
Prints the SHA-256 so you can pin it. There is no plate model here: see docs/POPIA.md.
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx"
DEST = Path("models/privacy/face_detection_yunet.onnx")


def main() -> None:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    try:
        urllib.request.urlretrieve(URL, DEST)
    except Exception as e:
        sys.exit(f"Download failed: {e}\nOpen {URL} in a browser and save it as {DEST}")
    digest = hashlib.sha256(DEST.read_bytes()).hexdigest()
    print(f"Saved {DEST} ({DEST.stat().st_size} bytes) sha256={digest}")


if __name__ == "__main__":
    main()
