"""Camera capture interface for Raspberry Pi Camera Module v2/v3.

Provides both live capture (picamera2) and offline image loading for benchmarking.
"""

import time
from pathlib import Path
from typing import Generator, Optional

import cv2
import numpy as np


class CameraCapture:
    """Wraps picamera2 for live frame capture."""

    def __init__(self, resolution: tuple[int, int] = (640, 480), framerate: int = 30):
        self.resolution = resolution
        self.framerate = framerate
        self._camera = None

    def start(self):
        from picamera2 import Picamera2

        self._camera = Picamera2()
        config = self._camera.create_preview_configuration(
            main={"size": self.resolution, "format": "RGB888"},
            controls={"FrameRate": self.framerate},
        )
        self._camera.configure(config)
        self._camera.start()
        time.sleep(2)  # allow sensor to warm up

    def grab_frame(self) -> np.ndarray:
        """Capture a single frame and return it as a BGR numpy array."""
        if self._camera is None:
            raise RuntimeError("Camera not started. Call start() first.")
        frame = self._camera.capture_array()
        # picamera2 returns RGB; convert to BGR for OpenCV compatibility
        return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    def stream_frames(self) -> Generator[np.ndarray, None, None]:
        """Yield frames continuously until interrupted."""
        while True:
            try:
                yield self.grab_frame()
            except KeyboardInterrupt:
                break

    def stop(self):
        if self._camera is not None:
            self._camera.stop()
            self._camera.close()
            self._camera = None


def load_image(path: str | Path) -> np.ndarray:
    """Load a single image from disk as BGR numpy array."""
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Could not load image: {path}")
    return img


def load_test_frames(
    data_dir: str | Path = "data/sample_lowlight", limit: int = 10
) -> list[np.ndarray]:
    """Load up to `limit` test images from the sample directory."""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        return []
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    files = sorted(f for f in data_dir.iterdir() if f.suffix.lower() in exts)
    frames = []
    for f in files[:limit]:
        img = cv2.imread(str(f))
        if img is not None:
            frames.append(img)
    return frames
