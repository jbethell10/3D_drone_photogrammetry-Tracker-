"""
video_ingest.py
----------------
Reads frames from a video file and provides the two signals used to pick
keyframes for structure-from-motion: sharpness (reject motion blur) and
tracked-point parallax (reject frames too close together to triangulate
reliably, without requiring so much motion that KLT tracking breaks).
"""

import cv2
import numpy as np


def open_video(path: str, max_dim: int = 1280):
    """
    Open a video file and yield (frame_idx, bgr, gray) for every frame,
    downscaled so the longer edge is at most `max_dim` pixels.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video '{path}'.")

    frame_idx = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break

        h, w = bgr.shape[:2]
        scale = min(1.0, max_dim / max(h, w))
        if scale < 1.0:
            bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        yield frame_idx, bgr, gray
        frame_idx += 1

    cap.release()


def blur_score(gray: np.ndarray) -> float:
    """Laplacian variance -- higher is sharper. Used to reject motion-blurred frames."""
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def median_parallax(obs_a: dict[int, tuple[float, float]], obs_b: dict[int, tuple[float, float]]) -> float:
    """Median pixel displacement between two observation sets, over shared track ids."""
    shared = obs_a.keys() & obs_b.keys()
    if not shared:
        return 0.0
    d = [np.hypot(obs_a[t][0] - obs_b[t][0], obs_a[t][1] - obs_b[t][1]) for t in shared]
    return float(np.median(d))
