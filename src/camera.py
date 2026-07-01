"""
camera.py
---------
Camera intrinsic matrix (K) estimation for a video source.

Video containers rarely expose per-frame focal length the way JPEG EXIF
does (and it's one physical camera for the whole clip anyway), so this
estimates K once from a phone-camera heuristic: a 24mm-equivalent field
of view on a 36mm-wide reference frame. Pass a more accurate
35mm-equivalent focal length in on the CLI if you know the camera used.
"""

import numpy as np


def estimate_K(width: int, height: int, focal_35mm_equiv: float = 24.0) -> np.ndarray:
    cx, cy = width / 2.0, height / 2.0
    f = max(width, height) * (focal_35mm_equiv / 36.0)
    return np.array([[f, 0, cx],
                      [0, f, cy],
                      [0, 0,  1]], dtype=np.float64)
