"""
image_processing.py
-------------------
Image loading, scaling, grayscale conversion, and K matrix estimation.

K estimation uses EXIF focal length when available (accurate), falling back
to a phone-camera heuristic (f ≈ long_dim × 2/3) when not.

The heuristic comes from a 24mm-equivalent phone lens on a 36mm-wide 35mm
reference frame: f_pixels = (24/36) × long_dim_pixels = 0.667 × long_dim.
"""

import cv2
import math
import numpy as np
from pathlib import Path


# ---------------------------------------------------------------------------
# EXIF reading (uses Pillow — already installed as a Python stdlib companion)
# ---------------------------------------------------------------------------

def _read_exif_focal(image_path: str) -> tuple[float | None, int | None]:
    """
    Return (focal_length_mm, focal_35mm_equiv) from EXIF, or (None, None).
    """
    try:
        from PIL import Image
        from PIL.ExifTags import TAGS
        img = Image.open(image_path)
        exif = img._getexif()
        if not exif:
            return None, None
        tag_map = {TAGS.get(k, k): v for k, v in exif.items()}
        fl      = tag_map.get("FocalLength")       # actual mm (may be tuple)
        fl35    = tag_map.get("FocalLengthIn35mmFilm")   # int
        if fl is not None:
            fl = float(fl) if not isinstance(fl, tuple) else fl[0] / fl[1]
        return fl, fl35
    except Exception:
        return None, None


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_and_scale(image_path: str, scale: float = 0.40) -> np.ndarray:
    """
    Load from disk and downscale using INTER_AREA (correct for shrinking).
    """
    bgr = cv2.imread(image_path)
    if bgr is None:
        raise FileNotFoundError(f"Could not open '{image_path}'.")

    h0, w0 = bgr.shape[:2]
    w1, h1 = int(w0 * scale), int(h0 * scale)
    scaled  = cv2.resize(bgr, (w1, h1), interpolation=cv2.INTER_AREA)
    print(f"[image_processing] '{Path(image_path).name}' {w0}×{h0} → {w1}×{h1}")
    return scaled


def to_grayscale(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


# ---------------------------------------------------------------------------
# Intrinsic matrix K
# ---------------------------------------------------------------------------

def estimate_K(bgr_scaled: np.ndarray, image_path: str, scale: float) -> np.ndarray:
    """
    Build the 3×3 camera intrinsic matrix K.

    Strategy (in order of accuracy):
    1. EXIF focal length + 35mm equivalent → exact pixel focal length.
    2. Heuristic: f ≈ (24/36) × long_dim_pixels  (≈ 0.667 × long_dim).
       This assumes a ~24mm-equivalent field of view, which covers most
       modern phone cameras. Much more accurate than max(w,h).

    Parameters
    ----------
    bgr_scaled  : np.ndarray — the already-scaled image (used for cx, cy)
    image_path  : str        — needed to read EXIF from the source file
    scale       : float      — the scale factor applied to reach bgr_scaled
    """
    h, w = bgr_scaled.shape[:2]
    cx, cy = w / 2.0, h / 2.0

    fl_mm, fl_35mm = _read_exif_focal(image_path)

    if fl_mm is not None and fl_35mm is not None and fl_35mm > 0:
        # Accurate path: derive focal length in pixels from EXIF.
        # crop_factor = 35mm_equiv / actual_mm
        # sensor_width_mm = 36mm_frame / crop_factor
        # f_pixels_original = actual_mm / sensor_width_mm × original_long_dim
        # We reconstruct original long dim from scaled dim.
        crop_factor      = fl_35mm / fl_mm
        sensor_width_mm  = 36.0 / crop_factor          # landscape sensor width
        long_dim_scaled  = max(w, h)
        long_dim_original = long_dim_scaled / scale     # undo the scale
        f_full_res        = fl_mm / sensor_width_mm * long_dim_original
        f = f_full_res * scale
        print(f"  K from EXIF: focal={fl_mm:.2f}mm ({fl_35mm}mm equiv) "
              f"→ f_pixels={f:.1f}")
    else:
        # Fallback: phone-camera heuristic (24mm equiv on 36mm frame).
        f = max(w, h) * (24.0 / 36.0)
        print(f"  K from heuristic: f_pixels={f:.1f} (no EXIF)")

    K = np.array([[f, 0, cx],
                  [0, f, cy],
                  [0, 0,  1]], dtype=np.float64)
    return K


# ---------------------------------------------------------------------------
# Convenience loader
# ---------------------------------------------------------------------------

def load_images(paths: list[str], scale: float = 0.40) -> list[dict]:
    """
    Load, scale, and prepare all input images.

    Returns list of dicts: {bgr, gray, K, path}
    """
    if not (2 <= len(paths) <= 4):
        raise ValueError(f"Expected 2–4 images, got {len(paths)}.")

    images = []
    for path in paths:
        bgr  = load_and_scale(path, scale)
        gray = to_grayscale(bgr)
        K    = estimate_K(bgr, path, scale)
        images.append({"bgr": bgr, "gray": gray, "K": K, "path": path})

    print(f"\n[image_processing] {len(images)} images loaded.\n")
    return images
