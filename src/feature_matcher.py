"""
feature_matcher.py
------------------
SIFT + FLANN + Lowe's ratio test across ALL N*(N-1)/2 image pairs.

Matching all pairs (not just anchor) means we sample every visible region
of the object, including parts not seen by camera 0. Pairs with too few
matches are silently skipped.
"""

import cv2
import numpy as np
from itertools import combinations


def build_sift() -> cv2.SIFT:           # type: ignore[name-defined]
    return cv2.SIFT_create(
        nfeatures=8000,
        contrastThreshold=0.02,
        edgeThreshold=15,
    )


def detect_and_compute(sift, gray):
    kp, desc = sift.detectAndCompute(gray, mask=None)
    print(f"  {len(kp)} keypoints.")
    return kp, desc


def match_and_filter(desc_a, desc_b, ratio_threshold=0.80):
    FLANN_INDEX_KDTREE = 1
    flann = cv2.FlannBasedMatcher(
        {"algorithm": FLANN_INDEX_KDTREE, "trees": 5},
        {"checks": 50},
    )
    knn  = flann.knnMatch(desc_a, desc_b, k=2)
    good = [m for m, n in knn if m.distance < ratio_threshold * n.distance]
    good.sort(key=lambda m: m.distance)
    return good


def matches_to_point_arrays(kp_a, kp_b, matches):
    pts_a = np.float32([kp_a[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    pts_b = np.float32([kp_b[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    return pts_a, pts_b


def save_match_debug(bgr_a, kp_a, bgr_b, kp_b, matches, path, max_lines=150):
    vis = cv2.drawMatches(
        bgr_a, kp_a, bgr_b, kp_b, matches[:max_lines], None,
        matchColor=(0, 255, 0),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    cv2.imwrite(path, vis)


def match_all_pairs(
    images: list[dict],
    ratio_threshold: float = 0.80,
    min_matches: int = 15,
    save_debug: bool = True,
) -> list[dict]:
    """
    Match every image against every other image (all N*(N-1)/2 pairs).

    This covers parts of the object not visible from camera 0, giving
    a much denser combined point cloud. Pairs below min_matches are skipped.

    Each returned pair carries:
        idx_a, idx_b   — image indices
        pts_a, pts_b   — (N,1,2) float32 pixel coords
        K_a, K_b       — per-image intrinsic matrices
        matches        — DMatch list
    """
    sift = build_sift()

    print("[feature_matcher] Extracting features ...")
    features = []
    for i, img in enumerate(images):
        print(f"  Image {i+1}/{len(images)} ...")
        kp, desc = detect_and_compute(sift, img["gray"])
        features.append({"kp": kp, "desc": desc})

    pairs = []
    n = len(images)
    for i, j in combinations(range(n), 2):
        print(f"\n[feature_matcher] Matching ({i+1}, {j+1}) ...")
        good = match_and_filter(
            features[i]["desc"], features[j]["desc"], ratio_threshold
        )
        print(f"  {len(good)} matches after ratio test.")

        if len(good) < min_matches:
            print(f"  Skipping — below min_matches={min_matches}.")
            continue

        pts_a, pts_b = matches_to_point_arrays(
            features[i]["kp"], features[j]["kp"], good
        )

        if save_debug:
            save_match_debug(
                images[i]["bgr"], features[i]["kp"],
                images[j]["bgr"], features[j]["kp"],
                good, f"data/debug_{i+1}_{j+1}.jpg",
            )

        pairs.append({
            "idx_a": i, "idx_b": j,
            "pts_a": pts_a, "pts_b": pts_b,
            "K_a": images[i]["K"], "K_b": images[j]["K"],
            "matches": good,
        })
        print(f"  Pair ({i+1}, {j+1}) ready: {len(good)} matches.")

    print(f"\n[feature_matcher] {len(pairs)} valid pair(s).\n")
    return pairs
