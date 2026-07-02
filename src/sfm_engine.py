"""
sfm_engine.py
-------------
Incremental structure-from-motion over a sequence of keyframes.

This replaces the old geometry_engine.py's flawed strategy of independently
triangulating every image pair and rigidly stitching the results together.
cv2.recoverPose always returns a unit-norm translation, so every
independently-solved pair has its own arbitrary scale -- merging them
without reconciling that scale was the root cause of the old pipeline's
broken geometry.

Strategy (standard incremental SfM):
  1. Bootstrap from the first two keyframes: essential matrix + recoverPose
     + triangulation. This fixes the one arbitrary global scale for the
     whole reconstruction -- everything after this point is tied back to it.
  2. For every subsequent keyframe, solve its pose via PnP (cv2.solvePnPRansac)
     against the 3D map points already triangulated. PnP needs no baseline
     assumption of its own -- it just fits the new camera to the existing,
     correctly-scaled point cloud. This is what actually fixes the bug,
     rather than working around it.
  3. Triangulate newly-visible track ids using the now-known absolute poses
     of two registered keyframes, extending the map.
"""

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Triangulation helper
# ---------------------------------------------------------------------------

def _triangulate_pair(P_a: np.ndarray, P_b: np.ndarray, pts_a: np.ndarray, pts_b: np.ndarray) -> np.ndarray:
    """pts_a, pts_b: (N, 2) pixel coordinates. Returns (N, 3) world points."""
    pts_hom = cv2.triangulatePoints(P_a, P_b, pts_a.T, pts_b.T)
    pts_hom /= pts_hom[3]
    return pts_hom[:3].T


def _reprojection_error(P: np.ndarray, pts: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    """Per-point pixel reprojection error of `xyz` (N,3) into camera P against `pts` (N,2)."""
    xyz_h = np.hstack([xyz, np.ones((len(xyz), 1))])
    proj = (P @ xyz_h.T).T
    proj_xy = proj[:, :2] / proj[:, 2:3]
    return np.linalg.norm(proj_xy - pts, axis=1)


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

def bootstrap(
    obs_a: dict[int, tuple[float, float]],
    obs_b: dict[int, tuple[float, float]],
    K: np.ndarray,
    ransac_threshold: float = 0.005,
    min_inliers: int = 30,
    max_triangulation_error: float = 5.0,
):
    """
    Recover relative pose and an initial 3D map from the first two keyframes.
    Camera a is the world origin. Returns (poses, points3d) or None on failure.

    A point whose reprojection error against its own two founding
    observations already exceeds `max_triangulation_error` is dropped
    immediately -- the essential-matrix RANSAC inlier mask (`pose_mask`)
    only checks that a correspondence is consistent with *some* rigid
    motion, not that its triangulated depth is actually well-conditioned
    or that the correspondence itself wasn't simply a mismatch. Points
    seeded from a single bad correspondence otherwise stay wrong for their
    entire lifetime in the map (later observations can't fix a point's
    3D position unless bundle adjustment gets enough good competing
    evidence to outweigh the bad seed), which is expensive to discover
    only at the very end of the pipeline.
    """
    shared = sorted(obs_a.keys() & obs_b.keys())
    if len(shared) < min_inliers:
        return None

    pts_a = np.float32([obs_a[t] for t in shared]).reshape(-1, 1, 2)
    pts_b = np.float32([obs_b[t] for t in shared]).reshape(-1, 1, 2)

    pts_a_n = cv2.undistortPoints(pts_a, K, distCoeffs=None)
    pts_b_n = cv2.undistortPoints(pts_b, K, distCoeffs=None)

    E, mask = cv2.findEssentialMat(
        pts_a_n, pts_b_n, focal=1.0, pp=(0.0, 0.0),
        method=cv2.RANSAC, prob=0.9999, threshold=ransac_threshold,
    )
    if E is None or mask is None:
        return None

    n_inliers, R, t, pose_mask = cv2.recoverPose(E, pts_a_n, pts_b_n, focal=1.0, pp=(0.0, 0.0), mask=mask)
    if n_inliers < min_inliers:
        return None

    inlier = pose_mask.ravel() > 0
    inlier_ids = [tid for tid, keep in zip(shared, inlier) if keep]

    P_a = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P_b = K @ np.hstack([R, t])
    inlier_pts_a = pts_a[inlier].reshape(-1, 2)
    inlier_pts_b = pts_b[inlier].reshape(-1, 2)
    xyz = _triangulate_pair(P_a, P_b, inlier_pts_a, inlier_pts_b)

    err_a = _reprojection_error(P_a, inlier_pts_a, xyz)
    err_b = _reprojection_error(P_b, inlier_pts_b, xyz)

    points3d = {
        tid: xyz[i] for i, tid in enumerate(inlier_ids)
        if xyz[i, 2] > 0 and err_a[i] <= max_triangulation_error and err_b[i] <= max_triangulation_error
    }
    poses = {"a": (np.eye(3), np.zeros((3, 1))), "b": (R, t)}
    return poses, points3d


# ---------------------------------------------------------------------------
# Incremental registration
# ---------------------------------------------------------------------------

def resection(
    obs: dict[int, tuple[float, float]],
    points3d: dict[int, np.ndarray],
    K: np.ndarray,
    reproj_error: float = 4.0,
    min_inliers: int = 20,
):
    """Solve a new keyframe's absolute pose via PnP against the existing map."""
    shared = [tid for tid in obs if tid in points3d]
    if len(shared) < min_inliers:
        return None

    obj_pts = np.float32([points3d[tid] for tid in shared])
    img_pts = np.float32([obs[tid] for tid in shared])

    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        obj_pts, img_pts, K, distCoeffs=None,
        reprojectionError=reproj_error, confidence=0.999, iterationsCount=500,
    )
    if not ok or inliers is None or len(inliers) < min_inliers:
        return None

    R, _ = cv2.Rodrigues(rvec)
    return R, tvec, len(inliers)


_SIFT = None


def _sift_features(gray: np.ndarray):
    """Cached SIFT keypoints+descriptors for a keyframe's grayscale image."""
    global _SIFT
    if _SIFT is None:
        _SIFT = cv2.SIFT_create(nfeatures=4000, contrastThreshold=0.02)
    kp, desc = _SIFT.detectAndCompute(gray, None)
    return kp, desc


def wide_baseline_resection(
    kf: dict,
    ref_kf: dict,
    points3d: dict[int, np.ndarray],
    K: np.ndarray,
    ratio_threshold: float = 0.75,
    match_pixel_tol: float = 3.0,
    reproj_error: float = 4.0,
    min_inliers: int = 15,
):
    """
    Fall back to wide-baseline SIFT matching when track-ID continuity has
    broken down: `resection()` can only use correspondences where the same
    KLT track ID survived from the map's founding observations all the way
    to the current keyframe, but continuous reseeding can churn through the
    entire tracked point population in a handful of keyframes even while
    plenty of real, matchable surface stays in view the whole time -- the
    physical points didn't go anywhere, only their ID numbers did.

    Matches `kf`'s SIFT features against `ref_kf` (an already-registered
    keyframe with a known pose), then for each match checks whether
    `ref_kf`'s matched pixel lands within `match_pixel_tol` of one of
    `ref_kf`'s own KLT-tracked observations that's already a map point --
    if so, that gives a (2D in kf, 3D from points3d) correspondence usable
    for PnP, bridging the two disconnected track segments at this keyframe.

    Requires `kf["gray"]` and `ref_kf["gray"]` (raw grayscale frames);
    returns None if unavailable, matching fails, or too few correspondences
    survive. `ref_kf["gray"]`'s SIFT features are recomputed each call --
    the caller is expected to only invoke this on resection() failure, so
    it's not on the hot path.
    """
    if "gray" not in kf or "gray" not in ref_kf:
        return None

    ref_track_ids = [tid for tid in ref_kf["obs"] if tid in points3d]
    if len(ref_track_ids) < min_inliers:
        return None
    ref_pts = np.float32([ref_kf["obs"][tid] for tid in ref_track_ids])

    kp_new, desc_new = _sift_features(kf["gray"])
    kp_ref, desc_ref = _sift_features(ref_kf["gray"])
    if desc_new is None or desc_ref is None or len(kp_new) < 2 or len(kp_ref) < 2:
        return None

    flann = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 5}, {"checks": 50})
    knn = flann.knnMatch(desc_new, desc_ref, k=2)
    good = [m for m, n in knn if m.distance < ratio_threshold * n.distance]
    if len(good) < min_inliers:
        return None

    obj_pts, img_pts = [], []
    for m in good:
        ref_xy = np.array(kp_ref[m.trainIdx].pt)
        dists = np.linalg.norm(ref_pts - ref_xy, axis=1)
        j = np.argmin(dists)
        if dists[j] <= match_pixel_tol:
            obj_pts.append(points3d[ref_track_ids[j]])
            img_pts.append(kp_new[m.queryIdx].pt)

    if len(obj_pts) < min_inliers:
        return None

    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        np.float32(obj_pts), np.float32(img_pts), K, distCoeffs=None,
        reprojectionError=reproj_error, confidence=0.999, iterationsCount=500,
    )
    if not ok or inliers is None or len(inliers) < min_inliers:
        return None

    R, _ = cv2.Rodrigues(rvec)
    return R, tvec, len(inliers)


def triangulate_new(
    obs_a: dict[int, tuple[float, float]],
    pose_a: tuple[np.ndarray, np.ndarray],
    obs_b: dict[int, tuple[float, float]],
    pose_b: tuple[np.ndarray, np.ndarray],
    K: np.ndarray,
    already_have: set[int],
    min_parallax_px: float = 2.0,
    max_triangulation_error: float = 5.0,
) -> dict[int, np.ndarray]:
    """Triangulate track ids visible in both keyframes but not yet in the map."""
    R_a, t_a = pose_a
    R_b, t_b = pose_b

    shared = [tid for tid in (obs_a.keys() & obs_b.keys()) if tid not in already_have]
    if not shared:
        return {}

    pts_a = np.float32([obs_a[t] for t in shared])
    pts_b = np.float32([obs_b[t] for t in shared])

    # Near-zero parallax is degenerate for triangulation -- skip those pairs.
    disp = np.linalg.norm(pts_a - pts_b, axis=1)
    keep = disp > min_parallax_px
    if not np.any(keep):
        return {}
    shared = [tid for tid, k in zip(shared, keep) if k]
    pts_a, pts_b = pts_a[keep], pts_b[keep]

    P_a = K @ np.hstack([R_a, t_a.reshape(3, 1)])
    P_b = K @ np.hstack([R_b, t_b.reshape(3, 1)])
    xyz = _triangulate_pair(P_a, P_b, pts_a, pts_b)

    err_a = _reprojection_error(P_a, pts_a, xyz)
    err_b = _reprojection_error(P_b, pts_b, xyz)

    good = {}
    for i, tid in enumerate(shared):
        z_a = (R_a @ xyz[i] + t_a.ravel())[2]
        z_b = (R_b @ xyz[i] + t_b.ravel())[2]
        if z_a > 0 and z_b > 0 and err_a[i] <= max_triangulation_error and err_b[i] <= max_triangulation_error:
            good[tid] = xyz[i]
    return good


# ---------------------------------------------------------------------------
# High-level entry point
# ---------------------------------------------------------------------------

def choose_bootstrap_pair(
    keyframes: list[dict],
    K: np.ndarray,
    ransac_threshold: float = 0.005,
    min_bootstrap_inliers: int = 30,
    search_window: int = 6,
):
    """
    Try bootstrapping keyframes[0] against each of the next `search_window`
    keyframes and keep whichever pair triangulates the most inlier points.

    Blindly bootstrapping from keyframes[0]/[1] risks a narrow-baseline pair
    (adjacent keyframes can be only a few degrees apart) -- triangulation
    from a narrow baseline is poorly conditioned (rays are nearly parallel,
    so depth is highly uncertain), and that uncertainty doesn't show up
    until later keyframes far from the bootstrap pair try to resection
    against it and fail. Inlier count after bootstrap's own RANSAC is a
    simple, principled proxy for "this pair had enough shared, reliable
    geometry" -- both insufficient parallax and insufficient overlap
    suppress it.

    Returns (j, boot_poses, points3d) for the winning second-keyframe index
    `j`, or None if no candidate pair bootstraps successfully.
    """
    best = None
    for j in range(1, min(search_window, len(keyframes) - 1) + 1):
        boot = bootstrap(
            keyframes[0]["obs"], keyframes[j]["obs"], K,
            ransac_threshold=ransac_threshold, min_inliers=min_bootstrap_inliers,
        )
        if boot is None:
            continue
        _, points3d = boot
        if best is None or len(points3d) > len(best[2]):
            best = (j, boot[0], points3d)
    return best


def _wide_baseline_candidates(
    keyframes: list[dict], poses: dict, last_good: int, max_candidates: int = 5
) -> list[int]:
    """
    Keyframe-list indices of already-registered keyframes to try
    wide-baseline matching against, most promising first: `last_good`
    (temporally closest, most likely to share surface) then a handful of
    others spread evenly across the registered set, in case even
    `last_good` has no shared surface left (e.g. it's itself near the
    start of a long stretch of track-ID churn).
    """
    idx_by_frame = {kf["idx"]: i for i, kf in enumerate(keyframes)}
    registered = sorted({idx_by_frame[fidx] for fidx in poses if fidx in idx_by_frame})
    if not registered:
        return []

    candidates = [last_good] if last_good in registered else []
    step = max(1, len(registered) // max_candidates)
    for k in registered[::step]:
        if k not in candidates:
            candidates.append(k)
        if len(candidates) >= max_candidates:
            break
    return candidates


def run_incremental_sfm(
    keyframes: list[dict],
    K: np.ndarray,
    ransac_threshold: float = 0.005,
    min_bootstrap_inliers: int = 30,
    min_pnp_inliers: int = 20,
    min_parallax_px: float = 2.0,
    bootstrap_search_window: int = 6,
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], dict[int, np.ndarray], tuple[int, int]]:
    """
    Register every keyframe's pose and build the 3D map.

    Each keyframe dict is {"idx": frame_idx, "obs": {track_id: (x, y)}}.
    Returns (poses, points3d, bootstrap_pair_idx) -- poses/points3d keyed by
    frame_idx / track_id, bootstrap_pair_idx is the (frame_idx, frame_idx)
    pair actually used to bootstrap (needed by callers that fix those two
    cameras during bundle adjustment).
    """
    if len(keyframes) < 2:
        raise RuntimeError("Need at least 2 keyframes to run SfM.")

    print(f"[sfm_engine] Searching keyframes 1..{min(bootstrap_search_window, len(keyframes)-1)} "
          f"for the best bootstrap partner for keyframe 0 ...")
    best = choose_bootstrap_pair(
        keyframes, K, ransac_threshold=ransac_threshold,
        min_bootstrap_inliers=min_bootstrap_inliers, search_window=bootstrap_search_window,
    )
    if best is None:
        raise RuntimeError(
            "Bootstrap failed -- no keyframe in the search window had enough "
            "reliable parallax/matches with keyframe 0. Try a slower orbit or lower --min-parallax."
        )
    j, boot_poses, points3d = best
    print(f"  Chose keyframe {j + 1} as bootstrap partner (frame {keyframes[j]['idx']}): "
          f"{len(points3d)} initial map points.")

    poses = {
        keyframes[0]["idx"]: boot_poses["a"],
        keyframes[j]["idx"]: boot_poses["b"],
    }
    bootstrap_pair_idx = (keyframes[0]["idx"], keyframes[j]["idx"])

    last_good = j  # index into `keyframes` of the most recently registered keyframe
    for i in range(1, len(keyframes)):
        if i == j:
            continue  # already registered as the bootstrap partner
        kf = keyframes[i]
        print(f"[sfm_engine] Resectioning keyframe {i + 1}/{len(keyframes)} (frame {kf['idx']}) ...")

        result = resection(kf["obs"], points3d, K, min_inliers=min_pnp_inliers)
        used_wide_baseline = False
        if result is None:
            # Track-ID continuity broke down (common well before a keyframe
            # actually runs out of real matchable surface -- reseeding can
            # churn through the tracked point population in a handful of
            # keyframes). Try bridging via descriptor matching against
            # already-registered keyframes before giving up on this one.
            for cand_idx in _wide_baseline_candidates(keyframes, poses, last_good):
                result = wide_baseline_resection(kf, keyframes[cand_idx], points3d, K)
                if result is not None:
                    used_wide_baseline = True
                    print(f"  Track-based resection failed; wide-baseline match against "
                          f"keyframe {cand_idx + 1} (frame {keyframes[cand_idx]['idx']}) succeeded.")
                    break

        if result is None:
            print("  Resection failed -- skipping keyframe.")
            continue

        R, t, n_inliers = result
        poses[kf["idx"]] = (R, t)
        print(f"  Resection ok: {n_inliers} inliers"
              f"{' (wide-baseline fallback)' if used_wide_baseline else ''}.")

        ref_kf = keyframes[last_good]
        new_pts = triangulate_new(
            ref_kf["obs"], poses[ref_kf["idx"]],
            kf["obs"], (R, t), K,
            already_have=set(points3d.keys()),
            min_parallax_px=min_parallax_px,
        )
        points3d.update(new_pts)
        last_good = i
        print(f"  +{len(new_pts)} new points ({len(points3d)} total).")

    print(f"\n[sfm_engine] {len(poses)}/{len(keyframes)} keyframes registered, "
          f"{len(points3d)} map points.\n")
    return poses, points3d, bootstrap_pair_idx
