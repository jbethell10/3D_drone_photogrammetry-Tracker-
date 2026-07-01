"""
geometry_engine.py
------------------
Pose recovery and triangulation across all image pairs, with world-frame
unification.

Strategy:
  1. Anchor pairs (idx_a == 0): triangulate directly → already in world frame.
     Also record the world pose of each non-zero camera.
  2. Non-anchor pairs (idx_a != 0): triangulate in local frame of camera idx_a,
     then transform to world frame using that camera's recorded world pose.

This lets us sample geometry visible only in non-anchor views (e.g. the back
of the can that camera 0 never sees).

Scale note: each pair's t is unit length. Anchor-pair points land at depths
proportional to scene_depth/baseline. Non-anchor points after world-transform
will be in the same neighbourhood if baselines are similar (roughly true when
the photographer moves at constant distance). A percentile clip removes the
remaining outliers.
"""

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Pose estimation
# ---------------------------------------------------------------------------

def estimate_pose(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    K_a: np.ndarray,
    K_b: np.ndarray,
    ransac_threshold: float = 0.005,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Recover (R, t) between two images with independent K matrices.

    Each point set is normalised by its own K before findEssentialMat so
    the model is correct even when images have different resolutions.

    Returns R, t, inlier_mask (0/1 values), n_inliers.
    """
    pts_a_norm = cv2.undistortPoints(pts_a, K_a, distCoeffs=None)
    pts_b_norm = cv2.undistortPoints(pts_b, K_b, distCoeffs=None)

    E, mask = cv2.findEssentialMat(
        pts_a_norm, pts_b_norm,
        focal=1.0, pp=(0.0, 0.0),
        method=cv2.RANSAC,
        prob=0.9999,
        threshold=ransac_threshold,
    )

    if E is None or mask is None:
        return None, None, None, 0

    retval, R, t, inlier_mask = cv2.recoverPose(
        E, pts_a_norm, pts_b_norm,
        focal=1.0, pp=(0.0, 0.0),
        mask=mask,
    )

    return R, t, inlier_mask, retval


# ---------------------------------------------------------------------------
# Triangulation
# ---------------------------------------------------------------------------

def triangulate(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    K_a: np.ndarray,
    K_b: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    inlier_mask: np.ndarray,
) -> np.ndarray:
    """
    Triangulate inlier correspondences. Camera A is at origin, B at (R, t).
    Returns points in camera A's local coordinate frame.
    """
    P_a = K_a @ np.hstack((np.eye(3), np.zeros((3, 1))))
    P_b = K_b @ np.hstack((R, t))

    mask_flat    = (inlier_mask.ravel() > 0)
    inlier_pts_a = pts_a[mask_flat].reshape(-1, 2).T
    inlier_pts_b = pts_b[mask_flat].reshape(-1, 2).T

    if inlier_pts_a.shape[1] == 0:
        return np.empty((0, 3))

    pts_hom  = cv2.triangulatePoints(P_a, P_b, inlier_pts_a, inlier_pts_b)
    pts_hom /= pts_hom[3]
    pts_3d   = pts_hom[:3].T

    # recoverPose already verified chirality for these inliers.
    # We only discard points with significantly negative Z (numerical noise).
    return pts_3d[pts_3d[:, 2] > -0.01]


# ---------------------------------------------------------------------------
# World-frame unification
# ---------------------------------------------------------------------------

def transform_to_world(
    pts_local: np.ndarray,
    R_world: np.ndarray,
    t_world: np.ndarray,
) -> np.ndarray:
    """
    Bring local-frame points into the world frame.

    world_pt = R_world · local_pt + t_world
    """
    return (R_world @ pts_local.T).T + t_world.ravel()


# ---------------------------------------------------------------------------
# High-level
# ---------------------------------------------------------------------------

def build_point_cloud(pairs: list[dict]) -> np.ndarray:
    """
    Triangulate all pairs and merge into one world-frame point cloud.

    Pass 1 — anchor pairs (idx_a == 0):
        Triangulate directly. Store world poses for all secondary cameras.

    Pass 2 — non-anchor pairs (idx_a != 0):
        Triangulate in local frame of camera idx_a, then transform to world
        using that camera's stored world pose.
    """
    # Camera 0 is the world origin.
    world_poses: dict[int, tuple[np.ndarray, np.ndarray]] = {
        0: (np.eye(3), np.zeros((3, 1)))
    }
    all_points: list[np.ndarray] = []

    # --- Pass 1: anchor pairs ---
    anchor_pairs = [p for p in pairs if p["idx_a"] == 0]
    other_pairs  = [p for p in pairs if p["idx_a"] != 0]

    for pair in anchor_pairs:
        a, b = pair["idx_a"], pair["idx_b"]
        print(f"[geometry_engine] Anchor pair ({a+1}, {b+1}) ...")
        R, t, mask, n = estimate_pose(
            pair["pts_a"], pair["pts_b"], pair["K_a"], pair["K_b"]
        )
        if R is None:
            print("  Essential Matrix failed — skipping.")
            continue
        print(f"  Chirality inliers: {n}/{len(pair['pts_a'])}")

        pts = triangulate(
            pair["pts_a"], pair["pts_b"],
            pair["K_a"], pair["K_b"],
            R, t, mask,
        )
        print(f"  Triangulated {len(pts)} points.")

        if len(pts) > 0:
            all_points.append(pts)
            world_poses[b] = (R, t)

    # --- Pass 2: non-anchor pairs ---
    for pair in other_pairs:
        a, b = pair["idx_a"], pair["idx_b"]
        if a not in world_poses:
            print(f"[geometry_engine] Skipping ({a+1},{b+1}) — no world pose for camera {a+1}.")
            continue

        print(f"[geometry_engine] Non-anchor pair ({a+1}, {b+1}) ...")
        R, t, mask, n = estimate_pose(
            pair["pts_a"], pair["pts_b"], pair["K_a"], pair["K_b"]
        )
        if R is None:
            print("  Essential Matrix failed — skipping.")
            continue
        print(f"  Chirality inliers: {n}/{len(pair['pts_a'])}")

        pts_local = triangulate(
            pair["pts_a"], pair["pts_b"],
            pair["K_a"], pair["K_b"],
            R, t, mask,
        )
        print(f"  Triangulated {len(pts_local)} local points.")

        if len(pts_local) > 0:
            R_w, t_w = world_poses[a]
            pts_world = transform_to_world(pts_local, R_w, t_w)
            all_points.append(pts_world)

    if not all_points:
        raise RuntimeError("No 3D points triangulated from any pair.")

    combined = np.vstack(all_points)
    n_raw = len(combined)

    # Clip per-axis 3% tails to remove background and outlier geometry.
    for axis in range(3):
        v  = combined[:, axis]
        lo = np.percentile(v, 3)
        hi = np.percentile(v, 97)
        combined = combined[(combined[:, axis] >= lo) & (combined[:, axis] <= hi)]

    print(f"\n[geometry_engine] Cloud: {n_raw} raw → {len(combined)} after clip.\n")
    return combined
