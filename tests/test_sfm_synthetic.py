"""
test_sfm_synthetic.py
----------------------
Synthetic ground-truth test for sfm_engine.py.

Generates a known 3D point cloud and a known 8-camera orbit, projects to
perfect (noise-free) 2D observations, and checks that run_incremental_sfm
recovers camera positions consistent with ground truth up to the single
global scale factor established at bootstrap.

This is the concrete proof that resection-based incremental SfM does not
have the old geometry_engine.py's scale-consistency bug: if later cameras
were landing at the wrong scale/depth relative to the bootstrap pair (the
old bug), this test would catch it numerically instead of just visually.

Run directly: python3 tests/test_sfm_synthetic.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from src.sfm_engine import run_incremental_sfm


def umeyama_alignment(A: np.ndarray, B: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Best-fit similarity transform (scale s, rotation R, translation t) mapping
    A onto B: minimises sum ||s * R @ A_i + t - B_i||^2. Needed because SfM
    reconstructions have a free global rotation/translation/scale (gauge
    freedom) -- comparing raw coordinates against ground truth isn't valid
    until both are expressed in the same frame.
    """
    mu_A, mu_B = A.mean(axis=0), B.mean(axis=0)
    Aa, Bb = A - mu_A, B - mu_B

    Sigma = (Bb.T @ Aa) / len(A)
    U, D, Vt = np.linalg.svd(Sigma)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1

    R = U @ S @ Vt
    var_A = (Aa ** 2).sum(axis=1).mean()
    s = np.trace(np.diag(D) @ S) / var_A
    t = mu_B - s * R @ mu_A
    return s, R, t


def look_at_pose(cam_pos: np.ndarray, target: np.ndarray = np.zeros(3)) -> tuple[np.ndarray, np.ndarray]:
    """World-to-camera (R, t), OpenCV convention (X right, Y down, Z forward)."""
    forward = target - cam_pos
    forward /= np.linalg.norm(forward)
    world_up = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)

    R = np.vstack([right, -up, forward])
    t = (-R @ cam_pos).reshape(3, 1)
    return R, t


def main():
    rng = np.random.default_rng(0)
    K = np.array([[800.0, 0, 320.0], [0, 800.0, 240.0], [0, 0, 1.0]])
    img_w, img_h = 640, 480

    n_points = 400
    points_gt = rng.uniform(-1.0, 1.0, size=(n_points, 3))

    n_cams = 8
    radius = 5.0
    angles = np.linspace(0, 2 * np.pi * (n_cams - 1) / n_cams, n_cams)
    cam_positions_gt = np.stack(
        [radius * np.cos(angles), np.zeros(n_cams), radius * np.sin(angles)], axis=1
    )
    poses_gt = [look_at_pose(c) for c in cam_positions_gt]

    print("Projecting synthetic points into each camera ...")
    keyframes = []
    for i, (R, t) in enumerate(poses_gt):
        Xc = (R @ points_gt.T).T + t.ravel()
        in_front = Xc[:, 2] > 0.1
        uvw = (K @ Xc.T).T
        uv = uvw[:, :2] / uvw[:, 2:3]
        in_bounds = (uv[:, 0] >= 0) & (uv[:, 0] < img_w) & (uv[:, 1] >= 0) & (uv[:, 1] < img_h)
        visible = in_front & in_bounds

        obs = {tid: (float(uv[tid, 0]), float(uv[tid, 1])) for tid in np.where(visible)[0]}
        keyframes.append({"idx": i, "obs": obs})
        print(f"  cam {i}: {len(obs)} points visible")

    poses, points3d, _boot_idx = run_incremental_sfm(keyframes, K, min_bootstrap_inliers=20, min_pnp_inliers=15)

    assert len(poses) == n_cams, f"Expected all {n_cams} cameras registered, got {len(poses)}"

    # SfM has a free global rotation/translation/scale (gauge freedom), so
    # align the recovered trajectory onto ground truth with a best-fit
    # similarity transform before comparing -- this is the correct way to
    # check that every camera landed in a single consistent scale/frame,
    # rather than each pair silently carrying its own arbitrary scale (the
    # old bug).
    recovered_positions = np.array([(-poses[i][0].T @ poses[i][1].ravel()) for i in range(n_cams)])
    s, R_align, t_align = umeyama_alignment(recovered_positions, cam_positions_gt)
    aligned = (s * (R_align @ recovered_positions.T).T) + t_align

    print(f"\nFitted alignment scale: {s:.4f} (true bootstrap baseline was "
          f"{np.linalg.norm(cam_positions_gt[1] - cam_positions_gt[0]):.4f})")
    print("Per-camera position error after alignment:")
    max_err = 0.0
    for i in range(n_cams):
        err = np.linalg.norm(aligned[i] - cam_positions_gt[i])
        max_err = max(max_err, err)
        print(f"  cam {i}: aligned {aligned[i].round(4)}  true {cam_positions_gt[i].round(4)}  error {err:.6f}")

    print(f"\nMax camera position error after alignment: {max_err:.6f} (orbit radius {radius})")
    assert max_err < 1e-3 * radius, f"Camera position error too large ({max_err:.6f}) -- scale consistency FAILED"
    print("\nPASS -- every camera is scale-consistent with the bootstrap pair (single rigid alignment fits all 8).")


if __name__ == "__main__":
    main()
