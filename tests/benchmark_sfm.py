"""
benchmark_sfm.py
-----------------
Ground-truth accuracy benchmark for sfm_engine.py + bundle_adjustment.py,
used for parameter tuning.

Unlike test_sfm_synthetic.py (a noise-free correctness regression test),
this injects controlled per-observation pixel noise and a fraction of
outlier (mismatched-track) observations to approximate real tracking
imprecision, while still having exact ground truth to score against --
real captured video has no ground truth at all, so this is the only way
to measure "accuracy" quantitatively while tuning parameters.

Scope: this exercises sfm_engine.py, bundle_adjustment.py, and the
reprojection-error point filter. It does NOT exercise tracker.py or
video_ingest.py, since those only matter against real image content --
this benchmark synthesizes 2D observations directly.

The scene (seed, point/camera count, noise, outlier fraction) is fixed
across the tuning loop so iterations are comparable -- it is the "test
dataset" for this benchmark, not something to change per iteration.

Run: python3 tests/benchmark_sfm.py [--noise-px 1.5] [--outlier-frac 0.08]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from tests.test_sfm_synthetic import look_at_pose, umeyama_alignment
from src.sfm_engine import run_incremental_sfm
from src.bundle_adjustment import refine, point_reprojection_rms


def build_scene(seed: int, n_points: int = 400, n_cams: int = 24, radius: float = 5.0,
                 noise_px: float = 1.5, outlier_frac: float = 0.08):
    rng = np.random.default_rng(seed)
    K = np.array([[800.0, 0, 320.0], [0, 800.0, 240.0], [0, 0, 1.0]])
    img_w, img_h = 640, 480

    points_gt = rng.uniform(-1.0, 1.0, size=(n_points, 3))
    angles = np.linspace(0, 2 * np.pi * (n_cams - 1) / n_cams, n_cams)
    cam_positions_gt = np.stack(
        [radius * np.cos(angles), np.zeros(n_cams), radius * np.sin(angles)], axis=1
    )
    poses_gt = [look_at_pose(c) for c in cam_positions_gt]

    keyframes = []
    for i, (R, t) in enumerate(poses_gt):
        Xc = (R @ points_gt.T).T + t.ravel()
        in_front = Xc[:, 2] > 0.1
        uvw = (K @ Xc.T).T
        uv = uvw[:, :2] / uvw[:, 2:3]
        uv = uv + rng.normal(0, noise_px, uv.shape)  # simulate detector/tracking noise
        in_bounds = (uv[:, 0] >= 0) & (uv[:, 0] < img_w) & (uv[:, 1] >= 0) & (uv[:, 1] < img_h)
        visible = in_front & in_bounds

        obs = {}
        for tid in np.where(visible)[0]:
            if rng.random() < outlier_frac:
                # Simulate a mismatched/occlusion-swapped track: a plausible
                # but wrong 2D position, not the true projection.
                obs[int(tid)] = (float(rng.uniform(0, img_w)), float(rng.uniform(0, img_h)))
            else:
                obs[int(tid)] = (float(uv[tid, 0]), float(uv[tid, 1]))
        keyframes.append({"idx": i, "obs": obs})

    return keyframes, K, cam_positions_gt


def run_benchmark(
    seed: int = 0, noise_px: float = 1.5, outlier_frac: float = 0.08,
    use_bundle_adjust: bool = True, max_point_reproj_error: float = 3.0,
    bundle_adjust_iters: int = 400,
) -> dict:
    keyframes, K, cam_positions_gt = build_scene(seed, noise_px=noise_px, outlier_frac=outlier_frac)

    try:
        poses, points3d = run_incremental_sfm(keyframes, K)
    except RuntimeError as e:
        return {"error": str(e)}

    if use_bundle_adjust:
        boot_idx = (keyframes[0]["idx"], keyframes[1]["idx"])
        poses, points3d = refine(
            poses, points3d, keyframes, K, fixed_indices=boot_idx, max_nfev=bundle_adjust_iters
        )

    errors = point_reprojection_rms(poses, points3d, keyframes, K)
    points3d = {tid: p for tid, p in points3d.items() if errors[tid] <= max_point_reproj_error}

    if len(poses) < 3:
        return {"error": f"only {len(poses)} cameras registered"}

    cam_ids = sorted(poses)
    recovered_positions = np.array([(-poses[i][0].T @ poses[i][1].ravel()) for i in cam_ids])
    gt_positions = np.array([cam_positions_gt[i] for i in cam_ids])
    s, R_align, t_align = umeyama_alignment(recovered_positions, gt_positions)
    aligned = (s * (R_align @ recovered_positions.T).T) + t_align
    cam_rms = float(np.sqrt(np.mean(np.sum((aligned - gt_positions) ** 2, axis=1))))

    return {
        "cam_rms_error": cam_rms,
        "n_cams_registered": len(poses),
        "n_cams_total": len(keyframes),
        "n_points": len(points3d),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--noise-px", type=float, default=1.5)
    parser.add_argument("--outlier-frac", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    result = run_benchmark(seed=args.seed, noise_px=args.noise_px, outlier_frac=args.outlier_frac)
    if "error" in result:
        print(f"METRIC FAILED error={result['error']}")
    else:
        print(f"METRIC cam_rms_error={result['cam_rms_error']:.5f} "
              f"n_cams={result['n_cams_registered']}/{result['n_cams_total']} "
              f"n_points={result['n_points']}")
