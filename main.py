"""
main.py
-------
Entry point for the video-based photogrammetry pipeline.

Usage:
    python3 main.py data/scan.mp4
    python3 main.py data/scan.mp4 --output output/mesh.ply --max-dim 1280
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from src.video_ingest import open_video, blur_score, median_parallax
from src.tracker import Tracker
from src.camera import estimate_K
from src.sfm_engine import run_incremental_sfm
from src.bundle_adjustment import refine, point_reprojection_rms
from src.reconstructor import reconstruct_mesh
from src.exporter import save_mesh, export_and_view


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="3D Scanner -- video-based photogrammetry pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "video",
        help="Path to an orbit video of the object (static object, camera moves around it; 15-30s is plenty).",
    )
    parser.add_argument("--output", default="output/mesh.ply", help="Output mesh path (.ply or .obj).")
    parser.add_argument("--max-dim", type=int, default=1280, help="Downscale frames so the longer edge is at most this many pixels.")
    parser.add_argument("--focal-35mm-equiv", type=float, default=24.0, help="Camera's 35mm-equivalent focal length, if known (improves K estimate).")
    parser.add_argument("--min-parallax", type=float, default=15.0, help="Minimum median tracked-point displacement (px) between keyframes.")
    parser.add_argument("--min-blur-score", type=float, default=40.0, help="Minimum Laplacian-variance sharpness to accept a frame as a keyframe candidate.")
    parser.add_argument("--no-bundle-adjust", action="store_true", help="Skip the global bundle adjustment refinement pass.")
    parser.add_argument("--bundle-adjust-iters", type=int, default=400, help="Max function evaluations for bundle adjustment.")
    parser.add_argument("--max-point-reproj-error", type=float, default=3.0, help="Drop map points whose RMS reprojection error (px) exceeds this before meshing.")
    parser.add_argument("--no-viewer", action="store_true", help="Save the mesh but skip launching the interactive viewer.")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Phase 1 -- Keyframe selection
# ---------------------------------------------------------------------------

def select_keyframes(video_path: str, max_dim: int, min_parallax: float,
                      min_blur_score: float, focal_35mm_equiv: float):
    """
    Walk every video frame through the tracker; keep a frame as a keyframe
    when it's sharp and has accumulated enough parallax since the last one.
    """
    tracker = Tracker()
    keyframes = []
    last_kf_obs = None
    K = None

    for frame_idx, _bgr, gray in open_video(video_path, max_dim=max_dim):
        if K is None:
            h, w = gray.shape
            K = estimate_K(w, h, focal_35mm_equiv=focal_35mm_equiv)

        if frame_idx == 0:
            tracker.init(gray)
            obs = tracker.observations()
            keyframes.append({"idx": frame_idx, "obs": obs})
            last_kf_obs = obs
            continue

        tracker.update(gray)

        if blur_score(gray) < min_blur_score:
            continue

        obs = tracker.observations()
        if median_parallax(last_kf_obs, obs) >= min_parallax:
            keyframes.append({"idx": frame_idx, "obs": obs})
            last_kf_obs = obs

    return keyframes, K


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    print("=" * 60)
    print("  3D Scanner Pipeline (video)")
    print("=" * 60)

    if not Path(args.video).is_file():
        print(f"[ERROR] File not found: '{args.video}'")
        sys.exit(1)

    print(f"\n[Phase 1] Reading '{args.video}' and selecting keyframes ...")
    keyframes, K = select_keyframes(
        args.video, args.max_dim, args.min_parallax, args.min_blur_score, args.focal_35mm_equiv
    )
    print(f"  {len(keyframes)} keyframes selected.")
    if len(keyframes) < 2:
        print("[ERROR] Not enough keyframes -- try a longer video or lower --min-parallax.")
        sys.exit(1)

    print("\n[Phase 2] Running incremental structure-from-motion ...")
    poses, points3d = run_incremental_sfm(keyframes, K)
    if len(points3d) == 0:
        print("[ERROR] No 3D points triangulated.")
        sys.exit(1)

    if not args.no_bundle_adjust:
        print("\n[Phase 3] Bundle adjustment ...")
        boot_idx = (keyframes[0]["idx"], keyframes[1]["idx"])
        poses, points3d = refine(
            poses, points3d, keyframes, K, fixed_indices=boot_idx,
            max_nfev=args.bundle_adjust_iters,
        )

    print(f"\n[Phase 3b] Dropping map points with RMS reprojection error > {args.max_point_reproj_error}px ...")
    errors = point_reprojection_rms(poses, points3d, keyframes, K)
    points3d = {tid: pt for tid, pt in points3d.items() if errors[tid] <= args.max_point_reproj_error}
    n_dropped = len(errors) - len(points3d)
    print(f"  Dropped {n_dropped}/{len(errors)} points ({len(points3d)} remain).")
    if len(points3d) < 50:
        print("[ERROR] Too few points survived reprojection filtering -- "
              "try a higher --max-point-reproj-error or check tracking quality.")
        sys.exit(1)

    print("\n[Phase 4] Reconstructing surface mesh ...")
    point_cloud = np.array(list(points3d.values()))
    mesh = reconstruct_mesh(point_cloud)

    if args.no_viewer:
        print("\n[Phase 5] Exporting ...")
        save_mesh(mesh, args.output)
    else:
        print("\n[Phase 5] Exporting and launching viewer ...")
        export_and_view(mesh, args.output)

    print("\n" + "=" * 60)
    print(f"  Done. Mesh saved to '{args.output}'")
    print("=" * 60)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    args = parse_args()
    run(args)
