"""
main.py
-------
Entry point for the 3D scanner pipeline.

Usage:
    python3 main.py data/img1.jpg data/img2.jpg
    python3 main.py data/img1.jpg data/img2.jpg data/img3.jpg data/img4.jpg
    python3 main.py data/img1.jpg data/img2.jpg --scale 0.3 --output output/mesh.ply
"""

import argparse
import sys
from pathlib import Path

from src.image_processing import load_images
from src.feature_matcher  import match_all_pairs
from src.geometry_engine  import build_point_cloud
from src.reconstructor    import reconstruct_mesh
from src.exporter         import export_and_view


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="3D Scanner — photogrammetry pipeline (2–4 images → mesh)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "images",
        nargs="+",
        metavar="IMAGE",
        help="Paths to 2–4 overlapping photos of the object.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=0.50,
        help="Downscale factor applied to all images before processing.",
    )
    parser.add_argument(
        "--ratio",
        type=float,
        default=0.75,
        help="Lowe's ratio test threshold for feature match filtering.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output/mesh.ply",
        help="Output path for the final mesh file (OBJ or PLY).",
    )
    parser.add_argument(
        "--no-debug",
        action="store_true",
        help="Skip saving match visualisation images.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    print("=" * 60)
    print("  3D Scanner Pipeline")
    print("=" * 60)

    # Validate input paths upfront.
    for p in args.images:
        if not Path(p).is_file():
            print(f"[ERROR] File not found: '{p}'")
            sys.exit(1)

    if not (2 <= len(args.images) <= 4):
        print(f"[ERROR] Provide 2–4 images. Got {len(args.images)}.")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Phase 1 — Load + preprocess
    # ------------------------------------------------------------------
    print(f"\n[Phase 1] Loading {len(args.images)} image(s) at {args.scale*100:.0f}% scale ...")
    images = load_images(args.images, scale=args.scale)

    # ------------------------------------------------------------------
    # Phase 2 — Feature extraction + matching
    # ------------------------------------------------------------------
    print("[Phase 2] Extracting features and matching sequential pairs ...")
    pairs = match_all_pairs(
        images,
        ratio_threshold=args.ratio,
        save_debug=not args.no_debug,
    )

    # ------------------------------------------------------------------
    # Phase 3 — Essential Matrix + triangulation
    # ------------------------------------------------------------------
    print("[Phase 3] Estimating pose and triangulating 3D points ...")
    point_cloud = build_point_cloud(pairs)

    # ------------------------------------------------------------------
    # Phase 4 — Surface reconstruction
    # ------------------------------------------------------------------
    print("[Phase 4] Reconstructing surface mesh ...")
    mesh = reconstruct_mesh(point_cloud)

    # ------------------------------------------------------------------
    # Phase 5 — Export + viewer
    # ------------------------------------------------------------------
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
