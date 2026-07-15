# 3D Drone Photogrammetry

![Python](https://img.shields.io/badge/python-3.11-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![SfM](https://img.shields.io/badge/structure--from--motion-built%20from%20scratch-orange)

**A video-based photogrammetry pipeline: feed in an orbit video of a static object, get back a reconstructed 3D mesh — with the structure-from-motion core built from scratch.**

Point a camera at an object, walk (or fly) around it, and hand the resulting video to this pipeline: KLT feature tracking selects keyframes, an incremental structure-from-motion solver (essential-matrix bootstrap → PnP resection → triangulation) recovers camera poses and a 3D point cloud, a hand-rolled bundle adjustment jointly refines everything against reprojection error, and Poisson surface reconstruction turns the resulting point cloud into a watertight mesh.

## Reconstructions

| Front | Top | Camera poses |
|---|---|---|
| ![Reconstructed mesh, front view](docs/images/core_front.png) | ![Reconstructed mesh, top view](docs/images/core_top.png) | ![Reconstructed mesh with recovered camera poses overlaid](docs/images/core_with_cams.png) |

A comparison render from a later pipeline iteration:

![Comparison render of a merged multi-video reconstruction, front view](docs/images/cmp_merged_front.png)

## Why this project

This is the sibling of my [AeroTrack](https://github.com/jbethell10/AeroTrack) drone-tracking project (SORT-style multi-object tracking, hand-rolled Kalman filter and homography). Same philosophy, different problem: **build the core algorithm yourself instead of importing a package that does the whole job.** There's no COLMAP or Meshroom under the hood — the SfM loop, the bundle adjustment, and the multi-video registration fallback are all implemented directly against OpenCV/SciPy primitives.

| Stage | Built from scratch? |
|---|---|
| Feature tracking | **Yes — orchestration.** Sparse KLT tracking (`cv2.calcOpticalFlowPyrLK`) with a hand-rolled forward-backward consistency check to drop drifted tracks, and reseeding logic that avoids regions already covered by live tracks (`src/tracker.py`). |
| Camera intrinsics | **Yes.** No EXIF/calibration available for arbitrary video, so `src/camera.py` estimates K from a phone-camera field-of-view heuristic (24mm-equivalent by default, overridable). |
| Structure-from-motion | **Yes.** A full incremental SfM loop written from the equations up (`src/sfm_engine.py`): essential-matrix bootstrap fixes the one global scale, every subsequent keyframe is registered via PnP resection against the growing 3D map, and new points are triangulated from pairs of now-known poses. Uses OpenCV's essential-matrix/PnP primitives, not a prebuilt SfM library. |
| Bundle adjustment | **Yes.** Hand-rolled residual/Jacobian packing over every camera pose and map point jointly (`src/bundle_adjustment.py`), solved with `scipy.optimize.least_squares` (sparse Jacobian, trust-region). The two bootstrap cameras are held fixed to remove the reconstruction's 7-DOF gauge freedom. |
| Multi-video registration | **Yes.** When PnP resection fails because a keyframe shares too few track IDs with the existing map (diagnosed on a real run: track-ID overlap with the bootstrap points fell from 72% to 0% within 44 keyframes due to continuous KLT reseeding), a wide-baseline SIFT + FLANN fallback re-matches it against the map directly. |
| Meshing | Open3D: statistical outlier removal → KNN normal estimation → Poisson surface reconstruction. Not reimplemented, deliberately — same reasoning as using pretrained YOLO in AeroTrack. |

## Architecture

```
orbit video(s)
   │
   ▼
Keyframe selection (video_ingest.py + tracker.py) ── keep a frame when
   │                                                  it's sharp (Laplacian
   │                                                  variance) and has
   │                                                  accumulated enough
   │                                                  KLT parallax since
   │                                                  the last keyframe
   ▼
Incremental SfM (sfm_engine.py) ── 1. bootstrap: essential matrix +
   │                                  recoverPose + triangulation (fixes
   │                                  the one global scale)
   │                               2. each later keyframe: PnP resection
   │                                  against the existing map, falling
   │                                  back to wide-baseline SIFT matching
   │                                  if track-ID continuity has broken
   │                               3. triangulate newly-visible points
   ▼
Bundle adjustment (bundle_adjustment.py) ── joint reprojection-error
   │                                        refinement over every pose
   │                                        and point; periodic passes
   │                                        during SfM bound drift before
   │                                        it compounds
   ▼
Reprojection filtering ── drop map points whose per-point error exceeds
   │                       a threshold before meshing
   ▼
Meshing (reconstructor.py) ── outlier removal → normal estimation →
   │                           Poisson reconstruction
   ▼
Export (exporter.py) ── .ply / .obj + interactive Open3D viewer
```

## Iterative tuning, with a ground-truth benchmark

Real captured video has no ground truth, so `tests/benchmark_sfm.py` builds a synthetic 24-camera orbit scene with injected per-observation pixel noise and a fixed fraction of outlier (mismatched-track) observations, and scores reconstructed camera positions against known ground truth (Umeyama alignment) — giving a single `cam_rms_error` number that's comparable across tuning iterations. `results_log.csv` is the running log of every iteration tried against that fixed benchmark, kept honest by recording the reverted attempts alongside the ones that worked:

- Baseline `cam_rms_error`: **0.45187**
- Biggest single win: rejecting points at triangulation time (not just at the end) if their reprojection error against their own founding observations is already too high — **0.45187 → 0.03969** (11.4x).
- Final logged result: **0.03823** (~11.8x improvement over baseline), all 24/24 cameras registered.
- A documented negative result worth calling out: restricting bundle adjustment to each camera's own RANSAC-inlier observations *improved* reprojection error dramatically (59px → 1.6px) but made actual position accuracy **4x worse** (0.03969 → 0.14678) — reverted, because it turned out to be circular (locking in whatever bias the initial pose estimate had). Reprojection error alone is not a trustworthy proxy for accuracy once you also control which residuals get to count.

Separately, `tests/test_sfm_synthetic.py` is a noise-free correctness regression test: a known point cloud and 8-camera orbit, checked against exact recovered geometry, to catch scale-consistency bugs numerically rather than only by eyeballing a mesh.

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install opencv-python numpy scipy open3d
```

## Quick start (no camera required)

A synthetic orbit video exercises the full pipeline end-to-end:

```bash
python3 tests/make_synthetic_video.py
python3 main.py data/synthetic_orbit.mp4 --output output/mesh.ply
```

To check correctness against known ground truth instead of eyeballing a mesh:

```bash
python3 tests/test_sfm_synthetic.py
python3 tests/benchmark_sfm.py --noise-px 1.5 --outlier-frac 0.08
```

## Running on your own footage

```bash
python3 main.py my_scan.mp4 --output output/mesh.ply --focal-35mm-equiv 26
```

Useful flags:

- `--max-dim` — downscale frames (default 1280px on the longer edge).
- `--min-parallax` / `--min-blur-score` — keyframe selection thresholds; lower `--min-parallax` if too few keyframes are selected.
- `--max-point-reproj-error` — how aggressively map points are filtered before meshing.
- `--no-bundle-adjust` — skip the global refinement pass (faster, less accurate).
- Multiple videos of the same static object can be passed together; later videos are registered against the first via wide-baseline matching to fill in coverage gaps.

## Honest limitations

- Camera intrinsics (K) come from a phone-camera field-of-view heuristic, not real calibration — the least accurate assumption in the pipeline unless a correct `--focal-35mm-equiv` is supplied.
- The object must be static with the camera moving around it (an orbit); there's no handling for a moving subject.
- Loop closure is implicit — pinning the bootstrap pair plus periodic and final bundle adjustment pulls the sequence back into consistency — rather than an explicit loop-closure detection/optimization stage.
- The wide-baseline SIFT fallback for multi-video registration was added to fix one diagnosed failure mode (track-ID churn over long sequences); it hasn't been stress-tested across arbitrary camera setups.
- Accuracy numbers above come from a synthetic benchmark with injected noise/outliers approximating real tracking imprecision — real footage has no ground truth to score against directly.
