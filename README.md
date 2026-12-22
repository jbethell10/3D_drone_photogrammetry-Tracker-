# Drone Photogrammetry

![Python](https://img.shields.io/badge/python-3.11-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![SfM](https://img.shields.io/badge/structure--from--motion-built%20from%20scratch-orange)

**Turns a video of an object into a 3D mesh. The geometry at its core is written from scratch, with no COLMAP.**

Film an object while circling it, and the pipeline works out where the camera was in every key frame, places thousands of
points in 3D, refines everything together, and fits a surface to the result.

![Mesh reconstructed from several videos of the same object](docs/images/cmp_merged_front.png)

| Point cloud, front | Point cloud, top | With recovered camera positions (green) |
|---|---|---|
| ![Point cloud from the front](docs/images/core_front.png) | ![Point cloud from above](docs/images/core_top.png) | ![Point cloud with camera positions in green](docs/images/core_with_cams.png) |

## Results

Real video has no ground truth, so I built a synthetic benchmark: 24 cameras circling a known scene, with noise and 8% bad
matches added on purpose.

| | Camera position error | Cameras recovered |
|---|---|---|
| First version | 0.45187 | 24 of 24 |
| **Final version** | **0.03823 (11.8x lower)** | **24 of 24** |

Error is in scene units. All eight tuning attempts, including the four I reverted, are logged in [`results_log.csv`](results_log.csv).

**The most useful result was a failure.** One change cut reprojection error, the usual quality score, from 59 px to 1.6 px, but
made the real camera positions about 4x worse. It had removed exactly the evidence that would have exposed its own mistakes.
Without ground truth, it would have looked like a win.

## What is built from scratch

It follows the same rule as my drone tracker, [AeroTrack](https://github.com/jbethell10/AeroTrack): write the core algorithm
instead of importing it. The structure-from-motion loop, bundle adjustment and multi-video registration sit directly on OpenCV
and SciPy building blocks.

| Stage | Built from scratch? |
|---|---|
| Feature tracking | **Yes — orchestration.** Sparse KLT tracking (`cv2.calcOpticalFlowPyrLK`) with a hand-rolled forward-backward consistency check to drop drifted tracks, and reseeding logic that avoids regions already covered by live tracks (`src/tracker.py`). |
| Camera intrinsics | **Yes.** No EXIF/calibration available for arbitrary video, so `src/camera.py` estimates K from a phone-camera field-of-view heuristic (24mm-equivalent by default, overridable). |
| Structure-from-motion | **Yes.** A full incremental SfM loop written from the equations up (`src/sfm_engine.py`): essential-matrix bootstrap fixes the one global scale, every subsequent keyframe is registered via PnP resection against the growing 3D map, and new points are triangulated from pairs of now-known poses. Uses OpenCV's essential-matrix/PnP primitives, not a prebuilt SfM library. |
| Bundle adjustment | **Yes.** Hand-rolled residual/Jacobian packing over every camera pose and map point jointly (`src/bundle_adjustment.py`), solved with `scipy.optimize.least_squares` (sparse Jacobian, trust-region). The two bootstrap cameras are held fixed to remove the reconstruction's 7-DOF gauge freedom. |
| Multi-video registration | **Yes.** When PnP resection fails because a keyframe shares too few track IDs with the existing map (diagnosed on a real run: track-ID overlap with the bootstrap points fell from 72% to 0% within 44 keyframes due to continuous KLT reseeding), a wide-baseline SIFT + FLANN fallback re-matches it against the map directly. |
| Meshing | **No.** Open3D: statistical outlier removal → KNN normal estimation → Poisson surface reconstruction. |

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

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick start (no camera required)

A synthetic orbit video exercises the full pipeline end-to-end:

```bash
python3 tests/make_synthetic_video.py
python3 main.py data/synthetic_orbit.mp4 --output output/mesh.ply
```

This takes about two minutes and opens a 3D viewer at the end. Add `--no-viewer` on a machine without a display.

To check it against known geometry. The first is exact and takes a second. The second is the benchmark above and takes about two minutes:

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

## Limitations

- Camera intrinsics (K) come from a phone-camera field-of-view heuristic, not real calibration — the least accurate assumption in the pipeline unless a correct `--focal-35mm-equiv` is supplied.
- The object must be static with the camera moving around it (an orbit); there's no handling for a moving subject.
- Loop closure is implicit — pinning the bootstrap pair plus periodic and final bundle adjustment pulls the sequence back into consistency — rather than an explicit loop-closure detection/optimization stage.
- The wide-baseline SIFT fallback for multi-video registration was added to fix one diagnosed failure mode (track-ID churn over long sequences); it hasn't been stress-tested across arbitrary camera setups.
- Accuracy numbers above come from a synthetic benchmark with injected noise/outliers approximating real tracking imprecision — real footage has no ground truth to score against directly.
