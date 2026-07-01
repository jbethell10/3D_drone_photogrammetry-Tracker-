"""
make_synthetic_video.py
------------------------
Generates a synthetic orbit video for exercising the full pipeline
end-to-end when no real capture is available yet. Renders ~150 textured
markers scattered on a sphere ("object" surface features), viewed by a
camera orbiting 360 degrees around it, and writes the frames to an mp4.

This is only a smoke-test aid, not a stand-in for real capture quality --
real photos/video will have much richer texture than these flat markers.

Run: python3 tests/make_synthetic_video.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from tests.test_sfm_synthetic import look_at_pose


def main():
    rng = np.random.default_rng(1)
    img_w, img_h = 960, 720
    K = np.array([[900.0, 0, img_w / 2], [0, 900.0, img_h / 2], [0, 0, 1.0]])

    n_points = 180
    # Scatter points on a lumpy sphere so there's real depth variation, not a flat wall.
    phi = rng.uniform(0, np.pi, n_points)
    theta = rng.uniform(0, 2 * np.pi, n_points)
    r = 1.0 + rng.uniform(-0.15, 0.15, n_points)
    points = np.stack([
        r * np.sin(phi) * np.cos(theta),
        r * np.cos(phi) * 0.8,
        r * np.sin(phi) * np.sin(theta),
    ], axis=1)
    colors = rng.integers(40, 230, size=(n_points, 3)).tolist()

    n_frames = 90
    radius = 4.0
    angles = np.linspace(0, 2 * np.pi, n_frames, endpoint=False)
    cam_positions = np.stack(
        [radius * np.cos(angles), np.full(n_frames, 0.3), radius * np.sin(angles)], axis=1
    )

    out_path = str(Path(__file__).resolve().parent.parent / "data" / "synthetic_orbit.mp4")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (img_w, img_h))

    print(f"Rendering {n_frames} frames -> {out_path}")
    for cam_pos in cam_positions:
        R, t = look_at_pose(cam_pos)
        frame = np.full((img_h, img_w, 3), 25, dtype=np.uint8)

        Xc = (R @ points.T).T + t.ravel()
        depth = Xc[:, 2]
        uvw = (K @ Xc.T).T
        uv = uvw[:, :2] / uvw[:, 2:3]

        order = np.argsort(-depth)  # painter's algorithm: far points first
        for i in order:
            if depth[i] <= 0.1:
                continue
            u, v = uv[i]
            if not (0 <= u < img_w and 0 <= v < img_h):
                continue
            size = max(3, int(70 / depth[i]))
            cv2.rectangle(
                frame,
                (int(u - size / 2), int(v - size / 2)),
                (int(u + size / 2), int(v + size / 2)),
                colors[i], -1,
            )
            cv2.rectangle(
                frame,
                (int(u - size / 2), int(v - size / 2)),
                (int(u + size / 2), int(v + size / 2)),
                (0, 0, 0), 1,
            )

        writer.write(frame)

    writer.release()
    print("Done.")


if __name__ == "__main__":
    main()
