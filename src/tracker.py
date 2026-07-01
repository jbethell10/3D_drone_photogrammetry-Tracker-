"""
tracker.py
----------
Sparse KLT feature tracking across consecutive video frames.

Each tracked feature carries a persistent track_id so its 2D position can
be looked up at any later frame the track survived to -- this is what lets
sfm_engine know, for a map point triangulated at frame 5, exactly where it
re-appears at frame 40 without a fresh wide-baseline descriptor match.

Forward-backward optical flow consistency filters out drifted/lost tracks:
a good track should land back near its start when flow is run in reverse.
New corners are seeded whenever live tracks drop too low, in a mask that
excludes regions already covered by existing tracks.
"""

import cv2
import numpy as np

LK_PARAMS = dict(
    winSize=(21, 21),
    maxLevel=3,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
)


class Tracker:
    def __init__(self, max_corners=1500, quality_level=0.01, min_distance=8,
                 fb_error_thresh=1.0, reseed_below=600):
        self.max_corners = max_corners
        self.quality_level = quality_level
        self.min_distance = min_distance
        self.fb_error_thresh = fb_error_thresh
        self.reseed_below = reseed_below

        self.prev_gray = None
        self.pts = np.empty((0, 1, 2), dtype=np.float32)   # active point positions
        self.ids = np.empty((0,), dtype=np.int64)           # track id per active point
        self._next_id = 0

    def _seed(self, gray: np.ndarray, mask: np.ndarray | None = None) -> None:
        corners = cv2.goodFeaturesToTrack(
            gray, maxCorners=self.max_corners, qualityLevel=self.quality_level,
            minDistance=self.min_distance, mask=mask,
        )
        if corners is None:
            return
        new_ids = np.arange(self._next_id, self._next_id + len(corners))
        self._next_id += len(corners)
        self.pts = np.vstack([self.pts, corners]).astype(np.float32)
        self.ids = np.concatenate([self.ids, new_ids])

    def _occupied_mask(self, gray: np.ndarray) -> np.ndarray:
        mask = np.full(gray.shape, 255, dtype=np.uint8)
        for x, y in self.pts.reshape(-1, 2):
            cv2.circle(mask, (int(x), int(y)), self.min_distance, 0, -1)
        return mask

    def init(self, gray: np.ndarray) -> None:
        """Seed the first frame's features."""
        self._seed(gray)
        self.prev_gray = gray

    def update(self, gray: np.ndarray) -> None:
        """Track existing points into `gray`, drop failures, reseed if sparse."""
        if len(self.pts) > 0:
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                self.prev_gray, gray, self.pts, None, **LK_PARAMS
            )
            back_pts, back_status, _ = cv2.calcOpticalFlowPyrLK(
                gray, self.prev_gray, next_pts, None, **LK_PARAMS
            )
            fb_error = np.linalg.norm((self.pts - back_pts).reshape(-1, 2), axis=1)

            good = (
                (status.ravel() == 1)
                & (back_status.ravel() == 1)
                & (fb_error < self.fb_error_thresh)
            )

            self.pts = next_pts[good]
            self.ids = self.ids[good]

        self.prev_gray = gray

        if len(self.pts) < self.reseed_below:
            self._seed(gray, mask=self._occupied_mask(gray))

    def observations(self) -> dict[int, tuple[float, float]]:
        """Current {track_id: (x, y)} for all live tracks."""
        return {
            int(tid): (float(x), float(y))
            for tid, (x, y) in zip(self.ids, self.pts.reshape(-1, 2))
        }
