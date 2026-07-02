"""
bundle_adjustment.py
---------------------
Global reprojection-error refinement over all registered keyframe poses
and 3D map points.

Incremental SfM (sfm_engine.py) fixes scale correctly frame-by-frame, but
small errors in each PnP resection still accumulate along the sequence --
this jointly re-optimises everything at the end against every observation
simultaneously, which is what actually closes the loop on an orbit video
(the last keyframe gets pulled back into consistency with the first
through the points they both observe) rather than a separate ad hoc
loop-closure heuristic.

Camera 0 and camera 1 (the bootstrap pair) are held fixed. A monocular
reconstruction has a 7-DOF gauge freedom -- any similarity transform
(rotation + translation + uniform scale) of the whole scene reprojects
identically -- and pinning the two bootstrap cameras removes all 7 DOF
without needing an external scale reference.
"""

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix


def _pack(poses: dict, points3d: dict, order_cams: list, order_pts: list) -> np.ndarray:
    cam_params = []
    for idx in order_cams:
        R, t = poses[idx]
        rvec, _ = cv2.Rodrigues(R)
        cam_params.append(np.concatenate([rvec.ravel(), t.ravel()]))
    cam_block = np.concatenate(cam_params) if cam_params else np.empty(0)

    pt_block = np.concatenate([points3d[tid] for tid in order_pts]) if order_pts else np.empty(0)
    return np.concatenate([cam_block, pt_block])


def _unpack(x: np.ndarray, n_free_cams: int, order_cams: list, order_pts: list, fixed_poses: dict):
    cams = dict(fixed_poses)
    cam_block = x[: n_free_cams * 6].reshape(-1, 6)
    for idx, row in zip(order_cams, cam_block):
        R, _ = cv2.Rodrigues(row[:3])
        t = row[3:6].reshape(3, 1)
        cams[idx] = (R, t)

    pts_block = x[n_free_cams * 6:].reshape(-1, 3)
    points3d = {tid: pts_block[i] for i, tid in enumerate(order_pts)}
    return cams, points3d


def _residuals(x, n_free_cams, order_cams, order_pts, fixed_poses, K, observations) -> np.ndarray:
    cams, points3d = _unpack(x, n_free_cams, order_cams, order_pts, fixed_poses)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    res = np.empty(2 * len(observations))
    for k, (cam_idx, tid, (u, v)) in enumerate(observations):
        R, t = cams[cam_idx]
        X = points3d[tid]
        Xc = R @ X + t.ravel()
        if Xc[2] <= 1e-6:
            res[2 * k: 2 * k + 2] = 0.0
            continue
        u_hat = fx * Xc[0] / Xc[2] + cx
        v_hat = fy * Xc[1] / Xc[2] + cy
        res[2 * k] = u_hat - u
        res[2 * k + 1] = v_hat - v
    return res


def _build_observations(poses: dict, points3d: dict, keyframes: list[dict]) -> list:
    obs_by_kf = {kf["idx"]: kf["obs"] for kf in keyframes}
    return [
        (cam_idx, tid, obs_by_kf.get(cam_idx, {})[tid])
        for cam_idx in poses
        for tid in obs_by_kf.get(cam_idx, {})
        if tid in points3d
    ]


def point_reprojection_rms(
    poses: dict[int, tuple[np.ndarray, np.ndarray]],
    points3d: dict[int, np.ndarray],
    keyframes: list[dict],
    K: np.ndarray,
) -> dict[int, float]:
    """
    Per-point median reprojection error across every keyframe that observes it.

    This catches a failure mode that spatial statistical outlier removal
    can't: a cluster of points that all drifted together during one arc of
    a sequence (e.g. from a stretch of imprecise tracking) is *locally*
    self-consistent -- each point looks normal relative to its neighbours --
    even though the whole cluster disagrees with the images that actually
    observed it. Reprojection error checks against that ground truth
    directly instead of inferring consistency from point-to-point spacing.

    Uses the median rather than RMS across a point's observations: a point
    can be seen by 20+ cameras, and RMS lets a single leftover bad
    observation (e.g. one KLT mismatch, or one observation bundle
    adjustment's own outlier-rejection pass didn't happen to touch) fail
    an otherwise well-triangulated point -- one ~100px residual among 24
    ~1px ones still pushes RMS to ~20px. The median is unmoved by a
    minority of bad observations, matching what we actually want to ask:
    "is this point's position basically right," not "does every single
    observation of it agree perfectly."
    """
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    observations = _build_observations(poses, points3d, keyframes)

    errs_by_point: dict[int, list] = {}
    for cam_idx, tid, (u, v) in observations:
        R, t = poses[cam_idx]
        Xc = R @ points3d[tid] + t.ravel()
        if Xc[2] <= 1e-6:
            err = 1e6  # behind the camera -- definitely bad
        else:
            u_hat = fx * Xc[0] / Xc[2] + cx
            v_hat = fy * Xc[1] / Xc[2] + cy
            err = np.hypot(u_hat - u, v_hat - v)
        errs_by_point.setdefault(tid, []).append(err)

    return {tid: float(np.median(errs)) for tid, errs in errs_by_point.items()}


def refine(
    poses: dict[int, tuple[np.ndarray, np.ndarray]],
    points3d: dict[int, np.ndarray],
    keyframes: list[dict],
    K: np.ndarray,
    fixed_indices: tuple[int, int],
    max_nfev: int = 400,
) -> tuple[dict, dict]:
    """Jointly refine every pose except `fixed_indices`, and every 3D point."""
    order_cams = [idx for idx in poses if idx not in fixed_indices]
    order_pts = list(points3d.keys())
    fixed_poses = {idx: poses[idx] for idx in fixed_indices if idx in poses}

    observations = _build_observations(poses, points3d, keyframes)

    if not observations or not order_pts:
        print("[bundle_adjustment] Nothing to refine.")
        return poses, points3d

    x0 = _pack(poses, points3d, order_cams, order_pts)
    n_free_cams = len(order_cams)

    res0 = _residuals(x0, n_free_cams, order_cams, order_pts, fixed_poses, K, observations)
    print(f"[bundle_adjustment] Refining {n_free_cams} cameras, {len(order_pts)} points, "
          f"{len(observations)} observations ...")
    print(f"  Initial RMS reprojection error: {np.sqrt(np.mean(res0 ** 2)):.3f} px")

    # Sparse Jacobian pattern: each observation's residual pair only depends
    # on its own camera's 6 params and its own point's 3 params.
    n_params = len(x0)
    n_res = 2 * len(observations)
    cam_index_of = {idx: i for i, idx in enumerate(order_cams)}
    pt_index_of = {tid: i for i, tid in enumerate(order_pts)}

    J = lil_matrix((n_res, n_params), dtype=bool)
    for k, (cam_idx, tid, _) in enumerate(observations):
        r0 = 2 * k
        if cam_idx in cam_index_of:
            c0 = cam_index_of[cam_idx] * 6
            J[r0:r0 + 2, c0:c0 + 6] = True
        p0 = n_free_cams * 6 + pt_index_of[tid] * 3
        J[r0:r0 + 2, p0:p0 + 3] = True

    # Two-stage optimisation. soft_l1's f_scale needs to be near the size of
    # a *genuine* inlier's residual -- with f_scale=2.0 and 25px starting
    # error, almost every residual looks "large" from the first iteration,
    # so the robust loss suppresses most of the gradient everywhere instead
    # of just on true outliers, and convergence stalls. A plain L2 pass
    # first closes the bulk of the error quickly; the robust pass then
    # only has to handle the smaller number of points that are genuinely
    # bad rather than fighting a loss function tuned for the wrong regime.
    common = dict(
        jac_sparsity=J, method="trf",
        args=(n_free_cams, order_cams, order_pts, fixed_poses, K, observations),
        verbose=0, ftol=1e-10, xtol=1e-10, gtol=1e-10,
    )

    pass1 = least_squares(_residuals, x0, loss="linear", max_nfev=max_nfev // 2, **common)
    res_mid = _residuals(pass1.x, n_free_cams, order_cams, order_pts, fixed_poses, K, observations)
    print(f"  After linear pass: RMS {np.sqrt(np.mean(res_mid ** 2)):.3f} px "
          f"({pass1.message}, nfev={pass1.nfev}/{max_nfev // 2})")

    result = least_squares(_residuals, pass1.x, loss="soft_l1", f_scale=2.0,
                            max_nfev=max_nfev - pass1.nfev, **common)

    res1 = _residuals(result.x, n_free_cams, order_cams, order_pts, fixed_poses, K, observations)
    print(f"  Refined RMS reprojection error: {np.sqrt(np.mean(res1 ** 2)):.3f} px")
    print(f"  Solver stopped: {result.message} (status={result.status}, nfev={result.nfev}/{max_nfev - pass1.nfev})")
    if result.nfev >= max_nfev - pass1.nfev:
        print("  WARNING: robust pass hit its function-evaluation cap -- "
              "consider a higher --bundle-adjust-iters.")

    # Iterative observation-level outlier rejection: drop individual (not
    # whole-point) observations whose residual is still large after the
    # *joint* fit above, and refine once more. This is judged on evidence
    # from the whole optimization working together, unlike an individual
    # camera's own RANSAC call -- a point can keep its 23 good observations
    # and lose only the 1 bad one, rather than an all-or-nothing keep/drop
    # at the point level.
    per_obs_err = np.linalg.norm(res1.reshape(-1, 2), axis=1)
    obs_outlier_threshold = 10.0
    keep_mask = per_obs_err <= obs_outlier_threshold
    n_dropped = int((~keep_mask).sum())
    print(f"  Observation-level cleanup: dropping {n_dropped}/{len(observations)} "
          f"observations with residual > {obs_outlier_threshold}px ...")

    if n_dropped == 0 or n_dropped == len(observations):
        return _unpack(result.x, n_free_cams, order_cams, order_pts, fixed_poses)

    observations2 = [obs for obs, keep in zip(observations, keep_mask) if keep]
    J2 = lil_matrix((2 * len(observations2), n_params), dtype=bool)
    for k, (cam_idx, tid, _) in enumerate(observations2):
        r0 = 2 * k
        if cam_idx in cam_index_of:
            c0 = cam_index_of[cam_idx] * 6
            J2[r0:r0 + 2, c0:c0 + 6] = True
        p0 = n_free_cams * 6 + pt_index_of[tid] * 3
        J2[r0:r0 + 2, p0:p0 + 3] = True

    result2 = least_squares(
        _residuals, result.x, jac_sparsity=J2, method="trf", loss="linear",
        args=(n_free_cams, order_cams, order_pts, fixed_poses, K, observations2),
        verbose=0, ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=max_nfev,
    )
    res2 = _residuals(result2.x, n_free_cams, order_cams, order_pts, fixed_poses, K, observations2)
    print(f"  After cleanup pass: RMS {np.sqrt(np.mean(res2 ** 2)):.3f} px ({result2.message})")

    return _unpack(result2.x, n_free_cams, order_cams, order_pts, fixed_poses)
