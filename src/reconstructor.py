"""
reconstructor.py
----------------
Converts a raw 3D point cloud into a clean watertight mesh using Open3D.

Pipeline:
  raw points (N×3)
      │
      ▼  Statistical outlier removal
  clean points
      │
      ▼  Normal estimation (KD-tree neighbours)
  oriented point cloud
      │
      ▼  Poisson surface reconstruction
  mesh (vertices + triangular faces)
"""

import numpy as np
import open3d as o3d


# ---------------------------------------------------------------------------
# Outlier removal
# ---------------------------------------------------------------------------

def remove_outliers(
    points: np.ndarray,
    nb_neighbors: int = 10,
    std_ratio: float = 2.0,
) -> o3d.geometry.PointCloud:
    """
    Remove noise points using a statistical outlier filter.

    For each point, computes the mean distance to its `nb_neighbors`
    nearest neighbours. Points whose mean distance is more than
    `std_ratio` standard deviations above the global mean are removed.

    Parameters
    ----------
    points : np.ndarray  (N, 3)
        Raw triangulated point cloud.
    nb_neighbors : int
        Number of neighbours used to compute per-point mean distance.
    std_ratio : float
        Threshold multiplier — lower = more aggressive filtering.

    Returns
    -------
    clean_pcd : o3d.geometry.PointCloud
    """
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    clean_pcd, _ = pcd.remove_statistical_outlier(
        nb_neighbors=nb_neighbors,
        std_ratio=std_ratio,
    )

    print(
        f"  Outlier removal: {len(points)} → "
        f"{len(clean_pcd.points)} points "
        f"({len(points) - len(clean_pcd.points)} removed)."
    )
    return clean_pcd


# ---------------------------------------------------------------------------
# Normal estimation
# ---------------------------------------------------------------------------

def estimate_normals(
    pcd: o3d.geometry.PointCloud,
    search_radius: float = 0.1,
    max_nn: int = 30,
) -> o3d.geometry.PointCloud:
    """
    Estimate surface normals for each point.

    Poisson reconstruction requires normals — they tell the algorithm
    which side of the surface is "outside". We estimate them by fitting
    a local plane to each point's neighbourhood.

    Parameters
    ----------
    pcd : o3d.geometry.PointCloud
    search_radius : float
        Radius of the neighbourhood sphere used for plane fitting.
    max_nn : int
        Maximum neighbours considered within the radius.

    Returns
    -------
    pcd : o3d.geometry.PointCloud  (with normals populated)
    """
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=search_radius,
            max_nn=max_nn,
        )
    )

    # Orient normals consistently so they all point "outward".
    pcd.orient_normals_consistent_tangent_plane(k=15)

    print(f"  Normals estimated and oriented for {len(pcd.points)} points.")
    return pcd


# ---------------------------------------------------------------------------
# Poisson surface reconstruction
# ---------------------------------------------------------------------------

def poisson_mesh(
    pcd: o3d.geometry.PointCloud,
    depth: int = 7,
    density_threshold: float = 0.05,
) -> o3d.geometry.TriangleMesh:
    """
    Run Poisson surface reconstruction to produce a watertight mesh.

    Poisson solves for an implicit function whose zero-level-set fits the
    oriented point cloud. `depth` controls the octree resolution —
    higher = finer detail but slower and more memory.

    Low-density vertices (artefacts at the mesh boundary where point
    coverage is sparse) are trimmed using `density_threshold`.

    Parameters
    ----------
    pcd : o3d.geometry.PointCloud
        Point cloud with normals from `estimate_normals`.
    depth : int
        Octree depth. 8–10 is typical for object-scale scans.
    density_threshold : float
        Fraction of lowest-density vertices to remove (0.01 = bottom 1%).

    Returns
    -------
    mesh : o3d.geometry.TriangleMesh
    """
    print(f"  Running Poisson reconstruction (depth={depth}) ...")

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=depth
    )

    # Remove low-density fringe triangles.
    densities_np = np.asarray(densities)
    cutoff = np.quantile(densities_np, density_threshold)
    keep = densities_np > cutoff
    mesh.remove_vertices_by_mask(~keep)

    mesh.compute_vertex_normals()

    print(
        f"  Mesh complete: "
        f"{len(mesh.vertices)} vertices, "
        f"{len(mesh.triangles)} triangles."
    )
    return mesh


# ---------------------------------------------------------------------------
# High-level entry point
# ---------------------------------------------------------------------------

def reconstruct_mesh(points: np.ndarray) -> o3d.geometry.TriangleMesh:
    """
    Full reconstruction pipeline: raw points → clean mesh.

    Parameters
    ----------
    points : np.ndarray  (N, 3)
        Combined point cloud from geometry_engine.build_point_cloud.

    Returns
    -------
    mesh : o3d.geometry.TriangleMesh
    """
    print("[reconstructor] Removing outliers ...")
    clean_pcd = remove_outliers(points)

    print("[reconstructor] Estimating surface normals ...")
    pcd_with_normals = estimate_normals(clean_pcd)

    print("[reconstructor] Running Poisson surface reconstruction ...")
    mesh = poisson_mesh(pcd_with_normals)

    return mesh
