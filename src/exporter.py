"""
exporter.py
-----------
Saves the reconstructed mesh to disk and launches an Open3D viewer.

Supported formats:
  .ply  — binary, preserves full precision, works in MeshLab / CloudCompare
  .obj  — ASCII, widely supported in Blender and most 3D tools
"""

from pathlib import Path
import open3d as o3d


def save_mesh(mesh: o3d.geometry.TriangleMesh, output_path: str) -> None:
    """
    Write the mesh to disk in PLY or OBJ format (detected from extension).

    Parameters
    ----------
    mesh : o3d.geometry.TriangleMesh
    output_path : str
        Destination file path. Extension must be .ply or .obj.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    success = o3d.io.write_triangle_mesh(str(out), mesh)

    if not success:
        raise RuntimeError(f"Open3D failed to write mesh to '{output_path}'.")

    size_kb = out.stat().st_size / 1024
    print(f"[exporter] Mesh saved → '{output_path}' ({size_kb:.1f} KB)")


def launch_viewer(mesh: o3d.geometry.TriangleMesh) -> None:
    """
    Open an interactive Open3D window to inspect the mesh.

    Controls:
      Left mouse   — rotate
      Right mouse  — pan
      Scroll       — zoom
      Q / Esc      — close
    """
    print("[exporter] Opening 3D viewer  (press Q or Esc to close) ...")

    # Paint a neutral grey so the mesh shape is easy to read.
    mesh.paint_uniform_color([0.6, 0.6, 0.6])

    o3d.visualization.draw_geometries(
        [mesh],
        window_name="3D Scanner — Reconstructed Mesh",
        width=1280,
        height=720,
        mesh_show_back_face=True,
    )


def export_and_view(mesh: o3d.geometry.TriangleMesh, output_path: str) -> None:
    """Save mesh to disk then open the interactive viewer."""
    save_mesh(mesh, output_path)
    launch_viewer(mesh)
