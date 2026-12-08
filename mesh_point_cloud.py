#!/usr/bin/env python3
"""Open3D Poisson mesh conversion executed in the isolated DA3 runtime."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d


def convert(points_path: Path, output_path: Path) -> Path:
    points = np.load(points_path, allow_pickle=False)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 100:
        raise ValueError(f"Point cloud must be an (N, 3) array with at least 100 points: {points_path}")
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    diagonal = float(np.linalg.norm(cloud.get_max_bound() - cloud.get_min_bound()))
    if not np.isfinite(diagonal) or diagonal <= 0:
        raise ValueError("Point cloud has zero or non-finite spatial extent")
    cloud = cloud.voxel_down_sample(max(1e-5, diagonal / 1200.0))
    radius = max(1e-5, diagonal / 40.0)
    cloud.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=40)
    )
    cloud.orient_normals_consistent_tangent_plane(50)
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud, depth=8)
    mesh.remove_vertices_by_mask(np.asarray(densities) < np.quantile(densities, 0.03))
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    if len(mesh.triangles) == 0:
        raise RuntimeError("Poisson reconstruction produced no triangles")
    output_path = output_path.with_suffix(".ply")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_triangle_mesh(str(output_path), mesh, write_ascii=False):
        raise RuntimeError(f"Open3D could not write final triangle mesh: {output_path}")
    print(str(output_path))
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("points_path", type=Path)
    parser.add_argument("output_path", type=Path)
    args = parser.parse_args()
    convert(args.points_path, args.output_path)


if __name__ == "__main__":
    main()
