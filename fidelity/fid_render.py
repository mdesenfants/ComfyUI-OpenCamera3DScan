"""Crop-window ray casting with smooth-shaded normals, plus mesh-intrinsic diagnostics."""
from pathlib import Path

import numpy as np
import trimesh

from fid_common import H, W, load_mesh


def weld(mesh):
    m = trimesh.Trimesh(np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces), process=False)
    m.merge_vertices(digits_vertex=6)
    return m


class MeshRender:
    """Renders depth/normal/hit for a window of a rig camera. Normals are smooth-shaded (welded vertex normals),
    returned in the OpenCV camera frame (x right, y down, z forward), so visible normals have z < 0."""

    def __init__(self, mesh_or_path):
        import open3d as o3d
        self.o3d = o3d
        mesh = load_mesh(str(mesh_or_path)) if isinstance(mesh_or_path, (str, Path)) else mesh_or_path
        self.mesh = weld(mesh)
        self.vn = np.asarray(self.mesh.vertex_normals, np.float32)
        self.F = np.asarray(self.mesh.faces, np.int64)
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(np.asarray(self.mesh.vertices, np.float64)),
            o3d.utility.Vector3iVector(self.F.astype(np.int32)))))

    def render(self, rig, i, box, step=1, normals=True):
        x0, y0, x1, y1 = box
        xs = np.arange(x0, x1, step, dtype=np.float32)
        ys = np.arange(y0, y1, step, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)
        d_cam = np.stack([(gx - rig.K[0, 2]) / rig.K[0, 0], (gy - rig.K[1, 2]) / rig.K[1, 1], np.ones_like(gx)], -1)
        E = rig.E[i]
        R, t = E[:3, :3], E[:3, 3]
        origin = -R.T @ t
        dirs = d_cam @ R
        rays = np.concatenate([np.broadcast_to(origin, dirs.shape), dirs], -1).astype(np.float32)
        ans = self.scene.cast_rays(self.o3d.core.Tensor(rays.reshape(-1, 6)))
        depth = ans["t_hit"].numpy().reshape(gx.shape).astype(np.float32)
        hit = np.isfinite(depth)
        out = dict(depth=np.where(hit, depth, np.inf).astype(np.float32), hit=hit)
        if normals:
            pid = ans["primitive_ids"].numpy().reshape(gx.shape)
            uv = ans["primitive_uvs"].numpy().reshape(gx.shape + (2,))
            pid_c = np.where(hit, pid, 0).astype(np.int64)
            f = self.F[pid_c]
            u, v = uv[..., 0:1], uv[..., 1:2]
            n = (1 - u - v) * self.vn[f[..., 0]] + u * self.vn[f[..., 1]] + v * self.vn[f[..., 2]]
            n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
            nc = n @ R.T.astype(np.float32)  # world -> camera
            nc = np.where(nc[..., 2:3] > 0, -nc, nc)
            nc[~hit] = 0
            out["normal"] = nc.astype(np.float32)
        return out

    def world_points(self, rig, i, box, depth, step=1):
        x0, y0, x1, y1 = box
        xs = np.arange(x0, x1, step, dtype=np.float32)
        ys = np.arange(y0, y1, step, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)
        E = rig.E[i]
        R, t = E[:3, :3], E[:3, 3]
        d_cam = np.stack([(gx - rig.K[0, 2]) / rig.K[0, 0], (gy - rig.K[1, 2]) / rig.K[1, 1], np.ones_like(gx)], -1)
        pc = d_cam * np.where(np.isfinite(depth), depth, 0)[..., None]
        return (pc - t) @ R  # R^T (pc - t)


def surface_variation(points, centers, radius, tree=None):
    """Pauly surface variation lambda_min / sum(lambda) around each center (0 flat ... 1/3 isotropic)."""
    from scipy.spatial import cKDTree
    tree = tree or cKDTree(points)
    nb = tree.query_ball_point(centers, radius)
    out = np.full(len(centers), np.nan)
    for k, idx in enumerate(nb):
        if len(idx) < 12:
            continue
        p = points[idx] - points[idx].mean(0)
        w = np.linalg.eigvalsh(p.T @ p)
        out[k] = w[0] / max(w.sum(), 1e-12)
    return out


def mesh_intrinsics(mesh, feature_center=None, feature_radius=None, n_samples=60000, seed=0, feature_name="feature"):
    """Diagnostic-only mesh statistics: dihedral sharpness, surface variation histogram and, when a feature centre/radius`n    is given (e.g. from manifest feature_boxes), the surface variation at the feature's outermost point."""
    m = weld(mesh)
    diag = float(np.linalg.norm(m.bounds[1] - m.bounds[0]))
    rng = np.random.default_rng(seed)
    pts, fid = trimesh.sample.sample_surface(m, n_samples, seed=seed)
    pts = np.asarray(pts)
    ang = np.asarray(m.face_adjacency_angles)
    el = np.linalg.norm(m.vertices[m.face_adjacency_edges[:, 0]] - m.vertices[m.face_adjacency_edges[:, 1]], axis=1)
    res = dict(
        vertices=int(len(m.vertices)), faces=int(len(m.faces)), bbox_diag=diag,
        watertight=bool(m.is_watertight),
        sharp_len_30deg=float(el[ang > np.radians(30)].sum() / diag),
        sharp_len_60deg=float(el[ang > np.radians(60)].sum() / diag),
        median_edge=float(np.median(m.edges_unique_length)),
    )
    from scipy.spatial import cKDTree
    tree = cKDTree(pts)
    sub = pts[rng.choice(len(pts), 4000, replace=False)]
    for rr in (0.01, 0.02, 0.04):
        sv = surface_variation(pts, sub, rr * diag, tree)
        sv = sv[np.isfinite(sv)]
        res[f"surface_var_r{int(rr * 100)}pct"] = dict(
            p50=float(np.percentile(sv, 50)), p90=float(np.percentile(sv, 90)), p99=float(np.percentile(sv, 99)),
            frac_gt_0p02=float((sv > 0.02).mean()))
    if feature_center is not None:
        d = np.linalg.norm(pts - np.asarray(feature_center, np.float64), axis=1)
        reg = pts[d < feature_radius]
        if len(reg) > 50:
            far = reg[np.argmax(np.linalg.norm(reg - pts.mean(0), axis=1))]
            res[f"{feature_name}_tip_xyz"] = far
            for rr in (0.01, 0.02, 0.04):
                sv = surface_variation(pts, far[None], rr * diag, tree)
                res[f"{feature_name}_tip_surface_var_r{int(rr * 100)}pct"] = float(sv[0])
            res[f"{feature_name}_region_points"] = int(len(reg))
    return res
