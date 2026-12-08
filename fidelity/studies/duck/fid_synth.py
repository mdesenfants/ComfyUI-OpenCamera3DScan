"""HISTORICAL DUCK STUDY ONLY: reproduces the original duck fidelity study; not part of the generic lane.
Requires --duck-workspace DIR (or OPENCAMERA3D_DUCK_WORKSPACE) for the historical inputs and FID_CAPTURE_MANIFEST
pointing at a duck manifest built by duck_manifest.py; outputs go to that manifest's NEW work_dir (the frozen
historical directory is never written). Duck numbers are historical results.

Synthetic scene for metric validation: a known-sharp mesh rendered along the real trajectory, plus degraded copies.

TRELLIS output is used here ONLY as a synthetic sharp reference; it is never a reference for the real capture.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).parent))
import _duck  # noqa: E402,F401  (historical duck study only: consumes --duck-workspace)
from _duck import CON  # noqa: E402
from fid_common import load_mesh  # noqa: E402
from fid_render import MeshRender, weld  # noqa: E402


def load_raw_aligned(pid):
    d = json.load(open(CON / "generators/proposals.json"))
    p = [x for x in d["proposals"] if x["id"] == pid][0]
    m = load_mesh(p["raw_mesh_path"])
    m.apply_transform(np.array(p["registration"]["raw_to_sfm_4x4"]))
    return m


# ---------------- degradations (all preserve the silhouette closely, which is why IoU cannot see them) ----------------

def smooth_copy(mesh, iters, lam=0.5, mu=-0.53):
    """Taubin smoothing on a row-normalised uniform Laplacian: removes detail without the shrinkage of
    plain Laplacian smoothing. Written directly because trimesh's filter diverges on non-manifold input."""
    import scipy.sparse as sp
    m = weld(mesh)
    n = len(m.vertices)
    e = np.asarray(m.edges_unique)
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    A = (A + A.T).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    iso = deg == 0
    W = sp.diags(1.0 / np.maximum(deg, 1)) @ A
    v = np.asarray(m.vertices, dtype=np.float64).copy()
    v0 = v.copy()
    for _ in range(iters):
        for f in (lam, mu):
            d = W @ v - v
            d[iso] = 0
            v = v + f * d
    ext0, ext1 = np.ptp(v0, 0), np.ptp(v, 0)
    assert np.isfinite(v).all() and np.all(np.abs(ext1 / ext0 - 1) < 0.08), f"smoothing changed size: {ext0} -> {ext1}"
    m.vertices = v
    return m


def clean_for_decimation(mesh):
    """Largest component only, no degenerate/duplicate faces, edge-manifold; debris and
    non-manifold edges make quadric decimation stall far above its target."""
    m = weld(mesh)
    comps = m.split(only_watertight=False)
    top = max(len(c.faces) for c in comps)
    m = trimesh.util.concatenate([c for c in comps if len(c.faces) >= 0.01 * top])
    m.update_faces(m.nondegenerate_faces())
    m.update_faces(m.unique_faces())
    m.remove_unreferenced_vertices()
    return m


def decimate_copy(mesh, faces, tol=0.15):
    import open3d as o3d

    def to_o3d(m):
        return o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.asarray(m.vertices)),
                                         o3d.utility.Vector3iVector(np.asarray(m.faces)))

    def clean(o):
        o.remove_degenerate_triangles(); o.remove_duplicated_triangles()
        o.remove_duplicated_vertices(); o.remove_non_manifold_edges(); o.remove_unreferenced_vertices()
        return o

    o = clean(to_o3d(clean_for_decimation(mesh)))
    for _ in range(4):
        if len(o.triangles) <= faces * (1 + tol):
            break
        o = clean(o.simplify_quadric_decimation(faces))
    got = len(o.triangles)
    assert abs(got - faces) <= tol * faces, f"decimation reached {got} faces for target {faces}"
    return trimesh.Trimesh(np.asarray(o.vertices), np.asarray(o.triangles), process=False)


def noise_copy(mesh, rel_sigma, seed=0, corr_iters=1):
    """Bumpy copy: spatially correlated normal-direction noise of the given relative amplitude."""
    m = weld(mesh)
    diag = float(np.linalg.norm(m.bounds[1] - m.bounds[0]))
    rng = np.random.default_rng(seed)
    z = rng.normal(size=len(m.vertices))
    adj = m.vertex_neighbors
    for _ in range(corr_iters):
        z = np.array([0.5 * z[k] + 0.5 * z[a].mean() if len(a) else z[k] for k, a in enumerate(adj)])
    z = z / (z.std() + 1e-12)
    m.vertices = m.vertices + m.vertex_normals * (z * rel_sigma * diag)[:, None]
    return m


def voxel_copy(mesh, res):
    """Voxel-stair surface like the visual hull: occupancy at res^3 -> marching cubes without smoothing."""
    m = weld(mesh)
    pitch = float(np.max(m.bounds[1] - m.bounds[0])) / res
    vg = m.voxelized(pitch).fill()
    out = vg.marching_cubes
    out.apply_transform(vg.transform)  # marching_cubes is in voxel-index space
    ext, ref = out.bounds[1] - out.bounds[0], m.bounds[1] - m.bounds[0]
    assert np.allclose(ext, ref, atol=2 * pitch), f"voxel copy extent {ext} vs {ref}"
    return out


# ---------------- scene ----------------

class SyntheticScene:
    def __init__(self, truth_mesh, rig, folds, bill_scene=None, seed=0):
        self.mr = MeshRender(truth_mesh)
        self.rig, self.seed = rig, seed
        self.up = np.array(folds["up_world"])
        diag = float(np.linalg.norm(self.mr.mesh.bounds[1] - self.mr.mesh.bounds[0]))
        self.diag, self.centre = diag, self.mr.mesh.bounds.mean(0)
        self.light = (self.up * 0.9 + np.array([0.4, -0.2, 0.3]))
        self.light /= np.linalg.norm(self.light)
        self.bill_scene = bill_scene
        self._cache = {}

    def _r(self, i, box):
        key = (i, box)
        if key not in self._cache:
            if len(self._cache) > 24:
                self._cache.pop(next(iter(self._cache)))
            r = self.mr.render(self.rig, i, box)
            self._cache[key] = r
        return self._cache[key]

    def _albedo(self, X):
        p = (X - self.centre) / self.diag
        t = 0.0
        for f, a, ph in ((14, 0.20, 0.3), (37, 0.16, 1.1), (83, 0.12, 2.0), (150, 0.08, 0.7)):
            t = t + a * np.sin(2 * np.pi * f * (p @ np.array([0.7, 0.3, 0.64])) + ph) * np.sin(
                2 * np.pi * f * 0.8 * (p @ np.array([-0.2, 0.9, 0.38])) + ph * 1.7)
        base = np.array([0.15, 0.78, 0.95])  # BGR yellow
        return np.clip(base[None, None] * (0.7 + t[..., None]) , 0, 1)

    def _shade(self, i, box):
        r = self._r(i, box)
        R = self.rig.E[i][:3, :3]
        nw = r["normal"] @ R
        X = self.mr.world_points(self.rig, i, box, r["depth"])
        alb = self._albedo(X)
        diff = np.clip((nw * self.light).sum(-1), 0, 1)
        vdir = unit_np(self.rig.center(i)[None, None] - X)
        hv = unit_np(self.light[None, None] + vdir)
        spec = np.clip((nw * hv).sum(-1), 0, 1) ** 60
        img = alb * (0.25 + 0.75 * diff[..., None]) + 0.35 * spec[..., None]
        return np.clip(img, 0, 1), spec

    def photo(self, i, box):
        img, _ = self._shade(i, box)
        r = self._r(i, box)
        rng = np.random.default_rng(self.seed * 100003 + i)
        bg = 0.08 + 0.02 * rng.normal(size=img.shape)
        out = np.where(r["hit"][..., None], img, bg)
        out = cv2.GaussianBlur(out.astype(np.float32), (0, 0), 0.7) + rng.normal(0, 0.006, size=out.shape)
        return (np.clip(out, 0, 1) * 255).astype(np.uint8)

    def mask(self, i, box):
        return self._r(i, box)["hit"].copy()

    def highlight(self, i, box):
        _, spec = self._shade(i, box)
        return cv2.dilate((spec > 0.5).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

    def est(self, i, box):
        r = self._r(i, box)
        hit = r["hit"]
        out = {}
        for tag, seed, sig_blur, amp in (("A", 1, 0.8, 0.135), ("B", 2, 1.2, 0.18)):
            rng = np.random.default_rng(self.seed * 1000003 + i * 7 + seed)
            n = cv2.GaussianBlur(r["normal"], (0, 0), sig_blur)
            nz = cv2.GaussianBlur(rng.normal(size=n.shape).astype(np.float32), (0, 0), 2.0)
            nz = nz / (nz.std() + 1e-9) * amp
            n = unit_np(n + nz)
            n[..., 2] = np.minimum(n[..., 2], -1e-3)
            out["n" + tag] = unit_np(n).astype(np.float32)
            out["v" + tag] = cv2.erode(hit.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        rng = np.random.default_rng(self.seed * 1000003 + i * 7 + 3)
        z = np.where(hit, r["depth"], 1.0)
        zn = cv2.GaussianBlur(rng.normal(size=z.shape).astype(np.float32), (0, 0), 3.0)
        zn = zn / (zn.std() + 1e-9) * 0.004
        out["z"] = (cv2.GaussianBlur(z.astype(np.float32), (0, 0), 1.5) * np.exp(zn)).astype(np.float32)
        out["vz"] = out["vA"]
        return out

    @property
    def feature_name(self):
        return getattr(self.bill_scene, "feature_name", None) or "bill"

    def feature_roi(self, i, box):
        return self.bill_scene.feature_roi(i, box) if self.bill_scene is not None else None


def unit_np(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
