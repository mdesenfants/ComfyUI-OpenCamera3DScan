"""B1/B2 candidate fitter: multi-view normal- and silhouette-supervised mesh refinement at native pixel scale.

Starts from any watertight mesh (default: the fold's train-only hull), subdivides coarse-to-fine and moves vertices so that
  * every vertex projects inside every train silhouette (visual-hull constraint) and contour vertices lie on the mask boundary,
  * hit-point normals agree with a monocular normal estimator (default MoGe-2, independent of the two evaluation
    estimators Marigold/StableNormal), robustly truncated and weighted by frame sharpness and viewing angle,
  * annealed Laplacian / normal-consistency regularisers keep the surface from fraying.
Only the fold's train frames are read (asserted against the fold's held-out set). Ray casting (open3d, CPU) picks the face under each pixel and is refreshed every few
steps; gradients flow through the barycentric vertex normals and the projections (PyTorch).

  fid_fit.py --fold A0 --recipe b12_v1 --out candidates/b12_v1/A0
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as Fn
import trimesh

sys.path.insert(0, str(Path(__file__).parent))
from fid_common import BENCH, FID, H, MANIFEST, W, Rig, assert_train_only, hull_path, jdump, load_mesh  # noqa: E402

CACHE = FID / "cache"

RECIPES = {
    # stages: (subdiv_levels_before, cycles, steps_per_cycle, lr_rel_start, lr_rel_end, lap, nc)
    "b12_v1": dict(
        estimator="moge2", pre_smooth=10, frames_per_cycle=6, pixel_stride=2, interior_erode=6, est_sil_min=0.5,
        w_normal=1.0, w_out=0.05, w_contour=0.03, sil_margin_px=0.5, normal_trunc_deg=45.0,
        ground_margin_rel=0.02, sharp_clip=(0.4, 1.5),
        stages=[(0, 60, 5, 0.12, 0.03, 2.0, 0.05), (1, 120, 5, 0.08, 0.015, 0.5, 0.02)],
    ),
    "smoke": dict(  # CPU plumbing check only
        estimator="moge2", pre_smooth=5, frames_per_cycle=3, pixel_stride=4, interior_erode=6, est_sil_min=0.5,
        w_normal=1.0, w_out=0.05, w_contour=0.03, sil_margin_px=0.5, normal_trunc_deg=45.0,
        ground_margin_rel=0.02, sharp_clip=(0.4, 1.5),
        stages=[(0, 6, 3, 0.12, 0.03, 2.0, 0.05), (1, 6, 3, 0.08, 0.015, 0.5, 0.02)],
    ),
    "b12_v2": dict(  # v1 with 4x stronger Laplacian / normal-consistency regularisation
        estimator="moge2", pre_smooth=10, frames_per_cycle=6, pixel_stride=2, interior_erode=6, est_sil_min=0.5,
        w_normal=1.0, w_out=0.05, w_contour=0.03, sil_margin_px=0.5, normal_trunc_deg=45.0,
        ground_margin_rel=0.02, sharp_clip=(0.4, 1.5),
        stages=[(0, 60, 5, 0.12, 0.03, 8.0, 0.2), (1, 120, 5, 0.08, 0.015, 2.0, 0.1)],
    ),
    "b12_v3": dict(  # v1 with 16x stronger regularisation
        estimator="moge2", pre_smooth=10, frames_per_cycle=6, pixel_stride=2, interior_erode=6, est_sil_min=0.5,
        w_normal=1.0, w_out=0.05, w_contour=0.03, sil_margin_px=0.5, normal_trunc_deg=45.0,
        ground_margin_rel=0.02, sharp_clip=(0.4, 1.5),
        stages=[(0, 60, 5, 0.12, 0.03, 32.0, 0.8), (1, 120, 5, 0.08, 0.015, 8.0, 0.4)],
    ),
    "b12_v2_hi": dict(  # v2 + a third (~460k vertex) stage with annealed regularisation
        estimator="moge2", pre_smooth=10, frames_per_cycle=6, pixel_stride=2, interior_erode=6, est_sil_min=0.5,
        w_normal=1.0, w_out=0.05, w_contour=0.03, sil_margin_px=0.5, normal_trunc_deg=45.0,
        ground_margin_rel=0.02, sharp_clip=(0.4, 1.5),
        stages=[(0, 60, 5, 0.12, 0.03, 8.0, 0.2), (1, 100, 5, 0.08, 0.015, 2.0, 0.1), (1, 100, 5, 0.05, 0.01, 0.5, 0.05)],
    ),
    "b12_v2_ps30": dict(  # v2 with stronger Taubin pre-smoothing of the voxel hull
        estimator="moge2", pre_smooth=30, frames_per_cycle=6, pixel_stride=2, interior_erode=6, est_sil_min=0.5,
        w_normal=1.0, w_out=0.05, w_contour=0.03, sil_margin_px=0.5, normal_trunc_deg=45.0,
        ground_margin_rel=0.02, sharp_clip=(0.4, 1.5),
        stages=[(0, 60, 5, 0.12, 0.03, 8.0, 0.2), (1, 120, 5, 0.08, 0.015, 2.0, 0.1)],
    ),
    "b12_v2_long": dict(  # v2 with 3x the cycles per stage
        estimator="moge2", pre_smooth=10, frames_per_cycle=6, pixel_stride=2, interior_erode=6, est_sil_min=0.5,
        w_normal=1.0, w_out=0.05, w_contour=0.03, sil_margin_px=0.5, normal_trunc_deg=45.0,
        ground_margin_rel=0.02, sharp_clip=(0.4, 1.5),
        stages=[(0, 180, 5, 0.12, 0.03, 8.0, 0.2), (1, 360, 5, 0.08, 0.015, 2.0, 0.1)],
    ),
    "b3_init": dict(  # v2_hi starting from the decimated TRELLIS prior (run with --init <prior.ply>); no pull term
        estimator="moge2", pre_smooth=10, frames_per_cycle=6, pixel_stride=2, interior_erode=6, est_sil_min=0.5,
        w_normal=1.0, w_out=0.05, w_contour=0.03, sil_margin_px=0.5, normal_trunc_deg=45.0,
        ground_margin_rel=0.02, sharp_clip=(0.4, 1.5), init_max_faces=120000, init_target_faces=58000,
        stages=[(0, 60, 5, 0.12, 0.03, 8.0, 0.2), (1, 100, 5, 0.08, 0.015, 2.0, 0.1), (1, 100, 5, 0.05, 0.01, 0.5, 0.05)],
    ),
    "b3_pull_weak": dict(  # v2_hi from the hull plus a weak Huber pull towards the prior SDF (run with --prior-sdf)
        estimator="moge2", pre_smooth=10, frames_per_cycle=6, pixel_stride=2, interior_erode=6, est_sil_min=0.5,
        w_normal=1.0, w_out=0.05, w_contour=0.03, sil_margin_px=0.5, normal_trunc_deg=45.0,
        ground_margin_rel=0.02, sharp_clip=(0.4, 1.5), w_prior=[0.02, 0.01, 0.005],
        stages=[(0, 60, 5, 0.12, 0.03, 8.0, 0.2), (1, 100, 5, 0.08, 0.015, 2.0, 0.1), (1, 100, 5, 0.05, 0.01, 0.5, 0.05)],
    ),
    "b3_pull_strong": dict(  # as above with 5x the pull
        estimator="moge2", pre_smooth=10, frames_per_cycle=6, pixel_stride=2, interior_erode=6, est_sil_min=0.5,
        w_normal=1.0, w_out=0.05, w_contour=0.03, sil_margin_px=0.5, normal_trunc_deg=45.0,
        ground_margin_rel=0.02, sharp_clip=(0.4, 1.5), w_prior=[0.1, 0.05, 0.025],
        stages=[(0, 60, 5, 0.12, 0.03, 8.0, 0.2), (1, 100, 5, 0.08, 0.015, 2.0, 0.1), (1, 100, 5, 0.05, 0.01, 0.5, 0.05)],
    ),
    "b3_init_pull": dict(  # prior init and weak pull (run with --init and --prior-sdf)
        estimator="moge2", pre_smooth=10, frames_per_cycle=6, pixel_stride=2, interior_erode=6, est_sil_min=0.5,
        w_normal=1.0, w_out=0.05, w_contour=0.03, sil_margin_px=0.5, normal_trunc_deg=45.0,
        ground_margin_rel=0.02, sharp_clip=(0.4, 1.5), init_max_faces=120000, init_target_faces=58000,
        w_prior=[0.02, 0.01, 0.005],
        stages=[(0, 60, 5, 0.12, 0.03, 8.0, 0.2), (1, 100, 5, 0.08, 0.015, 2.0, 0.1), (1, 100, 5, 0.05, 0.01, 0.5, 0.05)],
    ),
    "b3_fine_a": dict(  # detail-preserving: prior decimated to ~900k faces (no subdivision), only the displacement is smoothed
        estimator="moge2", pre_smooth=0, frames_per_cycle=6, pixel_stride=2, interior_erode=6, est_sil_min=0.5,
        w_normal=1.0, w_out=0.05, w_contour=0.03, sil_margin_px=0.5, normal_trunc_deg=45.0,
        ground_margin_rel=0.02, sharp_clip=(0.4, 1.5), init_max_faces=900000, init_target_faces=900000, reg_on_disp=True,
        stages=[(0, 60, 5, 0.04, 0.01, 1.0, 0.1), (0, 60, 5, 0.02, 0.005, 0.5, 0.05)],
    ),
    "b3_fine_b": dict(  # as b3_fine_a plus a pull towards the prior SDF (run with --prior-sdf)
        estimator="moge2", pre_smooth=0, frames_per_cycle=6, pixel_stride=2, interior_erode=6, est_sil_min=0.5,
        w_normal=1.0, w_out=0.05, w_contour=0.03, sil_margin_px=0.5, normal_trunc_deg=45.0,
        ground_margin_rel=0.02, sharp_clip=(0.4, 1.5), init_max_faces=900000, init_target_faces=900000, reg_on_disp=True,
        w_prior=[0.3, 0.3], stages=[(0, 60, 5, 0.04, 0.01, 1.0, 0.1), (0, 60, 5, 0.02, 0.005, 0.5, 0.05)],
    ),
    "b3_ls_a": dict(  # prior at ~900k faces refined through LargeSteps-smoothed displacements (lambda 30 edges^2)
        estimator="moge2", pre_smooth=0, frames_per_cycle=6, pixel_stride=2, interior_erode=6, est_sil_min=0.5,
        w_normal=1.0, w_out=0.05, w_contour=0.03, sil_margin_px=0.5, normal_trunc_deg=45.0,
        ground_margin_rel=0.02, sharp_clip=(0.4, 1.5), init_max_faces=900000, init_target_faces=900000, reg_on_disp=True,
        largesteps=30.0, stages=[(0, 80, 5, 0.1, 0.02, 0.2, 0.05)],
    ),
    "b3_ls_b": dict(  # as b3_ls_a with a wider smoothing kernel (lambda 150)
        estimator="moge2", pre_smooth=0, frames_per_cycle=6, pixel_stride=2, interior_erode=6, est_sil_min=0.5,
        w_normal=1.0, w_out=0.05, w_contour=0.03, sil_margin_px=0.5, normal_trunc_deg=45.0,
        ground_margin_rel=0.02, sharp_clip=(0.4, 1.5), init_max_faces=900000, init_target_faces=900000, reg_on_disp=True,
        largesteps=150.0, stages=[(0, 80, 5, 0.1, 0.02, 0.2, 0.05)],
    ),
    "b3_ls_c": dict(  # as b3_ls_a with the noisy monocular-normal term down-weighted so the prior keeps its own detail
        estimator="moge2", pre_smooth=0, frames_per_cycle=6, pixel_stride=2, interior_erode=6, est_sil_min=0.5,
        w_normal=0.25, w_out=0.05, w_contour=0.03, sil_margin_px=0.5, normal_trunc_deg=45.0,
        ground_margin_rel=0.02, sharp_clip=(0.4, 1.5), init_max_faces=900000, init_target_faces=900000, reg_on_disp=True,
        largesteps=30.0, stages=[(0, 80, 5, 0.1, 0.02, 0.2, 0.05)],
    ),
    "b3_ls_d": dict(  # as b3_ls_a with smaller steps (less drift from the prior)
        estimator="moge2", pre_smooth=0, frames_per_cycle=6, pixel_stride=2, interior_erode=6, est_sil_min=0.5,
        w_normal=1.0, w_out=0.05, w_contour=0.03, sil_margin_px=0.5, normal_trunc_deg=45.0,
        ground_margin_rel=0.02, sharp_clip=(0.4, 1.5), init_max_faces=900000, init_target_faces=900000, reg_on_disp=True,
        largesteps=30.0, stages=[(0, 80, 5, 0.03, 0.005, 0.2, 0.05)],
    ),
    "b3_ls_e": dict(  # as b3_ls_d with an even smaller step size
        estimator="moge2", pre_smooth=0, frames_per_cycle=6, pixel_stride=2, interior_erode=6, est_sil_min=0.5,
        w_normal=1.0, w_out=0.05, w_contour=0.03, sil_margin_px=0.5, normal_trunc_deg=45.0,
        ground_margin_rel=0.02, sharp_clip=(0.4, 1.5), init_max_faces=900000, init_target_faces=900000, reg_on_disp=True,
        largesteps=30.0, stages=[(0, 80, 5, 0.012, 0.002, 0.2, 0.05)],
    ),
    "b12_v1_hi": dict(  # adds a ~460k-vertex stage (about one pixel per face at the closest views)
        estimator="moge2", pre_smooth=10, frames_per_cycle=6, pixel_stride=2, interior_erode=6, est_sil_min=0.5,
        w_normal=1.0, w_out=0.05, w_contour=0.03, sil_margin_px=0.5, normal_trunc_deg=45.0,
        ground_margin_rel=0.02, sharp_clip=(0.4, 1.5),
        stages=[(0, 60, 5, 0.12, 0.03, 2.0, 0.05), (1, 100, 5, 0.08, 0.015, 0.5, 0.02), (1, 100, 5, 0.05, 0.01, 0.15, 0.01)],
    ),
}


def sha_json(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, default=str).encode()).hexdigest()


class FoldData:
    """Train-frame inputs: signed mask distance, estimator normals, sharpness weight (all lazily cached)."""

    def __init__(self, rig, fold, recipe, max_frames=None):
        self.rig, self.fold, self.r = rig, fold, recipe
        folds = json.load(open(BENCH / "folds.json"))
        if fold == "ALL":
            import fid_allfold
            folds = fid_allfold.inject(folds, rig)
        fd = folds["folds"][fold]
        frames = list(fd["train_frames"])
        self.frames = [i for i in frames if rig.status(i) in rig.capture.usable_status]
        if max_frames:
            self.frames = self.frames[::max(1, len(self.frames) // max_frames)][:max_frames]
        assert_train_only(self.frames, fd, f"fid_fit fold {fold}")
        self.up = np.array(folds["up_world"], np.float64)
        import fid_detail
        self.w = fid_detail.sharpness_weights(self.frames, tuple(recipe["sharp_clip"]), rig)
        self._sdt, self._nrm = {}, {}

    def sdt(self, i):
        if i not in self._sdt:
            m = self.rig.mask(i).astype(np.uint8)
            out = cv2.distanceTransform(1 - m, cv2.DIST_L2, 3)
            ins = cv2.distanceTransform(m, cv2.DIST_L2, 3)
            self._sdt[i] = (out - ins).astype(np.float16)
        return self._sdt[i]

    def normals(self, i):
        """(crop_box, normals float16 (1024,1024,3) OpenCV camera frame, valid flag)"""
        if i not in self._nrm:
            d = np.load(CACHE / self.r["estimator"] / f"{i:06d}.npz")
            sil = float(d["sil_score"])
            ok = np.isfinite(sil) and sil >= self.r["est_sil_min"]
            self._nrm[i] = (tuple(int(v) for v in d["crop_box"]), d["normals"], ok)
        return self._nrm[i]


def o3d_scene(V, F):
    import open3d as o3d
    sc = o3d.t.geometry.RaycastingScene()
    mesh = o3d.t.geometry.TriangleMesh()
    mesh.vertex.positions = o3d.core.Tensor(np.ascontiguousarray(V, np.float32))
    mesh.triangle.indices = o3d.core.Tensor(np.ascontiguousarray(F, np.int32))
    sc.add_triangles(mesh)
    return sc, o3d


def cast(scene, o3d, rig, i, box, stride, mask_interior):
    x0, y0, x1, y1 = box
    xs = np.arange(x0, x1, stride, dtype=np.float32)
    ys = np.arange(y0, y1, stride, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    d_cam = np.stack([(gx - rig.K[0, 2]) / rig.K[0, 0], (gy - rig.K[1, 2]) / rig.K[1, 1], np.ones_like(gx)], -1)
    E = rig.E[i]
    R, t = E[:3, :3], E[:3, 3]
    origin = -R.T @ t
    dirs = (d_cam @ R).astype(np.float32)
    rays = np.concatenate([np.broadcast_to(origin.astype(np.float32), dirs.shape), dirs], -1)
    ans = scene.cast_rays(o3d.core.Tensor(rays.reshape(-1, 6)))
    th = ans["t_hit"].numpy().reshape(gx.shape)
    pid = ans["primitive_ids"].numpy().reshape(gx.shape)
    uv = ans["primitive_uvs"].numpy().reshape(gx.shape + (2,))
    gyi, gxi = gy.astype(int), gx.astype(int)
    inside = (gyi < H) & (gxi < W)
    hit = np.isfinite(th) & inside & mask_interior[np.minimum(gyi, H - 1), np.minimum(gxi, W - 1)]
    return hit, pid, uv, dirs, gyi - y0, gxi - x0


def vertex_normals(V, F):
    fn = torch.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]], dim=1)
    vn = torch.zeros_like(V)
    for k in range(3):
        vn = vn.index_add(0, F[:, k], fn)
    return Fn.normalize(vn, dim=1), Fn.normalize(fn, dim=1)


class Mesh:
    def __init__(self, V, F, device):
        self.V0 = np.asarray(V, np.float64)
        self.F = np.asarray(F, np.int64)
        self.device = device
        m = trimesh.Trimesh(self.V0, self.F, process=False)
        self.edges = torch.as_tensor(m.edges_unique, device=device)
        self.adj = torch.as_tensor(m.face_adjacency, device=device)
        self.Ft = torch.as_tensor(self.F, device=device)
        self.deg = torch.zeros(len(self.V0), device=device).index_add(
            0, self.edges.reshape(-1), torch.ones(self.edges.numel(), device=device)).clamp(min=1)
        self.median_edge = float(np.median(m.edges_unique_length))

    def laplacian(self, V):
        nb = torch.zeros_like(V)
        nb = nb.index_add(0, self.edges[:, 0], V[self.edges[:, 1]]).index_add(0, self.edges[:, 1], V[self.edges[:, 0]])
        return V - nb / self.deg[:, None]

    def subdivide(self, V):
        v, f = trimesh.remesh.subdivide(np.asarray(V, np.float64), self.F)
        return Mesh(v, f, self.device)


def project(V, E, K, device):
    Et = torch.as_tensor(E, dtype=torch.float32, device=device)
    q = V @ Et[:3, :3].T + Et[:3, 3]
    u = K[0, 0] * q[:, 0] / q[:, 2] + K[0, 2]
    v = K[1, 1] * q[:, 1] / q[:, 2] + K[1, 2]
    return u, v, q[:, 2]


def sample_sdt(sdt_t, u, v):
    g = torch.stack([u / (W - 1) * 2 - 1, v / (H - 1) * 2 - 1], -1)[None, None]
    return Fn.grid_sample(sdt_t[None, None], g, mode="bilinear", padding_mode="border", align_corners=True)[0, 0, 0]


class PriorSDF:
    """Truncated signed-distance lattice of a (train-only) generative prior in SfM world coordinates; samples SDF and spread."""

    def __init__(self, path, device):
        d = np.load(path, allow_pickle=True)
        self.path = str(path)
        self.origin = torch.as_tensor(d["origin"], dtype=torch.float32, device=device)
        self.basis = torch.as_tensor(d["basis"], dtype=torch.float32, device=device)
        self.spacing = float(d["spacing"])
        self.trunc = float(d["truncation"])
        self.n_outputs = int(d["n_outputs"])
        self.dim1 = torch.as_tensor(d["dims"].astype(np.float32) - 1, device=device)
        self.sdf = torch.as_tensor(d["mean"].astype(np.float32), device=device)[None, None]
        self.std = torch.as_tensor(d["std"].astype(np.float32), device=device)[None, None] if self.n_outputs > 1 else None

    def _grid(self, X):
        idx = ((X - self.origin) @ self.basis.T) / self.spacing
        g = idx / self.dim1 * 2 - 1
        return g[:, [2, 1, 0]].reshape(1, -1, 1, 1, 3)  # lattice [i,j,k] is sampled as (z,y,x)

    def sample(self, X):
        g = self._grid(X)
        s = Fn.grid_sample(self.sdf, g, mode="bilinear", padding_mode="border", align_corners=True).reshape(-1)
        sd = None
        if self.std is not None:
            sd = Fn.grid_sample(self.std, g, mode="bilinear", padding_mode="border", align_corners=True).reshape(-1)
        return s, sd


class _LargeStepsFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, U, ls):
        ctx.ls = ls
        return torch.as_tensor(ls.lu.solve(U.detach().cpu().numpy().astype(np.float64)), dtype=U.dtype, device=U.device)

    @staticmethod
    def backward(ctx, g):
        return torch.as_tensor(ctx.ls.lu.solve(g.detach().cpu().numpy().astype(np.float64)), dtype=g.dtype, device=g.device), None


class LargeSteps:
    """Displacement D = (I + lam*L)^-1 U (Nicolet et al. 2021): updates become smooth, so per-vertex noise cannot roughen the surface."""

    def __init__(self, mesh, lam):
        import scipy.sparse as sp
        import scipy.sparse.linalg as spl
        e = mesh.edges.cpu().numpy()
        n = len(mesh.V0)
        A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
        A = (A + A.T).tocsr()
        L = sp.diags(np.asarray(A.sum(1)).ravel()) - A
        self.lu = spl.splu((sp.identity(n, format="csc") + lam * L).tocsc())

    def __call__(self, U):
        return _LargeStepsFn.apply(U, self)


def run(args):
    rig = Rig()
    r = dict(RECIPES[args.recipe])
    device = torch.device(args.device)
    data = FoldData(rig, args.fold, r, args.max_frames)
    init_path = args.init.replace("{fold}", args.fold)
    init = load_mesh(init_path) if init_path.endswith((".glb", ".gltf")) else trimesh.load(init_path, process=False)
    V0, F0 = np.asarray(init.vertices, np.float64), np.asarray(init.faces)
    if MANIFEST.ground_plane is not None:  # support plane: ground height from the fold's train-only (plane-clipped) hull
        hull = trimesh.load(str(hull_path(args.fold)), process=False)
        plane = float((np.asarray(hull.vertices) @ data.up).min())
    else:  # free-standing object (no support plane in the manifest): nothing is pinned or clamped
        plane = -np.inf
    n_init_faces = len(F0)
    if len(F0) > r.get("init_max_faces", 120000):
        import open3d as o3d
        om = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V0), o3d.utility.Vector3iVector(F0))
        om = om.simplify_quadric_decimation(target_number_of_triangles=int(r.get("init_target_faces", 58000)))
        V0, F0 = np.asarray(om.vertices), np.asarray(om.triangles)
    V0 = V0 - np.minimum(V0 @ data.up - plane, 0)[:, None] * data.up[None]
    if r["pre_smooth"]:
        sm = trimesh.Trimesh(V0, F0, process=False)
        trimesh.smoothing.filter_taubin(sm, iterations=r["pre_smooth"])
        V0 = np.asarray(sm.vertices)
    up = data.up
    prior = PriorSDF(args.prior_sdf.replace("{fold}", args.fold), device) if args.prior_sdf else None
    mesh = Mesh(V0, F0, device)
    diag = float(np.linalg.norm(V0.max(0) - V0.min(0)))
    K = rig.K
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = dict(schema="fid_fit_v1", fold=args.fold, recipe_name=args.recipe, recipe=r, recipe_sha256=sha_json(r),
                  init=init_path, init_sha256=hashlib.sha256(open(init_path, "rb").read()).hexdigest(),
                  init_faces_before_decimation=n_init_faces, init_faces=len(F0),
                  prior_sdf=prior.path if prior else None,
                  prior_sdf_sha256=hashlib.sha256(open(prior.path, "rb").read()).hexdigest() if prior else None,
                  train_frames=len(data.frames), train_frames_sha256=sha_json(data.frames),
                  plane_height=plane if np.isfinite(plane) else None, capture_id=MANIFEST.capture_id,
                  manifest_sha256=MANIFEST.sha256,
                  device=str(device), stages=[])
    fz = BENCH / "FROZEN.json"
    report["benchmark_freeze_sha256"] = json.load(open(fz))["freeze_sha256"] if fz.exists() else None
    V = torch.as_tensor(mesh.V0, dtype=torch.float32, device=device)
    perm_rng = np.random.default_rng(args.seed)
    order, ptr = [], 0
    up_t = torch.as_tensor(up, dtype=torch.float32, device=device)
    t_start = time.time()
    peak = 0
    for si, (sub, cycles, steps, lr0, lr1, lam_lap, lam_nc) in enumerate(r["stages"]):
        w_prior = float(r.get("w_prior", [0.0] * len(r["stages"]))[si])
        for _ in range(sub):
            mesh = mesh.subdivide(V.detach().cpu().numpy())
            V = torch.as_tensor(mesh.V0, dtype=torch.float32, device=device)
        base = V.detach().clone()
        pin = ((base @ up_t) < (plane + r["ground_margin_rel"] * diag)) if np.isfinite(plane) \
            else torch.zeros(len(base), dtype=torch.bool, device=device)
        free = (~pin)[:, None].float()
        U = torch.zeros_like(V, requires_grad=True)
        ls = LargeSteps(mesh, float(r["largesteps"])) if r.get("largesteps") else None
        Dfn = (lambda: ls(U)) if ls else (lambda: U)
        with torch.no_grad():
            _, fn0 = vertex_normals(base, mesh.Ft)
            cos_base = (fn0[mesh.adj[:, 0]] * fn0[mesh.adj[:, 1]]).sum(1)
        opt = torch.optim.Adam([U], lr=lr0 * mesh.median_edge)
        t0 = time.time()
        log = []
        for c in range(cycles):
            lr = (lr1 + (lr0 - lr1) * (1 - c / max(cycles - 1, 1))) * mesh.median_edge
            for g in opt.param_groups:
                g["lr"] = lr
            if ptr + r["frames_per_cycle"] > len(order):
                order = [int(i) for i in perm_rng.permutation(data.frames)]
                ptr = 0
            batch = order[ptr:ptr + r["frames_per_cycle"]]
            ptr += r["frames_per_cycle"]
            Vc = (base + Dfn().detach() * free).cpu().numpy()
            scn, o3d = o3d_scene(Vc, mesh.F)
            pix = []
            for i in batch:
                box, nrm, ok = data.normals(i)
                if not ok:
                    continue
                m = rig.mask(i)
                interior = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=r["interior_erode"]) > 0
                hit, pid, uv, dirs, ry, rx = cast(scn, o3d, rig, i, box, r["pixel_stride"], interior)
                if hit.sum() < 50:
                    continue
                nc = nrm[ry[hit], rx[hit]].astype(np.float32)
                tw = nc @ rig.E[i][:3, :3]  # camera -> world (R^T n in row form)
                ok_n = np.isfinite(tw).all(1) & (np.linalg.norm(tw, axis=1) > 0.5)
                tw = tw / np.maximum(np.linalg.norm(tw, axis=1, keepdims=True), 1e-6)
                pix.append(dict(f=pid[hit][ok_n].astype(np.int64), uv=uv[hit][ok_n], t=tw[ok_n], d=dirs[hit][ok_n],
                                w=np.full(int(ok_n.sum()), data.w[i], np.float32)))
            if not pix:
                continue
            f_ids = torch.as_tensor(np.concatenate([p["f"] for p in pix]), device=device).long()
            uv_t = torch.as_tensor(np.concatenate([p["uv"] for p in pix]), device=device)
            t_t = torch.as_tensor(np.concatenate([p["t"] for p in pix]), device=device)
            d_t = torch.as_tensor(np.concatenate([p["d"] for p in pix]), device=device)
            w_t = torch.as_tensor(np.concatenate([p["w"] for p in pix]), device=device)
            wv = (-(t_t * Fn.normalize(d_t, dim=1)).sum(1)).clamp(0.2, 1.0)
            sdts = [torch.as_tensor(data.sdt(i).astype(np.float32), device=device) for i in batch]
            cams = [torch.as_tensor(rig.center(i), dtype=torch.float32, device=device) for i in batch]
            trunc = 1 - float(np.cos(np.radians(r["normal_trunc_deg"])))
            ones = torch.ones(len(mesh.F), device=device)
            vt = torch.zeros(len(V), device=device)
            for k in range(3):
                vt = vt.index_add(0, mesh.Ft[:, k], ones)
            for _ in range(steps):
                opt.zero_grad(set_to_none=True)
                D = Dfn()
                Vv = base + D * free
                vn, fn = vertex_normals(Vv, mesh.Ft)
                tri = mesh.Ft[f_ids]
                n = (1 - uv_t[:, :1] - uv_t[:, 1:2]) * vn[tri[:, 0]] + uv_t[:, :1] * vn[tri[:, 1]] + uv_t[:, 1:2] * vn[tri[:, 2]]
                n = Fn.normalize(n, dim=1)
                n = torch.where(((n * d_t).sum(1, keepdim=True) > 0), -n, n)
                cos = (n * t_t).sum(1).clamp(-1, 1)
                l_norm = (w_t * wv * (1 - cos).clamp(max=trunc)).sum() / (w_t * wv).sum()
                l_out, l_con, ncon = 0.0, 0.0, 0
                cen = Vv[mesh.Ft].mean(1)
                for sd, camc, i in zip(sdts, cams, batch):
                    u, v, _z = project(Vv, rig.E[i], K, device)
                    s = sample_sdt(sd, u, v)
                    l_out = l_out + Fn.huber_loss(torch.relu(s - r["sil_margin_px"]), torch.zeros_like(s), delta=4.0)
                    front = ((fn.detach() * (cen.detach() - camc)).sum(1) < 0).float()
                    vf = torch.zeros(len(Vv), device=device)
                    for k in range(3):
                        vf = vf.index_add(0, mesh.Ft[:, k], front)
                    contour = (vf > 0) & (vf < vt)
                    if contour.any():
                        l_con = l_con + s[contour].abs().mean()
                        ncon += 1
                l_out = l_out / len(batch)
                l_con = l_con / max(ncon, 1)
                l_lap = mesh.laplacian(Vv).pow(2).sum(1).mean() / mesh.median_edge ** 2
                l_nc = (1 - (fn[mesh.adj[:, 0]] * fn[mesh.adj[:, 1]]).sum(1)).mean()
                if r.get("reg_on_disp"):  # keep the base mesh's own detail: smooth only the displacement, and only penalise new creases
                    l_lap = mesh.laplacian(D * free).pow(2).sum(1).mean() / mesh.median_edge ** 2
                    cos_now = (fn[mesh.adj[:, 0]] * fn[mesh.adj[:, 1]]).sum(1)
                    l_nc = (cos_base - cos_now).clamp(min=0).mean()
                l_prior = torch.zeros((), device=device)
                if prior is not None and w_prior > 0:
                    ps, psd = prior.sample(Vv)
                    wv_p = torch.exp(-psd / (0.25 * prior.trunc)) if psd is not None else 1.0
                    l_prior = (wv_p * Fn.huber_loss(ps / mesh.median_edge, torch.zeros_like(ps), delta=1.0, reduction="none")).mean()
                loss = (r["w_normal"] * l_norm + r["w_out"] * l_out + r["w_contour"] * l_con
                        + lam_lap * 0.05 * l_lap + lam_nc * l_nc + w_prior * l_prior)
                loss.backward()
                opt.step()
                with torch.no_grad():  # keep the surface above the ground plane
                    below = (((base + Dfn() * free) @ up_t) - plane).clamp(max=0)
                    U -= below[:, None] * up_t[None] * free
            if device.type == "cuda":
                peak = max(peak, torch.cuda.max_memory_allocated() / 2 ** 20)
            if c % 10 == 0 or c == cycles - 1:
                rec = dict(cycle=c, loss=float(loss), normal=float(l_norm),
                           mean_cos_deg=float(np.degrees(np.arccos(float(cos.mean().clamp(-1, 1))))),
                           out=float(l_out), contour=float(l_con), lap=float(l_lap), nc=float(l_nc), prior=float(l_prior),
                           pixels=int(len(f_ids)))
                log.append(rec)
                print(f"[{args.fold} s{si}] c{c}/{cycles} " + " ".join(f"{k}={v:.4g}" for k, v in rec.items() if k != "cycle"),
                      flush=True)
        V = (base + Dfn().detach() * free).detach()
        V = V - ((V @ up_t) - plane).clamp(max=0)[:, None] * up_t[None]
        Vn = V.cpu().numpy()
        res = trimesh.Trimesh(Vn, mesh.F, process=False)
        res.export(out / f"mesh_stage{si}.ply")
        report["stages"].append(dict(stage=si, vertices=len(Vn), faces=len(mesh.F), median_edge=mesh.median_edge,
                                     seconds=time.time() - t0, log=log, watertight=bool(res.is_watertight)))
    final = trimesh.Trimesh(V.cpu().numpy(), mesh.F, process=False)
    final.export(out / "mesh.ply")
    report.update(total_seconds=time.time() - t_start, peak_vram_mib=peak, final_vertices=len(final.vertices),
                  final_watertight=bool(final.is_watertight),
                  final_sha256=hashlib.sha256(open(out / "mesh.ply", "rb").read()).hexdigest())
    jdump(report, out / "fit_report.json")
    print("done", report["final_vertices"], "watertight", report["final_watertight"], f"{report['total_seconds']:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True)
    ap.add_argument("--recipe", default="b12_v1")
    ap.add_argument("--init", default=None, help="initial mesh ({fold} supported; default: the fold's train-only hull)")
    ap.add_argument("--prior-sdf", default=None, help="prior_sdf.npz of a train-only generative prior ({fold} supported)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-lock", action="store_true", help="CPU debugging only")
    ap.add_argument("--lock-wait", type=float, default=6 * 3600)
    a = ap.parse_args()
    a.init = a.init or str(hull_path(a.fold))
    if a.device == "cuda" and not a.no_lock:
        import fid_env
        with fid_env.gpu_lock(a.lock_wait):
            run(a)
    else:
        run(a)


if __name__ == "__main__":
    main()
