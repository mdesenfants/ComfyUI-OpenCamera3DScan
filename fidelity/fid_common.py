"""Shared geometry/image helpers of the fidelity lane, bound to ONE capture through its fid_capture_v1 manifest.

The manifest comes from $FID_CAPTURE_MANIFEST (see fid_manifest.py and docs/FIDELITY.md). There is no default
capture: importing this module without a manifest raises ManifestError. Module-level names keep the historical
study's spelling so the scripts read the same:

  MANIFEST   validated fid_manifest.Capture
  FID        the capture's work directory (benchmark/, cache/, candidates/, ...); ROOT and CON alias it
  W, H       pinhole frame size every metric is computed in
  CROP       native-resolution square crop edge, min(1024, W, H)
  PRIOR / POSTERIOR   optional baseline meshes named "prior" / "posterior" in the manifest (None otherwise)
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fid_manifest import MANIFEST_ENV, ManifestError, load  # noqa: E402,F401

MANIFEST = load(os.environ.get(MANIFEST_ENV))
FID = MANIFEST.work_dir
ROOT = CON = FID
BENCH = FID / "benchmark"
FRAMES = MANIFEST.base
POSTERIOR = MANIFEST.baselines.get("posterior")
PRIOR = MANIFEST.baselines.get("prior")
W, H = MANIFEST.pinhole_size
CROP = int(min(1024, W, H))


class Rig:
    """Undistorted pinhole (W x H) views of the capture's source frames, with world->camera (OpenCV) poses."""

    def __init__(self, capture=None):
        c = capture or MANIFEST
        self.capture = c
        # corner-origin intrinsics (COLMAP, NeRF) -> OpenCV integer pixel centres
        self.Ks = np.array(c.source_K, np.float64)
        self.K = np.array(c.pinhole_K, np.float64)
        if c.k_convention == "corner":
            self.Ks[:2, 2] -= 0.5
            self.K[:2, 2] -= 0.5
        self.D = np.array(c.distortion, np.float64)
        self.W, self.H = c.pinhole_size
        identity = ((self.D.size == 0 or not np.any(self.D)) and np.allclose(self.Ks, self.K)
                    and tuple(c.source_size) == tuple(c.pinhole_size))
        if identity:
            self.map1 = self.map2 = None
        else:
            self.map1, self.map2 = cv2.initUndistortRectifyMap(self.Ks, self.D if self.D.size else None, None, self.K,
                                                               (self.W, self.H), cv2.CV_32FC1)
        self.E = {i: f["extrinsic"] for i, f in sorted(c.frames.items())
                  if f["registered"] and f["extrinsic"] is not None}

    def _remap(self, im):
        if self.map1 is None:
            return im
        return cv2.remap(im, self.map1, self.map2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    def image(self, i):
        p = self.capture.frames[i]["image"]
        im = cv2.imread(str(p))
        if im is None:
            raise FileNotFoundError(f"unreadable frame image {p}")
        return self._remap(im)

    def mask(self, i):
        f = self.capture.frames[i]
        if f["mask"] is None:
            raise ValueError(f"frame {i} has no mask (status {f['mask_status']!r})")
        if self.capture.mask_channel == "alpha":
            m = cv2.imread(str(f["mask"]), cv2.IMREAD_UNCHANGED)
            m = m[..., 3] if m is not None and m.ndim == 3 and m.shape[2] == 4 else None
        else:
            m = cv2.imread(str(f["mask"]), cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise FileNotFoundError(f"unreadable mask {f['mask']} ({self.capture.mask_channel} channel)")
        return self._remap(m) > self.capture.mask_threshold

    def status(self, i):
        return self.capture.frames[i]["mask_status"]

    def usable(self):
        """Registered frames with a usable mask status: the only frames any fold may train or test on."""
        return [i for i in sorted(self.E) if self.capture.frames[i]["mask"] is not None
                and self.status(i) in self.capture.usable_status]

    def project(self, X, i):
        E = self.E[i]
        q = X @ E[:3, :3].T + E[:3, 3]
        uv = q[:, :2] / q[:, 2:3] * np.array([self.K[0, 0], self.K[1, 1]]) + self.K[:2, 2]
        return uv, q[:, 2]

    def center(self, i):
        E = self.E[i]
        return -E[:3, :3].T @ E[:3, 3]


def assert_train_only(train, fold, where=""):
    """Fail loudly if a held-out (test or buffer) frame of `fold` would reach a fitting/selection step."""
    leak = set(map(int, train)) & (set(fold.get("test_frames_all_stride1", [])) | set(fold.get("test_frames", []))
                                   | set(fold.get("buffer_frames", [])))
    if leak:
        raise AssertionError(f"{where}: held-out frames reached a train-only step: {sorted(leak)[:10]}")


def load_mesh(path):
    scene = trimesh.load_scene(path, process=False)
    node = scene.graph.nodes_geometry[0]
    T, name = scene.graph[node]
    mesh = scene.geometry[name]
    mesh.apply_transform(T)
    return mesh


class Caster:
    """open3d ray caster for a trimesh mesh."""

    def __init__(self, mesh):
        import open3d as o3d
        self.o3d = o3d
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(
            o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.asarray(mesh.vertices, np.float64)),
                                      o3d.utility.Vector3iVector(np.asarray(mesh.faces, np.int32)))))

    def depth(self, rig, i, step=1):
        """z-depth map in camera i at 1/step resolution (inf where no hit) and face-id map."""
        E = rig.E[i]
        ys, xs = np.mgrid[0:H:step, 0:W:step].astype(np.float32)
        d_cam = np.stack([(xs - rig.K[0, 2]) / rig.K[0, 0], (ys - rig.K[1, 2]) / rig.K[1, 1], np.ones_like(xs)], -1)
        R, t = E[:3, :3], E[:3, 3]
        origin = -R.T @ t
        dirs = d_cam @ R  # world dirs = R^T d_cam
        rays = np.concatenate([np.broadcast_to(origin, dirs.shape), dirs], -1).astype(np.float32)
        ans = self.scene.cast_rays(self.o3d.core.Tensor(rays.reshape(-1, 6)))
        t_hit = ans["t_hit"].numpy().reshape(xs.shape)  # dirs have z=1 in camera => t_hit == z-depth
        return t_hit, ans["primitive_ids"].numpy().reshape(xs.shape)


def crop_box(rig, i, size=CROP):
    """(x0, y0, x1, y1) of the CROP x CROP window centred on the mask bounding box, clipped to the frame."""
    ys, xs = np.nonzero(rig.mask(i))
    if not len(xs):
        raise ValueError(f"frame {i}: empty mask")
    cx, cy = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2
    x0 = int(np.clip(cx - size // 2, 0, W - size))
    y0 = int(np.clip(cy - size // 2, 0, H - size))
    return x0, y0, x0 + size, y0 + size


def hull_path(fold):
    """Train-only visual hull of a fold (the ALL hull for the in-sample build)."""
    return FID / "candidates" / "final" / "hull_ALL.ply" if fold == "ALL" else BENCH / "baselines" / f"hull_{fold}.ply"


def jdump(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
