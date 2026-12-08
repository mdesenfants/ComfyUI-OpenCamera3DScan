"""Synthetic captures for the fidelity tests (helpers only; imported by the other test_fid_* modules).

A textured sphere is ray-traced analytically for known pinhole cameras on orbit rings and written as a NeRF
`transforms.json` with RGB images and binary masks. Nothing here is measured data and no IMU is synthesised; the
fixtures only exercise geometry conventions, manifests, folds and freezes on non-duck sizes and paths.
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

NODE = Path(__file__).resolve().parents[1]
FIDELITY = NODE / "fidelity"
for _p in (str(FIDELITY), str(NODE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

RADIUS = 1.0
TEST_TMP_ENV = "OPENCAMERA3D_TEST_TMP"  # optional parent directory for test scratch trees (default: the system temp)
_SHARED = {}


def scratch(prefix="fid test "):
    """A TemporaryDirectory whose path contains spaces."""
    base = os.environ.get(TEST_TMP_ENV)
    if base:
        Path(base).mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix=prefix, dir=base, ignore_cleanup_errors=True)


def shared(name, builder):
    """Process-wide fixture: builder(root) runs once per test process; the tree is removed at interpreter exit."""
    if name not in _SHARED:
        tmp = scratch(f"fid shared {name} ")
        _SHARED[name] = (tmp, builder(Path(tmp.name)))
    return _SHARED[name][1]


def rotation(axis, deg):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    a = np.radians(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def look_at(centre, target, up):
    """OpenCV world->camera 4x4 (x right, y down, z forward) for a camera at `centre` looking at `target`."""
    z = target - centre
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    E = np.eye(4)
    E[:3, :3] = R
    E[:3, 3] = -R @ centre
    return E


def render(K, E, size, world_rot):
    """Corner-convention pinhole render of the unit sphere at the origin: (BGR uint8 image, uint8 mask 0/255)."""
    w, h = size
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    d_cam = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    R, t = E[:3, :3], E[:3, 3]
    o = -R.T @ t
    d = d_cam @ R
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    b = d @ o
    disc = b * b - (o @ o - RADIUS ** 2)
    hit = disc > 0
    s = -b - np.sqrt(np.maximum(disc, 0))
    p = o + s[..., None] * d
    q = p @ world_rot  # texture in the object frame, so a rotated world sees the same object
    lon = np.arctan2(q[..., 1], q[..., 0])
    lat = np.arcsin(np.clip(q[..., 2], -1, 1))
    checker = ((np.floor(lon / (np.pi / 8)) + np.floor(lat / (np.pi / 8))) % 2).astype(np.float32)
    shade = np.clip(-(p * d).sum(-1), 0, 1)
    val = (0.25 + 0.6 * checker) * (0.4 + 0.6 * shade)
    img = np.zeros((h, w, 3), np.uint8)
    img[hit] = (np.stack([val * 90, val * 160, val * 235], -1)[hit]).astype(np.uint8)
    img[~hit] = (40, 40, 40)
    return img, (hit * 255).astype(np.uint8)


def orbit(n_az, elevations, dist, world_rot, phase=0.0):
    up = world_rot @ np.array([0, 0, 1.0])
    poses = []
    for el in elevations:
        for k in range(n_az):
            az = np.radians(phase + 360.0 * k / n_az)
            c = dist * np.array([np.cos(np.radians(el)) * np.cos(az), np.cos(np.radians(el)) * np.sin(az),
                                 np.sin(np.radians(el))])
            poses.append(look_at(world_rot @ c, np.zeros(3), up))
    return poses


def make_nerf_capture(root, size=(640, 480), n_az=24, elevations=(5, 25, 50), fov_deg=50.0, dist=4.0,
                      world_rot=None, ext=".png", mask_every=1):
    """Write images/, masks/ and transforms.json below `root` (created). Returns the transforms.json path.

    world_rot rotates the whole scene (cameras and object), e.g. a z-up or tilted world instead of y-up."""
    import cv2
    root = Path(root)
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "masks").mkdir(parents=True, exist_ok=True)
    world_rot = np.eye(3) if world_rot is None else np.asarray(world_rot, float)
    w, h = size
    f = 0.5 * w / np.tan(np.radians(fov_deg) / 2)
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    frames = []
    for k, E in enumerate(orbit(n_az, elevations, dist, world_rot)):
        img, mask = render(K, E, size, world_rot)
        name = f"frame {k:04d}"
        cv2.imwrite(str(root / "images" / f"{name}{ext}"), img)
        row = {"file_path": f"images/{name}{ext}",
               "transform_matrix": (np.linalg.inv(E) @ np.diag([1.0, -1.0, -1.0, 1.0])).tolist()}
        if k % mask_every == 0:
            cv2.imwrite(str(root / "masks" / f"{name}.png"), mask)
            row["mask_file_path"] = f"masks/{name}.png"
        frames.append(row)
    d = {"fl_x": f, "fl_y": f, "cx": w / 2, "cy": h / 2, "w": w, "h": h, "frames": frames}
    path = root / "transforms.json"
    path.write_text(json.dumps(d, indent=1), encoding="utf-8")
    return path


def make_manifest(root, name="capture", **kw):
    """NeRF fixture + fid_capture_v1 manifest in `root/<name>`; returns the manifest path."""
    import fid_manifest
    cap = Path(root) / name
    transforms = make_nerf_capture(cap / "dataset files", **kw)
    return fid_manifest.from_nerf(transforms, cap / "capture manifest.json", work_dir="fid work", capture_id=name)


def write_config(path, **sections):
    """An opencamera_config JSON for tests (python.da3 defaults to this interpreter)."""
    data = {"python": {"da3": sys.executable}}
    for k, v in sections.items():
        if isinstance(v, dict):
            data.setdefault(k, {}).update(v)
        else:
            data[k] = v
    Path(path).write_text(json.dumps(data, indent=1), encoding="utf-8")
    return Path(path)


def script_env(manifest=None, config=None):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONPATH": os.pathsep.join([str(FIDELITY), str(NODE)])}
    env.pop("FID_CAPTURE_MANIFEST", None)
    env.pop("OPENCAMERA3D_DUCK_WORKSPACE", None)
    if manifest is not None:
        env["FID_CAPTURE_MANIFEST"] = str(manifest)
    if config is not None:
        env["OPENCAMERA3D_CONFIG"] = str(config)
    return env


def run_script(args, manifest=None, config=None, timeout=600):
    """Run a fidelity script (or `-c` code) in a fresh interpreter bound to one manifest."""
    import subprocess
    cmd = [sys.executable, *[str(a) for a in args]]
    return subprocess.run(cmd, cwd=FIDELITY, env=script_env(manifest, config), capture_output=True, text=True,
                          timeout=timeout)


class FixtureSanityTests(unittest.TestCase):
    def test_render_matches_projection_of_the_sphere(self):
        size = (320, 240)
        f = 0.5 * size[0] / np.tan(np.radians(25))
        K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1.0]])
        E = orbit(1, (20,), 4.0, np.eye(3))[0]
        _, mask = render(K, E, size, np.eye(3))
        ys, xs = np.nonzero(mask)
        # the sphere's projected centre is the image centre (camera looks at the origin)
        self.assertAlmostEqual(xs.mean() + 0.5, size[0] / 2, delta=1.0)
        self.assertAlmostEqual(ys.mean() + 0.5, size[1] / 2, delta=1.0)
        # apparent radius of a sphere at distance d: f * r / sqrt(d^2 - r^2)
        r_px = np.sqrt(len(xs) / np.pi)
        self.assertAlmostEqual(r_px, f * RADIUS / np.sqrt(16 - 1), delta=1.5)


if __name__ == "__main__":
    unittest.main()
