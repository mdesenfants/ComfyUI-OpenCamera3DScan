"""fid_capture_v1: the per-capture manifest that binds the fidelity lane to exactly one capture.

Everything the lane needs about a capture lives here (frames, masks, poses, intrinsics, distortion, work directory);
nothing is inferred from another scan. Relative paths resolve against the manifest's own directory.

  fid_manifest.py validate MANIFEST
  fid_manifest.py from-descriptive --descriptive JOB/new_capture/<key>/descriptive.json --out MANIFEST
  fid_manifest.py from-nerf --transforms DATASET/transforms.json --out MANIFEST [--pose-source dataset]
  fid_manifest.py rebase --manifest OTHER.json --out MANIFEST     # copy with relative paths and a fresh work_dir

Schema (keys marked * are required)::

  schema*            "fid_capture_v1"
  capture*           {id*, sha256* (64 hex), description}
  work_dir*          folds, freeze, caches, candidates and scores of this capture only
  pose_source*       e.g. "colmap_sfm_all_frames" or "dataset"
  pose_leakage*      plain-language note; default POSE_LEAKAGE
  imu_status*        "synchronized" | "video_only" | "not_applicable" (never synthesised)
  camera*            {K_convention*: "corner" (COLMAP/NeRF, pixel centres at +0.5) | "center" (OpenCV),
                      source*: {K*, size* [w,h], distortion*: {model*: "none"|"opencv", coeffs*}},
                      pinhole*: {K*, size* [w,h]}}           # undistorted frame every metric is computed in
  frames*            [{index*, image*, mask (path|null), mask_status*, registered*, extrinsic (3x4|4x4 world->camera,
                      OpenCV axes; null when not registered), image_sha256, mask_sha256}]
  mask               {threshold: 127, channel: "gray"|"alpha"}
  usable_mask_status list of mask statuses that may train or test (default ["ok", "uncertain"])
  up_hint            approximate world up (unit-free 3-vector); estimated from the cameras when absent
  ground_plane       {normal, distance}: normal . x + distance = height above the support (object side positive)
  baselines          {name: mesh path} optional reference meshes (in the pose frame)
  feature_boxes      {name: {frame index: [x0, y0, x1, y1]}} optional per-frame boxes in pinhole pixels; never required
  scale              {units: "sfm_world_units" (default), metric: false, metres_per_unit: null, reference: null}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
from pathlib import Path

import numpy as np

SCHEMA = "fid_capture_v1"
POSE_LEAKAGE = ("poses estimated from all frames incl. held-out; shape is fit train-only (held-out frames never reach "
                "prior selection, hull carving, fitting or provenance of a fold candidate)")
IMU_STATUSES = ("synchronized", "video_only", "not_applicable")
K_CONVENTIONS = ("corner", "center")
DEFAULT_USABLE = ("ok", "uncertain")
DISTORTION_LENGTHS = {"none": (0,), "opencv": (4, 5, 8)}
MANIFEST_ENV = "FID_CAPTURE_MANIFEST"
SHA_RE = set("0123456789abcdef")


class ManifestError(ValueError):
    """A fid_capture_v1 manifest is missing, malformed or inconsistent with the files it names."""


def _err(where, msg):
    raise ManifestError(f"{where}: {msg}")


def _matrix(value, shapes, where):
    try:
        a = np.asarray(value, np.float64)
    except (TypeError, ValueError):
        _err(where, f"not a numeric matrix: {str(value)[:80]}")
    if a.shape not in shapes:
        _err(where, f"shape {a.shape} is not one of {shapes}")
    if not np.all(np.isfinite(a)):
        _err(where, "contains non-finite values")
    return a


def _intrinsic(value, size, where):
    K = _matrix(value, [(3, 3)], where)
    if not np.allclose(K[2], [0, 0, 1], atol=1e-9) or abs(K[1, 0]) > 1e-9:
        _err(where, "must be [[fx,s,cx],[0,fy,cy],[0,0,1]]")
    if K[0, 0] <= 0 or K[1, 1] <= 0:
        _err(where, "focal lengths must be positive")
    w, h = size
    if not (0 < K[0, 2] < w and 0 < K[1, 2] < h):
        _err(where, f"principal point ({K[0, 2]:.1f},{K[1, 2]:.1f}) lies outside the {w}x{h} frame")
    return K


def _size(value, where):
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in value)):
        _err(where, f"must be [width, height] positive integers, got {value!r}")
    return int(value[0]), int(value[1])


def extrinsic_4x4(value, where="extrinsic"):
    """3x4 or 4x4 world->camera (OpenCV axes) -> validated 4x4."""
    E = _matrix(value, [(3, 4), (4, 4)], where)
    if E.shape == (4, 4):
        if not np.allclose(E[3], [0, 0, 0, 1], atol=1e-6):
            _err(where, "4x4 last row must be [0,0,0,1]")
    else:
        E = np.vstack([E, [0, 0, 0, 1]])
    R = E[:3, :3]
    if np.abs(R.T @ R - np.eye(3)).max() > 1e-3 or np.linalg.det(R) <= 0:
        _err(where, "rotation block is not a proper orthonormal rotation")
    return E


def resolve(base: Path, value) -> Path:
    p = Path(str(value)).expanduser()
    return p if p.is_absolute() else (base / p)


def _image_size(path):
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.size
    except ImportError:
        import cv2
        im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if im is None:
            raise ManifestError(f"unreadable image {path}")
        return im.shape[1], im.shape[0]


def manifest_sha256(data: dict) -> str:
    """Content hash of a manifest, excluding where its work directory happens to live."""
    body = {k: v for k, v in data.items() if k not in ("work_dir", "notes")}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class Capture:
    """A validated manifest with resolved absolute paths."""

    def __init__(self, data, path):
        self.data, self.path = data, Path(path).resolve()
        self.base = self.path.parent
        cam = data["camera"]
        self.k_convention = cam["K_convention"]
        self.source_size = tuple(cam["source"]["size"])
        self.pinhole_size = tuple(cam["pinhole"]["size"])
        self.source_K = np.asarray(cam["source"]["K"], np.float64)
        self.pinhole_K = np.asarray(cam["pinhole"]["K"], np.float64)
        dist = cam["source"]["distortion"]
        self.distortion_model = dist["model"]
        self.distortion = np.asarray(dist.get("coeffs") or [], np.float64)
        self.work_dir = resolve(self.base, data["work_dir"]).resolve()
        self.frames = {}
        for f in data["frames"]:
            self.frames[int(f["index"])] = dict(
                index=int(f["index"]), image=resolve(self.base, f["image"]),
                mask=None if f.get("mask") in (None, "") else resolve(self.base, f["mask"]),
                mask_status=str(f["mask_status"]), registered=bool(f["registered"]),
                extrinsic=None if f.get("extrinsic") is None else extrinsic_4x4(f["extrinsic"]))
        m = data.get("mask") or {}
        self.mask_threshold = int(m.get("threshold", 127))
        self.mask_channel = m.get("channel", "gray")
        self.usable_status = tuple(data.get("usable_mask_status") or DEFAULT_USABLE)
        self.up_hint = None if data.get("up_hint") is None else np.asarray(data["up_hint"], np.float64)
        self.ground_plane = data.get("ground_plane")
        self.baselines = {k: resolve(self.base, v) for k, v in (data.get("baselines") or {}).items()}
        self.feature_boxes = {name: {int(i): [float(v) for v in b] for i, b in boxes.items()}
                              for name, boxes in (data.get("feature_boxes") or {}).items()}
        self.scale = dict(units="sfm_world_units", metric=False, metres_per_unit=None, reference=None)
        self.scale.update(data.get("scale") or {})
        self.capture_id = data["capture"]["id"]
        self.capture_sha256 = data["capture"]["sha256"]
        self.sha256 = manifest_sha256(data)

    def usable(self):
        """Registered frames with a usable mask (the only frames any fold may train or test on)."""
        return sorted(i for i, f in self.frames.items()
                      if f["registered"] and f["extrinsic"] is not None and f["mask"] is not None
                      and f["mask_status"] in self.usable_status)


def validate(data: dict, base: Path, check_files=True, check_sizes=True) -> None:
    """Raises ManifestError naming the first problem. `base` is the manifest's directory."""
    base = Path(base)
    if not isinstance(data, dict):
        _err("manifest", "must be a JSON object")
    if data.get("schema") != SCHEMA:
        _err("schema", f"expected {SCHEMA!r}, got {data.get('schema')!r}")
    for key in ("capture", "work_dir", "pose_source", "pose_leakage", "imu_status", "camera", "frames"):
        if key not in data:
            _err(key, "required key is missing")
    cap = data["capture"]
    if not isinstance(cap, dict) or not str(cap.get("id") or "").strip():
        _err("capture.id", "required non-empty string")
    sha = str(cap.get("sha256") or "")
    if len(sha) != 64 or not set(sha) <= SHA_RE:
        _err("capture.sha256", f"must be 64 lowercase hex characters, got {sha[:20]!r}")
    for key in ("work_dir", "pose_source", "pose_leakage"):
        if not isinstance(data[key], str) or not data[key].strip():
            _err(key, "required non-empty string")
    if data["imu_status"] not in IMU_STATUSES:
        _err("imu_status", f"must be one of {IMU_STATUSES} (IMU is never synthesised), got {data['imu_status']!r}")
    cam = data["camera"]
    if not isinstance(cam, dict):
        _err("camera", "must be an object")
    if cam.get("K_convention") not in K_CONVENTIONS:
        _err("camera.K_convention", f"must be one of {K_CONVENTIONS}")
    for part in ("source", "pinhole"):
        if not isinstance(cam.get(part), dict):
            _err(f"camera.{part}", "required object")
    src_size = _size(cam["source"].get("size"), "camera.source.size")
    pin_size = _size(cam["pinhole"].get("size"), "camera.pinhole.size")
    _intrinsic(cam["source"].get("K"), src_size, "camera.source.K")
    _intrinsic(cam["pinhole"].get("K"), pin_size, "camera.pinhole.K")
    dist = cam["source"].get("distortion")
    if not isinstance(dist, dict) or dist.get("model") not in DISTORTION_LENGTHS:
        _err("camera.source.distortion", f"must be {{model: {list(DISTORTION_LENGTHS)}, coeffs: [...]}}")
    coeffs = dist.get("coeffs") or []
    if len(coeffs) not in DISTORTION_LENGTHS[dist["model"]]:
        _err("camera.source.distortion.coeffs",
             f"{dist['model']} needs {DISTORTION_LENGTHS[dist['model']]} coefficients, got {len(coeffs)}")
    if not all(isinstance(c, (int, float)) and math.isfinite(c) for c in coeffs):
        _err("camera.source.distortion.coeffs", "must be finite numbers")
    usable = tuple(data.get("usable_mask_status") or DEFAULT_USABLE)
    m = data.get("mask") or {}
    if m.get("channel", "gray") not in ("gray", "alpha"):
        _err("mask.channel", "must be 'gray' or 'alpha'")
    thr = m.get("threshold", 127)
    if not isinstance(thr, int) or not 0 <= thr < 255:
        _err("mask.threshold", "must be an integer in 0..254")
    frames = data["frames"]
    if not isinstance(frames, list) or not frames:
        _err("frames", "must be a non-empty list")
    seen = set()
    n_reg = 0
    for k, f in enumerate(frames):
        where = f"frames[{k}]"
        if not isinstance(f, dict):
            _err(where, "must be an object")
        idx = f.get("index")
        if not isinstance(idx, int) or isinstance(idx, bool) or idx < 0:
            _err(f"{where}.index", f"must be a non-negative integer, got {idx!r}")
        if idx in seen:
            _err(f"{where}.index", f"duplicate frame index {idx}")
        seen.add(idx)
        where = f"frame {idx}"
        for key in ("image", "mask_status", "registered"):
            if key not in f:
                _err(where, f"missing {key!r}")
        if not isinstance(f["registered"], bool):
            _err(f"{where}.registered", "must be true or false")
        if f["registered"]:
            if f.get("extrinsic") is None:
                _err(f"{where}.extrinsic", "registered frames need a world->camera extrinsic")
            extrinsic_4x4(f["extrinsic"], f"{where}.extrinsic")
            n_reg += 1
        elif f.get("extrinsic") is not None:
            extrinsic_4x4(f["extrinsic"], f"{where}.extrinsic")
        if f.get("mask") in (None, "") and f["mask_status"] in usable:
            _err(f"{where}.mask", f"mask_status {f['mask_status']!r} is usable but no mask file is given")
        if check_files:
            img = resolve(base, f["image"])
            if not img.is_file():
                _err(f"{where}.image", f"file not found: {img}")
            msk = None if f.get("mask") in (None, "") else resolve(base, f["mask"])
            if msk is not None and not msk.is_file():
                _err(f"{where}.mask", f"file not found: {msk}")
            if check_sizes:
                got = tuple(_image_size(img))
                if got != src_size:
                    _err(f"{where}.image", f"size {got[0]}x{got[1]} != camera.source.size {src_size[0]}x{src_size[1]}")
                if msk is not None:
                    got = tuple(_image_size(msk))
                    if got != src_size:
                        _err(f"{where}.mask", f"size {got[0]}x{got[1]} != camera.source.size "
                                              f"{src_size[0]}x{src_size[1]}")
    if n_reg == 0:
        _err("frames", "no registered frame")
    if data.get("up_hint") is not None:
        u = _matrix(data["up_hint"], [(3,)], "up_hint")
        if np.linalg.norm(u) < 1e-9:
            _err("up_hint", "must be non-zero")
    gp = data.get("ground_plane")
    if gp is not None:
        if not isinstance(gp, dict):
            _err("ground_plane", "must be {normal, distance}")
        n = _matrix(gp.get("normal"), [(3,)], "ground_plane.normal")
        if abs(np.linalg.norm(n) - 1) > 1e-3:
            _err("ground_plane.normal", "must be a unit vector")
        if not isinstance(gp.get("distance"), (int, float)) or not math.isfinite(gp["distance"]):
            _err("ground_plane.distance", "must be a finite number")
    for name, p in (data.get("baselines") or {}).items():
        if check_files and not resolve(base, p).is_file():
            _err(f"baselines.{name}", f"file not found: {resolve(base, p)}")
    fb = data.get("feature_boxes") or {}
    if not isinstance(fb, dict):
        _err("feature_boxes", "must be {name: {frame index: [x0,y0,x1,y1]}}")
    for name, boxes in fb.items():
        if not isinstance(boxes, dict):
            _err(f"feature_boxes.{name}", "must map frame index -> box")
        for i, b in boxes.items():
            where = f"feature_boxes.{name}[{i}]"
            try:
                ii = int(i)
            except ValueError:
                _err(where, "frame index must be an integer")
            if ii not in seen:
                _err(where, "frame index is not in frames")
            b = _matrix(b, [(4,)], where)
            if not (b[2] > b[0] and b[3] > b[1]):
                _err(where, "box must be [x0, y0, x1, y1] with x1 > x0 and y1 > y0")
            if b[2] <= 0 or b[3] <= 0 or b[0] >= pin_size[0] or b[1] >= pin_size[1]:
                _err(where, f"box lies outside the {pin_size[0]}x{pin_size[1]} pinhole frame")
    sc = data.get("scale") or {}
    if sc.get("metric"):
        if not sc.get("reference") or not isinstance(sc.get("metres_per_unit"), (int, float)):
            _err("scale", "metric scale needs a measured reference and metres_per_unit")
    elif sc.get("units", "sfm_world_units") != "sfm_world_units":
        _err("scale.units", "non-metric captures are in 'sfm_world_units'")


def load(path=None, check_files=True, check_sizes=False) -> Capture:
    """Load and validate a manifest from `path` or $FID_CAPTURE_MANIFEST."""
    path = path or os.environ.get(MANIFEST_ENV)
    if not path:
        raise ManifestError(f"No capture manifest: pass one explicitly or set {MANIFEST_ENV} "
                            "(see docs/FIDELITY.md; build one with fidelity/fid_manifest.py)")
    path = Path(path)
    if not path.is_file():
        raise ManifestError(f"capture manifest not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ManifestError(f"{path}: invalid JSON ({exc})") from exc
    validate(data, path.resolve().parent, check_files=check_files, check_sizes=check_sizes)
    return Capture(data, path)


def write(path, data, check_files=True, check_sizes=True) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    validate(data, path.resolve().parent, check_files=check_files, check_sizes=check_sizes)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(tmp, path)
    return path


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def _rel(path: Path, base: Path) -> str:
    try:
        return Path(os.path.relpath(Path(path).resolve(), base.resolve())).as_posix()
    except ValueError:  # another drive on Windows
        return str(Path(path).resolve())


def _skeleton(capture_id, sha, work_dir, pose_source, imu_status, K_convention, src_K, src_size, dist_model, coeffs,
              pin_K, pin_size):
    return {"schema": SCHEMA, "capture": {"id": capture_id, "sha256": sha}, "work_dir": work_dir,
            "pose_source": pose_source, "pose_leakage": POSE_LEAKAGE, "imu_status": imu_status,
            "camera": {"K_convention": K_convention,
                       "source": {"K": np.asarray(src_K, float).tolist(), "size": [int(v) for v in src_size],
                                  "distortion": {"model": dist_model, "coeffs": [float(c) for c in coeffs]}},
                       "pinhole": {"K": np.asarray(pin_K, float).tolist(), "size": [int(v) for v in pin_size]}},
            "mask": {"threshold": 127, "channel": "gray"}, "usable_mask_status": list(DEFAULT_USABLE),
            "scale": {"units": "sfm_world_units", "metric": False, "metres_per_unit": None, "reference": None},
            "frames": []}


# ------------------------------------------------------------------------------------------- NeRF transforms.json
def from_nerf(transforms, out, work_dir="work", pose_source="dataset", capture_id=None, hash_images=True):
    """NeRF/instant-ngp `transforms.json` (OpenGL camera-to-world, fl_x/fl_y/cx/cy/w/h) -> fid_capture_v1.

    OpenGL c2w (x right, y up, z backward) becomes OpenCV world->camera: c2w[:, 1:3] *= -1, then inverted. NeRF
    principal points use the corner-origin convention (cx = w/2 for a centred camera). Masks come from each frame's
    `mask_file_path` (or `mask_path`); without one the frame is unusable for the fidelity lane.
    """
    transforms, out = Path(transforms).resolve(), Path(out)
    d = json.loads(transforms.read_text(encoding="utf-8-sig"))
    root = transforms.parent
    base = out.resolve().parent

    def intr(src):
        w, h = int(src["w"]), int(src["h"])
        fx = float(src.get("fl_x") or (0.5 * w / math.tan(0.5 * float(src["camera_angle_x"]))))
        fy = float(src.get("fl_y") or fx)
        cx, cy = float(src.get("cx", w / 2)), float(src.get("cy", h / 2))
        dist = [float(src.get(k, 0.0)) for k in ("k1", "k2", "p1", "p2")]
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]), (w, h), dist

    K, size, dist = intr(d)
    model = "opencv" if any(abs(c) > 0 for c in dist) else "none"
    m = _skeleton(capture_id or root.name, sha256_file(transforms), work_dir, pose_source, "not_applicable", "corner",
                  K, size, model, dist if model == "opencv" else [], K, size)
    m["capture"]["description"] = f"NeRF transforms.json dataset ({transforms.name}); poses supplied by the dataset"
    for k, f in enumerate(d["frames"]):
        if any(key in f for key in ("fl_x", "w", "k1")):
            Kf, sf, df = intr({**d, **f})
            if not (np.allclose(Kf, K) and sf == size and np.allclose(df, dist)):
                raise ManifestError(f"frame {k}: per-frame intrinsics differ; only one shared camera is supported")
        img = root / f["file_path"]
        if not img.suffix:
            for ext in (".png", ".jpg", ".jpeg"):
                if img.with_suffix(ext).is_file():
                    img = img.with_suffix(ext)
                    break
        mp = f.get("mask_file_path") or f.get("mask_path")
        c2w = np.asarray(f["transform_matrix"], np.float64)
        c2w = c2w @ np.diag([1.0, -1.0, -1.0, 1.0])
        w2c = np.linalg.inv(c2w)
        row = {"index": k, "image": _rel(img, base), "mask": _rel(root / mp, base) if mp else None,
               "mask_status": "ok" if mp else "missing", "registered": True, "extrinsic": w2c.tolist()}
        if hash_images:
            row["image_sha256"] = sha256_file(img)
            if mp:
                row["mask_sha256"] = sha256_file(root / mp)
        m["frames"].append(row)
    return write(out, m)


# ------------------------------------------------------------------------------------------- bootstrap descriptive
def read_colmap_cameras(path):
    """cameras.bin -> list of (camera_id, model_id, width, height, params)."""
    nparams = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12}
    out = []
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            cid, model = struct.unpack("<ii", f.read(8))
            w, h = struct.unpack("<QQ", f.read(16))
            k = nparams[model]
            out.append((cid, model, int(w), int(h), list(struct.unpack(f"<{k}d", f.read(8 * k)))))
    return out


def _find_stage(job, name, predicate):
    hits = []
    for p in sorted((job / name).glob("*")):
        f = p / ("capture.json" if name == "ingest" else "masks.json")
        if f.is_file():
            try:
                if predicate(json.loads(f.read_text(encoding="utf-8-sig"))):
                    hits.append(f)
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
    return hits


def from_descriptive(descriptive, out, work_dir="work", prefer_native=True):
    """Main-pipeline adapter: orbit_bootstrap's descriptive.json (+ its COLMAP fit model, ingest and mask stages).

    With `prefer_native` the native-resolution frames (job/ingest/<key>/frames) and native masks
    (job/generic_masks/<key>/frames) are used with the SIMPLE_RADIAL camera from the fit model's cameras.bin; otherwise
    the 336-px rectified images/masks that descriptive.json lists are used with its (already undistorted) intrinsic.
    Only the frames descriptive.json accepted are registered; poses come from one all-frame CPU SfM (pose leakage).
    """
    descriptive, out = Path(descriptive).resolve(), Path(out)
    d = json.loads(descriptive.read_text(encoding="utf-8-sig"))
    base = out.resolve().parent
    rows = {int(r["encoded_index"]): r for r in d["frames"]}
    imu = "synchronized" if d.get("imu_available") else "video_only"
    gp = d.get("ground_plane") or {}
    native = None
    if prefer_native:
        job = descriptive.parents[2] if len(descriptive.parents) > 2 else descriptive.parent
        caps = _find_stage(job, "ingest", lambda c: c.get("capture_sha256") == d["capture_sha256"])
        masks = _find_stage(job, "generic_masks",
                            lambda m: (m.get("spec") or {}).get("capture_sha256") == d["capture_sha256"])
        cams = Path(d.get("fit_model") or "") / "cameras.bin"
        if caps and masks and cams.is_file():
            native = (caps[-1], masks[-1], read_colmap_cameras(cams))
    if native:
        cap_path, mask_path, cameras = native
        if len(cameras) != 1 or cameras[0][1] != 2:
            raise ManifestError(f"{cap_path}: expected one SIMPLE_RADIAL camera in the fit model")
        _, _, cw, ch, (f, cx, cy, k) = cameras[0]
        K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
        cap = json.loads(cap_path.read_text(encoding="utf-8-sig"))
        mk = json.loads(mask_path.read_text(encoding="utf-8-sig"))
        m = _skeleton(f"capture-{d['capture_sha256'][:12]}", d["capture_sha256"], work_dir, "colmap_sfm_all_frames",
                      imu, "corner", K, (cw, ch), "opencv", [k, 0.0, 0.0, 0.0], K, (cw, ch))
        mrows = {int(r["encoded_index"]): r for r in mk["rows"]}
        for fr in cap["frames"]:
            i = int(fr["index"])
            mr = mrows.get(i) or {}
            row = rows.get(i)
            mask = mr.get("mask")
            m["frames"].append({
                "index": i, "image": _rel(cap_path.parent / "frames" / fr["file"], base),
                "mask": _rel(mask_path.parent / mask, base) if mask else None,
                "mask_status": mr.get("status", "missing") if mask else "missing",
                "registered": row is not None, "extrinsic": row["extrinsic"] if row else None,
                "image_sha256": fr.get("sha256"), "mask_sha256": mr.get("mask_sha256")})
        m["capture"]["description"] = "orbit_bootstrap generic lane, native frames and masks"
    else:
        K = np.asarray(next(iter(rows.values()))["intrinsic"], np.float64)
        size = (int(d["width"]), int(d["height"]))
        m = _skeleton(f"capture-{d['capture_sha256'][:12]}", d["capture_sha256"], work_dir, "colmap_sfm_all_frames",
                      imu, "corner", K, size, "none", [], K, size)
        for i, r in sorted(rows.items()):
            m["frames"].append({"index": i, "image": _rel(Path(r["image"]), base), "mask": _rel(Path(r["mask"]), base),
                                "mask_status": "ok", "registered": True, "extrinsic": r["extrinsic"]})
        m["capture"]["description"] = "orbit_bootstrap generic lane, 336-px rectified frames"
    if gp.get("plane_normal") is not None:
        n = np.asarray(gp["plane_normal"], np.float64)
        s = np.linalg.norm(n)
        m["ground_plane"] = {"normal": (n / s).tolist(), "distance": float(gp["plane_distance"]) / s,
                             "source": "orbit_bootstrap SfM background landmarks (not gravity-calibrated)"}
        m["up_hint"] = (n / s).tolist()
    m["scale"]["units"] = d.get("uncertainty_units", "sfm_world_units")
    return write(out, m)


def rebase(manifest, out, work_dir="work"):
    """Copy an existing fid_capture_v1 manifest to `out` with every path re-expressed relative to its new location and a
    fresh work_dir (the source manifest's own work_dir, folds and freeze are never touched)."""
    src = load(manifest, check_sizes=False)
    data = json.loads(src.path.read_text(encoding="utf-8-sig"))
    base = Path(out).resolve().parent
    for f in data["frames"]:
        f["image"] = _rel(resolve(src.base, f["image"]), base)
        if f.get("mask") not in (None, ""):
            f["mask"] = _rel(resolve(src.base, f["mask"]), base)
    if data.get("baselines"):
        data["baselines"] = {k: _rel(resolve(src.base, v), base) for k, v in data["baselines"].items()}
    data["work_dir"] = work_dir
    return write(out, data, check_sizes=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate")
    v.add_argument("manifest")
    v.add_argument("--no-sizes", action="store_true")
    n = sub.add_parser("from-nerf")
    n.add_argument("--transforms", required=True)
    n.add_argument("--out", required=True)
    n.add_argument("--work-dir", default="work")
    n.add_argument("--pose-source", default="dataset")
    n.add_argument("--id", default=None)
    dd = sub.add_parser("from-descriptive")
    dd.add_argument("--descriptive", required=True)
    dd.add_argument("--out", required=True)
    dd.add_argument("--work-dir", default="work")
    dd.add_argument("--small", action="store_true", help="use the 336-px rectified frames even if native ones exist")
    rb = sub.add_parser("rebase", help="copy a manifest elsewhere with relative paths and a fresh work_dir")
    rb.add_argument("--manifest", required=True)
    rb.add_argument("--out", required=True)
    rb.add_argument("--work-dir", default="work")
    a = ap.parse_args(argv)
    if a.cmd == "validate":
        c = load(a.manifest, check_sizes=not a.no_sizes)
        print(json.dumps({"capture": c.capture_id, "frames": len(c.frames), "usable": len(c.usable()),
                          "pinhole": c.pinhole_size, "work_dir": str(c.work_dir), "sha256": c.sha256}))
    elif a.cmd == "from-nerf":
        print(from_nerf(a.transforms, a.out, a.work_dir, a.pose_source, a.id))
    elif a.cmd == "rebase":
        print(rebase(a.manifest, a.out, a.work_dir))
    else:
        print(from_descriptive(a.descriptive, a.out, a.work_dir, prefer_native=not a.small))


if __name__ == "__main__":
    sys.exit(main())
