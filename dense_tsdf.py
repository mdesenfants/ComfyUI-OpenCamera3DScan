"""DA3-SMALL depth + Open3D TSDF fusion: a permissively licensed dense backend.

Depth Anything 3 (DA3-SMALL; Apache-2.0 code and weights) predicts per-view depth, confidence, intrinsics and
world-to-camera extrinsics in one shared frame. ``check_consistency`` verifies those predictions agree with each
other across views before anything is fused, and Open3D (MIT) integrates them into a truncated signed distance
volume from which a triangle mesh is extracted.

Two solver modes:
  * ``da3_tsdf`` - DA3 estimates depth *and* cameras. Depth is relative (``"da3_relative"``), never metric. The gate
    only proves DA3 agrees with itself; a self-consistent but wrong camera solution can pass it. Experimental: see
    docs/DENSE_BACKENDS.md for the measured failures.
  * ``da3_tsdf_posed`` - known cameras (COLMAP text model or ``transforms.json``, e.g. from SfM, AR tracking or
    calibration) condition DA3; depth comes back in those cameras' units and fusion uses those cameras. DA3's
    per-view depth scale still drifts, so by default each view's depth is re-scaled to SIFT points triangulated with
    the known cameras (``anchor_depth_scale``) before the gate; views that cannot be anchored fail the gate.

Conventions (``CONVENTIONS``; checked, never assumed silently):
  * extrinsics are 4x4 world-to-camera matrices with OpenCV camera axes (x right, y down, z forward);
  * intrinsics are in pixels at the depth-map resolution; integer pixel coordinates (u, v) address pixel centres;
  * depth is z-depth along the optical axis in DA3's arbitrary shared unit (``"da3_relative"``) or, in posed mode,
    in the known cameras' unit (``"known_camera_units"``).

Python API: ``build_da3_depth_command``, ``build_da3_posed_command``, ``load_da3_prediction``, ``check_consistency``,
``triangulated_depth_scales``, ``anchor_depth_scale``, ``fuse_tsdf``, ``load_known_cameras`` and ``run_da3_tsdf``.
CLI: ``python dense_tsdf.py --images DIR --out DIR [--masks DIR] [--cameras PATH] ...`` (``--help``).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

_PKG_DIR = Path(__file__).resolve().parent
if str(_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_PKG_DIR))

BACKEND = "da3_small_open3d_tsdf"
SOLVER_MODE = "da3_tsdf"
SOLVER_MODE_POSED = "da3_tsdf_posed"
DEPTH_UNITS = "da3_relative"
KNOWN_CAMERA_UNITS = "known_camera_units"
LICENCES = {
    "depth_anything_3_code": "Apache-2.0 (ByteDance-Seed/Depth-Anything-3 LICENSE)",
    "da3_small_weights": "Apache-2.0 (huggingface.co/depth-anything/DA3-SMALL model card)",
    "open3d": "MIT",
    "dense_tsdf.py": "MIT (this project)",
}
CONVENTIONS = {
    "extrinsics": "world_to_camera 4x4",
    "camera_axes": "opencv: x right, y down, z forward",
    "intrinsics": "pixels at depth-map resolution; integer (u, v) is a pixel centre",
    "depth": "z-depth along the optical axis",
    "depth_units": DEPTH_UNITS,
    "metric_scale": False,
}
LIMITATIONS = (
    "da3_tsdf: relative scale only - mesh units are DA3's arbitrary shared unit, never metres. da3_tsdf_posed "
    "inherits the units (and any error) of the supplied cameras.",
    "Surfaces are fused at the DA3 depth-map resolution (process_res on the long side); finer detail is lost.",
    "Only observed surfaces are reconstructed: no hole filling unless a Poisson closure is requested and labelled.",
    "DA3 processes all views in one forward pass; VRAM grows with view count and process_res.",
    "Textureless, reflective, transparent or moving content degrades DA3 depth and poses; the consistency gate "
    "rejects inputs whose views disagree but cannot detect errors that are consistent across all views.",
    "da3_tsdf (no known cameras): the gate only checks DA3 against itself. A self-consistent but wrong camera "
    "solution (e.g. wrong focal length, or a near-symmetric object) can pass it, so the geometry is unverified; in "
    "evaluation DA3's own cameras were wrong on every test scene. View dropping therefore requires known cameras.",
    "da3_tsdf_posed: even with known cameras DA3's depth scale varies smoothly from view to view (up to about +-15% "
    "measured on a real scene), which the neighbour-agreement gate cannot see. Triangulation anchoring corrects it "
    "but needs textured overlap between nearby views; residual per-pixel depth error (a few percent of depth) remains.",
)
UNVERIFIED_CAMERAS_WARNING = ("Cameras were estimated by DA3 and are not verified against any external reference; the "
                              "consistency gate cannot detect a self-consistent but wrong camera solution. Supply known "
                              "cameras (da3_tsdf_posed) for verified geometry.")
REF_VIEW_STRATEGIES = ("empty", "first", "middle", "saddle_balanced", "saddle_sim_range")
SCALE_ANCHORS = ("auto", "none", "triangulated")
INPUT_SUFFIXES = (".png", ".jpg", ".jpeg")
CONVERTIBLE_SUFFIXES = (".webp", ".bmp", ".tif", ".tiff")
EXPORT_CANDIDATES = ("exports/npz/results.npz", "exports/mini_npz/results.npz")
FRAMES_FILE = "opencamera_frames.json"
MANIFEST_NAME = "dense_tsdf_manifest.json"


class ConsistencyError(RuntimeError):
    """DA3 views disagree; fusing them would produce a misleading mesh. ``report`` holds the evidence."""

    def __init__(self, report: dict, manifest: str | None = None):
        self.report = report
        self.manifest = manifest
        reasons = "; ".join(report.get("reasons", [])[:8]) or "unspecified"
        super().__init__(f"DA3 multi-view consistency check failed: {reasons}")


# ----------------------------------------------------------------------------------------------- DA3 command / I/O
def build_da3_depth_command(
    executable: str | os.PathLike,
    input_dir: str | os.PathLike,
    export_dir: str | os.PathLike,
    model_dir: str | os.PathLike,
    process_res: int = 504,
    ref_view_strategy: str = "saddle_balanced",
) -> list[str]:
    """DA3 CLI call that writes ``exports/npz/results.npz`` (depth, conf, intrinsics, w2c extrinsics, images)."""
    if not str(executable).strip():
        raise ValueError("DA3 executable must not be blank")
    if not str(model_dir).strip():
        raise ValueError("DA3 model_dir must not be blank")
    if not 336 <= int(process_res) <= 1024:
        raise ValueError(f"DA3 process_res must be 336..1024, received {process_res}")
    if ref_view_strategy not in REF_VIEW_STRATEGIES:
        raise ValueError(f"DA3 ref_view_strategy must be one of {REF_VIEW_STRATEGIES}, received {ref_view_strategy}")
    return [
        str(executable),
        "auto",
        str(input_dir),
        "--model-dir",
        str(model_dir),
        "--export-format",
        "npz",
        "--export-dir",
        str(export_dir),
        "--device",
        "cuda",
        "--process-res",
        str(int(process_res)),
        "--process-res-method",
        "upper_bound_resize",
        "--ref-view-strategy",
        ref_view_strategy,
        "--auto-cleanup",
    ]


def build_da3_posed_command(
    executable: str | os.PathLike,
    colmap_dir: str | os.PathLike,
    export_dir: str | os.PathLike,
    model_dir: str | os.PathLike,
    process_res: int = 504,
    ref_view_strategy: str = "saddle_balanced",
) -> list[str]:
    """Pose-conditioned DA3 CLI call: ``colmap_dir`` holds ``images/`` and a PINHOLE text model in ``sparse/``.

    ``da3 auto`` detects the COLMAP layout, conditions the network on the known cameras, rescales depth to the input
    camera units and exports the input world-to-camera extrinsics and intrinsics. (The dedicated ``da3 colmap``
    subcommand passes an undefined ``reference_view_strategy`` name in the DA3 revision tested, so it is avoided.)
    """
    command = build_da3_depth_command(executable, colmap_dir, export_dir, model_dir, process_res, ref_view_strategy)
    command.insert(-1, "--align-to-input-ext-scale")
    return command


def find_da3_export(export_dir: str | os.PathLike) -> Path:
    path = Path(export_dir)
    if path.is_file() and path.suffix == ".npz":
        return path
    for relative in EXPORT_CANDIDATES:
        candidate = path / relative
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No DA3 npz export ({EXPORT_CANDIDATES[0]}) under {path}")


def as_w2c44(extrinsics: np.ndarray, n_views: int | None = None) -> np.ndarray:
    ext = np.asarray(extrinsics, dtype=np.float64)
    if ext.ndim != 3 or ext.shape[1:] not in {(3, 4), (4, 4)}:
        raise ValueError(f"Extrinsics must have shape (N,3,4) or (N,4,4), received {ext.shape}")
    if n_views is not None and len(ext) != n_views:
        raise ValueError(f"{len(ext)} extrinsics for {n_views} depth maps")
    out = np.tile(np.eye(4), (len(ext), 1, 1))
    out[:, :3, :] = ext[:, :3, :]
    return out


def load_da3_prediction(export_dir: str | os.PathLike) -> dict[str, Any]:
    """Load a DA3 npz export into explicit arrays plus convention fields (see ``CONVENTIONS``)."""
    path = find_da3_export(export_dir)
    with np.load(path) as archive:
        data = {key: archive[key] for key in archive.files}
    missing = [key for key in ("depth", "intrinsics", "extrinsics") if key not in data]
    if missing:
        raise ValueError(f"DA3 export {path} lacks {missing}; run DA3 with --export-format npz")
    depth = np.asarray(data["depth"], dtype=np.float32)
    if depth.ndim != 3 or depth.shape[0] < 1:
        raise ValueError(f"DA3 depth must have shape (N,H,W), received {depth.shape}")
    n, height, width = depth.shape
    intrinsics = np.asarray(data["intrinsics"], dtype=np.float64)
    if intrinsics.shape != (n, 3, 3):
        raise ValueError(f"DA3 intrinsics must have shape ({n},3,3), received {intrinsics.shape}")
    conf = data.get("conf")
    if conf is not None:
        conf = np.asarray(conf, dtype=np.float32)
        if conf.shape != depth.shape:
            raise ValueError(f"DA3 confidence shape {conf.shape} differs from depth {depth.shape}")
    images = data.get("image")
    if images is not None and (images.shape[:3] != depth.shape or images.ndim != 4):
        images = None
    root = path.parents[2] if path.parent.name in {"npz", "mini_npz"} else path.parent
    frames = None
    if (root / FRAMES_FILE).is_file():
        frames = json.loads((root / FRAMES_FILE).read_text(encoding="utf-8"))
    return {
        "depth": depth,
        "conf": conf,
        "K": intrinsics,
        "w2c": as_w2c44(data["extrinsics"], n),
        "images": None if images is None else np.asarray(images, dtype=np.uint8),
        "n_views": n,
        "height": height,
        "width": width,
        "image_size": (width, height),
        "conventions": dict(CONVENTIONS),
        "units": DEPTH_UNITS,
        "source": str(path),
        "frames": frames,
    }


# ------------------------------------------------------------------------------------------------- geometry helpers
def backproject(depth: np.ndarray, u: np.ndarray, v: np.ndarray, K: np.ndarray, w2c: np.ndarray) -> np.ndarray:
    """World points for pixels (u, v) with z-depth ``depth`` (OpenCV camera, w2c extrinsic)."""
    rays = np.linalg.inv(K) @ np.stack([u, v, np.ones_like(u)], 0).astype(np.float64)
    cam = rays * np.asarray(depth, dtype=np.float64)[None]
    rotation, translation = w2c[:3, :3], w2c[:3, 3:4]
    return (rotation.T @ (cam - translation)).T


def project(points: np.ndarray, K: np.ndarray, w2c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cam = w2c[:3, :3] @ np.asarray(points, dtype=np.float64).T + w2c[:3, 3:4]
    z = cam[2]
    safe = np.where(np.abs(z) > 1e-12, z, 1e-12)
    pix = K @ (cam / safe)
    return pix[0], pix[1], z


def _valid_masks(pred: dict, conf_percentile: float | None) -> tuple[np.ndarray, list[float | None] | None]:
    """Finite, positive, in-mask depth whose DA3 confidence clears the view's own ``conf_percentile``.

    The percentile is taken per view: DA3 confidence is not comparable across views (it decays with a view's
    position in the batch), so one global cut can discard whole views whose depth is as accurate as the rest.
    """
    depth = pred["depth"]
    valid = np.isfinite(depth) & (depth > 0)
    if pred.get("mask") is not None:
        valid &= np.asarray(pred["mask"], dtype=bool)
    conf = pred.get("conf")
    if conf is None or conf_percentile is None or conf_percentile <= 0 or not valid.any():
        return valid, None
    floor = float(conf[valid].min())
    if float(conf[valid].max()) <= floor:
        return valid, None
    thresholds: list[float | None] = []
    for k in range(len(depth)):
        values = conf[k][valid[k]]
        if values.size == 0 or float(values.max()) <= floor:
            valid[k] = False
            thresholds.append(None)
            continue
        threshold = float(np.percentile(values, conf_percentile))
        # DA3 assigns its unreliable pixels a constant floor confidence; when that floor reaches the percentile,
        # ">=" would keep every floor pixel, so they are excluded explicitly.
        valid[k] &= (conf[k] > threshold) if threshold <= floor else (conf[k] >= threshold)
        thresholds.append(threshold)
    return valid, thresholds


def _view_label(pred: dict, index: int) -> str:
    frames = pred.get("frames") or []
    if index < len(frames) and isinstance(frames[index], dict) and frames[index].get("source"):
        return f"view {index} ({frames[index]['source']})"
    return f"view {index}"


def _check_pose(w2c: np.ndarray, tol: float) -> list[str]:
    problems = []
    if not np.all(np.isfinite(w2c)):
        return ["non-finite extrinsic"]
    rotation = w2c[:3, :3]
    if np.abs(rotation.T @ rotation - np.eye(3)).max() > tol:
        problems.append("rotation is not orthonormal")
    if abs(np.linalg.det(rotation) - 1.0) > tol:
        problems.append(f"rotation determinant {np.linalg.det(rotation):.4f} != 1")
    if np.abs(w2c[3] - np.array([0, 0, 0, 1.0])).max() > 1e-6:
        problems.append("bottom row is not [0,0,0,1]")
    return problems


def _check_intrinsics(K: np.ndarray, width: int, height: int, max_pp_offset: float,
                      fov_range: tuple[float, float], max_aspect: float) -> tuple[list[str], dict]:
    problems = []
    fx, fy, cx, cy, skew = K[0, 0], K[1, 1], K[0, 2], K[1, 2], K[0, 1]
    info = {"fx": float(fx), "fy": float(fy), "cx": float(cx), "cy": float(cy)}
    if not np.all(np.isfinite(K)):
        return ["non-finite intrinsics"], info
    if np.abs(K[2] - np.array([0, 0, 1.0])).max() > 1e-6 or abs(K[1, 0]) > 1e-6:
        problems.append("intrinsics are not upper-triangular with K[2]=[0,0,1]")
    if fx <= 1 or fy <= 1:
        problems.append(f"focal length fx={fx:.4g}, fy={fy:.4g} is not in pixels")
        return problems, info
    if abs(skew) > 1e-3 * fx:
        problems.append(f"non-zero skew {skew:.4g}")
    if max(fx / fy, fy / fx) > max_aspect:
        problems.append(f"pixel aspect fx/fy={fx / fy:.3f} is implausible")
    offset_x, offset_y = cx / width - 0.5, cy / height - 0.5
    info.update(pp_offset_x=float(offset_x), pp_offset_y=float(offset_y))
    if abs(offset_x) > max_pp_offset or abs(offset_y) > max_pp_offset:
        problems.append(
            f"principal point ({cx:.1f},{cy:.1f}) is far from the centre of the {width}x{height} depth map; "
            "intrinsics may be for another resolution or use another convention"
        )
    fov = float(np.degrees(2 * np.arctan(width / (2 * fx))))
    info["hfov_deg"] = fov
    if not fov_range[0] <= fov <= fov_range[1]:
        problems.append(f"horizontal field of view {fov:.1f} deg outside {fov_range}")
    return problems, info


def _pair_stats(i: int, j: int, samples: list, pred: dict, valid: np.ndarray, rel_tol: float) -> dict | None:
    points, _ = samples[i]
    if points is None:
        return None
    height, width = valid.shape[1:]
    u, v, z = project(points, pred["K"][j], pred["w2c"][j])
    ui, vi = np.rint(u).astype(np.int64), np.rint(v).astype(np.int64)
    inside = (z > 0) & (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)
    ui, vi = np.clip(ui, 0, width - 1), np.clip(vi, 0, height - 1)
    target = pred["depth"][j][vi, ui].astype(np.float64)
    usable = inside & valid[j][vi, ui]
    if usable.sum() < 30:
        return None
    rel = (z[usable] - target[usable]) / target[usable]
    abs_rel = np.abs(rel)
    return {
        "src": i,
        "dst": j,
        "n": int(usable.sum()),
        "median_abs_rel": float(np.median(abs_rel)),
        "p90_abs_rel": float(np.percentile(abs_rel, 90)),
        "inlier_ratio": float(np.mean(abs_rel < rel_tol)),
        "log_ratio": float(np.median(np.log(target[usable] / z[usable]))),
    }


def check_consistency(
    pred: dict,
    *,
    conf_percentile: float | None = 40.0,
    neighbours: int = 3,
    samples_per_view: int = 4000,
    rel_tol: float = 0.05,
    max_median_rel_err: float = 0.05,
    min_inlier_ratio: float = 0.5,
    min_view_inlier_ratio: float = 0.3,
    view_outlier_factor: float = 3.0,
    max_scale_deviation: float = 0.10,
    min_overlap: float = 0.10,
    max_pp_offset: float = 0.15,
    fov_range: tuple[float, float] = (10.0, 150.0),
    max_aspect: float = 1.1,
    orthonormal_tol: float = 1e-3,
    seed: int = 0,
) -> dict:
    """Multi-view agreement of DA3 depth, intrinsics and poses; ``passed`` is False with ``reasons`` otherwise.

    For each view, confident pixels are back-projected and warped into its best-overlapping neighbours; the warped
    z is compared with the neighbour's own depth (relative error, inlier ratio), and the per-view depth scale relative
    to its neighbours is the geometric mean of the two warp directions. Units are ``da3_relative``.
    """
    depth = np.asarray(pred["depth"])
    n, height, width = depth.shape
    K, w2c = np.asarray(pred["K"], dtype=np.float64), np.asarray(pred["w2c"], dtype=np.float64)
    thresholds = {
        "conf_percentile": conf_percentile, "neighbours": neighbours, "samples_per_view": samples_per_view,
        "rel_tol": rel_tol, "max_median_rel_err": max_median_rel_err, "min_inlier_ratio": min_inlier_ratio,
        "min_view_inlier_ratio": min_view_inlier_ratio, "view_outlier_factor": view_outlier_factor,
        "max_scale_deviation": max_scale_deviation,
        "min_overlap": min_overlap, "max_pp_offset": max_pp_offset, "fov_range": list(fov_range),
        "max_aspect": max_aspect, "orthonormal_tol": orthonormal_tol,
    }
    reasons: list[str] = []
    report: dict[str, Any] = {
        "units": pred.get("units", DEPTH_UNITS), "metric_scale": False, "conventions": dict(CONVENTIONS),
        "n_views": n, "depth_size": [width, height], "thresholds": thresholds,
    }
    view_failures: dict[int, list[str]] = {}

    def flag(index: int, message: str) -> None:
        reasons.append(message)
        view_failures.setdefault(index, []).append(message)

    if K.shape != (n, 3, 3) or w2c.shape != (n, 4, 4):
        report.update(passed=False, reasons=[f"camera arrays K{K.shape}/w2c{w2c.shape} do not match {n} views"])
        return report
    if n < 2:
        report.update(passed=False, reasons=["at least two views are required"])
        return report

    pose_problems = {i: p for i in range(n) if (p := _check_pose(w2c[i], orthonormal_tol))}
    for i, problems in pose_problems.items():
        reasons.append(f"{_view_label(pred, i)} pose: {', '.join(problems)}")
    intrinsics = []
    for i in range(n):
        problems, info = _check_intrinsics(K[i], width, height, max_pp_offset, fov_range, max_aspect)
        intrinsics.append(info)
        if problems:
            reasons.append(f"{_view_label(pred, i)} intrinsics: {'; '.join(problems)}")
    report["intrinsics"] = {
        "fx_median": float(np.median([x["fx"] for x in intrinsics])),
        "fx_spread": float(np.ptp([x["fx"] for x in intrinsics]) / max(np.median([x["fx"] for x in intrinsics]), 1e-9)),
        "hfov_deg_median": float(np.median([x.get("hfov_deg", np.nan) for x in intrinsics])),
    }
    report["poses_ok"] = not pose_problems
    if pose_problems or any(not np.all(np.isfinite(k)) or k[0, 0] <= 1 for k in K):
        report.update(passed=False, reasons=reasons)
        return report

    raw_valid = np.isfinite(depth) & (depth > 0)
    valid, conf_threshold = _valid_masks(pred, conf_percentile)
    report["conf_threshold"] = conf_threshold
    report["valid_depth_fraction"] = [float(x) for x in raw_valid.reshape(n, -1).mean(1)]
    report["confident_fraction"] = [float(x) for x in valid.reshape(n, -1).mean(1)]
    rng = np.random.default_rng(seed)
    samples = []
    for i in range(n):
        flat = np.flatnonzero(valid[i].ravel())
        if len(flat) < 50:
            flag(i, f"{_view_label(pred, i)} has only {len(flat)} confident depth pixels")
            samples.append((None, None))
            continue
        pick = rng.choice(flat, size=min(samples_per_view, len(flat)), replace=False)
        v, u = np.divmod(pick, width)
        samples.append((backproject(depth[i].ravel()[pick], u.astype(np.float64), v.astype(np.float64), K[i], w2c[i]),
                        pick))

    centres = np.stack([-m[:3, :3].T @ m[:3, 3] for m in w2c])
    overlap = np.zeros((n, n))
    view_angle = np.full((n, n), 180.0)
    for i in range(n):
        if samples[i][0] is None:
            continue
        points = samples[i][0]
        ray_i = points - centres[i]
        ray_i /= np.linalg.norm(ray_i, axis=1, keepdims=True) + 1e-12
        for j in range(n):
            if i != j:
                u, v, z = project(points, K[j], w2c[j])
                inside = (z > 0) & (u >= -0.5) & (u <= width - 0.5) & (v >= -0.5) & (v <= height - 0.5)
                overlap[i, j] = float(np.mean(inside))
                if inside.any():
                    ray_j = points[inside] - centres[j]
                    ray_j /= np.linalg.norm(ray_j, axis=1, keepdims=True) + 1e-12
                    cosine = np.clip((ray_i[inside] * ray_j).sum(1), -1.0, 1.0)
                    view_angle[i, j] = float(np.degrees(np.median(np.arccos(cosine))))
    symmetric = np.minimum(overlap, overlap.T)
    angle = np.maximum(view_angle, view_angle.T)
    # Neighbours share the frustum AND look at the shared points from similar directions, so that self-occlusion
    # (e.g. the far side of an object seen from the opposite camera) is not mistaken for a depth disagreement.
    pairs = set()
    for i in range(n):
        candidates = [j for j in range(n) if j != i and symmetric[i, j] >= min_overlap]
        order = sorted(candidates, key=lambda j: (angle[i, j], -symmetric[i, j]))[:neighbours]
        pairs.update((min(i, int(j)), max(i, int(j))) for j in order)
    depth_scale = float(np.median(depth[valid])) if valid.any() else 1.0
    spread = float(np.linalg.norm(centres - np.median(centres, axis=0), axis=1).max())
    report["camera_spread_over_depth"] = spread / max(depth_scale, 1e-12)
    if spread < 1e-3 * depth_scale:
        reasons.append("all camera centres coincide (no parallax); depth cannot be cross-checked - are camera-to-world "
                       "matrices being passed as world-to-camera?")
    stats = {}
    for i, j in sorted(pairs):
        for a, b in ((i, j), (j, i)):
            result = _pair_stats(a, b, samples, pred, valid, rel_tol)
            if result is not None:
                result["view_angle_deg"] = float(angle[a, b])
                stats[(a, b)] = result

    global_median = float(np.median([s["median_abs_rel"] for s in stats.values()])) if stats else None
    per_view = []
    for i in range(n):
        linked = sorted({b if a == i else a for (a, b) in stats if i in (a, b)})
        inliers = [stats[k]["inlier_ratio"] for k in stats if i in k]
        errors = [stats[k]["median_abs_rel"] for k in stats if i in k]
        logs = []
        for j in linked:
            if (i, j) in stats and (j, i) in stats:
                logs.append(0.5 * (stats[(j, i)]["log_ratio"] - stats[(i, j)]["log_ratio"]))
        scale = float(np.exp(np.median(logs))) if logs else None
        entry = {
            "view": i, "neighbours": linked, "inlier_ratio": float(np.median(inliers)) if inliers else None,
            "median_abs_rel": float(np.median(errors)) if errors else None,
            "scale_vs_neighbours": scale, "max_overlap": float(symmetric[i].max()),
        }
        per_view.append(entry)
        label = _view_label(pred, i)
        if not linked:
            if i not in view_failures:
                flag(i, f"{label} has no neighbour with overlap >= {min_overlap:.2f} (disconnected or wrong pose)")
            continue
        if entry["inlier_ratio"] is not None and entry["inlier_ratio"] < min_view_inlier_ratio:
            flag(i, f"{label} agrees with its neighbours on only {entry['inlier_ratio']:.0%} of pixels "
                           f"(< {min_view_inlier_ratio:.0%}); pose or depth is inconsistent")
        view_limit = max(rel_tol, view_outlier_factor * (global_median or 0.0))
        if entry["median_abs_rel"] is not None and entry["median_abs_rel"] > view_limit:
            flag(i, f"{label} relative depth error vs its neighbours {entry['median_abs_rel']:.3f} is an outlier "
                           f"(> {view_limit:.3f} = max(rel_tol, {view_outlier_factor:g} x scene median)); "
                           "its pose or depth disagrees with the other views")
        if scale is not None and abs(scale - 1.0) > max_scale_deviation:
            flag(i, f"{label} depth scale differs from its neighbours by {scale - 1.0:+.1%} "
                           f"(> {max_scale_deviation:.0%})")
    medians = [s["median_abs_rel"] for s in stats.values()]
    p90s = [s["p90_abs_rel"] for s in stats.values()]
    inlier_all = [s["inlier_ratio"] for s in stats.values()]
    report["pairs"] = {
        "count": len(stats),
        "median_abs_rel": float(np.median(medians)) if medians else None,
        "p90_abs_rel": float(np.median(p90s)) if p90s else None,
        "inlier_ratio": float(np.median(inlier_all)) if inlier_all else None,
        "worst_median_abs_rel": float(np.max(medians)) if medians else None,
        "detail": [stats[k] for k in sorted(stats)],
    }
    if not stats:
        reasons.append("no overlapping view pairs could be compared")
    else:
        if report["pairs"]["median_abs_rel"] > max_median_rel_err:
            reasons.append(f"median multi-view relative depth error {report['pairs']['median_abs_rel']:.3f} "
                           f"> {max_median_rel_err}")
        if report["pairs"]["inlier_ratio"] < min_inlier_ratio:
            reasons.append(f"median multi-view inlier ratio {report['pairs']['inlier_ratio']:.2f} < {min_inlier_ratio}")
    scales = [x["scale_vs_neighbours"] for x in per_view if x["scale_vs_neighbours"] is not None]
    report["scale_vs_neighbours"] = {
        "min": float(min(scales)) if scales else None, "max": float(max(scales)) if scales else None,
    }
    report["per_view"] = per_view
    report["failed_views"] = sorted(view_failures)
    report["view_reasons"] = {str(i): messages for i, messages in sorted(view_failures.items())}
    flagged = {m for messages in view_failures.values() for m in messages}
    report["global_reasons"] = [r for r in reasons if r not in flagged]
    report["passed"] = not reasons
    report["reasons"] = reasons
    return report


def subset_prediction(pred: dict, keep) -> dict:
    """The prediction restricted to view indices ``keep`` (arrays, frames and masks)."""
    keep = [int(k) for k in keep]
    out = dict(pred)
    for key in ("depth", "conf", "K", "w2c", "images", "mask"):
        if pred.get(key) is not None:
            out[key] = np.asarray(pred[key])[keep]
    if pred.get("frames"):
        out["frames"] = [pred["frames"][k] for k in keep]
    out["n_views"] = len(keep)
    return out


# ------------------------------------------------------------------------------------ depth-scale anchoring (posed)
def _gray_for_features(item, long_side: int) -> np.ndarray:
    import cv2

    image = cv2.imread(str(item), cv2.IMREAD_UNCHANGED) if isinstance(item, (str, os.PathLike)) else np.asarray(item)
    if image is None:
        raise ValueError(f"Unreadable image {item}")
    if image.ndim == 3:
        image = cv2.cvtColor(image[..., :3], cv2.COLOR_BGR2GRAY)
    if image.dtype != np.uint8:
        image = cv2.convertScaleAbs(image, alpha=255.0 / max(float(image.max()), 1e-9))
    factor = long_side / max(image.shape[:2])
    if factor < 1.0:
        image = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    return image


def triangulated_depth_scales(
    pred: dict,
    images,
    *,
    long_side: int = 1600,
    neighbours: int = 3,
    max_features: int = 8000,
    ratio_test: float = 0.75,
    max_reproj_px: float = 1.5,
    min_angle_deg: float = 2.0,
    min_points: int = 50,
) -> dict:
    """Per-view depth scale anchored to the cameras in ``pred``: SIFT matches between each view and its nearest
    cameras are triangulated with ``pred``'s K/w2c and the triangulated z is compared with DA3 depth at the same
    pixels (``scale`` = median of z_triangulated / z_da3, ``spread`` = median |ratio / scale - 1|).

    Only meaningful with EXTERNAL cameras (pose-conditioned mode): with DA3's own cameras it merely re-measures DA3's
    self-consistency. Views with fewer than ``min_points`` triangulated points get ``scale=None``. Foreground masks in
    ``pred["mask"]`` restrict the features.
    """
    import cv2

    started = time.perf_counter()
    n, height, width = pred["n_views"], pred["height"], pred["width"]
    if len(images) != n:
        raise ValueError(f"{len(images)} images for {n} views")
    K_depth, w2c = np.asarray(pred["K"], dtype=np.float64), np.asarray(pred["w2c"], dtype=np.float64)
    depth = np.asarray(pred["depth"])
    sift = cv2.SIFT_create(nfeatures=max_features)
    grays, Ks, features = [], [], []
    for k, item in enumerate(images):
        gray = _gray_for_features(item, long_side)
        h, w = gray.shape
        sx, sy = w / width, h / height
        if abs(sx - sy) > 0.01 * max(sx, sy):
            raise ValueError(f"view {k}: image {w}x{h} does not have the depth map's aspect ratio {width}x{height}")
        K = K_depth[k].copy()
        K[0] *= sx
        K[1] *= sy
        mask = None
        if pred.get("mask") is not None:
            mask = cv2.resize(np.asarray(pred["mask"][k]).astype(np.uint8) * 255, (w, h),
                              interpolation=cv2.INTER_NEAREST)
        grays.append(gray)
        Ks.append(K)
        features.append(sift.detectAndCompute(gray, mask))
    centres = np.stack([-m[:3, :3].T @ m[:3, 3] for m in w2c])
    pairs = set()
    for i in range(n):
        for j in np.argsort(np.linalg.norm(centres - centres[i], axis=1))[1:neighbours + 1]:
            pairs.add((min(i, int(j)), max(i, int(j))))
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    ratios: list[list[np.ndarray]] = [[] for _ in range(n)]
    pair_points = {}
    for i, j in sorted(pairs):
        (kp_i, desc_i), (kp_j, desc_j) = features[i], features[j]
        if desc_i is None or desc_j is None or len(kp_i) < 2 or len(kp_j) < 2:
            continue
        good = [m for m in matcher.knnMatch(desc_i, desc_j, k=2) if len(m) == 2 and m[0].distance < ratio_test * m[1].distance]
        good = [m[0] for m in good]
        if len(good) < 8:
            continue
        p_i = np.float64([kp_i[m.queryIdx].pt for m in good])
        p_j = np.float64([kp_j[m.trainIdx].pt for m in good])
        P_i, P_j = Ks[i] @ w2c[i][:3], Ks[j] @ w2c[j][:3]
        X = cv2.triangulatePoints(P_i, P_j, p_i.T, p_j.T)
        X = (X[:3] / np.where(np.abs(X[3]) > 1e-12, X[3], 1e-12)).T
        ok = np.all(np.isfinite(X), axis=1)
        z = {}
        for k, p in ((i, p_i), (j, p_j)):
            cam = w2c[k][:3, :3] @ X.T + w2c[k][:3, 3:4]
            uv = (Ks[k] @ cam)[:2] / np.where(np.abs(cam[2]) > 1e-12, cam[2], 1e-12)
            ok &= (cam[2] > 0) & (np.linalg.norm(uv.T - p, axis=1) < max_reproj_px)
            z[k] = cam[2]
        ray_i, ray_j = X - centres[i], X - centres[j]
        cosine = (ray_i * ray_j).sum(1) / (np.linalg.norm(ray_i, axis=1) * np.linalg.norm(ray_j, axis=1) + 1e-12)
        ok &= np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))) > min_angle_deg
        pair_points[f"{i}-{j}"] = int(ok.sum())
        for k, p in ((i, p_i), (j, p_j)):
            h, w = grays[k].shape
            u = np.clip(np.rint(p[ok, 0] * width / w).astype(int), 0, width - 1)
            v = np.clip(np.rint(p[ok, 1] * height / h).astype(int), 0, height - 1)
            d = depth[k][v, u]
            use = np.isfinite(d) & (d > 0)
            ratios[k].append(z[k][ok][use] / d[use])
    per_view = []
    for k in range(n):
        values = np.concatenate(ratios[k]) if ratios[k] else np.zeros(0)
        entry = {"view": k, "points": int(len(values)), "scale": None, "spread": None}
        if len(values) >= min_points:
            scale = float(np.median(values))
            entry.update(scale=scale, spread=float(np.median(np.abs(values / scale - 1.0))))
        per_view.append(entry)
    return {
        "method": "SIFT matches with nearest cameras, triangulated with the known cameras; per-view median ratio",
        "params": {"long_side": long_side, "neighbours": neighbours, "max_features": max_features,
                   "ratio_test": ratio_test, "max_reproj_px": max_reproj_px, "min_angle_deg": min_angle_deg,
                   "min_points": min_points},
        "pairs": pair_points,
        "per_view": per_view,
        "seconds": round(time.perf_counter() - started, 3),
    }


def anchor_depth_scale(pred: dict, images, *, max_spread: float = 0.05, min_anchored_fraction: float = 0.5,
                       **options) -> tuple[dict, dict]:
    """Re-scale each view's depth to the points triangulated from the known cameras (``triangulated_depth_scales``).

    Returns ``(anchored_pred, report)``. ``report["view_reasons"]`` names views that could not be anchored (too few
    points; they keep the median scale) or whose depth disagrees with the triangulated points by more than
    ``max_spread`` after scaling; ``report["global_reasons"]`` is set when fewer than ``min_anchored_fraction`` of the
    views could be anchored. Both are meant to fail the consistency gate (see ``run_da3_tsdf``).
    """
    tri = triangulated_depth_scales(pred, images, **options)
    n = pred["n_views"]
    min_points = tri["params"]["min_points"]
    scales = [v["scale"] for v in tri["per_view"] if v["scale"] is not None]
    fallback = float(np.median(scales)) if scales else 1.0
    view_reasons: dict[str, str] = {}
    global_reasons: list[str] = []
    if len(scales) < max(2, int(np.ceil(min_anchored_fraction * n))):
        global_reasons.append(f"depth-scale anchoring: only {len(scales)}/{n} views have >= {min_points} points "
                              "triangulated from the known cameras (too little textured overlap, or wrong cameras)")
    applied = []
    for entry in tri["per_view"]:
        k, label = entry["view"], _view_label(pred, entry["view"])
        if entry["scale"] is None:
            applied.append(fallback)
            view_reasons[str(k)] = (f"{label}: only {entry['points']} points triangulated from the known cameras "
                                    f"(< {min_points}); its depth scale cannot be anchored")
            continue
        applied.append(entry["scale"])
        if entry["spread"] > max_spread:
            view_reasons[str(k)] = (f"{label}: DA3 depth disagrees with points triangulated from the known cameras by "
                                    f"{entry['spread']:.1%} (median, after scaling; > {max_spread:.0%})")
    depth = np.asarray(pred["depth"])
    out = dict(pred)
    out["depth"] = (depth * np.asarray(applied, dtype=np.float64)[:, None, None]).astype(depth.dtype)
    report = {
        "mode": "triangulated", **tri, "applied_scales": applied, "fallback_scale": fallback,
        "anchored_views": len(scales), "scale_range": [float(min(scales)), float(max(scales))] if scales else None,
        "max_spread": max_spread, "min_anchored_fraction": min_anchored_fraction,
        "view_reasons": view_reasons, "global_reasons": global_reasons,
    }
    return out, report


def _add_gate_failures(report: dict, view_reasons: dict[str, str], global_reasons: list[str]) -> dict:
    """Merge extra per-view / scene-level failures (e.g. from scale anchoring) into a ``check_consistency`` report."""
    report.setdefault("reasons", [])
    report.setdefault("view_reasons", {})
    report.setdefault("global_reasons", [])
    failed = set(report.get("failed_views", []))
    for key, message in view_reasons.items():
        report["view_reasons"].setdefault(str(key), []).append(message)
        report["reasons"].append(message)
        failed.add(int(key))
    report["global_reasons"] += global_reasons
    report["reasons"] += global_reasons
    report["failed_views"] = sorted(failed)
    report["passed"] = not report["reasons"]
    return report


# -------------------------------------------------------------------------------------------------- TSDF fusion
def _resize_stack(arrays, width: int, height: int, nearest: bool) -> list[np.ndarray]:
    import cv2

    out = []
    for array in arrays:
        array = np.asarray(array)
        if array.shape[:2] != (height, width):
            array = cv2.resize(array, (width, height),
                               interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)
        out.append(array)
    return out


def estimate_scene_scale(pred: dict, valid: np.ndarray, per_view: int = 20000, seed: int = 0) -> dict:
    depth, K, w2c = pred["depth"], pred["K"], pred["w2c"]
    n, height, width = depth.shape
    rng = np.random.default_rng(seed)
    points = []
    for i in range(n):
        flat = np.flatnonzero(valid[i].ravel())
        if not len(flat):
            continue
        pick = rng.choice(flat, size=min(per_view, len(flat)), replace=False)
        v, u = np.divmod(pick, width)
        points.append(backproject(depth[i].ravel()[pick], u.astype(float), v.astype(float), K[i], w2c[i]))
    if not points:
        raise RuntimeError("No valid depth pixels to fuse")
    cloud = np.concatenate(points)
    low, high = np.percentile(cloud, 1, axis=0), np.percentile(cloud, 99, axis=0)
    return {
        "median_depth": float(np.median(depth[valid])),
        "p98_depth": float(np.percentile(depth[valid], 98)),
        "median_fx": float(np.median(K[:, 0, 0])),
        "bbox_min": low.tolist(),
        "bbox_max": high.tolist(),
        "bbox_diag": float(np.linalg.norm(high - low)),
    }


def mesh_topology(vertices: np.ndarray, triangles: np.ndarray) -> dict:
    triangles = np.asarray(triangles, dtype=np.int64)
    if not len(triangles):
        return {"vertices": int(len(vertices)), "triangles": 0, "boundary_edges": 0, "non_manifold_edges": 0,
                "watertight": False}
    edges = np.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    boundary, non_manifold = int(np.sum(counts == 1)), int(np.sum(counts > 2))
    return {
        "vertices": int(len(vertices)),
        "triangles": int(len(triangles)),
        "boundary_edges": boundary,
        "non_manifold_edges": non_manifold,
        "watertight": boundary == 0 and non_manifold == 0,
    }


def _keep_components(mesh, keep: int) -> dict:
    clusters, counts, _ = mesh.cluster_connected_triangles()
    clusters, counts = np.asarray(clusters), np.asarray(counts)
    info = {"components_before": int(len(counts)), "components_kept": int(len(counts))}
    if keep <= 0 or len(counts) <= keep:
        return info
    kept = np.argsort(-counts)[:keep]
    remove = ~np.isin(clusters, kept)
    info.update(components_kept=int(keep), removed_triangle_fraction=float(remove.mean()))
    mesh.remove_triangles_by_mask(remove)
    mesh.remove_unreferenced_vertices()
    return info


def _poisson_close(mesh, out_path: Path, depth: int = 9) -> dict:
    import open3d as o3d

    cloud = o3d.geometry.PointCloud(mesh.vertices)
    cloud.normals = mesh.vertex_normals
    if mesh.has_vertex_colors():
        cloud.colors = mesh.vertex_colors
    closed, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud, depth=depth)
    _keep_components(closed, 1)
    closed.compute_vertex_normals()
    if not o3d.io.write_triangle_mesh(str(out_path), closed):
        raise RuntimeError(f"Failed to write {out_path}")
    return {
        "path": str(out_path),
        "method": f"Open3D screened Poisson (depth {depth}) on TSDF vertices, largest component",
        "hallucinated_surface": True,
        "label": "CLOSED BY POISSON: unobserved regions are invented; do not use for measurement",
        **mesh_topology(np.asarray(closed.vertices), np.asarray(closed.triangles)),
    }


def fuse_tsdf(
    pred: dict,
    images: np.ndarray | list | None = None,
    out_mesh: str | os.PathLike = "dense_tsdf.ply",
    voxel: float | None = None,
    trunc: float | None = None,
    conf_percentile: float | None = 40.0,
    mask: np.ndarray | list | None = None,
    *,
    depth_max: float | None = None,
    keep_components: int = 1,
    close: str = "none",
    noise_rel: float | None = None,
    voxel_px_factor: float = 1.5,
    max_voxels_across: int = 768,
    min_weight: float = 1.0,
    block_resolution: int = 8,
) -> tuple[Path, dict]:
    """Fuse DA3 depth into an Open3D VoxelBlockGrid TSDF (CPU) and write a cleaned PLY triangle mesh.

    ``images``: optional (N,h,w,3) uint8 RGB used for vertex colour (DA3's processed images by default).
    ``mask``: optional (N,h,w) foreground masks; pixels outside are not integrated (object-only fusion).
    ``voxel``: default ``max(voxel_px_factor * pixel footprint at median depth, robust bbox diagonal /
    max_voxels_across)``. ``trunc``: default ``max(4 * voxel, 3 * noise_rel * median depth)``.
    ``min_weight``: minimum number of integrated observations for a voxel to be meshed.
    ``keep_components``: keep the N largest connected components (0 keeps all).
    ``close="poisson"`` additionally writes a separately labelled, hallucinated watertight closure.

    The legacy ``ScalableTSDFVolume`` is not used: with Open3D 0.20 on Windows it integrates but extracts an empty
    mesh even for a fronto-parallel plane, whereas the tensor ``VoxelBlockGrid`` works on the same input.
    """
    import open3d as o3d
    import open3d.core as o3c

    if close not in {"none", "poisson"}:
        raise ValueError("close must be 'none' or 'poisson'")
    started = time.perf_counter()
    depth = np.asarray(pred["depth"], dtype=np.float32)
    n, height, width = depth.shape
    K, w2c = np.asarray(pred["K"], dtype=np.float64), np.asarray(pred["w2c"], dtype=np.float64)
    valid, conf_threshold = _valid_masks(pred, conf_percentile)
    if mask is not None:
        if len(mask) != n:
            raise ValueError(f"{len(mask)} masks for {n} views")
        resized = _resize_stack([np.asarray(m).astype(np.uint8) for m in mask], width, height, nearest=True)
        valid &= np.stack(resized).astype(bool)
    if images is None:
        images = pred.get("images")
    if images is None:
        colours = [np.full((height, width, 3), 160, np.uint8) for _ in range(n)]
    else:
        if len(images) != n:
            raise ValueError(f"{len(images)} images for {n} views")
        colours = [np.ascontiguousarray(c[..., :3]).astype(np.uint8) for c in _resize_stack(images, width, height, False)]
    scale = estimate_scene_scale(pred, valid)
    footprint = scale["median_depth"] / scale["median_fx"]
    auto_voxel = max(voxel_px_factor * footprint, scale["bbox_diag"] / max_voxels_across)
    voxel = float(voxel) if voxel else float(auto_voxel)
    if voxel <= 0 or scale["bbox_diag"] / voxel > 8192:
        raise ValueError(f"Voxel {voxel:.4g} is implausible for scene diagonal {scale['bbox_diag']:.4g}")
    trunc = float(trunc) if trunc else float(max(4.0 * voxel, 3.0 * (noise_rel or 0.0) * scale["median_depth"]))
    depth_max = float(depth_max) if depth_max else float(1.5 * scale["p98_depth"])
    trunc_multiplier = trunc / voxel

    device = o3c.Device("CPU:0")
    grid = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight", "color"), attr_dtypes=(o3c.float32, o3c.float32, o3c.float32),
        attr_channels=((1), (1), (3)), voxel_size=voxel, block_resolution=block_resolution,
        block_count=20000, device=device)
    integrated = 0
    skipped: list[dict] = []
    for i in range(n):
        d = np.ascontiguousarray(np.where(valid[i] & (depth[i] < depth_max), depth[i], 0.0), dtype=np.float32)
        count = int(np.count_nonzero(d))
        if count == 0:
            skipped.append({"view": i, "reason": "no confident in-mask depth below depth_max"})
            continue
        depth_image = o3d.t.geometry.Image(o3c.Tensor(d, device=device))
        colour_image = o3d.t.geometry.Image(o3c.Tensor(np.ascontiguousarray(colours[i], np.float32) / 255.0,
                                                       device=device))
        intrinsic = o3c.Tensor(K[i], o3c.float64)
        extrinsic = o3c.Tensor(w2c[i], o3c.float64)
        try:
            blocks = grid.compute_unique_block_coordinates(depth_image, intrinsic, extrinsic, 1.0, depth_max,
                                                           trunc_multiplier)
        except RuntimeError as exc:
            if "No block is touched" not in str(exc):
                raise
            skipped.append({"view": i, "reason": "no TSDF block touched"})
            continue
        grid.integrate(blocks, depth_image, colour_image, intrinsic, intrinsic, extrinsic, 1.0, depth_max,
                       trunc_multiplier)
        integrated += count
    if len(skipped) == n:
        raise RuntimeError("TSDF fusion integrated no view; depth, masks or poses are unusable")
    integrate_seconds = time.perf_counter() - started
    active_blocks = int(grid.hashmap().size())
    mesh = grid.extract_triangle_mesh(weight_threshold=float(min_weight)).to_legacy()
    del grid
    raw = mesh_topology(np.asarray(mesh.vertices), np.asarray(mesh.triangles))
    if raw["triangles"] == 0:
        raise RuntimeError("TSDF fusion produced no surface; depth, masks or poses are unusable")
    mesh.remove_duplicated_vertices()
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    if mesh.has_vertex_colors():
        mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(np.asarray(mesh.vertex_colors), 0.0, 1.0))
    components = _keep_components(mesh, keep_components)
    mesh.compute_vertex_normals()
    out_mesh = Path(out_mesh)
    out_mesh.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_triangle_mesh(str(out_mesh), mesh):
        raise RuntimeError(f"Failed to write {out_mesh}")
    vertices = np.asarray(mesh.vertices)
    detail: dict[str, Any] = {
        "backend": f"Open3D {o3d.__version__} VoxelBlockGrid TSDF (tensor API, CPU)",
        "tsdf_device": "CPU",
        "units": DEPTH_UNITS,
        "voxel": voxel,
        "trunc": trunc,
        "depth_max": depth_max,
        "auto_voxel": float(auto_voxel),
        "min_weight": float(min_weight),
        "conf_percentile": conf_percentile,
        "conf_threshold": conf_threshold,
        "masked": mask is not None,
        "integrated_pixels": integrated,
        "integrated_views": n - len(skipped),
        "skipped_views": skipped,
        "active_blocks": active_blocks,
        "voxel_memory_mib": round(active_blocks * block_resolution ** 3 * 20 / 2 ** 20, 1),
        "scene": scale,
        "raw_mesh": raw,
        **components,
        "mesh": mesh_topology(vertices, np.asarray(mesh.triangles)),
        "bounds_min": vertices.min(0).tolist(),
        "bounds_max": vertices.max(0).tolist(),
        "integrate_seconds": round(integrate_seconds, 3),
    }
    if close == "poisson":
        detail["closure"] = _poisson_close(mesh, out_mesh.with_name(out_mesh.stem + "_poisson_closed.ply"))
    detail["seconds"] = round(time.perf_counter() - started, 3)
    return out_mesh, detail


# ---------------------------------------------------------------------------------------------- orchestration
def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def gpu_used_mib() -> int | None:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--id=0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=8, check=True)
        return int(result.stdout.strip().splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def resolve_da3_runtime(executable: str | os.PathLike | None = None, model_dir: str | os.PathLike | None = None,
                        config=None) -> tuple[str, Path]:
    """Return (DA3 CLI path, local DA3-SMALL directory) or raise FileNotFoundError naming what is missing."""
    if executable is None or model_dir is None:
        if config is None:
            from opencamera_config import load_config

            config = load_config()
    candidate = str(executable) if executable is not None else str(config.executable("da3", "da3", must_exist=False))
    found = shutil.which(candidate) or (str(Path(candidate).resolve()) if Path(candidate).is_file() else None)
    if not found:
        raise FileNotFoundError(f"Depth Anything 3 CLI not found: {candidate}. Install the DA3 runtime "
                                "(scripts/setup_dense_runtime.ps1) or set python.da3 in the configuration.")
    model = Path(model_dir) if model_dir is not None else config.model("da3_small", must_exist=False)
    if not (model / "config.json").is_file() or not (model / "model.safetensors").is_file():
        raise FileNotFoundError(
            f"DA3-SMALL model directory {model} must contain config.json and model.safetensors. Download "
            "depth-anything/DA3-SMALL (Apache-2.0) yourself and set models.da3_small; remote ids are refused so "
            "nothing is fetched implicitly.")
    return found, model


def _list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Image directory not found: {folder}")
    suffixes = INPUT_SUFFIXES + CONVERTIBLE_SUFFIXES
    return sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in suffixes),
                  key=lambda p: p.name.casefold())


# ------------------------------------------------------------------------------------------------- known cameras
def _qvec_to_rotation(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def _rotation_to_qvec(rotation: np.ndarray) -> np.ndarray:
    (rxx, ryx, rzx), (rxy, ryy, rzy), (rxz, ryz, rzz) = np.asarray(rotation, dtype=np.float64)
    k = np.array([
        [rxx - ryy - rzz, 0, 0, 0],
        [ryx + rxy, ryy - rxx - rzz, 0, 0],
        [rzx + rxz, rzy + ryz, rzz - rxx - ryy, 0],
        [ryz - rzy, rzx - rxz, rxy - ryx, rxx + ryy + rzz]]) / 3.0
    values, vectors = np.linalg.eigh(k)
    q = vectors[[3, 0, 1, 2], np.argmax(values)]
    return -q if q[0] < 0 else q


def _cameras_from_colmap_text(folder: Path) -> dict[str, dict]:
    for candidate in (folder, folder / "sparse" / "0", folder / "sparse"):
        if (candidate / "cameras.txt").is_file() and (candidate / "images.txt").is_file():
            folder = candidate
            break
    else:
        if any(folder.glob("**/cameras.bin")):
            raise ValueError(f"{folder} holds a binary COLMAP model; convert it with 'colmap model_converter "
                             "--output_type TXT' first")
        raise FileNotFoundError(f"No COLMAP text model (cameras.txt + images.txt) in {folder}")
    cams = {}
    for line in (folder / "cameras.txt").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts or parts[0].startswith("#"):
            continue
        model, width, height, params = parts[1], int(parts[2]), int(parts[3]), [float(p) for p in parts[4:]]
        if model == "PINHOLE":
            fx, fy, cx, cy = params[:4]
        elif model == "SIMPLE_PINHOLE":
            fx, cx, cy = params[:3]
            fy = fx
        else:
            raise ValueError(f"COLMAP camera model {model} has distortion; undistort the images (PINHOLE) first")
        cams[parts[0]] = (np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]), (width, height))
    out = {}
    lines = iter((folder / "images.txt").read_text(encoding="utf-8").splitlines())
    for line in lines:
        parts = line.split()
        if not parts or parts[0].startswith("#"):
            continue
        next(lines, None)  # POINTS2D line (may be empty)
        w2c = np.eye(4)
        w2c[:3, :3] = _qvec_to_rotation([float(v) for v in parts[1:5]])
        w2c[:3, 3] = [float(v) for v in parts[5:8]]
        K, size = cams[parts[8]]
        out[Path(" ".join(parts[9:])).name] = {"K": K.copy(), "w2c": w2c, "size": size}
    return out


def _cameras_from_transforms(path: Path) -> dict[str, dict]:
    meta = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for frame in meta.get("frames", []):
        get = lambda key: frame.get(key, meta.get(key))  # noqa: E731 - per-frame values override shared ones
        width, height = int(get("w")), int(get("h"))
        fx = get("fl_x") or 0.5 * width / np.tan(0.5 * float(get("camera_angle_x")))
        fy = get("fl_y") or fx
        cx, cy = get("cx") if get("cx") is not None else width / 2, get("cy") if get("cy") is not None else height / 2
        c2w = np.asarray(frame["transform_matrix"], dtype=np.float64) @ np.diag([1.0, -1.0, -1.0, 1.0])
        K = np.array([[float(fx), 0, float(cx)], [0, float(fy), float(cy)], [0, 0, 1.0]])
        out[Path(frame["file_path"]).name] = {"K": K, "w2c": np.linalg.inv(c2w), "size": (width, height)}
    if not out:
        raise ValueError(f"{path} has no frames")
    return out


def load_known_cameras(path: str | os.PathLike) -> dict[str, dict]:
    """Known cameras keyed by image file name: ``{"K": 3x3 px, "w2c": 4x4 OpenCV world-to-camera, "size": (w, h)}``.

    Accepts a COLMAP *text* model directory (cameras.txt + images.txt; PINHOLE or SIMPLE_PINHOLE, i.e. undistorted
    images) or a NeRF-style ``transforms.json`` (OpenGL camera-to-world matrices, converted here).
    """
    path = Path(path)
    if path.is_dir():
        return _cameras_from_colmap_text(path)
    if path.name in {"cameras.txt", "images.txt"}:
        return _cameras_from_colmap_text(path.parent)
    if path.suffix.lower() == ".json" and path.is_file():
        return _cameras_from_transforms(path)
    raise FileNotFoundError(f"Known cameras must be a COLMAP text model directory or transforms.json: {path}")


def write_colmap_text_model(sparse_dir: Path, entries: list[dict]) -> None:
    """Write PINHOLE cameras/images (and an empty points3D) so ``da3 colmap`` reads them in ``entries`` order."""
    sparse_dir.mkdir(parents=True, exist_ok=True)
    cameras = ["# CAMERA_ID MODEL WIDTH HEIGHT fx fy cx cy"]
    images = ["# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME", "# (empty POINTS2D lines)"]
    for k, entry in enumerate(entries, start=1):
        K, w2c = np.asarray(entry["K"], dtype=np.float64), np.asarray(entry["w2c"], dtype=np.float64)
        cameras.append(f"{k} PINHOLE {entry['width']} {entry['height']} "
                       f"{K[0, 0]:.10g} {K[1, 1]:.10g} {K[0, 2]:.10g} {K[1, 2]:.10g}")
        q, t = _rotation_to_qvec(w2c[:3, :3]), w2c[:3, 3]
        images.append(f"{k} " + " ".join(f"{v:.12g}" for v in (*q, *t)) + f" {k} {entry['name']}")
        images.append("")
    (sparse_dir / "cameras.txt").write_text("\n".join(cameras) + "\n", encoding="utf-8")
    (sparse_dir / "images.txt").write_text("\n".join(images) + "\n", encoding="utf-8")
    (sparse_dir / "points3D.txt").write_text("# no 3D points: poses only\n", encoding="utf-8")


def attach_known_cameras(records: list[dict], frames_dir: Path, cameras: dict[str, dict],
                         orthonormal_tol: float = 1e-3) -> list[dict]:
    """Match staged frames to known cameras by file name (or stem) and rescale K to the staged image size."""
    import cv2

    by_stem = {Path(name).stem.casefold(): value for name, value in cameras.items()}
    entries = []
    for record in records:
        camera = cameras.get(record["source"]) or by_stem.get(Path(record["source"]).stem.casefold())
        if camera is None:
            raise KeyError(f"No known camera for {record['source']}")
        w2c, K = np.asarray(camera["w2c"], dtype=np.float64), np.asarray(camera["K"], dtype=np.float64)
        problems = _check_pose(w2c, orthonormal_tol)
        if problems or not np.all(np.isfinite(K)) or K[0, 0] <= 0 or K[1, 1] <= 0:
            raise ValueError(f"Known camera for {record['source']} is invalid: {problems or 'bad intrinsics'}")
        image = cv2.imread(str(frames_dir / record["staged"]), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"Unreadable staged frame {record['staged']}")
        height, width = image.shape[:2]
        cam_w, cam_h = camera.get("size") or (width, height)
        sx, sy = width / cam_w, height / cam_h
        if abs(sx - sy) > 0.01 * max(sx, sy):
            raise ValueError(f"{record['source']} is {width}x{height} but its camera is {cam_w}x{cam_h} "
                             "(aspect ratio differs: cropped images need their own intrinsics)")
        K = K.copy()
        K[0] *= sx
        K[1] *= sy
        record["camera"] = {"K": K.tolist(), "w2c": w2c.tolist(), "size": [width, height]}
        entries.append({"name": record["staged"], "K": K, "w2c": w2c, "width": width, "height": height})
    return entries


def _compare_known_cameras(pred: dict, records: list[dict]) -> dict:
    """How far the exported cameras are from the supplied ones (DA3 must pass them through unchanged)."""
    w2c_diff, w2c_max, focal_diff, pp_diff = 0.0, 0.0, 0.0, 0.0
    for k, record in enumerate(records):
        camera = record.get("camera")
        if not camera:
            raise ValueError(f"Frame {record.get('staged')} has no known camera")
        w2c = np.asarray(camera["w2c"], dtype=np.float64)
        K = np.asarray(camera["K"], dtype=np.float64).copy()
        K[0] *= pred["width"] / camera["size"][0]
        K[1] *= pred["height"] / camera["size"][1]
        w2c_diff = max(w2c_diff, float(np.abs(pred["w2c"][k][:3] - w2c[:3]).max()))
        w2c_max = max(w2c_max, float(np.abs(w2c[:3]).max()))
        focal_diff = max(focal_diff, float(np.abs(np.diag(pred["K"][k])[:2] / np.diag(K)[:2] - 1).max()))
        pp_diff = max(pp_diff, float(np.abs(pred["K"][k][:2, 2] - K[:2, 2]).max()))
    return {"max_w2c_abs_diff": w2c_diff, "w2c_abs_max": w2c_max, "max_focal_rel_diff": focal_diff,
            "max_principal_point_px_diff": pp_diff}


def read_mask(path: Path) -> np.ndarray:
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Unreadable mask {path}")
    if image.ndim == 2:
        return image > (127 if image.dtype == np.uint8 else image.max() / 2)
    if image.shape[2] == 4 and image[..., 3].min() != image[..., 3].max():
        return image[..., 3] > 127
    return image[..., :3].max(axis=2) > 127


def stage_inputs(images_dir: Path, frames_dir: Path, masks_dir: Path | None = None,
                 max_views: int | None = None) -> list[dict]:
    """Copy images to ``frame_0000.ext`` names so DA3's sorted order is the recorded order."""
    import cv2

    files = _list_images(Path(images_dir))
    if len(files) < 2:
        raise ValueError(f"DA3+TSDF needs at least two images in {images_dir}, found {len(files)}")
    if max_views and len(files) > max_views:
        keep = np.unique(np.linspace(0, len(files) - 1, max_views).round().astype(int))
        files = [files[k] for k in keep]
    frames_dir.mkdir(parents=True, exist_ok=True)
    for stale in frames_dir.iterdir():
        if stale.is_file():
            stale.unlink()
    records = []
    for k, source in enumerate(files):
        suffix = source.suffix.lower()
        if suffix in INPUT_SUFFIXES:
            target = frames_dir / f"frame_{k:04d}{suffix}"
            shutil.copy2(source, target)
        else:
            target = frames_dir / f"frame_{k:04d}.png"
            image = cv2.imread(str(source), cv2.IMREAD_COLOR)
            if image is None or not cv2.imwrite(str(target), image):
                raise ValueError(f"Cannot convert {source} to PNG")
        record = {"index": k, "source": source.name, "staged": target.name, "mask": None}
        if masks_dir is not None:
            matches = [p for p in _list_images(Path(masks_dir)) if p.stem.casefold() == source.stem.casefold()]
            if not matches:
                raise FileNotFoundError(f"No mask named {source.stem}.* in {masks_dir}")
            record["mask"] = str(matches[0])
        records.append(record)
    return records


def _run_monitored(command: list[str], cap_mib: int, timeout_seconds: float, log_dir: Path) -> dict:
    started = time.monotonic()
    peak, samples, exceeded, code = None, 0, None, None
    with (log_dir / "da3_stdout.log").open("w", encoding="utf-8") as out, \
            (log_dir / "da3_stderr.log").open("w", encoding="utf-8") as err:
        process = subprocess.Popen(command, stdout=out, stderr=err,
                                   env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        try:
            while True:
                used = gpu_used_mib()
                if used is not None:
                    samples += 1
                    peak = used if peak is None else max(peak, used)
                    if used > cap_mib:
                        exceeded = used
                        break
                try:
                    code = process.wait(timeout=0.5)
                    break
                except subprocess.TimeoutExpired:
                    if time.monotonic() - started > timeout_seconds:
                        break
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    seconds = round(time.monotonic() - started, 3)
    if exceeded is not None:
        raise RuntimeError(f"Whole-device VRAM reached {exceeded} MiB > cap {cap_mib} MiB; DA3 was terminated")
    if code is None:
        raise RuntimeError(f"DA3 exceeded {timeout_seconds} s and was terminated")
    if code != 0:
        tail = (log_dir / "da3_stderr.log").read_text(encoding="utf-8", errors="replace").strip()[-4000:]
        raise RuntimeError(f"DA3 failed with exit code {code}: {tail}")
    return {"exit_code": code, "seconds": seconds, "peak_vram_mib": peak, "vram_samples": samples}


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _write_manifest(path: Path, payload: dict) -> str:
    from dense_2dgs import write_dense_solver_manifest

    return write_dense_solver_manifest(path, _jsonable(payload))


def run_da3_tsdf(
    images_dir: str | os.PathLike,
    out_dir: str | os.PathLike,
    *,
    masks_dir: str | os.PathLike | None = None,
    executable: str | os.PathLike | None = None,
    model_dir: str | os.PathLike | None = None,
    config=None,
    process_res: int = 504,
    ref_view_strategy: str = "saddle_balanced",
    conf_percentile: float = 40.0,
    voxel: float | None = None,
    trunc: float | None = None,
    keep_components: int = 1,
    close: str = "none",
    max_views: int | None = None,
    allow_inconsistent: bool = False,
    consistency_options: dict | None = None,
    lock_wait_seconds: float = 3600.0,
    timeout_seconds: float = 3600.0,
    gpu_cap_mib: int | None = None,
    reuse_export: bool = False,
    known_cameras: str | os.PathLike | dict | None = None,
    max_camera_deviation: float = 1e-3,
    drop_failed_views: bool = False,
    min_kept_fraction: float = 0.75,
    scale_anchor: str = "auto",
    anchor_options: dict | None = None,
) -> tuple[Path, dict]:
    """Images -> DA3-SMALL (GPU, shared lock, VRAM-capped) -> consistency gate -> CPU TSDF mesh + manifest.

    Fails closed: raises ``ConsistencyError`` when the views disagree unless ``allow_inconsistent`` is set, in
    which case the manifest records the override. ``reuse_export`` fuses an existing ``out_dir/da3`` export.
    ``drop_failed_views`` (known cameras only) removes views that failed per-view checks (never scene-level
    failures) and re-runs the full gate on the rest, repeating while views still fail and at least
    ``min_kept_fraction`` of the views remain; only the views of a passing gate are fused.

    ``known_cameras`` (COLMAP text model directory, ``transforms.json`` or a ``load_known_cameras``-style dict keyed
    by image file name) switches to pose-conditioned DA3: the network is conditioned on those cameras, depth is
    returned in their units and fusion uses them instead of DA3's own pose/intrinsics estimates.

    ``scale_anchor``: ``"auto"`` = ``"triangulated"`` with known cameras, ``"none"`` without. ``"triangulated"``
    re-scales each view's depth to SIFT points triangulated from the known cameras (``anchor_depth_scale``;
    ``anchor_options`` are passed to it); views it cannot anchor fail the gate like any other per-view failure.
    """
    if scale_anchor not in SCALE_ANCHORS:
        raise ValueError(f"scale_anchor must be one of {SCALE_ANCHORS}")
    posed = known_cameras is not None
    anchor_mode = ("triangulated" if posed else "none") if scale_anchor == "auto" else scale_anchor
    if anchor_mode == "triangulated" and not posed:
        raise ValueError("scale_anchor='triangulated' needs known cameras; with DA3's own cameras it would only "
                         "re-measure DA3's self-consistency")
    if drop_failed_views and not posed:
        raise ValueError("drop_failed_views needs known cameras; with DA3's own cameras, dropping the views that fail "
                         "the self-consistency gate can leave a subset that passes while the cameras are still wrong")
    total_started = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if config is None:
        from opencamera_config import load_config

        config = load_config()
    exe, model = resolve_da3_runtime(executable, model_dir, config)
    cap = int(gpu_cap_mib or config.gpu_cap_mib)
    if not 1024 <= cap <= 11776:
        raise ValueError("Whole-device VRAM cap must be 1024..11776 MiB")
    lock_path = Path(config.gpu_lock)
    colmap_dir, export_dir = out_dir / "colmap", out_dir / "da3"
    frames_dir = colmap_dir / "images" if posed else out_dir / "frames"
    timings: dict[str, float] = {}
    if posed:
        command = build_da3_posed_command(exe, colmap_dir, export_dir, model, process_res, ref_view_strategy)
    else:
        command = build_da3_depth_command(exe, frames_dir, export_dir, model, process_res, ref_view_strategy)
    da3_run: dict[str, Any] = {"reused_export": bool(reuse_export)}

    started = time.perf_counter()
    if reuse_export:
        frames_file = export_dir / FRAMES_FILE
        if not frames_file.is_file():
            raise FileNotFoundError(f"reuse_export needs {frames_file} from an earlier run")
        records = json.loads(frames_file.read_text(encoding="utf-8"))
        if posed and not all(r.get("camera") for r in records):
            raise ValueError(f"{frames_file} has no known cameras; it was not a pose-conditioned run")
        previous = out_dir / MANIFEST_NAME
        if previous.is_file():
            try:
                prior = json.loads(previous.read_text(encoding="utf-8")).get("da3") or {}
            except (OSError, ValueError):
                prior = {}
            da3_run["original_run"] = prior.get("original_run") if prior.get("reused_export") else (prior or None)
    else:
        records = stage_inputs(Path(images_dir), frames_dir, Path(masks_dir) if masks_dir else None, max_views)
        if posed:
            cameras = known_cameras if isinstance(known_cameras, dict) else load_known_cameras(known_cameras)
            write_colmap_text_model(colmap_dir / "sparse", attach_known_cameras(records, frames_dir, cameras))
    timings["stage"] = round(time.perf_counter() - started, 3)

    if not reuse_export:
        from orbit_batch import exclusive

        started = time.perf_counter()
        with contextlib.ExitStack() as stack:
            try:
                stack.enter_context(exclusive(lock_path, lock_wait_seconds))
            except (PermissionError, BlockingIOError) as exc:
                raise RuntimeError(f"GPU lock {lock_path} still busy after {lock_wait_seconds} s") from exc
            timings["gpu_lock_wait"] = round(time.perf_counter() - started, 3)
            baseline = gpu_used_mib()
            if baseline is not None and baseline >= cap:
                raise RuntimeError(f"Whole-device VRAM already at {baseline} MiB >= cap {cap} MiB")
            export_dir.mkdir(parents=True, exist_ok=True)
            da3_run.update(_run_monitored(command, cap, timeout_seconds, out_dir), baseline_vram_mib=baseline)
        timings["da3"] = da3_run["seconds"]
        (export_dir / FRAMES_FILE).write_text(json.dumps(records, indent=2), encoding="utf-8")

    started = time.perf_counter()
    pred = load_da3_prediction(export_dir)
    if pred["n_views"] != len(records):
        raise RuntimeError(f"DA3 returned {pred['n_views']} views for {len(records)} staged images")
    pred["frames"] = records
    camera_check = None
    if posed:
        camera_check = _compare_known_cameras(pred, records)
        if camera_check["max_w2c_abs_diff"] > max_camera_deviation * max(1.0, camera_check["w2c_abs_max"]) or \
                camera_check["max_focal_rel_diff"] > 0.01:
            raise RuntimeError(f"DA3 export does not carry the supplied cameras: {camera_check}")
        pred["units"] = KNOWN_CAMERA_UNITS
    masks = [read_mask(Path(r["mask"])) for r in records] if records and records[0].get("mask") else None
    if masks is not None:
        if len(masks) != pred["n_views"]:
            raise RuntimeError(f"{len(masks)} masks for {pred['n_views']} views")
        pred["mask"] = np.stack(_resize_stack([m.astype(np.uint8) for m in masks], pred["width"], pred["height"],
                                              nearest=True)).astype(bool)
    timings["load"] = round(time.perf_counter() - started, 3)

    anchor = None
    if anchor_mode == "triangulated":
        started = time.perf_counter()
        pred, anchor = anchor_depth_scale(pred, [frames_dir / r["staged"] for r in records], **(anchor_options or {}))
        timings["scale_anchor"] = round(time.perf_counter() - started, 3)

    started = time.perf_counter()
    report = check_consistency(pred, conf_percentile=conf_percentile, **(consistency_options or {}))
    if anchor is not None:
        _add_gate_failures(report, anchor["view_reasons"], anchor["global_reasons"])
    fused_pred, fused_masks, dropped = pred, masks, []
    kept = list(range(pred["n_views"]))
    min_kept = max(2, int(np.ceil(min_kept_fraction * pred["n_views"])))
    initial, rounds = None, 0
    # Each round drops the views that failed per-view checks and re-runs the FULL gate on the rest, until it passes,
    # a scene-level check fails or fewer than min_kept views would remain; nothing is fused unverified.
    while not report["passed"] and drop_failed_views and report.get("failed_views") and \
            not report.get("global_reasons"):
        failed = set(report["failed_views"])
        candidate = [kept[i] for i in range(len(kept)) if i not in failed]
        if len(candidate) < min_kept:
            break
        rounds += 1
        dropped += [{"index": kept[i], "source": records[kept[i]].get("source"), "round": rounds,
                     "reasons": report["view_reasons"][str(i)]} for i in sorted(failed)]
        if initial is None:
            initial = {k: report[k] for k in ("passed", "reasons", "failed_views", "pairs") if k in report}
        kept = candidate
        fused_pred = subset_prediction(pred, kept)
        fused_masks = [masks[i] for i in kept] if masks is not None else None
        report = check_consistency(fused_pred, conf_percentile=conf_percentile, **(consistency_options or {}))
    if initial is not None:
        report["initial_check_all_views"] = initial
        report["dropped_views"] = dropped
        report["drop_rounds"] = rounds
    timings["consistency"] = round(time.perf_counter() - started, 3)
    detail: dict[str, Any] = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "solver_mode": SOLVER_MODE_POSED if posed else SOLVER_MODE,
        "backend": BACKEND,
        "pipeline": ("known cameras -> pose-conditioned DA3-SMALL depth (npz export) -> "
                     + ("per-view depth scale anchored to SIFT points triangulated from the known cameras -> "
                        if anchor is not None else "")
                     + "multi-view consistency gate -> Open3D TSDF (CPU) mesh") if posed else
                    "DA3-SMALL depth/pose (npz export) -> multi-view consistency gate -> Open3D TSDF (CPU) mesh",
        "camera_source": "known_cameras" if posed else "da3_estimated",
        "known_cameras": None if not posed or isinstance(known_cameras, dict) else str(known_cameras),
        "known_camera_check": camera_check,
        "depth_scale_anchor": anchor if anchor is not None else {"mode": "none"},
        "licences": dict(LICENCES),
        "conventions": {**CONVENTIONS, "depth_units": pred["units"]},
        "units": pred["units"],
        "metric_scale": "inherited_from_known_cameras" if posed else False,
        "model_dir": str(model),
        "model_sha256": _sha256(model / "model.safetensors"),
        "da3_command": command,
        "da3": da3_run,
        "frames": records,
        "views": pred["n_views"],
        "views_fused": fused_pred["n_views"],
        "dropped_views": dropped,
        "depth_size": [pred["width"], pred["height"]],
        "process_res": int(process_res),
        "gpu_cap_mib": cap,
        "consistency": report,
        "consistency_override": False,
        "camera_validation": ("known cameras supplied; DA3 export verified to carry them" if posed else
                              "none: DA3-estimated cameras, self-consistency only"),
        "warnings": [] if posed else [UNVERIFIED_CAMERAS_WARNING],
        "limitations": list(LIMITATIONS),
    }
    manifest = out_dir / MANIFEST_NAME
    if not report["passed"]:
        if not allow_inconsistent:
            detail.update(status="rejected_inconsistent", timings=timings)
            raise ConsistencyError(report, _write_manifest(manifest, detail))
        detail["consistency_override"] = True
        detail["warnings"] = ["Consistency gate FAILED and was overridden by allow_inconsistent; "
                              "the mesh may be geometrically wrong."] + report["reasons"] + detail["warnings"]

    mesh_path, fusion = fuse_tsdf(
        fused_pred, None, out_dir / "dense_tsdf.ply", voxel, trunc, conf_percentile, fused_masks,
        keep_components=keep_components, close=close, noise_rel=report.get("pairs", {}).get("median_abs_rel"))
    timings["fusion"] = fusion["seconds"]
    timings["total"] = round(time.perf_counter() - total_started, 3)
    detail.update(
        status="complete",
        final_mesh=str(mesh_path),
        fusion=fusion,
        timings=timings,
        peak_vram_mib=da3_run.get("peak_vram_mib"),
        verified_triangle_geometry=fusion["mesh"]["triangles"] > 0,
    )
    detail["manifest"] = _write_manifest(manifest, detail)
    return mesh_path, _jsonable(detail)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DA3-SMALL depth + Open3D TSDF fusion (relative scale)")
    parser.add_argument("--images", required=True, type=Path, help="directory of .png/.jpg frames")
    parser.add_argument("--out", required=True, type=Path, help="run directory (frames/, da3/, mesh, manifest)")
    parser.add_argument("--masks", type=Path, help="optional foreground masks with the same file stems")
    parser.add_argument("--da3", help="DA3 CLI executable (default: from configuration)")
    parser.add_argument("--model", help="local DA3-SMALL directory (default: models.da3_small)")
    parser.add_argument("--config", help="configuration JSON (default: OPENCAMERA3D_CONFIG / local config)")
    parser.add_argument("--process-res", type=int, default=504)
    parser.add_argument("--ref-view-strategy", default="saddle_balanced", choices=REF_VIEW_STRATEGIES)
    parser.add_argument("--conf-percentile", type=float, default=40.0)
    parser.add_argument("--voxel", type=float)
    parser.add_argument("--trunc", type=float)
    parser.add_argument("--keep-components", type=int, default=1)
    parser.add_argument("--close", choices=("none", "poisson"), default="none")
    parser.add_argument("--max-views", type=int)
    parser.add_argument("--allow-inconsistent", action="store_true", help="fuse even if the consistency gate fails")
    parser.add_argument("--reuse-export", action="store_true", help="fuse an existing OUT/da3 export")
    parser.add_argument("--cameras", type=Path,
                        help="known cameras (COLMAP text model dir or transforms.json): pose-conditioned DA3")
    parser.add_argument("--drop-failed-views", action="store_true",
                        help="with --cameras: drop views failing per-view checks, re-check the rest and fuse only "
                             "verified views")
    parser.add_argument("--min-kept-fraction", type=float, default=0.75)
    parser.add_argument("--scale-anchor", choices=SCALE_ANCHORS, default="auto",
                        help="per-view depth scale anchoring to points triangulated from --cameras "
                             "(auto: on with --cameras, off without)")
    parser.add_argument("--lock-wait", type=float, default=3600.0)
    parser.add_argument("--timeout", type=float, default=3600.0)
    args = parser.parse_args(argv)
    if args.drop_failed_views and args.cameras is None:
        parser.error("--drop-failed-views needs --cameras (a self-consistent subset of DA3's own cameras can still be "
                     "wrong)")
    config = None
    if args.config:
        from opencamera_config import load_config

        config = load_config(args.config)
    try:
        mesh, detail = run_da3_tsdf(
            args.images, args.out, masks_dir=args.masks, executable=args.da3, model_dir=args.model, config=config,
            process_res=args.process_res, ref_view_strategy=args.ref_view_strategy,
            conf_percentile=args.conf_percentile, voxel=args.voxel, trunc=args.trunc,
            keep_components=args.keep_components, close=args.close, max_views=args.max_views,
            allow_inconsistent=args.allow_inconsistent, lock_wait_seconds=args.lock_wait,
            timeout_seconds=args.timeout, reuse_export=args.reuse_export, known_cameras=args.cameras,
            drop_failed_views=args.drop_failed_views, min_kept_fraction=args.min_kept_fraction,
            scale_anchor=args.scale_anchor)
    except ConsistencyError as exc:
        print(json.dumps({"status": "rejected_inconsistent", "reasons": exc.report.get("reasons"),
                          "manifest": exc.manifest}, indent=2))
        return 3
    summary = {k: detail[k] for k in ("status", "final_mesh", "manifest", "views", "views_fused", "timings",
                                      "peak_vram_mib")}
    summary["dropped_views"] = [{k: v[k] for k in ("index", "source")} for v in detail["dropped_views"]]
    summary["mesh"] = detail["fusion"]["mesh"]
    anchor = detail.get("depth_scale_anchor") or {}
    summary["depth_scale_anchor"] = {k: anchor.get(k) for k in ("mode", "anchored_views", "scale_range", "seconds")
                                     if k in anchor}
    summary["consistency"] = {k: detail["consistency"].get(k) for k in ("passed", "reasons")}
    summary["consistency"]["pairs"] = {k: v for k, v in detail["consistency"].get("pairs", {}).items() if k != "detail"}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
