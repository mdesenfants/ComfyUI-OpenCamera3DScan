"""Read-only duck capture ingest and train-only sparse reconstruction for Stage 0."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import sqlite3
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc
from scipy.spatial.transform import Rotation, Slerp


ROOT = Path(__file__).resolve().parents[1]
DUCK = ROOT / "android" / "evidence" / "duck"
DEPTH = DUCK / "depth"
CAP = DUCK / "unpacked" / "VID_20261127_093325"
VIDEO = CAP / (CAP.name + ".mp4")
MAP = DUCK / "salvage" / "learned" / "31_depth_train_aliked"
BASE = MAP / "sparse" / "best"
UND = DEPTH / "fit_undistorted" / "sparse"
TRAIN = DEPTH / "splits" / "train" / "images"
BUNDLE = DEPTH / "fit_bundle" / "fit_bundle.json"
SPLIT = DEPTH / "split_and_transform_evidence.json"
ZIP = DUCK.parent / "p3_pixel_captures" / (CAP.name + ".zip")
DEFAULT_OUT = ROOT / "output" / "duck" / "consensus" / "poses"
N = 906
SIZE = (540, 960)
N_FOLDS = 5
BUFFER_DEG = 8.0
PAIR_BASE = 2**31 - 1


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def save(p, data):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.name + ".writing")
    t.write_text(json.dumps(data, indent=1, allow_nan=False), encoding="utf-8")
    os.replace(t, p)


def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def frame_no(name):
    return int(Path(name).stem.split("_")[-1])


def source_audit():
    split = load(SPLIT)
    files = [ZIP, BUNDLE, SPLIT, MAP / "database.db", MAP / "result.json",
             *sorted(CAP.glob("*")), *sorted(BASE.glob("*.bin")), *sorted(UND.glob("*.bin"))]
    h = {str(f.relative_to(ROOT)): digest(f) for f in files}
    for file, key in [(VIDEO, "source_video_sha256"), (ZIP, "source_zip_sha256")]:
        if h[str(file.relative_to(ROOT))] != split[key]:
            raise RuntimeError(f"Original hash mismatch: {file}")
    d = hashlib.sha256()
    paths = sorted(TRAIN.glob("*.jpg"), key=lambda p: frame_no(p.name))
    for p in paths:
        d.update(p.name.encode())
        d.update(p.read_bytes())
    if d.hexdigest() != load(MAP / "result.json")["input_manifest"]["sha256"]:
        raise RuntimeError("Retained sparse map anchor images changed")
    if sorted(frame_no(p.name) for p in paths) != sorted(split["fit_indices"]):
        raise RuntimeError("Map source not exactly the historical fit split")
    return {"sha256": h, "anchor_jpg_manifest_sha256": d.hexdigest()}


def decode(out, key):
    d = out / "cache" / ("gray-" + key[:16])
    d.mkdir(parents=True, exist_ok=True)
    p, meta = d / "half_portrait.npy", d / "decode.json"
    if not (p.exists() and meta.exists()):
        raw = cv2.VideoCapture(str(VIDEO))
        raw.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        if not raw.isOpened() or raw.get(cv2.CAP_PROP_ORIENTATION_AUTO):
            raise RuntimeError("Cannot disable orientation auto-rotation")
        t = d / "half_portrait.writing.npy"
        buf = np.lib.format.open_memmap(t, mode="w+", dtype="u1", shape=(N, SIZE[1], SIZE[0]))
        for i in range(N):
            ok, frame = raw.read()
            if not ok or frame.shape[:2] != (1080, 1920):
                raise RuntimeError(f"Missing/wrong raw video frame {i}")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            buf[i] = cv2.resize(cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE), SIZE,
                                interpolation=cv2.INTER_AREA)
        if raw.read()[0]:
            raise RuntimeError("Unexpected additional frame(s)")
        raw.release()
        del buf
        os.replace(t, p)
        save(meta, {"original_sha256": key, "decoded": N, "source_wh": [1920, 1080],
                    "portrait_wh": [1080, 1920], "scale": 0.5, "rotation_clockwise_deg": 90})
    gray = np.load(p, mmap_mode="r")
    if gray.shape != (N, SIZE[1], SIZE[0]) or gray.dtype != np.uint8:
        raise RuntimeError("Invalid decode cache")
    return gray


def imu():
    with (CAP / (CAP.name + "_frame_timing.csv")).open() as f:
        rows = list(csv.DictReader(f))
    if [int(r["encoded_index"]) for r in rows] != list(range(N)):
        raise ValueError("Non-contiguous camera timing")
    ts = np.array([int(r["camera_timestamp_ns"]) for r in rows], dtype=np.int64)
    gyro = np.loadtxt(CAP / (CAP.name + "_gyro.csv"), delimiter=",")
    accel = np.loadtxt(CAP / (CAP.name + "_accel.csv"), delimiter=",")
    gt, at = gyro[:, 3], accel[:, 3]
    g, a = gyro[:, :3], accel[:, :3]
    if min(np.diff(gt)) <= 0 or min(np.diff(at)) <= 0 or not (
            max(gt[0], at[0]) <= ts[0] < ts[-1] <= min(gt[-1], at[-1])):
        raise ValueError("IMU stream does not cover monotonically timestamped frames")
    mag = np.linalg.norm(g, axis=1)
    dynamics = np.interp(gt, at, np.linalg.norm(a - np.median(a, axis=0), axis=1))
    quiet = (mag <= np.percentile(mag, 10)) & (dynamics <= np.percentile(dynamics, 15))
    bias = np.median(g[quiet], axis=0)
    g = g - bias
    gravity = np.column_stack([np.convolve(a[:, k], np.ones(25)/25., "same") for k in range(3)])
    gravity /= np.maximum(1e-8, np.linalg.norm(gravity, axis=1)[:, None])
    gravity = np.column_stack([np.interp(gt, at, gravity[:, k]) for k in range(3)])
    dt = np.diff(gt)*1e-9
    yaw = np.r_[0, np.cumsum(np.sum(g * gravity, axis=1)[:-1]*dt)]
    rots, r = [Rotation.identity().as_quat()], Rotation.identity()
    for dr in Rotation.from_rotvec(.5*(g[:-1]+g[1:])*dt[:, None]):
        r = r*dr
        rots.append(r.as_quat())
    frame_rot = Slerp((gt-gt[0])*1e-9, Rotation.from_quat(rots))((ts-gt[0])*1e-9)
    interp = lambda t, v: np.column_stack([np.interp(ts, t, v[:, k]) for k in range(3)])
    return (ts, np.array([int(r["presentation_timestamp_us"]) for r in rows]),
            np.degrees(np.interp(ts, gt, yaw)), frame_rot.as_matrix(), interp(gt, g),
            interp(at, a), bias)


def split_sets(yaw):
    s = load(SPLIT)
    idx = np.arange(N)
    spent, expanded = np.zeros(N, bool), np.zeros(N, bool)
    for l, r in s["final_test_blocks"]:
        spent |= (idx >= l) & (idx <= r)
        expanded |= (idx >= l-s["final_test_buffer_frames"]) & (idx <= r+s["final_test_buffer_frames"])
    if expanded[np.asarray(s["fit_indices"])].any():
        raise RuntimeError("Spent/buffer image in original map inputs")
    angle = (yaw - yaw[0]) % 360.0
    folds = []
    for i in range(N_FOLDS):
        width = 360/N_FOLDS
        start = i*width
        distance = np.abs((angle-start-width/2+180) % 360-180)
        val = ((angle >= start) & (angle < start+width)) & ~expanded
        buf = (distance <= width/2+BUFFER_DEG) & ~val & ~expanded
        train = ~val & ~buf & ~expanded
        folds.append({"fold": i, "sector_deg": [start, start+width],
                      "train": np.flatnonzero(train).tolist(), "validation": np.flatnonzero(val).tolist(),
                      "buffer": np.flatnonzero(buf).tolist(),
                      "shared_map_input_overlap_with_validation_or_buffer":
                          sorted(set(s["fit_indices"]) & set(np.flatnonzero(~train).tolist()))})
    if sorted(j for f in folds for j in f["validation"]) != np.flatnonzero(~expanded).tolist():
        raise RuntimeError("Rotating sectors do not partition nonspent frames")
    return spent, expanded, folds


def filtered_db(path, eligible):
    """Make an actual reduced DB; a held-out verified edge must never reach the mapper."""
    shutil.copyfile(MAP / "database.db", path)
    with sqlite3.connect(path) as db:
        rows = db.execute("SELECT image_id,name FROM images").fetchall()
        use = {k for k, n in rows if frame_no(n) in eligible}
        if not use:
            raise ValueError("No training anchors")
        db.execute("CREATE TEMP TABLE keep(id INTEGER PRIMARY KEY)")
        db.executemany("INSERT INTO keep VALUES(?)", [(i,) for i in use])
        for tbl in ["matches", "two_view_geometries"]:
            db.execute(f"DELETE FROM {tbl} WHERE pair_id/{PAIR_BASE} NOT IN keep OR pair_id%{PAIR_BASE} NOT IN keep")
        for tbl in ["keypoints", "descriptors", "images"]:
            db.execute(f"DELETE FROM {tbl} WHERE image_id NOT IN keep")
        db.execute("DELETE FROM frame_data WHERE data_id NOT IN keep")
        db.execute("DELETE FROM frames WHERE frame_id NOT IN (SELECT frame_id FROM frame_data)")
        db.execute("DELETE FROM pose_priors")
        params = np.frombuffer(db.execute("SELECT params FROM cameras").fetchone()[0], np.float64)
        # This is the original EXIF-free 1.2*max(W,H) initialization, not the all-anchor BA solution.
        if not np.allclose(params, [2304., 540., 960., 0.]):
            raise ValueError("Unexpected initial camera params; fold independence not established")
        info = {"input_anchor_indices": sorted(frame_no(n) for k,n in rows if k in use),
                "verified_train_pairs": db.execute("SELECT COUNT(*) FROM two_view_geometries WHERE rows>0").fetchone()[0],
                "initial_simple_radial": params.tolist()}
    return info


def fold_map(out, fold, key, threads):
    d = out / "cache" / ("maps-" + key[:16]) / f"fold{fold['fold']}"
    d.mkdir(parents=True, exist_ok=True)
    result = d / "result.json"
    if result.exists():
        return load(result)
    db = d / "filtered.db"
    info = filtered_db(db, set(fold["train"]))
    sparse = d / "sparse"
    sparse.mkdir(exist_ok=True)
    opts = pc.IncrementalPipelineOptions()
    opts.num_threads = threads
    opts.random_seed = 17
    opts.ba_use_gpu = False
    opts.extract_colors = False
    opts.image_names = [f"frame_{i:04d}.jpg" for i in info["input_anchor_indices"]]
    solutions = pc.incremental_mapping(db, TRAIN, sparse, options=opts)
    info["component_sizes"] = {str(i): len(r.images) for i,r in solutions.items()}
    if solutions:
        i, model = max(solutions.items(), key=lambda p: len(p[1].images))
        info["model"] = str(sparse / str(i))
        info["registered_anchor_indices"] = sorted(frame_no(x.name) for x in model.images.values())
        if not set(info["registered_anchor_indices"]).issubset(fold["train"]):
            raise RuntimeError("Fold mapper admitted a nontraining image")
        info["camera_simple_radial"] = next(iter(model.cameras.values())).params.tolist()
        info["points"] = len(model.points3D)
        info["mean_ba_reprojection_px"] = model.compute_mean_reprojection_error()
    else:
        info["model"] = None
    info["bundle_adjustment"] = "CPU incremental SfM with joint local/global BA on restricted sparse train anchors only, not a dense joint BA"
    save(result, info)
    return info
