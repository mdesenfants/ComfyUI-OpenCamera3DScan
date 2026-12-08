"""Fidelity benchmark v1: native-resolution, held-out, anti-blob scoring of any mesh against a Scene.

A Scene supplies per-frame crops (photo, mask, estimator normals/depth, highlight, optional feature ROI); the real
scene reads the capture named by the fid_capture_v1 manifest. Feature ROI metrics (photo_<feature>) exist only when the
manifest supplies feature_boxes; they are never required.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from fid_common import BENCH, CROP, FID, MANIFEST, Rig, assert_train_only, jdump  # noqa: E402
from fid_metrics import (S, Perceptual, depth_edge_metrics, normal_metrics, photo_metrics,  # noqa: E402
                         silhouette_metrics, unit)
from fid_render import MeshRender  # noqa: E402

FEATURE = next(iter(MANIFEST.feature_boxes), None)
SETTINGS = dict(
    version="fid_bench_v1",
    crop=CROP,
    n_train_neighbours=4,
    neighbour_sigma_deg=30.0,
    vis_rel_tol=0.012,
    min_composite_weight=0.1,
    gain_clip=(0.6, 1.6),
    train_depth_step=2,
    metrics=S,
    feature=FEATURE,
    feature_roi_pad=0.4,
    est_sil_min=0.5,  # posterior-free silhouette QC of an estimator's normal map; below (or NaN) the frame is invalid for it
)


class RealScene:
    """Photos, masks, monocular-estimator caches and optional feature boxes of the capture (crop-space arrays)."""

    def __init__(self, rig, est_names=("marigold", "stablenormal"), depth_name="da3"):
        self.rig = rig
        self.est_names = est_names
        self.depth_name = depth_name
        self.feature_name = FEATURE
        self.feature = dict(MANIFEST.feature_boxes.get(FEATURE, {})) if FEATURE else {}
        self._photo = {}

    def photo(self, i, box):
        if i not in self._photo:
            if len(self._photo) > 40:
                self._photo.pop(next(iter(self._photo)))
            self._photo[i] = self.rig.image(i)
        im = self._photo[i]
        return im[box[1]:box[3], box[0]:box[2]]

    def mask(self, i, box):
        return self.rig.mask(i)[box[1]:box[3], box[0]:box[2]]

    @staticmethod
    def _load(name, i, box):
        z = np.load(FID / "cache" / name / f"{i:06d}.npz")
        assert tuple(int(v) for v in z["crop_box"]) == tuple(box), (name, i)
        if "normals" in z.files:
            n = z["normals"].astype(np.float32)
            ln = np.linalg.norm(n, axis=-1)
            valid = np.isfinite(ln) & (ln > 0.5)
            sil = float(z["sil_score"]) if "sil_score" in z.files else float("nan")
            if not sil >= SETTINGS["est_sil_min"]:  # also rejects NaN (flat or inverted maps)
                valid = np.zeros_like(valid)
            return dict(normal=n / np.maximum(ln, 1e-9)[..., None], valid=valid)
        d = z["depth"].astype(np.float32)
        return dict(depth=d, valid=np.isfinite(d) & (d > 0))

    def est(self, i, box):
        a = self._load(self.est_names[0], i, box)
        b = self._load(self.est_names[1], i, box)
        d = self._load(self.depth_name, i, box)
        return dict(nA=a["normal"], vA=a["valid"], nB=b["normal"], vB=b["valid"], z=d["depth"], vz=d["valid"])

    def highlight(self, i, box):
        im = self.photo(i, box)
        mk = self.mask(i, box)
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        hl = ((hsv[..., 2] > 235) & (hsv[..., 1] < 110)) | (g > 245)
        hl &= cv2.dilate(mk.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        return cv2.dilate(hl.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

    def feature_roi(self, i, box):
        bb = self.feature.get(i)
        if bb is None:
            return None
        x0, y0, x1, y1 = bb
        pw, ph = (x1 - x0) * SETTINGS["feature_roi_pad"], (y1 - y0) * SETTINGS["feature_roi_pad"]
        r = np.zeros((box[3] - box[1], box[2] - box[0]), bool)
        xa, ya = int(max(x0 - pw - box[0], 0)), int(max(y0 - ph - box[1], 0))
        xb, yb = int(min(x1 + pw - box[0], r.shape[1])), int(min(y1 + ph - box[1], r.shape[0]))
        if xb <= xa or yb <= ya:
            return None
        r[ya:yb, xa:xb] = True
        return r


def cam_dir(rig, i, centre):
    v = rig.center(i) - centre
    return v / np.linalg.norm(v)


class Scorer:
    def __init__(self, rig, scene, folds, perc=None):
        self.rig, self.scene, self.folds = rig, scene, folds
        self.perc = perc
        self.centre = np.array(folds["orbit_center_world"])
        self._dirs = {i: cam_dir(rig, i, self.centre) for i in rig.E}
        self.boxes = {int(k): tuple(v["crop"]) for k, v in folds["frames"].items()}

    def neighbours(self, i, train):
        t = np.array(train)
        d = np.stack([self._dirs[j] for j in t])
        ang = np.degrees(np.arccos(np.clip(d @ self._dirs[i], -1, 1)))
        o = np.argsort(ang)[: SETTINGS["n_train_neighbours"]]
        return [(int(t[k]), float(ang[k])) for k in o]

    def composite(self, mr, i, box, r, photo, mask, hl, train, cache):
        rig = self.rig
        X = mr.world_points(rig, i, box, r["depth"])
        nw = r["normal"] @ rig.E[i][:3, :3]  # camera -> world normals
        acc = np.zeros(photo.shape, np.float32)
        wsum = np.zeros(photo.shape[:2], np.float32)
        Xf = X.reshape(-1, 3)
        used = []
        for j, ang in self.neighbours(i, train):
            bj = self.boxes[j]
            if j not in cache:
                st = SETTINGS["train_depth_step"]
                cache[j] = mr.render(rig, j, bj, step=st, normals=False)["depth"]
                if len(cache) > 60:
                    cache.pop(next(iter(cache)))
            dj = cache[j]
            uv, z = rig.project(Xf, j)
            u = (uv[:, 0] - bj[0]).reshape(photo.shape[:2])
            v = (uv[:, 1] - bj[1]).reshape(photo.shape[:2])
            z = z.reshape(photo.shape[:2])
            st = SETTINGS["train_depth_step"]
            inb = (u >= 0) & (u < bj[2] - bj[0] - 1) & (v >= 0) & (v < bj[3] - bj[1] - 1) & (z > 0) & r["hit"]
            ui = np.clip(np.rint(u / st).astype(int), 0, dj.shape[1] - 1)
            vi = np.clip(np.rint(v / st).astype(int), 0, dj.shape[0] - 1)
            vis = inb & np.isfinite(dj[vi, ui]) & (np.abs(dj[vi, ui] - z) < SETTINGS["vis_rel_tol"] * z)
            cosv = np.clip((nw * self._dirs[j]).sum(-1), 0, 1)  # approx: view direction ~ camera direction
            w = (vis * cosv * np.exp(-((ang / SETTINGS["neighbour_sigma_deg"]) ** 2))).astype(np.float32)
            if w.sum() < 50:
                continue
            pj = self.scene.photo(j, bj)
            warp = cv2.remap(pj, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR).astype(np.float32)
            ov = (w > 0.05) & mask & ~hl
            if ov.sum() > 200:
                g = np.median(photo[ov].astype(np.float32) / np.maximum(warp[ov], 1.0), axis=0)
                warp *= np.clip(g, *SETTINGS["gain_clip"])[None, None]
            acc += warp * w[..., None]
            wsum += w
            used.append(j)
        valid = (wsum > SETTINGS["min_composite_weight"]) & mask & r["hit"]
        comp = photo.copy()
        comp[valid] = np.clip(acc[valid] / wsum[valid, None], 0, 255).astype(np.uint8)
        return comp, valid, used

    def score_frame(self, mr, i, fold_name, cache):
        rig, sc = self.rig, self.scene
        box = self.boxes[i]
        train = self.folds["folds"][fold_name]["train_frames"]
        photo, mask, hl = sc.photo(i, box), sc.mask(i, box), sc.highlight(i, box)
        r = mr.render(rig, i, box)
        row = dict(frame=i, fold=fold_name)
        row.update(silhouette_metrics(r["hit"], mask))
        e = sc.est(i, box)
        roi_fn = getattr(sc, "feature_roi", None)
        roi = roi_fn(i, box) if roi_fn is not None else None
        row["normals"] = normal_metrics(r["normal"], r["hit"], e["nA"], e["vA"], e["nB"], e["vB"], mask, hl, roi)
        row["depth_edges"] = depth_edge_metrics(r["depth"], r["hit"], e["z"], e["vz"], mask)
        comp, valid, used = self.composite(mr, i, box, r, photo, mask, hl, train, cache)
        row["coverage"] = float(valid.sum() / max(mask.sum(), 1))
        row["train_neighbours"] = used
        if self.perc is not None:
            with self.perc.session():
                row["photo"] = photo_metrics(comp, photo, mask, self.perc)
                if roi is not None:
                    name = getattr(sc, "feature_name", None) or "feature"
                    row[f"photo_{name}"] = photo_metrics(comp, photo, mask & roi, self.perc, tight_pad=8)
        return row


def flatten(row, prefix=""):
    out = {}
    for k, v in row.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        elif isinstance(v, (int, float, np.floating, np.integer, bool)) and not isinstance(v, bool):
            out[key] = float(v)
    return out


def aggregate(rows, n_boot=400, block=8, seed=0):
    """Mean +/- 95% CI per flattened metric; bootstrap over contiguous blocks of frames (they are correlated)."""
    rows = sorted(rows, key=lambda r: r["frame"])
    flat = [flatten(r) for r in rows]
    keys = sorted({k for f in flat for k in f})
    blocks = [list(range(s, min(s + block, len(rows)))) for s in range(0, len(rows), block)]
    rng = np.random.default_rng(seed)
    out = {}
    for k in keys:
        vals = np.array([f.get(k, np.nan) for f in flat])
        if np.isfinite(vals).sum() < 3:
            continue
        mean = float(np.nanmean(vals))
        bs = []
        for _ in range(n_boot):
            idx = np.concatenate([blocks[b] for b in rng.integers(0, len(blocks), len(blocks))])
            bs.append(np.nanmean(vals[idx]))
        out[k] = dict(mean=mean, lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                      n=int(np.isfinite(vals).sum()))
    return out


def score_mesh(mesh, name, scene, rig, folds, fold_names, stride=1, perc=None, log=print):
    per_fold = isinstance(mesh, str) and "{fold}" in mesh  # per-fold train-only meshes, e.g. hull_{fold}.ply
    mr = None if per_fold else MeshRender(mesh)
    sc = Scorer(rig, scene, folds, perc)
    res = dict(name=name, settings=SETTINGS, capture=dict(id=MANIFEST.capture_id, sha256=MANIFEST.capture_sha256,
                                                          manifest_sha256=MANIFEST.sha256), folds={})
    for fn in fold_names:
        if fn == "ALL" or fn not in folds["folds"]:
            raise ValueError(f"fold {fn!r} is not a held-out fold of this capture ({sorted(folds['folds'])})")
        fd = folds["folds"][fn]
        frames = fd["test_frames"][::stride]
        assert_train_only(fd["train_frames"], fd, f"bench {fn}")
        if per_fold:
            mr = MeshRender(mesh.format(fold=fn))
        cache, rows, t0 = {}, [], time.time()
        for i in frames:
            rows.append(sc.score_frame(mr, i, fn, cache))
        log(f"[{name}] fold {fn}: {len(rows)} frames in {time.time() - t0:.0f}s")
        res["folds"][fn] = dict(frames=frames, rows=rows, aggregate=aggregate(rows))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--folds", default=None, help="comma list (default: every fold in folds.json)")
    ap.add_argument("--stride", type=int, default=1, help="subsample of the fold's estimator-cached test frames")
    ap.add_argument("--no-photo", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rig = Rig()
    folds = json.load(open(BENCH / "folds.json"))
    perc = None if a.no_photo else Perceptual()
    scene = RealScene(rig)
    names = a.folds.split(",") if a.folds else list(folds["folds"])
    res = score_mesh(a.mesh, a.name, scene, rig, folds, names, a.stride, perc)
    out = Path(a.out) if a.out else BENCH / "scores" / f"{a.name}.json"
    jdump(res, out)
    print("wrote", out)


if __name__ == "__main__":
    main()
