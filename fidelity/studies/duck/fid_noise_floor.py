"""HISTORICAL DUCK STUDY ONLY: reproduces the original duck fidelity study; not part of the generic lane.
Requires --duck-workspace DIR (or OPENCAMERA3D_DUCK_WORKSPACE) for the historical inputs and FID_CAPTURE_MANIFEST
pointing at a duck manifest built by duck_manifest.py; outputs go to that manifest's NEW work_dir (the frozen
historical directory is never written). Duck numbers are historical results.

Estimator agreement (noise floor) between the two EVALUATION normal estimators + the 3-frame sample figure.

Reads the cached normals of marigold and stablenormal (fid_estimators.py run ...), compares them per pixel over the photo
object mask on the benchmark frames, and writes
  benchmark/estimator_noise_floor.json   median / p90 angular difference (pooled and per frame, plus QC-stratified)
  benchmark/estimators_sample.png        photo | estimator A | estimator B | MoGe-2 | posterior (RGB-encoded normals)
MoGe-2 is never compared with the evaluation estimators (it is reserved for fitting); it only appears in the figure.
The posterior appears only in the figure.

  python fid_noise_floor.py [--frames 690,126,304]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _duck  # noqa: E402,F401  (historical duck study only: consumes --duck-workspace)
import fid_axis_verify as av  # noqa: E402
import fid_estimators as fe  # noqa: E402
from fid_common import FID, Rig, jdump  # noqa: E402

BENCH = FID / "benchmark"
A, B = "marigold", "stablenormal"
BIN = 0.1  # degrees
QC = av.QC_SIL


def load(name, i):
    d = np.load(fe.CACHE / name / f"{i:06d}.npz")
    return d["normals"].astype(np.float32), float(d["sil_score"])


def hist_stats(h):
    c = np.cumsum(h)
    n = c[-1]
    if n == 0:
        return {"pixels": 0, "median_deg": None, "p90_deg": None, "mean_deg": None}
    edges = np.arange(len(h) + 1) * BIN
    mid = (edges[:-1] + edges[1:]) / 2
    q = lambda p: float(np.interp(p * n, np.r_[0, c], edges))
    return {"pixels": int(n), "median_deg": q(0.5), "p75_deg": q(0.75), "p90_deg": q(0.9), "p95_deg": q(0.95),
            "mean_deg": float((h * mid).sum() / n)}


def pairwise(rig, folds, frames):
    nb = int(180 / BIN)
    h_all, h_int = np.zeros(nb), np.zeros(nb)
    per = {}
    for k, i in enumerate(frames):
        a, sa = load(A, i)
        b, sb = load(B, i)
        x0, y0, x1, y1 = folds["frames"][str(i)]["crop"]
        m = rig.mask(i)[y0:y1, x0:x1].astype(np.uint8)
        mi = cv2.erode(m, np.ones((15, 15), np.uint8)).astype(bool)
        m = m.astype(bool)
        a /= np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-8)
        b /= np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-8)
        ang = np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))
        hm = np.bincount(np.minimum((ang[m] / BIN).astype(int), nb - 1), minlength=nb).astype(np.float64)
        hi = np.bincount(np.minimum((ang[mi] / BIN).astype(int), nb - 1), minlength=nb).astype(np.float64)
        per[i] = {"hist": hm, "hist_interior": hi, "sil_" + A: sa, "sil_" + B: sb,
                  "median_deg": float(np.median(ang[m])), "p90_deg": float(np.percentile(ang[m], 90)), "mean_deg": float(ang[m].mean()),
                  "mask_pixels": int(m.sum())}
        if k % 50 == 0:
            print(f"  {k + 1}/{len(frames)} frame {i}: median {per[i]['median_deg']:.1f} p90 {per[i]['p90_deg']:.1f}", flush=True)
    return per


def block(per, ids):
    if not ids:
        return {"frames": 0}
    h = sum(per[i]["hist"] for i in ids)
    hi = sum(per[i]["hist_interior"] for i in ids)
    med = np.array([per[i]["median_deg"] for i in ids])
    p90 = np.array([per[i]["p90_deg"] for i in ids])
    return {"frames": len(ids), "pooled_object_mask": hist_stats(h), "pooled_interior_15px_eroded": hist_stats(hi),
            "per_frame_median_deg": {"p10": float(np.percentile(med, 10)), "median": float(np.median(med)), "p90": float(np.percentile(med, 90))},
            "per_frame_p90_deg": {"p10": float(np.percentile(p90, 10)), "median": float(np.median(p90)), "p90": float(np.percentile(p90, 90))}}


def clean(o):
    """NaN -> None so the JSON stays strictly valid (a NaN silhouette score means no confident in-plane normals in the band)."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, float) and o != o:
        return None
    return o


def noise_floor(rig, folds):
    frames = [i for i in folds["bench_frames"] if (fe.CACHE / A / f"{i:06d}.npz").is_file() and (fe.CACHE / B / f"{i:06d}.npz").is_file()]
    print(f"{len(frames)} / {len(folds['bench_frames'])} bench frames have both caches", flush=True)
    per = pairwise(rig, folds, frames)
    both = [i for i in frames if per[i]["sil_" + A] >= QC and per[i]["sil_" + B] >= QC]
    only_b = [i for i in frames if per[i]["sil_" + A] < QC <= per[i]["sil_" + B]]
    out = {
        "estimator_A": A, "estimator_B": B,
        "estimator_A_settings": fe.SETTINGS[A], "estimator_B_settings": fe.SETTINGS[B],
        "excluded": "moge2 (reserved for fitting) and the posterior are never part of this comparison",
        "metric": "per-pixel angle (deg) between unit normals in OpenCV camera convention; pixels = photo object mask (rig.mask) inside the 1024x1024 crop",
        "bench_frames_requested": len(folds["bench_frames"]), "bench_frames_used": len(frames),
        "all_frames": block(per, frames),
        "both_pass_silhouette_qc": block(per, both),
        "qc": {"definition": f"fid_estimators.silhouette_score >= {QC} (posterior-free; inverted/uninformative maps score <= ~0.3)",
               "frames_pass_" + A: int(sum(per[i]["sil_" + A] >= QC for i in frames)),
               "frames_pass_" + B: int(sum(per[i]["sil_" + B] >= QC for i in frames)),
               "frames_pass_both": len(both), "frames_" + A + "_fails_" + B + "_passes": len(only_b),
               "silhouette_median_" + A: float(np.nanmedian([per[i]["sil_" + A] for i in frames])),
               "silhouette_median_" + B: float(np.nanmedian([per[i]["sil_" + B] for i in frames])),
               "frames_with_undefined_silhouette_" + A: int(sum(per[i]["sil_" + A] != per[i]["sil_" + A] for i in frames)),
               "frames_with_undefined_silhouette_" + B: int(sum(per[i]["sil_" + B] != per[i]["sil_" + B] for i in frames)),
               "note": "undefined (null) = fewer than one band pixel with in-plane normal magnitude > 0.3, i.e. a flat map; treated as failing QC"},
        "per_frame": {str(i): {k: v for k, v in per[i].items() if not k.startswith("hist")} for i in frames}}
    out = clean(out)
    jdump(out, BENCH / "estimator_noise_floor.json")
    a, q = out["all_frames"]["pooled_object_mask"], out["both_pass_silhouette_qc"].get("pooled_object_mask")
    print(f"all frames: median {a['median_deg']:.1f} p90 {a['p90_deg']:.1f} mean {a['mean_deg']:.1f}")
    if q:
        print(f"both pass QC ({len(both)} frames): median {q['median_deg']:.1f} p90 {q['p90_deg']:.1f} mean {q['mean_deg']:.1f}")
    return out


def enc(n, m=None):
    """RGB (displayed as BGR for cv2) encoding of OpenCV-convention normals: R=x right, G=-y (up), B=-z (toward camera)."""
    rgb = np.stack([n[..., 0], -n[..., 1], -n[..., 2]], -1) * 0.5 + 0.5
    img = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)[..., ::-1].copy()
    if m is not None:
        img[~m] = (40, 40, 40)
    return img


def figure(rig, folds, frames, nf):
    size = 384
    mesh, caster, fn = av.posterior_setup()
    heads = ["photo", f"A: {A}", f"B: {B}", "MoGe-2 (fit reserve)", "posterior (GT)"]
    rows = []
    for i in frames:
        x0, y0, x1, y1 = box = folds["frames"][str(i)]["crop"]
        m = rig.mask(i)[y0:y1, x0:x1]
        photo = fe.frame_crop(rig, folds, i)
        tiles = [photo]
        scores = {}
        for name in (A, B, "moge2"):
            n, s = load(name, i)
            scores[name] = s
            tiles.append(enc(n, m))
        g, hit = av.camera_normals(caster, fn, rig, i, box)
        tiles.append(enc(g, hit))
        tiles = [cv2.resize(t, (size, size), interpolation=cv2.INTER_AREA) for t in tiles]
        label = f"frame {i}  az {folds['frames'][str(i)]['az']:.0f} el {folds['frames'][str(i)]['el']:.0f}"
        cv2.putText(tiles[0], label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        for t, name in zip(tiles[1:4], (A, B, "moge2")):
            cv2.putText(t, f"sil {scores[name]:+.2f}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(np.hstack(tiles))
    head = np.full((28, size * 5, 3), 20, np.uint8)
    for k, h in enumerate(heads):
        cv2.putText(head, h, (k * size + 6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    foot = np.full((28, size * 5, 3), 20, np.uint8)
    cv2.putText(foot, "RGB = (nx, -ny, -nz)*0.5+0.5, OpenCV camera frame (R: right, G: up, B: toward camera); sil = posterior-free silhouette QC",
                (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    img = np.vstack([head] + rows + [foot])
    cv2.imwrite(str(BENCH / "estimators_sample.png"), img)
    print("wrote", BENCH / "estimators_sample.png", img.shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="690,126,304", help="3 frame ids for the figure (need all four caches)")
    ap.add_argument("--skip-noise", action="store_true")
    a = ap.parse_args()
    rig = Rig()
    folds = json.load(open(fe.FOLDS))
    if not a.skip_noise:
        noise_floor(rig, folds)
    figure(rig, folds, [int(x) for x in a.frames.split(",")], 3)


if __name__ == "__main__":
    main()
