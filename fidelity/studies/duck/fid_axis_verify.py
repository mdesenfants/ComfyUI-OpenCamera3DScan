"""HISTORICAL DUCK STUDY ONLY: reproduces the original duck fidelity study; not part of the generic lane.
Requires --duck-workspace DIR (or OPENCAMERA3D_DUCK_WORKSPACE) for the historical inputs and FID_CAPTURE_MANIFEST
pointing at a duck manifest built by duck_manifest.py; outputs go to that manifest's NEW work_dir (the frozen
historical directory is never written). Duck numbers are historical results.

Data-driven axis-convention check for the monocular normal estimators.

For ~12 diverse benchmark frames the POSTERIOR GLB (coarse, only used here as a sign/axis reference) is ray cast,
its face normals are rotated into the camera frame (sign chosen so z<0, i.e. facing the camera, OpenCV convention),
and each estimator's RAW output is compared against it under all 48 signed axis permutations.
The posterior is used for nothing else. As a posterior-free cross-check, each estimator's in-plane normals are also compared
with the outward 2D silhouette normal of the photo mask (fid_estimators.silhouette_score); frames where the adopted transform
passes that QC (>= 0.5) are re-evaluated separately, because the diffusion estimators occasionally return an inverted or
uninformative map that would otherwise bias a pooled vote towards a hedging transform.

  python fid_axis_verify.py [--frames 12]  ->  benchmark/axis_verification.json
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _duck  # noqa: E402,F401  (historical duck study only: consumes --duck-workspace)
import fid_estimators as fe  # noqa: E402
from _duck import POSTERIOR  # noqa: E402
from fid_common import FID, Caster, Rig, jdump, load_mesh  # noqa: E402

OUT = FID / "benchmark" / "axis_verification.json"
PERMS = list(itertools.permutations(range(3)))
SIGNS = list(itertools.product((1, -1), repeat=3))
TRANSFORMS = [(p, s) for p in PERMS for s in SIGNS]  # 48


def describe(perm, sign):
    names = "xyz"
    return "(" + ", ".join(("-" if s < 0 else "") + names[p] for p, s in zip(perm, sign)) + ")"


def posterior_setup():
    mesh = load_mesh(POSTERIOR)
    return mesh, Caster(mesh), np.asarray(mesh.face_normals, np.float64)


def smoothed_face_normals(mesh, rings=2):
    """Diagnostic only: face normals averaged over `rings` rings of face adjacency."""
    import scipy.sparse as sp
    n = len(mesh.faces)
    adj = np.asarray(mesh.face_adjacency)
    A = sp.coo_matrix((np.ones(len(adj) * 2), (np.r_[adj[:, 0], adj[:, 1]], np.r_[adj[:, 1], adj[:, 0]])), shape=(n, n)).tocsr()
    A = A + sp.identity(n)
    fn = np.asarray(mesh.face_normals, np.float64)
    for _ in range(rings):
        fn = A @ fn
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    return fn


def camera_normals(caster, face_normals, rig, i, box):
    """True visible-surface normals of the mesh in the OpenCV camera frame for crop `box`, plus hit mask. z<0 by construction."""
    t_hit, fid = caster.depth(rig, i)
    x0, y0, x1, y1 = box
    t_hit, fid = t_hit[y0:y1, x0:x1], fid[y0:y1, x0:x1]
    hit = np.isfinite(t_hit) & (fid >= 0) & (fid < len(face_normals))
    n = np.zeros(fid.shape + (3,), np.float32)
    R = rig.E[i][:3, :3]
    nc = face_normals[np.where(hit, fid, 0)] @ R.T
    nc[nc[..., 2] > 0] *= -1  # outward normals of visible faces point to the camera (z<0)
    n[hit] = nc[hit]
    return n, hit


def pick_frames(folds, rig, count):
    """Farthest-point sampling on the (azimuth, elevation) sphere over benchmark frames with an 'ok' mask."""
    ids = [i for i in folds["bench_frames"] if rig.status(i) == "ok" and i in rig.E]
    az = np.radians([folds["frames"][str(i)]["az"] for i in ids])
    el = np.radians([folds["frames"][str(i)]["el"] for i in ids])
    v = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], 1)
    chosen = [int(np.argmax(el))]
    d = np.arccos(np.clip(v @ v[chosen[0]], -1, 1))
    while len(chosen) < count:
        j = int(np.argmax(d))
        chosen.append(j)
        d = np.minimum(d, np.arccos(np.clip(v @ v[j], -1, 1)))
    return [ids[j] for j in chosen]


def evaluate(raws, gts, valid, frame_idx, nfr):
    """Mean angular error (deg) of every transform on pooled valid pixels, plus per-frame means."""
    raw = np.concatenate([r[m] for r, m in zip(raws, valid)]).astype(np.float32)
    gt = np.concatenate([g[m] for g, m in zip(gts, valid)]).astype(np.float32)
    raw /= np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-8)
    res = []
    for perm, sign in TRANSFORMS:
        t = raw[:, list(perm)] * np.array(sign, np.float32)
        ang = np.degrees(np.arccos(np.clip((t * gt).sum(1), -1, 1)))
        per = np.bincount(frame_idx, weights=ang, minlength=nfr) / np.maximum(np.bincount(frame_idx, minlength=nfr), 1)
        res.append({"perm": perm, "sign": sign, "name": describe(perm, sign), "mean_deg": float(ang.mean()),
                    "median_deg": float(np.median(ang)), "per_frame_mean_deg": per.tolist()})
    return res


XY_VARIANTS = {"(x,y)": (1, 1), "(-x,-y)": (-1, -1), "(-x,y)": (-1, 1), "(x,-y)": (1, -1)}
QC_SIL = 0.5  # a frame "passes" for an estimator when the adopted transform gives a silhouette score >= this


def silhouette_xy(raw, mask, sx, sy):
    r = np.asarray(raw, np.float32) * np.array([sx, sy, 1], np.float32)
    r /= np.maximum(np.linalg.norm(r, axis=-1, keepdims=True), 1e-8)
    return fe.silhouette_score(r, mask)[0]


def summarise(raws, gts, gts_s, valid, keep_all=True):
    """Pooled 48-transform evaluation over the given frames (list of per-frame raw maps / GT / valid masks)."""
    n = len(raws)
    frame_idx = np.concatenate([np.full(int(v.sum()), k) for k, v in enumerate(valid)])
    res = evaluate(raws, gts, valid, frame_idx, n)
    order = sorted(range(48), key=lambda k: res[k]["mean_deg"])
    pf = np.array([r["per_frame_mean_deg"] for r in res])  # 48 x frames
    best, run = res[order[0]], res[order[1]]
    out = {
        "chosen_perm": best["perm"], "chosen_sign": best["sign"], "chosen_name": best["name"],
        "best_mean_deg": best["mean_deg"], "best_median_deg": best["median_deg"],
        "runner_up_name": run["name"], "runner_up_perm": run["perm"], "runner_up_sign": run["sign"],
        "runner_up_mean_deg": run["mean_deg"], "margin_deg": run["mean_deg"] - best["mean_deg"],
        "frames_where_chosen_is_best": int((pf.argmin(0) == order[0]).sum()), "n_frames": n,
        "per_frame_best_mean_deg": best["per_frame_mean_deg"],
        "per_frame_winner": [res[k]["name"] for k in pf.argmin(0)],
        "top5": [{"name": res[k]["name"], "mean_deg": res[k]["mean_deg"]} for k in order[:5]],
        "all_48_mean_deg": {r["name"]: r["mean_deg"] for r in res}}
    if keep_all:
        res_s = evaluate(raws, gts_s, valid, frame_idx, n)
        order_s = sorted(range(48), key=lambda k: res_s[k]["mean_deg"])
        out.update({
            "smoothed_gt_best_name": res_s[order_s[0]]["name"], "smoothed_gt_best_mean_deg": res_s[order_s[0]]["mean_deg"],
            "smoothed_gt_runner_up_mean_deg": res_s[order_s[1]]["mean_deg"],
            "identity_mean_deg": next(r["mean_deg"] for r in res if r["perm"] == (0, 1, 2) and r["sign"] == (1, 1, 1)),
            "per_frame_mean_deg_all_48": {r["name"]: r["per_frame_mean_deg"] for r in res}})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--erode", type=int, default=7, help="px erosion of the photo mask to avoid boundary misalignment")
    a = ap.parse_args()
    rig = Rig()
    folds = json.load(open(fe.FOLDS))
    mesh, caster, fn_raw = posterior_setup()
    fn_smooth = smoothed_face_normals(mesh)
    frames = pick_frames(folds, rig, a.frames)
    crops, gts, gts_s, valid, boxes = [], [], [], [], []
    for i in frames:
        box = folds["frames"][str(i)]["crop"]
        g, hit = camera_normals(caster, fn_raw, rig, i, box)
        gs, _ = camera_normals(caster, fn_smooth, rig, i, box)
        m = rig.mask(i)[box[1]:box[3], box[0]:box[2]].astype(np.uint8)
        m = cv2.erode(m, np.ones((a.erode, a.erode), np.uint8)).astype(bool)
        crops.append(fe.frame_crop(rig, folds, i)); gts.append(g); gts_s.append(gs); valid.append(hit & m); boxes.append(box)
        print(f"frame {i}: az={folds['frames'][str(i)]['az']:.0f} el={folds['frames'][str(i)]['el']:.0f} valid px={int((hit & m).sum())}", flush=True)
    frame_idx = np.concatenate([np.full(int(v.sum()), k) for k, v in enumerate(valid)])
    report = {"frames": frames, "n_frames": len(frames), "valid_pixels": int(len(frame_idx)), "erode_px": a.erode,
              "gt": "POSTERIOR face normals, camera frame (OpenCV), sign so z<0; smoothed = 2-ring face-adjacency average (diagnostic)",
              "frame_az_el": {str(i): [folds["frames"][str(i)]["az"], folds["frames"][str(i)]["el"]] for i in frames},
              "estimators": {}}
    sys.path.insert(0, str(fe.NODES))
    from orbit_batch import exclusive
    raw_fns = {"marigold": fe.marigold_normals_raw, "stablenormal": fe.stablenormal_raw, "moge2": fe.moge2_normals_raw}
    with exclusive(fe.LOCK, wait_seconds=4 * 3600), fe.VramMonitor() as mon:
        for name, fn in raw_fns.items():
            t0 = time.time()
            raws = []
            for c in crops:
                raws += fn([c])
            fe.unload()
            block = summarise(raws, gts, gts_s, valid)
            sil = {k: [silhouette_xy(r, rig.mask(i)[b[1]:b[3], b[0]:b[2]], sx, sy) for r, i, b in zip(raws, frames, boxes)]
                   for k, (sx, sy) in XY_VARIANTS.items()}
            ad = fe.AXIS[name]
            ad_name = describe(ad["perm"], ad["sign"])
            ad_sil = [fe.silhouette_score(fe.apply_axis(r, ad["perm"], ad["sign"]), rig.mask(i)[b[1]:b[3], b[0]:b[2]])[0]
                      for r, i, b in zip(raws, frames, boxes)]
            good = [k for k, s in enumerate(ad_sil) if s >= QC_SIL]
            block.update({
                "silhouette_xy_variants_mean": {k: float(np.mean(v)) for k, v in sil.items()},
                "silhouette_xy_variants_per_frame": sil,
                "adopted": ad_name, "adopted_silhouette_per_frame": ad_sil,
                "adopted_equals_pooled_winner": ad_name == block["chosen_name"],
                "qc_threshold": QC_SIL, "qc_passing_frames": [frames[k] for k in good]})
            if len(good) >= 3:
                block["qc_subset"] = summarise([raws[k] for k in good], [gts[k] for k in good], [gts_s[k] for k in good],
                                               [valid[k] for k in good], keep_all=False)
            block["seconds"] = time.time() - t0
            report["estimators"][name] = block
            print(f"{name}: pooled best {block['chosen_name']} {block['best_mean_deg']:.1f} deg, runner-up {block['runner_up_name']} "
                  f"{block['runner_up_mean_deg']:.1f} (margin {block['margin_deg']:.1f}), best on {block['frames_where_chosen_is_best']}/"
                  f"{len(frames)} frames | adopted {ad_name}, QC-passing {len(good)}/{len(frames)}", flush=True)
            if "qc_subset" in block:
                q = block["qc_subset"]
                print(f"   QC subset: best {q['chosen_name']} {q['best_mean_deg']:.1f}, runner-up {q['runner_up_name']} "
                      f"{q['runner_up_mean_deg']:.1f} (margin {q['margin_deg']:.1f}), best on {q['frames_where_chosen_is_best']}/{q['n_frames']}", flush=True)
        report["peak_vram_whole_device_mib"] = mon.peak
    jdump(report, OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
