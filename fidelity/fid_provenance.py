"""Per-vertex provenance, uncertainty and photo colour for a fidelity candidate mesh.

  fid_provenance.py --mesh MESH --out DIR [--frames A0:train|A0:test|all] [--max-frames 150]
                    [--prior-ply PRIOR.ply --spread prior_vertex_spread.npy] [--glb out.glb] [--ensure-normals]

For every vertex the script counts the frames that really see it (z-buffer test against the mesh itself, facing > 0.3),
compares the vertex normal with the independent MoGe-2 monocular normals (never the benchmark's evaluation estimators),
checks that it projects inside the photo mask, and samples a photo colour from the most frontal views.
--ensure-normals computes missing MoGe-2 normals for the selected frames first (fid_estimators.py, under the GPU lock).

Provenance codes (_PROVENANCE):
  0 measured        >= 3 frames see it, median normal error <= 22 deg, silhouette-consistent
  1 measured+prior  >= 1 frame sees it and the median normal error is <= 35 deg, but the evidence is thinner
  2 prior-only      never seen, or seen but the photos do not confirm it (generative-prior or regularised surface)
Uncertainty is the ensemble spread of the TRELLIS prior (std of the fused SDF at the nearest prior vertex), in the
capture's world units; it is NOT a calibrated credible interval and is not defined where no prior spread exists.
The visibility depth tolerance defaults to 4 pixels at the median camera distance (scene-scaled; --depth-tol overrides).
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from fid_common import BENCH, FID, H, MANIFEST, W, Caster, Rig, assert_train_only, jdump, load_mesh  # noqa: E402

CACHE = FID / "cache"
STEP = 3
DEPTH_TOL_PX = 4.0  # visibility tolerance in pixels at the median camera distance (0.02 units on the historical duck)
FACING_MIN = 0.3
CODES = {0: "measured", 1: "measured+prior", 2: "prior-only"}


def load_folds():
    import fid_allfold
    return fid_allfold.inject(json.load(open(BENCH / "folds.json")))


def select_frames(rig, spec, max_frames, folds=None):
    usable = set(rig.capture.usable_status)
    if spec == "all":
        ids = [i for i in sorted(rig.E) if rig.status(i) in usable]
    else:
        folds = folds or load_folds()
        fold, which = spec.split(":")
        ids = [i for i in folds["folds"][fold][f"{which}_frames"] if i in rig.E and rig.status(i) in usable]
        if which == "train" and fold != "ALL":
            assert_train_only(ids, folds["folds"][fold], f"provenance {fold}")
    if len(ids) > max_frames:
        ids = [ids[k] for k in np.linspace(0, len(ids) - 1, max_frames).round().astype(int)]
    return ids


def auto_depth_tol(rig, mesh, frames, px=DEPTH_TOL_PX):
    """px pixels expressed in world units at the median distance between the cameras and the mesh centre."""
    c = np.asarray(mesh.vertices, np.float64).mean(0)
    d = np.median([np.linalg.norm(rig.center(i) - c) for i in frames])
    return float(px * d / rig.K[0, 0])


def ensure_normals(frames, log=print):
    missing = [i for i in frames if not (CACHE / "moge2" / f"{i:06d}.npz").is_file()]
    if missing:
        log(f"computing MoGe-2 normals for {len(missing)} frames")
        subprocess.run([sys.executable, str(Path(__file__).parent / "fid_estimators.py"), "run", "--estimator", "moge2",
                        "--frames", ",".join(str(i) for i in missing)], check=True)
    return len(missing)


def analyse(mesh, rig, frames, depth_tol, log=print):
    V = np.asarray(mesh.vertices, np.float64)
    F = np.asarray(mesh.faces)
    vn = np.asarray(mesh.vertex_normals, np.float64)
    n = len(V)
    caster = Caster(mesh)
    err = np.full((n, len(frames)), np.nan, np.float16)
    count = np.zeros(n, np.int32)
    sil_bad = np.zeros(n, np.int32)
    best_cos = np.full((n, 3), -1.0, np.float32)
    best_col = np.zeros((n, 3, 3), np.uint8)
    for k, i in enumerate(frames):
        uv, z = rig.project(V, i)
        inside = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < H - 1)
        depth, _ = caster.depth(rig, i, STEP)
        ui = np.clip(np.round(uv[:, 0] / STEP).astype(int), 0, depth.shape[1] - 1)
        vi = np.clip(np.round(uv[:, 1] / STEP).astype(int), 0, depth.shape[0] - 1)
        # a vertex is visible when the nearest surface along its ray is the vertex itself (loose, STEP-pixel tolerance)
        dmin = np.minimum.reduce([depth[np.clip(vi + a, 0, depth.shape[0] - 1), np.clip(ui + b, 0, depth.shape[1] - 1)]
                                  for a in (-1, 0, 1) for b in (-1, 0, 1)])
        vis = inside & np.isfinite(dmin) & (z - dmin < depth_tol)
        c = rig.center(i)
        dvec = V - c
        dvec /= np.linalg.norm(dvec, axis=1, keepdims=True)
        cosv = -(vn * dvec).sum(1)
        use = vis & (cosv > FACING_MIN)
        count += use
        E = rig.E[i]
        if use.any():
            sd = cv2.distanceTransform(1 - rig.mask(i).astype(np.uint8), cv2.DIST_L2, 3)
            su = sd[np.clip(np.round(uv[use, 1]).astype(int), 0, H - 1), np.clip(np.round(uv[use, 0]).astype(int), 0, W - 1)]
            idx = np.nonzero(use)[0]
            sil_bad[idx[su > 2.0]] += 1
            img = rig.image(i)
            col = img[np.clip(np.round(uv[idx, 1]).astype(int), 0, H - 1), np.clip(np.round(uv[idx, 0]).astype(int), 0, W - 1)][:, ::-1]
            worst = best_cos[idx].argmin(1)
            better = cosv[idx] > best_cos[idx, worst]
            sel = idx[better]
            best_cos[sel, worst[better]] = cosv[sel]
            best_col[sel, worst[better]] = col[better]
            f = CACHE / "moge2" / f"{i:06d}.npz"
            if f.exists():
                d = np.load(f)
                sil = float(d["sil_score"])
                if np.isfinite(sil) and sil >= 0.5:
                    x0, y0, x1, y1 = (int(v) for v in d["crop_box"])
                    nm = d["normals"].astype(np.float32)
                    px = np.round(uv[idx, 0]).astype(int) - x0
                    py = np.round(uv[idx, 1]).astype(int) - y0
                    ok = (px >= 0) & (px < nm.shape[1]) & (py >= 0) & (py < nm.shape[0])
                    nv = (vn[idx] @ E[:3, :3].T)
                    ne = nm[np.clip(py, 0, nm.shape[0] - 1), np.clip(px, 0, nm.shape[1] - 1)]
                    ne = np.where((ne[:, 2:3] > 0), -ne, ne)  # face the camera (OpenCV: camera looks along +z)
                    nv = np.where((nv[:, 2:3] > 0), -nv, nv)
                    ang = np.degrees(np.arccos(np.clip((ne * nv).sum(1) / np.maximum(
                        np.linalg.norm(ne, axis=1) * np.linalg.norm(nv, axis=1), 1e-9), -1, 1)))
                    good = ok & np.isfinite(ang)
                    err[idx[good], k] = ang[good]
        if k % 20 == 0:
            log(f"frame {k + 1}/{len(frames)}  visible_now={int(use.sum())}")
    with np.errstate(all="ignore"):
        med = np.nanmedian(err.astype(np.float32), axis=1)
    nerr = np.sum(np.isfinite(err.astype(np.float32)), axis=1)
    sil_frac_bad = np.where(count > 0, sil_bad / np.maximum(count, 1), 0.0)
    prov = np.full(n, 2, np.uint8)
    prov[(count >= 1) & (nerr >= 1) & (med <= 35.0)] = 1
    prov[(count >= 3) & (nerr >= 3) & (med <= 22.0) & (sil_frac_bad <= 0.1)] = 0
    colour, have = photo_colour(V, best_cos, best_col)
    return dict(prov=prov, count=count, med_err=med, n_err=nerr, sil_bad=sil_frac_bad, colour=colour, seen=have)


def photo_colour(V, best_cos, best_col, facing_min=FACING_MIN):
    """Per-vertex photo colour: median over the filled most-frontal slots only (a vertex seen by one frame keeps that
    frame's colour; empty slots are never averaged in as black). Unseen vertices copy the nearest seen vertex."""
    filled = best_cos > facing_min
    have = filled.any(1)
    colour = np.zeros((len(V), 3), np.uint8)
    if have.any():
        cols = np.where(filled[have][..., None], best_col[have].astype(np.float32), np.nan)
        colour[have] = np.nanmedian(cols, axis=1).astype(np.uint8)
        if (~have).any():
            _, nn = cKDTree(np.asarray(V)[have]).query(np.asarray(V)[~have])
            colour[~have] = colour[have][nn]
    return colour, have


def spread_for(V, prior_ply, spread_npy):
    P = np.asarray(load_mesh(prior_ply).vertices)
    s = np.load(spread_npy).astype(np.float32)
    if len(s) != len(P):
        raise SystemExit(f"spread length {len(s)} != prior vertices {len(P)}")
    d, nn = cKDTree(P).query(V)
    return s[nn], d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", default="all")
    ap.add_argument("--max-frames", type=int, default=150)
    ap.add_argument("--prior-ply", default=None)
    ap.add_argument("--spread", default=None)
    ap.add_argument("--glb", default=None)
    ap.add_argument("--name", default="mesh")
    ap.add_argument("--depth-tol", type=float, default=None, help="visibility tolerance in world units (default: 4 px, scene-scaled)")
    ap.add_argument("--ensure-normals", action="store_true", help="compute missing MoGe-2 normals for the selected frames first")
    a = ap.parse_args()
    rig = Rig()
    mesh = load_mesh(a.mesh)
    frames = select_frames(rig, a.frames, a.max_frames)
    if not frames:
        raise SystemExit(f"no usable frames for --frames {a.frames}")
    if a.ensure_normals:
        ensure_normals(frames)
    n_normals = sum((CACHE / "moge2" / f"{i:06d}.npz").is_file() for i in frames)
    if n_normals == 0:
        raise SystemExit("no MoGe-2 normals cached for the selected frames: every vertex would be 'prior-only'. Run "
                         "fid_estimators.py run --estimator moge2 --frames <frames> or pass --ensure-normals")
    depth_tol = a.depth_tol if a.depth_tol is not None else auto_depth_tol(rig, mesh, frames)
    print(f"{a.name}: {len(mesh.vertices)} vertices, {len(frames)} frames ({a.frames}), {n_normals} with MoGe-2 normals, "
          f"depth tolerance {depth_tol:.5g}", flush=True)
    r = analyse(mesh, rig, frames, depth_tol)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    V = np.asarray(mesh.vertices)
    unc = None
    if a.prior_ply and a.spread:
        unc, dist = spread_for(V, a.prior_ply, a.spread)
        r["unc"], r["prior_dist"] = unc, dist
    np.savez_compressed(out / f"{a.name}_provenance.npz", **{k: v for k, v in r.items()})
    prov = r["prov"]
    summary = dict(
        schema="fid_provenance_v1", name=a.name, mesh=Path(a.mesh).name,  # no local paths in shareable sidecars
        mesh_sha256=hashlib.sha256(Path(a.mesh).read_bytes()).hexdigest(), frame_spec=a.frames, frames=len(frames),
        frames_with_normal_reference=int(n_normals), depth_tolerance_world=depth_tol,
        capture=dict(id=MANIFEST.capture_id, manifest_sha256=MANIFEST.sha256),
        vertices=int(len(V)), codes=CODES,
        fractions={CODES[c]: float((prov == c).mean()) for c in CODES},
        seen_fraction=float(r["seen"].mean()), median_normal_error_seen_deg=float(np.nanmedian(r["med_err"])),
        uncertainty_units=MANIFEST.scale.get("units", "sfm_world_units"),
        uncertainty_note="TRELLIS ensemble SDF std at the nearest prior vertex; not a credible interval",
        uncertainty_median=None if unc is None else float(np.median(unc)),
        thresholds=dict(measured="n>=3, median normal error<=22deg, silhouette-bad<=10%",
                        measured_plus_prior="n>=1, median normal error<=35deg", prior_only="otherwise"),
        normal_reference="MoGe-2 (independent of the benchmark's evaluation estimators)")
    jdump(summary, out / f"{a.name}_provenance.json")
    print(json.dumps(summary["fractions"]), flush=True)
    if a.glb:
        m = trimesh.Trimesh(V, mesh.faces, process=False)
        m.vertex_normals = np.asarray(mesh.vertex_normals)
        m.visual.vertex_colors = np.concatenate([r["colour"], np.full((len(V), 1), 255, np.uint8)], 1)
        m.vertex_attributes["_PROVENANCE"] = prov.astype(np.float32)
        m.vertex_attributes["_VIEW_COUNT"] = r["count"].astype(np.float32)
        m.vertex_attributes["_NORMAL_ERR_DEG"] = np.nan_to_num(r["med_err"], nan=-1.0).astype(np.float32)
        if unc is not None:
            m.vertex_attributes["_UNCERTAINTY"] = unc.astype(np.float32)
        m.export(a.glb)
        print("wrote", a.glb, flush=True)


if __name__ == "__main__":
    main()
