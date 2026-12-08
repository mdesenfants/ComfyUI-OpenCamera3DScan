"""Per-fold train-only visual hulls (pose frame of the capture), optionally clipped at the manifest's ground plane.

The ground plane (manifest `ground_plane`: height = normal . x + distance) is a scene property shared by every fold;
captures without one are carved unclipped. The carving cube is scene-scaled: a coarse carve inside the camera ring
locates the object, then the fine carve covers its bounds plus a margin.

  fid_hull.py [--folds A0,A1] [--half H]      # fold hulls -> work_dir/benchmark/baselines/hull_<fold>.ply
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).parent))
from fid_common import BENCH, MANIFEST, Rig, assert_train_only, jdump  # noqa: E402

RES = 112           # voxels per axis
COARSE_RES = 48
MASK_DILATE = 3     # px at 1/DS resolution; tolerates mask edge noise
DS = 4
MISS_FRAC = 0.01    # a voxel may fall outside up to this fraction of train silhouettes
MIN_SEEN_FRAC = 0.5  # ... and must project inside at least this fraction of the train images (objects that fill the
#                      frame otherwise keep never-observed voxels near the camera ring)
MARGIN = 1.1        # fine cube half-extent = MARGIN x object half-extent + 2 fine voxels


def ground_plane(folds=None):
    """(up, plane_height, info): to_mesh keeps up . x >= plane_height. plane_height is None without a plane."""
    gp = MANIFEST.ground_plane
    if gp is None:
        up = np.asarray((folds or {}).get("up_world", [0, 0, 1]), np.float64)
        return up / np.linalg.norm(up), None, dict(source="none", note="no ground plane in the manifest; unclipped")
    n = np.asarray(gp["normal"], np.float64)
    n /= np.linalg.norm(n)
    h = -float(gp["distance"])
    return n, h, dict(source=gp.get("source", "manifest ground_plane"), up_world=n.tolist(), plane_height=h,
                      note="single scalar shared by all folds; scene property (the support), not object shape")


def carve(rig, frames, centre, res=RES, half=2.1, downsample=DS):
    g = (np.arange(res) + 0.5) / res * 2 * half - half
    X = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3) + centre
    miss = np.zeros(len(X), np.int32)
    seen = np.zeros(len(X), np.int32)
    K = np.ones((2 * MASK_DILATE + 1, 2 * MASK_DILATE + 1), np.uint8)
    used = 0
    for i in frames:
        m = rig.mask(i).astype(np.uint8)
        m = cv2.resize(m, (m.shape[1] // downsample, m.shape[0] // downsample), interpolation=cv2.INTER_AREA) > 0
        m = cv2.dilate(m.astype(np.uint8), K) > 0
        uv, z = rig.project(X, i)
        uv = np.nan_to_num(uv, nan=-1e9, posinf=-1e9, neginf=-1e9)  # points on the camera plane: never inside
        u = np.round(uv[:, 0] / downsample).astype(int)
        v = np.round(uv[:, 1] / downsample).astype(int)
        inside = (u >= 0) & (u < m.shape[1]) & (v >= 0) & (v < m.shape[0]) & (z > 0)
        hit = np.zeros(len(X), bool)
        hit[inside] = m[v[inside], u[inside]]
        miss += (inside & ~hit)
        seen += inside
        used += 1
    occ = ((miss <= MISS_FRAC * used) & (seen >= MIN_SEEN_FRAC * used)).reshape(res, res, res)
    return occ, g, used


def carve_box(rig, frames, centre, up=None, plane_h=None):
    """Scene-scaled carving cube (centre, half) from a coarse carve inside the camera ring."""
    r = float(np.median([np.linalg.norm(rig.center(i) - centre) for i in frames]))
    half0 = 0.8 * r
    occ, g, _ = carve(rig, frames, centre, res=COARSE_RES, half=half0, downsample=2 * DS)
    if not occ.any():
        raise ValueError("coarse carve is empty: masks and poses do not agree on any common volume")
    X = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1)[occ] + centre
    if plane_h is not None:
        keep = X @ up >= plane_h - 2 * (g[1] - g[0])
        X = X[keep] if keep.any() else X
    step0 = g[1] - g[0]
    lo, hi = X.min(0) - step0, X.max(0) + step0
    c = (lo + hi) / 2
    half = float(MARGIN * (hi - lo).max() / 2)
    half += 2 * 2 * half / RES
    return c, half, dict(camera_radius=r, coarse_half=half0, coarse_occupied=int(occ.sum()),
                         touches_coarse_boundary=bool(occ[[0, -1]].any() or occ[:, [0, -1]].any()
                                                      or occ[:, :, [0, -1]].any()))


def to_mesh(occ, g, centre, up, plane_h):
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes
    pad = gaussian_filter(np.pad(occ.astype(np.float32), 1), 0.8)
    step = g[1] - g[0]
    n = pad.shape[0]
    gp = (np.arange(n) - 1) * step + g[0]
    field = pad - 0.5
    if plane_h is not None:
        X = np.stack(np.meshgrid(gp, gp, gp, indexing="ij"), -1) + centre
        height = (X @ up) - plane_h
        # CSG intersection with the ground half-space: the zero level set is planar where the plane cuts the hull
        field = np.minimum(field, height / step * 0.5)
    verts, faces, _, _ = marching_cubes(field, 0.0)
    verts = (verts - 1) * step + g[0] + centre
    m = trimesh.Trimesh(verts, faces, process=True)
    m.remove_unreferenced_vertices()
    return m


def hull_for(rig, frames, folds, half=None, fold=None):
    up, plane_h, plane_info = ground_plane(folds)
    centre = np.array(folds["orbit_center_world"], np.float64)
    if fold is not None and fold in folds["folds"]:
        assert_train_only(frames, folds["folds"][fold], f"hull {fold}")
    box = dict(mode="fixed", half=half)
    if half is None:
        centre, half, box = carve_box(rig, frames, centre, up, plane_h)
        box.update(mode="auto")
    occ, g, used = carve(rig, frames, centre, half=half)
    box.update(centre=centre.tolist(), half=half)
    return to_mesh(occ, g, centre, up, plane_h), occ, used, plane_info, box


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default=None, help="comma list (default: every fold in folds.json)")
    ap.add_argument("--half", type=float, default=None, help="fixed carving half-extent in world units (default auto)")
    a = ap.parse_args()
    folds = json.load(open(BENCH / "folds.json"))
    rig = Rig()
    out_dir = BENCH / "baselines"
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = dict(carve=dict(res=RES, mask_dilate_px=MASK_DILATE, downsample=DS, miss_frac=MISS_FRAC,
                         min_seen_frac=MIN_SEEN_FRAC), folds={})
    for fn in (a.folds.split(",") if a.folds else list(folds["folds"])):
        tr = [i for i in folds["folds"][fn]["train_frames"] if i in rig.E]
        m, occ, used, plane_info, box = hull_for(rig, tr, folds, a.half, fn)
        rep["plane"] = plane_info
        p = out_dir / f"hull_{fn}.ply"
        m.export(p)
        rep["folds"][fn] = dict(train_frames=used, vertices=len(m.vertices), faces=len(m.faces),
                                watertight=bool(m.is_watertight), occupied_voxels=int(occ.sum()),
                                bounds=m.bounds.tolist(), box=box, path=p.name)
        print(fn, used, len(m.vertices), m.is_watertight, flush=True)
    jdump(rep, out_dir / "hull_report.json")


if __name__ == "__main__":
    main()
