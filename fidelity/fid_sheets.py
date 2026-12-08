"""Detail and blinded A/B sheets: source-photo ROI crops next to normal/shaded renders of candidate meshes.

  fid_sheets.py detail --name NAME --cands a=path,b=path --roi feature|full [--feature NAME] [--frames 6] [--folds A0,E1]
  fid_sheets.py ab --name NAME --a pathA --b pathB [--frames 8]   # blinded: random left/right per row, key in NAME.key.json

Candidate paths may contain `{fold}`; frames are drawn from held-out (test) frames of the fold(s) and the candidate
is rendered at native pixel scale. Renders are for human inspection only; they are not scored.
--roi feature crops around the manifest's optional feature_boxes (first name unless --feature); frames without a box
are skipped in that mode. Without feature boxes use --roi full.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from fid_common import BENCH, H, MANIFEST, W, Rig, jdump  # noqa: E402
from fid_render import MeshRender  # noqa: E402

CELL = 320
LIGHT = np.array([0.25, -0.35, -1.0]) / np.linalg.norm([0.25, -0.35, -1.0])


def roi_box(boxes, i, mask_bbox, mode, pad=0.4):
    if mode == "feature" and i in boxes:
        x0, y0, x1, y1 = boxes[i]
        cx, cy, s = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * (1 + 2 * pad)
    else:
        x0, y0, x1, y1 = mask_bbox
        cx, cy, s = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * 1.08
    s = int(max(s, 96))
    bx = int(np.clip(cx - s // 2, 0, W - s))
    by = int(np.clip(cy - s // 2, 0, H - s))
    return bx, by, bx + s, by + s


def shade(r, photo_crop):
    n, hit = r["normal"], r["hit"]
    lam = np.clip((n * LIGHT).sum(-1), 0, 1)
    g = (0.25 + 0.75 * lam)[..., None]
    dim = photo_crop.mean(-1, keepdims=True) * 0.35
    shaded = np.where(hit[..., None], np.repeat(g, 3, -1) * 235, dim)
    ncol = np.where(hit[..., None], (n * 0.5 + 0.5)[..., ::-1] * 255, dim)
    return shaded.astype(np.uint8), ncol.astype(np.uint8)


def cell(img, label=None):
    c = cv2.resize(img, (CELL, CELL), interpolation=cv2.INTER_CUBIC if img.shape[0] < CELL else cv2.INTER_AREA)
    if label:
        cv2.putText(c, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    return c


def pick_frames(folds, fold_names, n, boxes, mode):
    pool = []
    for fn in fold_names:
        pool += [(fn, i) for i in folds["folds"][fn]["test_frames"] if mode != "feature" or i in boxes]
    pool.sort(key=lambda t: folds["frames"][str(t[1])]["az"])
    idx = np.linspace(0, len(pool) - 1, min(n, len(pool))).round().astype(int)
    return [pool[k] for k in idx]


def load_cands(spec):
    out = {}
    for item in spec.split(","):
        k, p = item.split("=", 1)
        out[k] = p
    return out


def renderer_for(path, fold, cache):
    p = path.replace("{fold}", fold)
    if p not in cache:
        cache[p] = MeshRender(p)
    return cache[p]


def build(cands, frames, mode, rig, boxes, blind_seed=None):
    cache, rows, key = {}, [], []
    rng = np.random.default_rng(blind_seed) if blind_seed is not None else None
    for fn, i in frames:
        mb = np.nonzero(rig.mask(i))
        mask_bbox = (mb[1].min(), mb[0].min(), mb[1].max(), mb[0].max())
        box = roi_box(boxes, i, mask_bbox, mode)
        photo = rig.image(i)[box[1]:box[3], box[0]:box[2]]
        names = list(cands)
        if rng is not None:
            names = [names[k] for k in rng.permutation(len(names))]
            key.append(dict(frame=i, fold=fn, order=names))
        cells = [cell(photo, f"photo f{i} {box[2] - box[0]}px")]
        for k, nm in enumerate(names):
            r = renderer_for(cands[nm], fn, cache).render(rig, i, box)
            sh, nc = shade(r, photo)
            tag = "AB"[k] if rng is not None else nm
            cells += [cell(sh, tag), cell(nc, tag + " normals")]
        rows.append(np.hstack(cells))
    return np.vstack(rows), key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["detail", "ab"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--cands", default=None)
    ap.add_argument("--a", default=None)
    ap.add_argument("--b", default=None)
    ap.add_argument("--roi", default="full", choices=["feature", "full"])
    ap.add_argument("--feature", default=None, help="feature_boxes name (default: the first one in the manifest)")
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--folds", default=None, help="comma list (default: every held-out fold)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rig, folds = Rig(), json.load(open(BENCH / "folds.json"))
    boxes = {}
    if a.roi == "feature":
        name = a.feature or next(iter(MANIFEST.feature_boxes), None)
        if name not in MANIFEST.feature_boxes:
            raise SystemExit(f"--roi feature needs feature_boxes in the manifest (have {sorted(MANIFEST.feature_boxes)}); use --roi full")
        boxes = MANIFEST.feature_boxes[name]
    fold_names = a.folds.split(",") if a.folds else list(folds["folds"])
    frames = pick_frames(folds, fold_names, a.frames, boxes, a.roi)
    if not frames:
        raise SystemExit("no held-out frames match the requested folds/ROI")
    out_dir = BENCH.parent / "sheets"
    out_dir.mkdir(exist_ok=True)
    p = out_dir / f"{a.name}.png"
    if a.cmd == "detail":
        img, _ = build(load_cands(a.cands), frames, a.roi, rig, boxes)
    else:
        img, key = build({"X": a.a, "Y": a.b}, frames, a.roi, rig, boxes, blind_seed=a.seed)
        jdump(dict(a=a.a, b=a.b, seed=a.seed, rows=key, note="sheet columns 'A'/'B' follow `order` (X=a, Y=b)"),
              out_dir / f"{a.name}.key.json")
    cv2.imwrite(str(p), img)
    print("wrote", p, img.shape)


if __name__ == "__main__":
    main()
