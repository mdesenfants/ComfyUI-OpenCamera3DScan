"""Capture-independent per-frame image-quality statistics (CPU), cached per capture.

For every requested frame, on the undistorted pinhole image:
  lap_var      variance of the 3x3 Laplacian of the grey image inside the 7x7-eroded object mask (sharpness/detail)
  mask_px      object mask area in pixels
  bbox         [x0, y0, x1, y1] of the mask
  margin_px    smallest distance from the mask bounding box to the frame border (whole object visible if >= 12)
  feature_px   {name: box area in px} for the manifest's optional feature_boxes (never required)

Used by the TRELLIS view selection (sharp, large, fully visible, angularly diverse views) and as the fitter's frame
weight. Results are cached in <work_dir>/cache/detail.json keyed by the manifest hash.
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fid_common import FID, MANIFEST, Rig  # noqa: E402

CACHE = FID / "cache" / "detail.json"
ERODE = 7


def frame_stats(rig, i):
    m = rig.mask(i)
    ys, xs = np.nonzero(m)
    if len(xs) < 50:
        return dict(ok=False, mask_px=int(len(xs)))
    gray = cv2.cvtColor(rig.image(i), cv2.COLOR_BGR2GRAY).astype(np.float32)
    inner = cv2.erode(m.astype(np.uint8), np.ones((ERODE, ERODE), np.uint8)) > 0
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    vals = lap[inner] if inner.any() else lap[m]
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    out = dict(ok=True, lap_var=float(vals.var()), mask_px=int(m.sum()), bbox=[x0, y0, x1, y1],
               margin_px=int(min(x0, y0, rig.W - x1, rig.H - y1)), feature_px={})
    for name, boxes in rig.capture.feature_boxes.items():
        if i in boxes:
            b = boxes[i]
            out["feature_px"][name] = float(max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]))
    return out


def stats(frames, rig=None, cache=CACHE):
    """{frame: stats} for `frames`, computing and caching missing ones."""
    rig = rig or Rig()
    data = {}
    if cache.is_file():
        try:
            d = json.load(open(cache, encoding="utf-8"))
            if d.get("manifest_sha256") == MANIFEST.sha256:
                data = d["frames"]
        except (OSError, ValueError, KeyError):
            data = {}
    todo = [int(i) for i in frames if str(int(i)) not in data]
    for i in todo:
        data[str(i)] = frame_stats(rig, i)
    if todo:
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"schema": "fid_detail_v1", "manifest_sha256": MANIFEST.sha256, "frames": data}, f)
        os.replace(tmp, cache)
    return {int(i): data[str(int(i))] for i in frames}


def sharpness_weights(frames, clip=(0.4, 1.5), rig=None):
    """Per-frame fitting weight sqrt(lap_var / median), clipped (frames without a usable mask get the lower clip)."""
    st = stats(frames, rig)
    lap = np.array([st[i].get("lap_var", np.nan) for i in frames], np.float64)
    med = np.nanmedian(lap) if np.isfinite(lap).any() else 1.0
    w = np.sqrt(np.where(np.isfinite(lap), lap, 0.0) / max(med, 1e-12))
    return dict(zip(frames, np.clip(w, *clip)))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", default="usable", help="usable | comma list")
    a = ap.parse_args()
    r = Rig()
    ids = r.usable() if a.frames == "usable" else [int(x) for x in a.frames.split(",") if x.strip()]
    s = stats(ids, r)
    lv = [v["lap_var"] for v in s.values() if v.get("ok")]
    print(f"{len(s)} frames, median lap_var {np.median(lv) if lv else float('nan'):.2f}")
