"""Historical duck study only: build a fid_capture_v1 manifest from the duck workspace's poses.json / masks.json.

  duck_manifest.py --duck-workspace DIR --out OUT/duck_capture.json --work-dir OUT/duck_work

Used to show that the manifest-driven Rig reproduces the original duck Rig exactly (K, distortion, extrinsics,
registered set, masks, W/H). The output manifest belongs outside the repository. Duck numbers are historical results.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

import _duck  # noqa: F401  (resolves --duck-workspace before argparse sees argv)
from _duck import CON, FID, FRAMES, POSTERIOR, PRIOR  # noqa: E402
from fid_manifest import POSE_LEAKAGE, SCHEMA, _rel, write  # noqa: E402


def build(out, work_dir):
    out = Path(out)
    base = out.resolve().parent
    poses = json.loads((CON / "poses" / "poses.json").read_text(encoding="utf-8"))
    masks = json.loads((CON / "masks" / "masks.json").read_text(encoding="utf-8"))["rows"]
    sc = poses["source_camera"]
    ds = json.loads((CON / "descriptive_ok_uncertain" / "bound" / "dataset.json").read_text(encoding="utf-8"))
    sx = poses["width"] / ds["width"]
    bill = {str(f["encoded_index"]): [v * sx for v in f["bill_bbox_xyxy"]]
            for f in ds["frames"] if f.get("bill_bbox_xyxy")}
    # the historical hulls clipped at one scalar height along the folds' up axis (hull_report.json "plane")
    plane = json.loads((FID / "benchmark" / "baselines" / "hull_report.json").read_text(encoding="utf-8"))["plane"]
    pn = np.asarray(plane["up_world"], float)
    pn /= np.linalg.norm(pn)
    frames = []
    byidx = {r["encoded_index"]: r for r in poses["frames"]}
    for i, mrow in enumerate(masks):
        r = byidx.get(i, {})
        reg = bool(r.get("registered")) and r.get("extrinsic") is not None
        frames.append({"index": i, "image": _rel(FRAMES / f"image_{i:06d}.jpg", base),
                       "mask": _rel(CON / "masks" / mrow["mask"], base) if mrow.get("mask") else None,
                       "mask_status": mrow["status"] if mrow.get("mask") else "missing",
                       "registered": reg, "extrinsic": r["extrinsic"] if reg else None,
                       "mask_sha256": mrow.get("mask_sha256"), "image_sha256": mrow.get("source_sha256")})
    m = {"schema": SCHEMA,
         "capture": {"id": "duck-historical", "sha256": FRAMES.parent.name,
                     "description": "historical duck phone orbit (dense consensus poses); reproduction only"},
         "work_dir": _rel(Path(work_dir), base),
         "pose_source": "dense consensus SfM over all frames (duck-dense-poses-v1)", "pose_leakage": POSE_LEAKAGE,
         "imu_status": "synchronized",
         "camera": {"K_convention": "corner",
                    "source": {"K": sc["intrinsic"], "size": [sc["width"], sc["height"]],
                               "distortion": {"model": "opencv", "coeffs": sc["opencv_distortion_k1_k2_p1_p2"]}},
                    "pinhole": {"K": poses["intrinsic"], "size": [poses["width"], poses["height"]]}},
         "mask": {"threshold": 127, "channel": "gray"}, "usable_mask_status": ["ok", "uncertain"],
         "up_hint": pn.tolist(),
         "ground_plane": {"normal": pn.tolist(), "distance": -float(plane["plane_height"]),
                          "source": "historical ground-clipped hull minimum along the fold up axis"},
         "baselines": {k: _rel(p, base) for k, p in (("posterior", POSTERIOR), ("prior", PRIOR)) if p.is_file()},
         "feature_boxes": {"bill": bill},
         "scale": {"units": "sfm_world_units", "metric": False, "metres_per_unit": None, "reference": None},
         "frames": frames}
    return write(out, m, check_sizes=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--work-dir", required=True,
                    help="a NEW directory for this reproduction; never the historical study directory (it is frozen)")
    a = ap.parse_args()
    if Path(a.work_dir).resolve() == FID.resolve():
        raise SystemExit("refusing to bind the historical (frozen) duck fidelity directory as a work_dir")
    print(build(a.out, a.work_dir))
    sys.exit(0)
