"""HISTORICAL DUCK STUDY ONLY: reproduces the original duck fidelity study; not part of the generic lane.
Requires --duck-workspace DIR (or OPENCAMERA3D_DUCK_WORKSPACE) for the historical inputs and FID_CAPTURE_MANIFEST
pointing at a duck manifest built by duck_manifest.py; outputs go to that manifest's NEW work_dir (the frozen
historical directory is never written). Duck numbers are historical results.

Screening table: mean of the decision metrics per candidate and fold from benchmark/scores/<prefix><name>_<fold>.json.

  fid_screen.py scr_b12_v1 scr_b12_v2 ... [--folds A0,E1] [--ref _dev_hull]
Screening is no-photo, stride 4 (about 17 held-out frames per fold) and is only used to choose hyperparameters on A0 and E1.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import _duck  # noqa: E402,F401  (historical duck study only: consumes --duck-workspace)
import fid_bench as B  # noqa: E402
from fid_common import FID  # noqa: E402

KEYS = [("normals.err_med", "nerr"), ("normals.lt22_A", "lt22"), ("normals.mid_hf_corr", "hfcorr"), ("normals.nedge_f2", "ef2"),
        ("normals.hf_err_med", "hf_err"), ("iou", "iou")]


def load(name, fold):
    p = FID / "benchmark" / "scores" / f"{name}_{fold}.json"
    if not p.exists():
        p = FID / "benchmark" / "scores" / f"{name}.json"
    if not p.exists():
        return None
    d = json.load(open(p))
    rows = d["folds"].get(fold, {}).get("rows")
    if not rows:
        return None
    return [B.flatten(r) for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--folds", default="A0,E1")
    a = ap.parse_args()
    folds = a.folds.split(",")
    print("name".ljust(28), "fold", *[k[1].rjust(8) for k in KEYS], "  n")
    for n in a.names:
        for f in folds:
            rows = load(n, f)
            if rows is None:
                continue
            vals = []
            for k, _ in KEYS:
                v = [r.get(k) for r in rows]
                v = [x for x in v if x is not None and np.isfinite(x)]
                vals.append(float(np.mean(v)) if v else float("nan"))
            print(n.ljust(28), f.ljust(4), *[f"{x:8.4f}" for x in vals], f"{len(rows):4d}")


if __name__ == "__main__":
    main()
