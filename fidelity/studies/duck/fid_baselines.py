"""HISTORICAL DUCK STUDY ONLY: reproduces the original duck fidelity study; not part of the generic lane.
Requires --duck-workspace DIR (or OPENCAMERA3D_DUCK_WORKSPACE) for the historical inputs and FID_CAPTURE_MANIFEST
pointing at a duck manifest built by duck_manifest.py; outputs go to that manifest's NEW work_dir (the frozen
historical directory is never written). Duck numbers are historical results.

Baseline scoring on the frozen fidelity benchmark: run scorers in parallel batches, then tabulate.

Every baseline except the per-fold hull was fit before the folds existed (71 historical views, or all 595/337
frames for the consensus and posterior), so held-out scores for them are IN-SAMPLE and flagged as such.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import _duck  # noqa: E402,F401  (historical duck study only: consumes --duck-workspace)
from _duck import CON  # noqa: E402
from fid_common import FID, jdump  # noqa: E402
from fid_bench import aggregate  # noqa: E402

BENCH = FID / "benchmark"
SCORES = BENCH / "scores"
PY = sys.executable
FOLDS = "A0,A1,A2,E0,E1"
STRIDE = 2

# name -> (path, scope, note)
BASELINES = {
    "hull_perfold": (str(BENCH / "baselines" / "hull_{fold}.ply"), "train_only",
                     "voxel-carved on each fold's train masks; ground plane scalar from the historical hull"),
    "2dgs_legacy": (str(CON / "legacy_comparison/2DGS.glb"), "in_sample", "fit before the folds existed"),
    "pixal_legacy": (str(CON / "legacy_comparison/Pixal.glb"), "in_sample", "fit before the folds existed"),
    "pixal_300": (str(CON / "generators/pixal-300/aligned_sfm.glb"), "in_sample", "single-view generator"),
    "pixal_mv_a": (str(CON / "generators/pixal-mv-300-546-159-729/aligned_sfm.glb"), "in_sample", "4-view generator"),
    "pixal_mv_b": (str(CON / "generators/pixal-mv-312-24-735-171/aligned_sfm.glb"), "in_sample", "4-view generator"),
    "trellis_24": (str(CON / "generators/trellis-24/aligned_sfm.glb"), "in_sample", "decimated aligned proposal"),
    "trellis_312": (str(CON / "generators/trellis-312/aligned_sfm.glb"), "in_sample", "decimated aligned proposal"),
    "trellis_735": (str(CON / "generators/trellis-735/aligned_sfm.glb"), "in_sample", "decimated aligned proposal"),
    "trellis_24_raw": (str(BENCH / "validation/sharp.ply"), "in_sample",
                       "raw 1.3M-vertex proposal, cleaned (also the synthetic validation reference)"),
    "consensus_337": (str(CON / "descriptive_rescued/consensus.glb"), "in_sample", "337-view descriptive consensus"),
    "posterior_595": (str(CON / "posterior-final-descriptive/posterior.glb"), "in_sample",
                      "595-view descriptive posterior (the reference the success targets are relative to)"),
}

REPORT_KEYS = [
    "iou", "sil_f2", "sil_chamfer",
    "normals.err_med", "normals.hf_err_med", "normals.mid_hf_corr", "normals.hf_corr", "normals.nedge_f2",
    "normals.nedge_chamfer", "normals.lt22_A",
    "photo.lpips", "photo.dists", "photo.dino_sim", "photo.grad_ssim", "photo.hf_ratio_log_abs",
    "photo_bill.lpips", "photo_bill.dists", "photo_bill.dino_sim", "normals.roi_err_med_A", "normals.roi_err_med_B",
]


def run(names, parallel):
    todo = [n for n in names if not (SCORES / f"base_{n}.json").exists()]
    for b in range(0, len(todo), parallel):
        procs = []
        for n in todo[b:b + parallel]:
            log = open(SCORES / f"base_{n}.log", "w")
            procs.append(subprocess.Popen(
                [PY, str(Path(__file__).parent / "fid_bench.py"), "--mesh", BASELINES[n][0], "--name", f"base_{n}",
                 "--folds", FOLDS, "--stride", str(STRIDE)], stdout=log, stderr=subprocess.STDOUT))
        for p in procs:
            p.wait()
        print("batch done:", todo[b:b + parallel], [p.returncode for p in procs], flush=True)


def tabulate():
    out = dict(schema="fid_baseline_scores_v1", folds=FOLDS.split(","), stride=STRIDE, baselines={})
    for n, (path, scope, note) in BASELINES.items():
        p = SCORES / f"base_{n}.json"
        if not p.exists():
            out["baselines"][n] = dict(status="missing", scope=scope)
            continue
        d = json.load(open(p))
        rows = [r for f in d["folds"].values() for r in f["rows"]]
        agg = aggregate(rows)
        per_fold = {fn: {k: v["mean"] for k, v in f["aggregate"].items() if k in REPORT_KEYS} for fn, f in d["folds"].items()}
        out["baselines"][n] = dict(status="scored", scope=scope, note=note, mesh=path, frames=len(rows),
                                   metrics={k: agg[k] for k in REPORT_KEYS if k in agg}, per_fold=per_fold)
    jdump(out, BENCH / "baseline_scores.json")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "table"])
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    names = a.only.split(",") if a.only else list(BASELINES)
    if a.cmd == "run":
        run(names, a.parallel)
    out = tabulate()
    for n, b in out["baselines"].items():
        if b["status"] != "scored":
            print(f"{n:16s} {b['status']}")
            continue
        m = b["metrics"]

        def g(k):
            return f"{m[k]['mean']:.3f}" if k in m else "  -  "
        print(f"{n:16s} {b['scope']:10s} n={b['frames']:3d} iou={g('iou')} nerr={g('normals.err_med')} "
              f"hf={g('normals.mid_hf_corr')} nF2={g('normals.nedge_f2')} lpips={g('photo.lpips')} "
              f"dists={g('photo.dists')} hfr={g('photo.hf_ratio_log_abs')}")


if __name__ == "__main__":
    main()
