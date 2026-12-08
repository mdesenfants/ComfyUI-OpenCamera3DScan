"""HISTORICAL DUCK STUDY ONLY: reproduces the original duck fidelity study; not part of the generic lane.
Requires --duck-workspace DIR (or OPENCAMERA3D_DUCK_WORKSPACE) for the historical inputs and FID_CAPTURE_MANIFEST
pointing at a duck manifest built by duck_manifest.py; outputs go to that manifest's NEW work_dir (the frozen
historical directory is never written). Duck numbers are historical results.

Metric validation: every benchmark metric must rank a known-sharp mesh above each degraded copy.

Usage:
  fid_metrics_validate.py build                    # write degraded meshes under benchmark/validation_meshes
  fid_metrics_validate.py score --variant NAME     # score one variant on the synthetic scene (resumable)
  fid_metrics_validate.py summarize                # paired sharp-vs-degraded ranking -> metric_validation.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import _duck  # noqa: E402,F401  (historical duck study only: consumes --duck-workspace)
from fid_bench import BENCH, RealScene, Scorer, aggregate, flatten  # noqa: E402
from fid_common import Rig, jdump  # noqa: E402
from fid_render import MeshRender  # noqa: E402
from fid_synth import (SyntheticScene, clean_for_decimation, decimate_copy, load_raw_aligned,  # noqa: E402
                       noise_copy, smooth_copy, voxel_copy)

VAL = BENCH / "validation"
TRUTH = "trellis-24"
VARIANTS = ["sharp", "dec300k", "dec60k", "dec15k", "dec15k_smooth8", "dec15k_smooth30",
            "dec60k_noise0p15", "dec60k_noise0p4", "voxel64", "voxel96"]
# open3d quadric decimation floors near 12.7k faces on this mesh's topology, so no coarser decimated copy is built.
MILD = {"dec300k"}  # informational sensitivity point; excluded from the pass rule
FRAME_STRIDE = 3    # of each fold's stride-2 test frames
FOLDS = ("A0", "E1")

# direction: +1 higher is better, -1 lower is better, "one" closer to 1 is better (log-abs transform)
DIRECTION = {
    "iou": +1, "sil_f1": +1, "sil_f2": +1, "sil_f4": +1, "sil_chamfer": -1,
    "normals.err_med": -1, "normals.err_med_A": -1, "normals.err_med_B": -1, "normals.hf_err_med": -1,
    "normals.lt11_A": +1, "normals.lt22_A": +1, "normals.hf_corr": +1, "normals.hf_energy_ratio_n": "one",
    "normals.mid_hf_corr": +1, "normals.mid_hf_energy_ratio_n": "one",
    "normals.nedge_f1": +1, "normals.nedge_f2": +1, "normals.nedge_f4": +1, "normals.nedge_chamfer": -1,
    "depth_edges.dedge_f2": +1, "depth_edges.dedge_chamfer": -1,
    "photo.lpips": -1, "photo.dists": -1, "photo.dino_sim": +1, "photo.grad_ssim": +1, "photo.hf_ratio_log_abs": -1,
    "photo_bill.lpips": -1, "photo_bill.dists": -1, "photo_bill.dino_sim": +1, "photo_bill.grad_ssim": +1,
    "photo_bill.hf_ratio_log_abs": -1,
}


def build_variants():
    import trimesh
    VAL.mkdir(parents=True, exist_ok=True)

    def cached(name, fn):
        p = VAL / f"{name}.ply"
        return trimesh.load(p, process=False) if p.exists() else fn()

    sharp = cached("sharp", lambda: clean_for_decimation(load_raw_aligned(TRUTH)))  # debris-free base for all copies
    out = {"sharp": sharp}
    out["dec300k"] = cached("dec300k", lambda: decimate_copy(sharp, 300_000))
    d60 = out["dec60k"] = cached("dec60k", lambda: decimate_copy(sharp, 60_000))
    d15 = out["dec15k"] = cached("dec15k", lambda: decimate_copy(sharp, 15_000))
    out["dec15k_smooth8"] = cached("dec15k_smooth8", lambda: smooth_copy(d15, 8))
    out["dec15k_smooth30"] = cached("dec15k_smooth30", lambda: smooth_copy(d15, 30))
    out["dec60k_noise0p15"] = cached("dec60k_noise0p15", lambda: noise_copy(d60, 0.0015))
    out["dec60k_noise0p4"] = cached("dec60k_noise0p4", lambda: noise_copy(d60, 0.004))
    out["voxel64"] = cached("voxel64", lambda: voxel_copy(sharp, 64))
    out["voxel96"] = cached("voxel96", lambda: voxel_copy(sharp, 96))
    for k, m in out.items():
        if not (VAL / f"{k}.ply").exists():
            m.export(VAL / f"{k}.ply")
        print(k, len(m.vertices), len(m.faces), flush=True)
    return out


def load_variant(name):
    import trimesh
    return trimesh.load(VAL / f"{name}.ply", process=False)


def cmd_score(a):
    from fid_metrics import Perceptual
    rig = Rig()
    folds = json.load(open(BENCH / "folds.json"))
    truth = load_variant("sharp")  # the debris-free base that every degraded copy derives from
    bill = RealScene.__new__(RealScene)
    bill.rig = rig
    ds = json.load(open(_duck.CON / "descriptive_ok_uncertain" / "bound" / "dataset.json"))
    from fid_common import W
    sx = W / ds["width"]
    bill.feature_name = "bill"
    bill.feature = {f["encoded_index"]: [v * sx for v in f["bill_bbox_xyxy"]] for f in ds["frames"] if f.get("bill_bbox_xyxy")}
    scene = SyntheticScene(truth, rig, folds, bill_scene=bill)
    perc = None if a.no_photo else Perceptual()
    sc = Scorer(rig, scene, folds, perc)
    mr = MeshRender(load_variant(a.variant))
    res = dict(variant=a.variant, truth=TRUTH, folds={})
    out = VAL / f"score_{a.variant}.json"
    for fn in FOLDS:
        frames = folds["folds"][fn]["test_frames"][::FRAME_STRIDE]
        cache, rows = {}, []
        for k, i in enumerate(frames):
            rows.append(sc.score_frame(mr, i, fn, cache))
            if k % 10 == 0:
                print(f"{a.variant} {fn} {k + 1}/{len(frames)}", flush=True)
        res["folds"][fn] = dict(frames=frames, rows=rows)
    jdump(res, out)
    print("wrote", out)


def paired(a_rows, b_rows, key, direction, n_boot=1000, block=6, seed=0):
    """Mean paired improvement of `a` (sharp) over `b` (degraded) for one flattened key, with block-bootstrap CI."""
    fa = {r["frame"]: flatten(r) for r in a_rows}
    fb = {r["frame"]: flatten(r) for r in b_rows}
    ids = sorted(set(fa) & set(fb))
    d = []
    for i in ids:
        x, y = fa[i].get(key), fb[i].get(key)
        if x is None or y is None or not np.isfinite(x) or not np.isfinite(y):
            continue
        if direction == "one":
            x, y = -abs(np.log(max(x, 1e-6))), -abs(np.log(max(y, 1e-6)))
        else:
            x, y = direction * x, direction * y
        d.append(x - y)
    d = np.array(d)
    if len(d) < 6:
        return None
    rng = np.random.default_rng(seed)
    blocks = [np.arange(s, min(s + block, len(d))) for s in range(0, len(d), block)]
    bs = [d[np.concatenate([blocks[b] for b in rng.integers(0, len(blocks), len(blocks))])].mean() for _ in range(n_boot)]
    return dict(n=int(len(d)), mean_gain=float(d.mean()), ci_lo=float(np.percentile(bs, 2.5)),
                ci_hi=float(np.percentile(bs, 97.5)), win_frac=float((d > 0).mean()))


def cmd_summarize(a):
    data = {}
    for v in VARIANTS:
        p = VAL / f"score_{v}.json"
        if p.exists():
            data[v] = json.load(open(p))
    if "sharp" not in data:
        raise SystemExit("sharp scores missing")

    def rows(v, fn=None):
        return [r for f, d in data[v]["folds"].items() if fn is None or f == fn for r in d["rows"]]
    table, verdict = {}, {}
    for key, direction in DIRECTION.items():
        per = {}
        for v in data:
            if v == "sharp":
                continue
            r = paired(rows("sharp"), rows(v), key, direction)
            if r is not None:
                per[v] = r
        if not per:
            verdict[key] = dict(status="no_data")
            continue
        table[key] = per
        required = [v for v in per if v not in MILD]
        fails = [v for v in required if not (per[v]["ci_lo"] > 0)]
        verdict[key] = dict(status="pass" if not fails else "fail", failed_against=fails,
                            sensitivity_mild={v: per[v]["mean_gain"] > 0 and per[v]["ci_lo"] > 0 for v in per if v in MILD},
                            min_win_frac=min(per[v]["win_frac"] for v in required) if required else None)
    out = dict(
        schema="fid_metric_validation_v1", truth=TRUTH, variants=[v for v in VARIANTS if v in data],
        mild_variants=sorted(MILD), pass_rule="sharp beats every non-mild degraded copy: block-bootstrap 95% CI lower bound of the paired gain > 0",
        frame_stride=FRAME_STRIDE, folds=list(FOLDS),
        note=("TRELLIS output is a synthetic sharp reference only; real-capture scores never use it as a reference. "
              "Estimators are simulated as true normals/depth + blur + correlated noise (independent seeds)."),
        verdict=verdict, paired=table,
        kept_metrics=[k for k, v in verdict.items() if v["status"] == "pass"],
        dropped_metrics=[k for k, v in verdict.items() if v["status"] == "fail"],
    )
    jdump(out, BENCH / "metric_validation.json")
    print("kept:", out["kept_metrics"])
    print("dropped:", out["dropped_metrics"])
    for k, v in verdict.items():
        print(f"{v['status']:7s} {k:34s} fails={v.get('failed_against')} minwin={v.get('min_win_frac')}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    s = sub.add_parser("score")
    s.add_argument("--variant", required=True)
    s.add_argument("--no-photo", action="store_true")
    sub.add_parser("summarize")
    a = ap.parse_args()
    {"build": lambda a: build_variants(), "score": cmd_score, "summarize": cmd_summarize}[a.cmd](a)


if __name__ == "__main__":
    main()
