"""HISTORICAL DUCK STUDY ONLY: reproduces the original duck fidelity study; not part of the generic lane.
Requires --duck-workspace DIR (or OPENCAMERA3D_DUCK_WORKSPACE) for the historical inputs and FID_CAPTURE_MANIFEST
pointing at a duck manifest built by duck_manifest.py; outputs go to that manifest's NEW work_dir (the frozen
historical directory is never written). Duck numbers are historical results.

TRELLIS.2 BF16 vs INT8-ConvRot comparison (CPU only; reads outputs of fid_trellis_precision.py and the frozen benchmark scores).

  fid_precision_compare.py cost                         # runtime / peak VRAM per run (run.json), per-stage means
  fid_precision_compare.py gen --folds A0,E1            # per-output geometry: precision pairs vs seed pairs vs INT8 re-run
  fid_precision_compare.py scores --bf16 NAME --int8 NAME --folds A0,E1 --out TAG   # paired frozen-benchmark deltas
Results are written to candidates/trellis_precision/. Nothing here changes a frozen benchmark file or an existing output.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import _duck  # noqa: E402,F401  (historical duck study only: consumes --duck-workspace)
from fid_common import FID  # noqa: E402

CAND = FID / "candidates/trellis_prior"
OUT = FID / "candidates/trellis_precision"
SETS, SEEDS = (0, 1, 2), (42, 43)
DIRS = {"int8": "", "bf16": "_bf16", "int8rep": "_int8rep"}


def jread(p):
    with open(p) as f:
        return json.load(f)


def jwrite(p, o):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(o, f, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))


def run_json(fold, kind, s, seed):
    p = CAND / f"{fold}{DIRS[kind]}/gen/view_set_{s}/seed{seed}/run.json"
    return jread(p) if p.is_file() else None


# ------------------------------------------------------------------------------------------------------ cost
def cmd_cost(a):
    rows = []
    for fold in a.folds.split(","):
        for kind in DIRS:
            for s, seed in itertools.product(SETS, SEEDS):
                r = run_json(fold, kind, s, seed)
                if not r:
                    continue
                st = r["stages"]
                q = r["quantization_offload_mode"]
                t = lambda k: st[k]["t_s"]
                rows.append(dict(
                    fold=fold, kind=kind, set=s, seed=seed, graph_s=r["seconds_node_graph"], slot_s=r["seconds_gpu_slot"],
                    t_structure=t("structure_sample") - t("load_models"), t_shape512=t("shape512_sample") - t("structure_decode"),
                    t_shape_hr=t("shape_hr_sample") - t("shape512_sample"), t_load=t("load_models") - t("conditioning"),
                    torch_alloc_mib=r["peak_vram_torch_allocated_mib"], torch_res_mib=r["peak_vram_torch_reserved_mib"],
                    device_peak_mib=r["peak_vram_whole_device_sampled_mib"], baseline_mib=q.get("gpu_baseline_mib_other_apps"),
                    cap_alloc_mib=q.get("allocator_cap_mib"), comfy_args=" ".join(q.get("comfy_args", [])),
                    voxels32=r["structure_voxels_32"], hr_tokens=r["hr_hr_tokens"] if "hr_hr_tokens" in r else r["hr_tokens"]))
    jwrite(OUT / "cost_runs.json", rows)
    print("kind     fold n  graph_s  slot_s  struct  s512   hr    load  torch_alloc torch_res dev_peak baseline  args")
    for fold in a.folds.split(","):
        for kind in DIRS:
            rs = [r for r in rows if r["fold"] == fold and r["kind"] == kind]
            if not rs:
                continue
            m = lambda k: np.mean([r[k] for r in rs])
            print(f"{kind:8s} {fold:3s} {len(rs):2d} {m('graph_s'):7.1f} {m('slot_s'):7.1f} {m('t_structure'):6.1f} {m('t_shape512'):6.1f} "
                  f"{m('t_shape_hr'):6.1f} {m('t_load'):5.1f} {m('torch_alloc_mib'):10.0f} {m('torch_res_mib'):9.0f} "
                  f"{m('device_peak_mib'):8.0f} {m('baseline_mib'):8.0f}  {rs[0]['comfy_args']}")


# ------------------------------------------------------------------------------------------------------ gen geometry
def load_scene(path):
    import open3d as o3d
    import trimesh
    m = trimesh.load(str(path), force="mesh", process=False)
    t = o3d.t.geometry.TriangleMesh()
    t.vertex.positions = o3d.core.Tensor(np.asarray(m.vertices, np.float32))
    t.triangle.indices = o3d.core.Tensor(np.asarray(m.faces, np.int32))
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(t)
    return m, sc, o3d


def surface_stats(m):
    adj = m.face_adjacency_angles
    deg = np.degrees(adj)
    return dict(faces=int(len(m.faces)), area=float(m.area), volume=float(m.volume) if m.is_watertight else None,
                watertight=bool(m.is_watertight), dihedral_mean_deg=float(deg.mean()), dihedral_p95_deg=float(np.percentile(deg, 95)),
                frac_dihedral_gt30=float((deg > 30).mean()))


def pair_metrics(A, B, px, n_surf=300_000):
    (mA, sA, o3d), (mB, sB, _) = A, B
    out = {}
    d = {}
    nrm = {}
    for tag, (m, other) in dict(ab=(mA, sB), ba=(mB, sA)).items():
        pts, fid = m.sample(n_surf, return_index=True)
        q = o3d.core.Tensor(np.asarray(pts, np.float32))
        r = other.compute_closest_points(q)
        cp = r["points"].numpy()
        d[tag] = np.linalg.norm(cp - pts, axis=1)
        other_mesh = mB if tag == "ab" else mA
        n_other = other_mesh.face_normals[r["primitive_ids"].numpy().astype(np.int64)]
        cosv = np.clip(np.einsum("ij,ij->i", m.face_normals[fid], n_other), -1, 1)
        nrm[tag] = np.degrees(np.arccos(cosv))
    dd = np.concatenate([d["ab"], d["ba"]])
    nn = np.concatenate([nrm["ab"], nrm["ba"]])
    out["chamfer_mean_px"] = float(dd.mean() / px)
    out["chamfer_p95_px"] = float(np.percentile(dd, 95) / px)
    out["chamfer_p99_px"] = float(np.percentile(dd, 99) / px)
    out["frac_within_2px"] = float((dd <= 2 * px).mean())
    out["normal_dev_med_deg"] = float(np.median(nn[dd <= 4 * px])) if (dd <= 4 * px).any() else None
    out["frac_normal_dev_gt45"] = float((nn[dd <= 4 * px] > 45).mean()) if (dd <= 4 * px).any() else None
    out["sil_iou_mv"] = mv_sil_iou(sA, sB, mA, mB, o3d)
    return out


def view_dirs():
    az = np.radians(np.arange(0, 360, 30))
    dirs = []
    for el in (30, 55, 80):
        e = np.radians(el)
        dirs += [np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)]) for a in az]
    return dirs


def mv_sil_iou(sA, sB, mA, mB, o3d, n=160):
    """Mean silhouette IoU over 36 orthographic views. Robust to inner shells and open meshes, unlike ray-parity occupancy.
    The directions are only fixed in the SfM lattice; gravity is not needed for a symmetric A-vs-B overlap."""
    c = (np.minimum(mA.bounds[0], mB.bounds[0]) + np.maximum(mA.bounds[1], mB.bounds[1])) / 2
    R = np.linalg.norm(np.maximum(mA.bounds[1], mB.bounds[1]) - np.minimum(mA.bounds[0], mB.bounds[0])) / 2 * 1.05
    g = np.linspace(-R, R, n)
    gu, gv = np.meshgrid(g, g)
    ious = []
    for d in view_dirs():
        u = np.cross(d, [0, 0, 1.0])
        u /= np.linalg.norm(u)
        v = np.cross(d, u)
        org = c + gu[..., None] * u + gv[..., None] * v - 3 * R * d
        rays = np.concatenate([org, np.broadcast_to(d, org.shape)], -1).reshape(-1, 6).astype(np.float32)
        ra = np.isfinite(sA.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy())
        rb = np.isfinite(sB.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy())
        u_ = (ra | rb).sum()
        ious.append((ra & rb).sum() / u_ if u_ else np.nan)
    return float(np.nanmean(ious))


def cmd_gen(a):
    res = {}
    for fold in a.folds.split(","):
        px = jread(CAND / fold / "prior_report.json")["fused_prior"]["grid_spacing_world"]
        scenes, stats = {}, {}

        def get(kind, s, seed):
            k = (kind, s, seed)
            if k not in scenes:
                p = CAND / f"{fold}{DIRS[kind]}/aligned/set{s}_seed{seed}.ply"
                if not p.is_file():
                    return None
                scenes[k] = load_scene(p)
                stats[k] = surface_stats(scenes[k][0])
            return scenes[k]
        pairs = []
        for s, seed in itertools.product(SETS, SEEDS):
            pairs.append(("precision_same_set_seed", "bf16", "int8", s, seed, s, seed))
        for kind in ("int8", "bf16"):
            for s in SETS:
                pairs.append((f"seed42_vs_seed43_{kind}", kind, kind, s, 42, s, 43))
        for s in SETS:
            pairs.append(("rerun_int8_same_set_seed", "int8rep", "int8", s, 42, s, 42))
        for kind in ("int8", "bf16"):
            for seed in SEEDS:
                for s1, s2 in itertools.combinations(SETS, 2):
                    pairs.append((f"viewset_pairs_{kind}", kind, kind, s1, seed, s2, seed))
        rows = []
        for grp, ka, kb, s1, d1, s2, d2 in pairs:
            A, B = get(ka, s1, d1), get(kb, s2, d2)
            if A is None or B is None:
                continue
            m = pair_metrics(A, B, px)
            rows.append(dict(group=grp, a=f"{ka}:set{s1}_seed{d1}", b=f"{kb}:set{s2}_seed{d2}", **m))
            print(f"[{fold}] {grp:28s} {rows[-1]['a']:18s} {rows[-1]['b']:18s} chamfer {m['chamfer_mean_px']:.2f}px p95 {m['chamfer_p95_px']:.1f} "
                  f"silIoU {m['sil_iou_mv']:.3f} ndev {m['normal_dev_med_deg']:.1f}", flush=True)
        pa, pb = CAND / fold / "prior.ply", CAND / f"{fold}_bf16" / "prior.ply"
        if pa.is_file() and pb.is_file():
            PA, PB = load_scene(pa), load_scene(pb)
            m = pair_metrics(PA, PB, px)
            rows.append(dict(group="fused_prior_int8_vs_bf16", a="int8:prior", b="bf16:prior", **m))
            print(f"[{fold}] fused prior int8 vs bf16: chamfer {m['chamfer_mean_px']:.2f}px p95 {m['chamfer_p95_px']:.1f} "
                  f"silIoU {m['sil_iou_mv']:.3f} ndev {m['normal_dev_med_deg']:.1f}", flush=True)
            stats[("int8", "prior", "fused")] = surface_stats(PA[0])
            stats[("bf16", "prior", "fused")] = surface_stats(PB[0])
        groups = {}
        for g in sorted({r["group"] for r in rows}):
            rs = [r for r in rows if r["group"] == g]
            groups[g] = {k: dict(mean=float(np.mean([r[k] for r in rs if r[k] is not None])),
                                 sd=float(np.std([r[k] for r in rs if r[k] is not None])), n=len(rs))
                         for k in ("chamfer_mean_px", "chamfer_p95_px", "chamfer_p99_px", "frac_within_2px", "normal_dev_med_deg",
                                   "frac_normal_dev_gt45", "sil_iou_mv")}
        per_output = {f"{k[0]}:set{k[1]}_seed{k[2]}": v for k, v in stats.items()}
        res[fold] = dict(px_world=px, pairs=rows, groups=groups, per_output_surface=per_output)
    jwrite(OUT / f"gen_compare_{a.folds.replace(',', '_')}.json", res)
    print(json.dumps({f: v["groups"] for f, v in res.items()}, indent=1)[:6000])


def cmd_res1536(a):
    """A0 set0 seed42 at 1536^3: BF16 vs INT8, plus each against its own 1024^3 output (resolution effect)."""
    px = jread(CAND / "A0" / "prior_report.json")["fused_prior"]["grid_spacing_world"]
    P = {"int8_1536": CAND / "A0_r1536/aligned/set0_seed42.ply", "bf16_1536": CAND / "A0_bf16_r1536/aligned/set0_seed42.ply",
         "int8_1024": CAND / "A0/aligned/set0_seed42.ply", "bf16_1024": CAND / "A0_bf16/aligned/set0_seed42.ply"}
    S = {k: load_scene(p) for k, p in P.items()}
    rows = []
    for name, ka, kb in (("precision_at_1536", "bf16_1536", "int8_1536"), ("precision_at_1024", "bf16_1024", "int8_1024"),
                         ("resolution_effect_int8", "int8_1536", "int8_1024"), ("resolution_effect_bf16", "bf16_1536", "bf16_1024")):
        m = pair_metrics(S[ka], S[kb], px)
        rows.append(dict(pair=name, a=ka, b=kb, **m))
        print(f"{name:26s} chamfer {m['chamfer_mean_px']:.2f}px p95 {m['chamfer_p95_px']:.1f} silIoU {m['sil_iou_mv']:.3f} "
              f"ndev {m['normal_dev_med_deg']:.1f}", flush=True)
    stats = {k: surface_stats(v[0]) for k, v in S.items()}
    jwrite(OUT / "res1536_compare_A0.json", dict(px_world=px, pairs=rows, surface=stats,
                                                  note="aligned PLYs are decimated to 400k faces and may be non-watertight"))


# ------------------------------------------------------------------------------------------------------ benchmark scores
KEYS = [("normals.err_med", -1), ("normals.lt22", -1), ("normals.nedge_f2", +1), ("normals.mid_hf_corr", +1), ("normals.hf_err_med", -1),
        ("photo.lpips", -1), ("photo.dists", -1), ("photo.grad_ssim", +1), ("photo.hf_ratio_log_abs", -1), ("iou", +1)]


def cmd_scores(a):
    import fid_freeze as FZ
    folds = set(a.folds.split(","))
    rows_b = {}
    for nm in a.bf16.split(","):
        rows_b.update(FZ.load_rows(nm))
    rows_i = {}
    for nm in a.int8.split(","):
        rows_i.update(FZ.load_rows(nm))
    ids = [k for k in sorted(set(rows_b) & set(rows_i)) if k[0] in folds]
    from fid_bench import flatten
    out = {"bf16": a.bf16, "int8": a.int8, "frames": len(ids), "folds": sorted(folds), "metrics": {}}
    rng = np.random.default_rng(0)
    for key, direction in KEYS:
        x = np.array([flatten(rows_b[k]).get(key, np.nan) for k in ids])
        y = np.array([flatten(rows_i[k]).get(key, np.nan) for k in ids])
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 6:
            continue
        d = (x - y)[ok]
        blocks = [np.arange(s, min(s + 6, len(d))) for s in range(0, len(d), 6)]
        bs = [d[np.concatenate([blocks[b] for b in rng.integers(0, len(blocks), len(blocks))])].mean() for _ in range(2000)]
        lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        better = (hi < 0) if direction < 0 else (lo > 0)
        worse = (lo > 0) if direction < 0 else (hi < 0)
        out["metrics"][key] = dict(n=int(ok.sum()), bf16=float(x[ok].mean()), int8=float(y[ok].mean()), delta=float(d.mean()),
                                   rel_change=float(d.mean() / max(abs(y[ok].mean()), 1e-9)), ci_lo=lo, ci_hi=hi,
                                   verdict="bf16 better" if better else ("bf16 worse" if worse else "no resolvable difference"))
    jwrite(OUT / f"score_compare_{a.out}.json", out)
    print(f"{a.bf16} vs {a.int8}: {len(ids)} paired frames {sorted(folds)}")
    for k, v in out["metrics"].items():
        print(f"  {k:24s} bf16 {v['bf16']:9.4f} int8 {v['int8']:9.4f} delta {v['delta']:+8.4f} [{v['ci_lo']:+.4f},{v['ci_hi']:+.4f}] {v['verdict']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cost", "gen", "scores", "res1536"])
    ap.add_argument("--folds", default="A0,E1")
    ap.add_argument("--bf16")
    ap.add_argument("--int8")
    ap.add_argument("--out", default="prior")
    a = ap.parse_args()
    {"cost": cmd_cost, "gen": cmd_gen, "scores": cmd_scores, "res1536": cmd_res1536}[a.cmd](a)


if __name__ == "__main__":
    main()
