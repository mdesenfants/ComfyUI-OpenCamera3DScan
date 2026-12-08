"""HISTORICAL DUCK STUDY ONLY: reproduces the original duck fidelity study; not part of the generic lane.
Requires --duck-workspace DIR (or OPENCAMERA3D_DUCK_WORKSPACE) for the historical inputs and FID_CAPTURE_MANIFEST
pointing at a duck manifest built by duck_manifest.py; outputs go to that manifest's NEW work_dir (the frozen
historical directory is never written). Duck numbers are historical results.

Collects the BF16-vs-INT8 comparison results into candidates/trellis_precision/summary.json (read-only on everything else)."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import _duck  # noqa: E402,F401  (historical duck study only: consumes --duck-workspace)
from fid_common import FID  # noqa: E402

OUT = FID / "candidates/trellis_precision"
CAND = FID / "candidates"


def jr(p):
    with open(p) as f:
        return json.load(f)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cost():
    rows = jr(OUT / "cost_runs.json")
    out = {}
    for kind in ("int8", "bf16", "int8rep"):
        rs = [r for r in rows if r["kind"] == kind]
        if not rs:
            continue
        m = lambda k: float(np.mean([r[k] for r in rs]))
        out[kind] = dict(n=len(rs), graph_s=m("graph_s"), slot_s=m("slot_s"), structure_s=m("t_structure"), shape512_s=m("t_shape512"),
                         shape_hr_s=m("t_shape_hr"), load_s=m("t_load"), torch_alloc_mib=m("torch_alloc_mib"),
                         torch_reserved_mib=m("torch_res_mib"), device_peak_mib=m("device_peak_mib"), gpu_baseline_mib=m("baseline_mib"),
                         device_peak_minus_baseline_mib=m("device_peak_mib") - m("baseline_mib"))
        for f in ("A0", "E1"):
            q = [r for r in rs if r["fold"] == f]
            if q:
                out[kind][f"slot_s_{f}"] = float(np.mean([r["slot_s"] for r in q]))
    out["slot_ratio_bf16_over_int8"] = out["bf16"]["slot_s"] / out["int8"]["slot_s"]
    out["graph_ratio_bf16_over_int8"] = out["bf16"]["graph_s"] / out["int8"]["graph_s"]
    out["shape_hr_ratio_bf16_over_int8"] = out["bf16"]["shape_hr_s"] / out["int8"]["shape_hr_s"]
    return out


def res1536():
    out = {}
    for kind, d in (("int8", "A0_r1536"), ("bf16", "A0_bf16_r1536")):
        r = jr(CAND / "trellis_prior" / d / "gen/view_set_0/seed42/run.json")
        out[kind] = {k: r.get(k) for k in ("seconds_node_graph", "seconds_gpu_slot", "peak_vram_torch_allocated_mib",
                                            "peak_vram_torch_reserved_mib", "peak_vram_whole_device_sampled_mib")}
        out[kind]["gpu_baseline_mib"] = r["quantization_offload_mode"]["gpu_baseline_mib_other_apps"]
        out[kind]["comfy_args"] = r["quantization_offload_mode"]["comfy_args"]
        out[kind]["checkpoint"] = r["quantization_offload_mode"]["checkpoint"]
    out["slot_ratio_bf16_over_int8"] = out["bf16"]["seconds_gpu_slot"] / out["int8"]["seconds_gpu_slot"]
    out["geometry"] = jr(OUT / "res1536_compare_A0.json")
    return out


def main():
    scores = {}
    for tag in ("prior_A0", "prior_E1", "prior_A0E1", "ls_A0", "ls_E1", "ls_A0E1"):
        p = OUT / f"score_compare_{tag}.json"
        if p.is_file():
            scores[tag] = jr(p)
    models = {p.name: dict(bytes=p.stat().st_size, sha256=sha(p)) for p in sorted((OUT / "models").glob("*"))}
    summary = dict(
        question="TRELLIS.2 BF16 vs INT8-ConvRot on the duck: fidelity (frozen benchmark), runtime, peak VRAM",
        cost=cost(),
        res1536_A0_set0_seed42=res1536(),
        generation_geometry={f: jr(OUT / f"gen_compare_{f}.json")[f]["groups"] for f in ("A0", "E1")
                             if (OUT / f"gen_compare_{f}.json").is_file()},
        benchmark_paired_scores=scores,
        ls_surface_stats=jr(OUT / "ls_surface_stats.json"),
        model_files=models,
    )
    with open(OUT / "summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    c = summary["cost"]
    print("slot ratio", round(c["slot_ratio_bf16_over_int8"], 3), "graph ratio", round(c["graph_ratio_bf16_over_int8"], 3),
          "hr ratio", round(c["shape_hr_ratio_bf16_over_int8"], 3))
    print({k: (v["slot_s"], v["device_peak_mib"], v["device_peak_minus_baseline_mib"]) for k, v in c.items() if isinstance(v, dict)})
    print("1536 slot ratio", round(summary["res1536_A0_set0_seed42"]["slot_ratio_bf16_over_int8"], 3))
    for k, v in models.items():
        print(k, v["bytes"], v["sha256"][:16])


if __name__ == "__main__":
    main()
