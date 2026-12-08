"""Freeze and verify ONE capture's fidelity benchmark; compare a scored candidate against the frozen success targets.

  fid_freeze.py freeze     # write <work_dir>/benchmark/FROZEN.json (refuses to overwrite)
  fid_freeze.py verify     # recompute hashes; fail closed on drift or on a freeze that belongs to another capture
  fid_freeze.py compare --cand NAME [--ref base_hull]   # paired targets table from scores/NAME.json

A freeze binds: the generic benchmark code (hashes), the scoring SETTINGS, this capture's folds.json, and the
manifest content hash + capture id/sha256. Each capture has its own freeze inside its own work_dir; a freeze from
another capture is rejected. Monocular estimator caches are computed after the freeze from frozen settings and
are content-addressed by their own files; they are evaluation-only (never used for fitting) and not frozen here.

Success targets (relative to the reference mesh, held-out frames, paired per (fold, frame), block-bootstrap 95% CI):
  normals.err_med      >= 15% lower
  normals.nedge_f2     higher            normals.mid_hf_corr  higher
  photo.lpips          lower             photo.dists          lower
  photo.grad_ssim      higher
  iou                  not worse than -0.01
Decision metrics are the ones that passed the historical synthetic validation (KEPT_METRICS); the others
(DROPPED_METRICS) are reported only.
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from fid_bench import BENCH, FEATURE, SETTINGS  # noqa: E402
from fid_common import MANIFEST, jdump  # noqa: E402

SCRIPTS = Path(__file__).parent
FROZEN = BENCH / "FROZEN.json"
SCHEMA = "fid_benchmark_freeze_v2"
CODE = ["fid_manifest.py", "fid_common.py", "fid_env.py", "fid_folds.py", "fid_render.py", "fid_metrics.py",
        "fid_bench.py", "fid_hull.py", "fid_allfold.py", "fid_estimators.py", "fid_freeze.py"]
DATA = ["folds.json"]
ESTIMATOR_CACHES = ["da3", "marigold", "stablenormal"]  # evaluation estimators; moge2 is a fitting cue, never scored against

_PHOTO = ["lpips", "dists", "dino_sim", "grad_ssim"]
KEPT_METRICS = (["iou", "sil_f1", "sil_f2", "sil_f4", "sil_chamfer"]
                + [f"normals.{k}" for k in ("err_med", "err_med_A", "err_med_B", "hf_err_med", "lt11_A", "lt22_A",
                                             "hf_corr", "mid_hf_corr", "nedge_f1", "nedge_f2", "nedge_f4",
                                             "nedge_chamfer")]
                + [f"photo.{k}" for k in _PHOTO]
                + ([f"photo_{FEATURE}.{k}" for k in _PHOTO] if FEATURE else []))
DROPPED_METRICS = (["normals.hf_energy_ratio_n", "normals.mid_hf_energy_ratio_n", "depth_edges.dedge_f2",
                    "depth_edges.dedge_chamfer", "photo.hf_ratio_log_abs"]
                   + ([f"photo_{FEATURE}.hf_ratio_log_abs"] if FEATURE else []))
TARGETS = {
    "normals.err_med": dict(direction=-1, min_rel_gain=0.15),
    "normals.nedge_f2": dict(direction=+1),
    "normals.mid_hf_corr": dict(direction=+1),
    "photo.lpips": dict(direction=-1),
    "photo.dists": dict(direction=-1),
    "photo.grad_ssim": dict(direction=+1),
}
IOU_GUARD = -0.01


class FreezeError(RuntimeError):
    """The capture's freeze is missing, belongs to another capture, or the benchmark drifted since it was written."""


def sha_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def sha_json(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, default=str).encode()).hexdigest()


def cache_digest(name):
    d = BENCH.parent / "cache" / name
    files = sorted(d.glob("*.npz"))
    h = hashlib.sha256()
    for p in files:
        h.update(p.name.encode())
        h.update(sha_file(p).encode())
    return dict(files=len(files), sha256=h.hexdigest())


def snapshot():
    folds_path = BENCH / "folds.json"
    if not folds_path.is_file():
        raise FreezeError(f"no folds at {folds_path}; run fid_folds.py first")
    folds = json.loads(folds_path.read_text(encoding="utf-8"))
    if folds.get("capture_sha256") not in (None, MANIFEST.capture_sha256):
        raise FreezeError(f"{folds_path} was generated for capture {folds.get('capture_sha256')}, "
                          f"not {MANIFEST.capture_sha256}")
    return dict(
        schema=SCHEMA,
        capture=dict(id=MANIFEST.capture_id, sha256=MANIFEST.capture_sha256),
        manifest_sha256=MANIFEST.sha256,
        work_dir_role="this capture only",
        code={n: sha_file(SCRIPTS / n) for n in CODE},
        settings_sha256=sha_json(SETTINGS),
        settings=SETTINGS,
        data={n: sha_file(BENCH / n) for n in DATA if (BENCH / n).exists()},
        estimator_caches="computed after the freeze from the frozen settings; evaluation-only",
        kept_metrics=KEPT_METRICS,
        dropped_metrics=DROPPED_METRICS,
        targets=TARGETS,
        iou_guard=IOU_GUARD,
        folds=sorted(folds["folds"]),
        folds_sha256=sha_file(folds_path),
    )


def freeze():
    if FROZEN.exists():
        raise FreezeError(f"{FROZEN} exists; a freeze is immutable (use a new work_dir to refreeze)")
    snap = snapshot()
    snap["freeze_sha256"] = sha_json(snap)
    snap["frozen_at"] = datetime.now().isoformat(timespec="seconds")
    tmp = FROZEN.with_suffix(".tmp")
    jdump(snap, tmp)
    if FROZEN.exists():
        tmp.unlink()
        raise FreezeError(f"{FROZEN} appeared while freezing; refusing to overwrite")
    tmp.replace(FROZEN)
    return snap["freeze_sha256"]


def verify(quiet=False):
    """freeze_sha256 of this capture's benchmark; FreezeError on any drift (fails closed)."""
    if not FROZEN.is_file():
        raise FreezeError(f"no freeze at {FROZEN}; prepare the capture first (fid_freeze.py freeze)")
    old = json.loads(FROZEN.read_text(encoding="utf-8"))
    if old.get("schema") != SCHEMA:
        raise FreezeError(f"{FROZEN} has schema {old.get('schema')!r}, not {SCHEMA!r} (historical or foreign freeze)")
    cap = old.get("capture") or {}
    if cap.get("sha256") != MANIFEST.capture_sha256 or cap.get("id") != MANIFEST.capture_id:
        raise FreezeError(f"{FROZEN} belongs to capture {cap.get('id')!r} ({str(cap.get('sha256'))[:12]}), "
                          f"not to {MANIFEST.capture_id!r} ({MANIFEST.capture_sha256[:12]})")
    body = {k: v for k, v in old.items() if k not in ("freeze_sha256", "frozen_at")}
    if sha_json(body) != old.get("freeze_sha256"):
        raise FreezeError(f"{FROZEN} was edited after freezing (freeze_sha256 mismatch)")
    new = snapshot()
    bad = [f"{sect}:{k}" for sect in ("code", "data") for k, v in old[sect].items() if new[sect].get(k) != v]
    bad += [k for k in ("settings_sha256", "kept_metrics", "folds_sha256", "manifest_sha256") if old[k] != new[k]]
    if bad:
        raise FreezeError(f"BENCHMARK DRIFT in {FROZEN}: {bad}")
    if not quiet:
        print("benchmark verified:", old["freeze_sha256"])
    return old["freeze_sha256"]


def load_rows(name):
    d = json.load(open(BENCH / "scores" / f"{name}.json"))
    out = {}
    for fn, f in d["folds"].items():
        for r in f["rows"]:
            out[(fn, r["frame"])] = r
    return out


def compare(cand, ref, n_boot=1000, block=6, seed=0, rows=None):
    from fid_bench import flatten
    rc, rr = rows if rows is not None else (load_rows(cand), load_rows(ref))
    ids = sorted(set(rc) & set(rr))
    fc, fr = [flatten(rc[k]) for k in ids], [flatten(rr[k]) for k in ids]
    kept = set(KEPT_METRICS)
    rng = np.random.default_rng(seed)
    res = {}
    for key in sorted(set(fc[0]) & set(fr[0]) if ids else []):
        x = np.array([a.get(key, np.nan) for a in fc])
        y = np.array([b.get(key, np.nan) for b in fr])
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 6:
            continue
        d = (x - y)[ok]
        blocks = [np.arange(s, min(s + block, len(d))) for s in range(0, len(d), block)]
        bs = [d[np.concatenate([blocks[b] for b in rng.integers(0, len(blocks), len(blocks))])].mean()
              for _ in range(n_boot)]
        res[key] = dict(n=int(ok.sum()), cand=float(x[ok].mean()), ref=float(y[ok].mean()), delta=float(d.mean()),
                        ci_lo=float(np.percentile(bs, 2.5)), ci_hi=float(np.percentile(bs, 97.5)))
    verdict = {}
    for key, t in TARGETS.items():
        if key not in kept:
            verdict[key] = dict(status="not_decision_metric")
            continue
        r = res.get(key)
        if r is None:
            verdict[key] = dict(status="no_data")
            continue
        better = r["ci_hi"] < 0 if t["direction"] == -1 else r["ci_lo"] > 0
        extra = True
        if "min_rel_gain" in t:
            extra = (r["ref"] - r["cand"]) / max(abs(r["ref"]), 1e-9) >= t["min_rel_gain"]
        verdict[key] = dict(status="met" if (better and extra) else ("better_not_target" if better else "not_met"),
                            rel_change=(r["cand"] - r["ref"]) / max(abs(r["ref"]), 1e-9), **r)
    iou = res.get("iou")
    verdict["iou_guard"] = dict(status="no_data") if iou is None else dict(
        status="ok" if iou["ci_hi"] > IOU_GUARD and iou["delta"] >= IOU_GUARD else "regressed", **iou)
    verdict["_met"] = sum(v.get("status") == "met" for k, v in verdict.items() if k in TARGETS)
    return dict(cand=cand, ref=ref, frames=len(ids), verdict=verdict, paired=res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["freeze", "verify", "compare"])
    ap.add_argument("--cand", default=None)
    ap.add_argument("--ref", default="base_hull")
    a = ap.parse_args()
    try:
        if a.cmd == "freeze":
            print("frozen", freeze())
        elif a.cmd == "verify":
            verify()
        else:
            out = compare(a.cand, a.ref)
            print(f"{a.cand} vs {a.ref}: {out['frames']} paired held-out frames; "
                  f"targets met {out['verdict']['_met']}/{len(TARGETS)}")
            for k, v in out["verdict"].items():
                if not k.startswith("_"):
                    print(f"  {k:26s} {v['status']:20s}",
                          {x: round(v[x], 4) for x in ("cand", "ref", "delta", "ci_lo", "ci_hi") if x in v})
            jdump(out, BENCH / "scores" / f"compare_{a.cand}_vs_{a.ref}.json")
    except FreezeError as exc:
        print(f"FREEZE ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
