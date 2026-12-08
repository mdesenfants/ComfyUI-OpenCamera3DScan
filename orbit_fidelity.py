"""Fidelity lane for any capture described by a fid_capture_v1 manifest.

prepare_capture  manifest (from bootstrap descriptive.json, a NeRF transforms.json or an existing manifest)
                 -> per-capture folds + train-only hulls -> per-capture benchmark freeze
run_lane         TRELLIS.2 prior -> LargeSteps refinement -> watertight provenance GLB -> turntable
stage_for(score) held-out scoring of any mesh on one fold of the capture's own frozen benchmark

The work is done by the generic scripts in ``fidelity/``; this module wraps them as restartable, content-addressed
stages (orbit_batch) and refuses to run a step when the capture's own freeze has drifted. Each capture has its own
work_dir, folds and freeze; nothing here refers to another capture. See docs/FIDELITY.md.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from orbit_batch import Stage, run_stage

NODE = Path(__file__).resolve().parent
FIDELITY = NODE / "fidelity"
MANIFEST_ENV = "FID_CAPTURE_MANIFEST"
DEFAULT_RECIPE = "b3_ls_e"
STEPS = ("prior", "refine", "export", "turntable", "score")
PREPARE_STEPS = ("manifest", "folds", "freeze")
RECIPES = ("b3_ls_e",)
KINDS = ("descriptive", "nerf", "manifest")
PRECISIONS = ("int8", "bf16")
DEFAULT_PRECISION = "int8"
PRIOR_PRODUCTS = ("prior.ply", "prior_report.json", "prior_vertex_spread.npy", "align_report.json")
FREEZE_CODE = ("fid_manifest.py", "fid_common.py", "fid_env.py", "fid_folds.py", "fid_render.py", "fid_metrics.py",
               "fid_bench.py", "fid_hull.py", "fid_allfold.py", "fid_estimators.py", "fid_freeze.py")
FOLD_CODE = ("fid_manifest.py", "fid_common.py", "fid_env.py", "fid_folds.py", "fid_hull.py", "fid_allfold.py")
EVAL_ESTIMATORS = ("marigold", "stablenormal", "da3")  # evaluation-only; never a fitting input
FIT_ESTIMATOR = "moge2"
LABELS = "provenance 0 measured, 1 measured+prior, 2 prior-only; prior-only detail is generated, not observed"
DECISION = ("normals.err_med", "normals.lt22_A", "normals.mid_hf_corr", "normals.nedge_f2", "photo.lpips",
            "photo.dists", "photo.grad_ssim", "iou")


def interpreter():
    """The fidelity-script environment (python.da3 in opencamera_config); raises ConfigError naming the key."""
    from opencamera_config import load_config
    return load_config().python("da3")


def _manifest(manifest):
    path = Path(manifest).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Capture manifest not found: {path}. Build one with prepare_capture or "
                                "fidelity/fid_manifest.py (docs/FIDELITY.md).")
    return path


def work_dir(manifest):
    """The manifest's work_dir (folds, freeze, caches, candidates and scores of that capture only)."""
    path = _manifest(manifest)
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if data.get("schema") != "fid_capture_v1" or not data.get("work_dir"):
        raise ValueError(f"{path} is not a fid_capture_v1 manifest with a work_dir")
    wd = Path(data["work_dir"]).expanduser()
    return (wd if wd.is_absolute() else path.parent / wd).resolve()


def benchmark_dir(manifest):
    return work_dir(manifest) / "benchmark"


def hull_mesh(manifest, fold):
    """Train-only visual hull of a fold (the all-frame hull for ALL): the reference baseline for scoring."""
    wd = work_dir(manifest)
    path = wd / "candidates" / "final" / "hull_ALL.ply" if fold == "ALL" else wd / "benchmark" / "baselines" / f"hull_{fold}.ply"
    if not path.is_file():
        raise FileNotFoundError(f"No hull for fold {fold} at {path}; run prepare_capture first")
    return path


def _folds(manifest):
    path = benchmark_dir(manifest) / "folds.json"
    if not path.is_file():
        raise FileNotFoundError(f"No folds for {manifest} at {path}; run prepare_capture (or fid_folds.py) first")
    return json.loads(path.read_text(encoding="utf-8"))


def fold_names(manifest):
    """['ALL', <held-out folds of this capture>]. ALL is the in-sample descriptive scope, never held-out evidence."""
    return ["ALL"] + [n for n in _folds(manifest)["folds"] if n != "ALL"]


def _env(manifest):
    return {**os.environ, MANIFEST_ENV: str(_manifest(manifest)), "PYTHONIOENCODING": "utf-8",
            "PYTHONPATH": os.pathsep.join([str(FIDELITY), str(NODE)])}


def _run(cmd, manifest, what):
    done = subprocess.run([str(c) for c in cmd], cwd=FIDELITY, env=_env(manifest))
    if done.returncode:
        raise RuntimeError(f"Fidelity {what} failed with exit code {done.returncode}")


def verify_freeze(manifest):
    """Fail closed when the capture's benchmark code, settings, folds or manifest no longer match its FROZEN.json,
    or when the freeze belongs to another capture. Returns the freeze sha256."""
    manifest = _manifest(manifest)
    done = subprocess.run([str(interpreter()), str(FIDELITY / "fid_freeze.py"), "verify"], capture_output=True,
                          text=True, cwd=FIDELITY, env=_env(manifest))
    if done.returncode:
        raise RuntimeError("Fidelity benchmark drift or failed verification: " + (done.stdout + done.stderr)[-800:])
    return json.loads((benchmark_dir(manifest) / "FROZEN.json").read_text(encoding="utf-8"))["freeze_sha256"]


def prior_tag(views=4, res=1024, seeds="42,43", n_sets=3, precision=DEFAULT_PRECISION, key=""):
    """Candidate-folder suffix: one folder per prior setting and stage key (code + inputs), so a selection or
    generation is reused only when an interrupted stage with the same key resumes."""
    tag = f"_{precision}_v{int(views)}_n{int(n_sets)}_r{int(res)}_s{str(seeds).replace(',', '-')}"
    return tag + (f"_k{key[:12]}" if key else "")


def _stage_key(stage_dir):
    name = Path(stage_dir).name
    return name if re.fullmatch(r"[0-9a-f]{64}", name) else ""


def build_command(manifest, step, fold, stage_dir, prior=None, mesh=None, recipe=DEFAULT_RECIPE, res=1024, views=4,
                  seeds="42,43", n_sets=3, precision=DEFAULT_PRECISION, stride=2, photo=True, name="candidate",
                  budget=11776):
    """The exact subprocess (script and arguments) that realises one step. Pure: no files are read."""
    if step not in STEPS:
        raise ValueError(f"Unsupported step {step!r}; steps: {STEPS}")
    if not fold or not str(fold).replace("_", "").isalnum():
        raise ValueError(f"Invalid fold name {fold!r}")
    if recipe not in RECIPES:
        raise ValueError(f"Unsupported recipe {recipe!r}; screened recipes: {RECIPES}")
    if precision not in PRECISIONS:
        raise ValueError(f"Unsupported TRELLIS precision {precision!r}; choose one of {PRECISIONS}")
    stage_dir = Path(stage_dir)
    if step == "prior":
        return [str(FIDELITY / "fid_trellis_prior.py"), "--fold", fold, "--views", str(int(views)),
                "--n-sets", str(int(n_sets)), "--res", str(int(res)), "--seeds", str(seeds),
                "--precision", precision, "--cap-mib", str(int(budget)),
                "--tag", prior_tag(views, res, seeds, n_sets, precision, _stage_key(stage_dir)), "--stages", "select,gen,align,fuse,sheet"]
    if step == "refine":
        if not prior:
            raise ValueError("refine needs the prior mesh")
        return [str(FIDELITY / "fid_fit.py"), "--fold", fold, "--recipe", recipe, "--init", str(prior),
                "--out", str(stage_dir / "fit")]
    if step == "export":
        if not (mesh and prior):
            raise ValueError("export needs the refined mesh and the prior it was initialised from")
        spread = Path(prior).with_name("prior_vertex_spread.npy")
        return [str(FIDELITY / "fid_provenance.py"), "--mesh", str(mesh), "--out", str(stage_dir / "provenance"),
                "--frames", "all" if fold == "ALL" else f"{fold}:train", "--max-frames", "150", "--ensure-normals",
                "--prior-ply", str(prior), "--spread", str(spread), "--glb", str(stage_dir / "fidelity.glb"),
                "--name", "fidelity"]
    if step == "turntable":
        if not mesh:
            raise ValueError("turntable needs a mesh")
        return [str(FIDELITY / "fid_turntable.py"), "--meshes", f"fidelity={mesh}", "--out", str(stage_dir / "turntable"),
                "--elevations", "30,55,80", "--frames", "36", "--size", "480", "--tag", "fidelity"]
    if fold == "ALL":
        raise ValueError("The benchmark has no held-out frames for ALL; score a fold-trained mesh instead")
    if not mesh:
        raise ValueError("score needs a mesh")
    cmd = [str(FIDELITY / "fid_bench.py"), "--mesh", str(mesh), "--name", name, "--folds", fold,
           "--stride", str(int(stride)), "--out", str(stage_dir / "score.json")]
    return cmd if photo else cmd + ["--no-photo"]


def estimator_commands(step, fold, stride=2):
    """Monocular caches a step needs before it runs. MoGe-2 normals are the only fitting cue (train frames only);
    Marigold / StableNormal / DA3 are evaluation estimators on held-out test frames and never reach a fit."""
    script = str(FIDELITY / "fid_estimators.py")
    if step == "refine":
        frames = "usable" if fold == "ALL" else f"train:{fold}"
        return [[script, "run", "--estimator", FIT_ESTIMATOR, "--frames", frames]]
    if step == "score":
        return [[script, "run", "--estimator", e, "--frames", f"test:{fold}:{int(stride)}"] for e in EVAL_ESTIMATORS]
    return []


def collect(manifest, step, fold, stage_dir, **options):
    """Copy a step's products from the capture's work_dir into the content-addressed stage directory."""
    if step != "prior":
        return
    keys = ("views", "res", "seeds", "n_sets", "precision")
    tag = prior_tag(**{k: options[k] for k in keys if options.get(k) is not None}, key=_stage_key(stage_dir))
    source = work_dir(manifest) / "candidates" / "trellis_prior" / f"{fold}{tag}"
    if not (source / "DONE.json").is_file():
        raise RuntimeError(f"The prior finished without {source / 'DONE.json'}")
    for name in (*PRIOR_PRODUCTS, "DONE.json"):
        shutil.copy2(source / name, Path(stage_dir) / name)


def run_worker(manifest, step, fold, stage_dir, **options):
    manifest = _manifest(manifest)
    verify_freeze(manifest)
    py = interpreter()
    for cmd in estimator_commands(step, fold, options.get("stride", 2)):
        _run([py, *cmd], manifest, f"{step} estimator cache ({cmd[3]})")
    _run([py, *build_command(manifest, step, fold, stage_dir, **options)], manifest, f"step {step}")
    collect(manifest, step, fold, stage_dir, **options)


def _record(report, value, name):
    if report is not None:
        report.setdefault("stages", []).append(
            {k: value.get(k) for k in ("key", "cache_hit", "directory", "seconds", "peak_device_sample_mib", "status")}
            | {"name": name})


def _code(names):
    return [FIDELITY / n for n in names]


def prepare_capture(job, source, kind="descriptive", budget=11776, release=None, report=None):
    """Build and validate this capture's fid_capture_v1 manifest, then its folds/hulls and its own benchmark freeze,
    each as a cached stage under `job`. Returns the manifest path (its work_dir sits beside it).

    kind: "descriptive" = orbit_bootstrap descriptive.json, "nerf" = transforms.json, "manifest" = an existing
    fid_capture_v1 manifest (copied with a fresh work_dir; the original's folds and freeze are never touched)."""
    if kind not in KINDS:
        raise ValueError(f"Unsupported capture kind {kind!r}; choose one of {KINDS}")
    source = Path(source).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Capture source not found: {source}")
    job, py, me = Path(job), interpreter(), Path(__file__).resolve()
    # The freeze code is a manifest-stage input: a new benchmark code version gets a new work_dir and a new freeze
    # instead of drifting (and failing) against an old one.
    value = run_stage(job, Stage("fidelity_manifest", me, ("--step", "manifest", "--kind", kind, "--source", str(source)),
                                 (source, *_code(FREEZE_CODE)), ("capture.json",),
                                 "CPU: build and validate the per-capture fid_capture_v1 manifest", False),
                      py, budget, {"kind": kind})
    _record(report, value, "fidelity_manifest")
    if release:
        release()
    manifest = Path(value["directory"]) / "capture.json"
    value = run_stage(job, Stage("fidelity_folds", me, ("--step", "folds", "--manifest", str(manifest)),
                                 (manifest, *_code(FOLD_CODE)), ("folds.json", "hull_report.json"),
                                 "CPU: azimuth/elevation held-out folds and train-only visual hulls", False),
                      py, budget, {})
    _record(report, value, "fidelity_folds")
    if release:
        release()
    folds = Path(value["directory"]) / "folds.json"
    value = run_stage(job, Stage("fidelity_freeze", me, ("--step", "freeze", "--manifest", str(manifest)),
                                 (manifest, folds, *_code(FREEZE_CODE)), ("FROZEN.json",),
                                 "CPU: per-capture benchmark freeze (never overwritten; verified on every use)", False),
                      py, budget, {})
    _record(report, value, "fidelity_freeze")
    if release:
        release()
    return manifest


def prepare_worker(step, stage_dir, manifest=None, kind=None, source=None):
    sys.path[:0] = [str(FIDELITY)]
    stage_dir = Path(stage_dir)
    if step == "manifest":
        import fid_manifest as fm
        out = stage_dir / "capture.json"
        if kind == "descriptive":
            fm.from_descriptive(source, out, work_dir="work")
        elif kind == "nerf":
            fm.from_nerf(source, out, work_dir="work")
        else:
            fm.rebase(source, out, work_dir="work")
        fm.load(out, check_sizes=True)
        return
    manifest = _manifest(manifest)
    py, bench = interpreter(), benchmark_dir(manifest)
    if step == "folds":
        if not (bench / "folds.json").is_file():
            _run([py, FIDELITY / "fid_folds.py"], manifest, "fold generation")
        folds = json.loads((bench / "folds.json").read_text(encoding="utf-8"))
        if any(not (bench / "baselines" / f"hull_{n}.ply").is_file() for n in folds["folds"]) or \
                not (bench / "baselines" / "hull_report.json").is_file():
            _run([py, FIDELITY / "fid_hull.py"], manifest, "fold hulls")
        if not (work_dir(manifest) / "candidates" / "final" / "hull_ALL.ply").is_file():
            _run([py, FIDELITY / "fid_allfold.py", "hull"], manifest, "all-frame hull")
        shutil.copy2(bench / "folds.json", stage_dir / "folds.json")
        shutil.copy2(bench / "baselines" / "hull_report.json", stage_dir / "hull_report.json")
        return
    if not (bench / "FROZEN.json").is_file():
        _run([py, FIDELITY / "fid_freeze.py", "freeze"], manifest, "freeze")
    verify_freeze(manifest)
    shutil.copy2(bench / "FROZEN.json", stage_dir / "FROZEN.json")


def stage_for(job, manifest, step, fold, budget, release=None, report=None, **options):
    """Run one step for one fold as a cached stage. The scripts take the shared GPU lock themselves while they use
    the GPU, so the runner does not hold it."""
    if step not in STEPS:
        raise ValueError(f"Unsupported step {step!r}; steps: {STEPS}")
    manifest = _manifest(manifest)
    names = fold_names(manifest)
    if fold not in names:
        raise ValueError(f"Fold {fold!r} is not defined for this capture; choose one of {names}")
    freeze = verify_freeze(manifest)
    bench = benchmark_dir(manifest)
    args = ["--manifest", manifest, "--step", step, "--fold", fold]
    inputs = [*sorted(FIDELITY.glob("fid_*.py")), manifest, bench / "folds.json", bench / "FROZEN.json"]
    for flag, key in (("--prior", "prior"), ("--mesh", "mesh")):
        if options.get(key):
            args += [flag, Path(options[key]).resolve()]
            inputs.append(Path(options[key]).resolve())
    if step == "export" and options.get("prior"):
        inputs.append(Path(options["prior"]).resolve().with_name("prior_vertex_spread.npy"))
    for flag, key in (("--recipe", "recipe"), ("--res", "res"), ("--views", "views"), ("--seeds", "seeds"),
                      ("--n-sets", "n_sets"), ("--precision", "precision"), ("--stride", "stride"), ("--name", "name")):
        if options.get(key) is not None:
            args += [flag, options[key]]
    if options.get("photo") is False:
        args.append("--no-photo")
    if step == "prior":
        args += ["--budget", int(budget)]
    products = {"prior": PRIOR_PRODUCTS + ("DONE.json",), "refine": ("fit/mesh.ply", "fit/fit_report.json"),
                "export": ("fidelity.glb", "provenance"), "turntable": ("turntable",),
                "score": ("score.json",)}[step]
    desc = Stage(f"fidelity_{step}", Path(__file__).resolve(), tuple(map(str, args)), tuple(inputs), products,
                 "Generic fidelity scripts, resumable; each takes the shared GPU lock only while it uses the GPU", False)
    value = run_stage(Path(job), desc, interpreter(), budget, {"freeze": freeze})
    _record(report, value, f"fidelity_{step}")
    if release:
        release()
    return Path(value["directory"])


def summarize(score_path, fold):
    """Mean and 95% block-bootstrap interval of the decision metrics. Lower is better only for errors, LPIPS and DISTS."""
    aggregate = json.loads(Path(score_path).read_text(encoding="utf-8"))["folds"][fold]["aggregate"]
    return {k: {x: round(aggregate[k][x], 4) for x in ("mean", "lo", "hi", "n")} for k in DECISION if k in aggregate}


def run_lane(job, manifest, fold="ALL", budget=11776, release=None, report=None, recipe=DEFAULT_RECIPE, **prior_options):
    """prior -> refine -> export -> turntable for one fold. Returns product paths and the labelled scope.

    prior_options: views, res, seeds, n_sets, precision ("int8" default, "bf16" opt-in)."""
    manifest = _manifest(manifest)
    prior = stage_for(job, manifest, "prior", fold, budget, release, report, **prior_options)
    fit = stage_for(job, manifest, "refine", fold, budget, release, report, recipe=recipe, prior=prior / "prior.ply")
    glb = stage_for(job, manifest, "export", fold, budget, release, report, mesh=fit / "fit" / "mesh.ply",
                    prior=prior / "prior.ply")
    turn = stage_for(job, manifest, "turntable", fold, budget, release, report, mesh=fit / "fit" / "mesh.ply")
    scope = ("final_descriptive_all: fitted on every registered frame, in-sample, not held-out evidence"
             if fold == "ALL" else f"fold {fold}: fitted on that fold's training frames only")
    done = json.loads((prior / "DONE.json").read_text(encoding="utf-8"))
    return {"prior": str(prior / "prior.ply"), "mesh": str(fit / "fit" / "mesh.ply"), "glb": str(glb / "fidelity.glb"),
            "provenance": str(glb / "provenance"), "turntable": str(turn / "turntable"), "scope": scope,
            "labels": LABELS, "freeze_sha256": verify_freeze(manifest), "manifest": str(manifest),
            "trellis_precision": done.get("trellis_precision")}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--step", choices=STEPS + PREPARE_STEPS, required=True)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--kind", choices=KINDS)
    p.add_argument("--source", type=Path)
    p.add_argument("--fold")
    p.add_argument("--prior", type=Path)
    p.add_argument("--mesh", type=Path)
    p.add_argument("--recipe", default=DEFAULT_RECIPE)
    p.add_argument("--res", type=int, default=1024)
    p.add_argument("--views", type=int, default=4)
    p.add_argument("--seeds", default="42,43")
    p.add_argument("--n-sets", type=int, default=3)
    p.add_argument("--precision", choices=PRECISIONS, default=DEFAULT_PRECISION)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--name", default="candidate")
    p.add_argument("--no-photo", action="store_true")
    p.add_argument("--budget", type=int, default=11776)
    p.add_argument("--stage-dir", type=Path, required=True)
    a = p.parse_args(argv)
    a.stage_dir.mkdir(parents=True, exist_ok=True)
    if a.step in PREPARE_STEPS:
        if a.step == "manifest" and not (a.kind and a.source):
            p.error("--step manifest needs --kind and --source")
        if a.step != "manifest" and not a.manifest:
            p.error(f"--step {a.step} needs --manifest")
        prepare_worker(a.step, a.stage_dir, a.manifest, a.kind, a.source)
        return
    if not (a.manifest and a.fold):
        p.error(f"--step {a.step} needs --manifest and --fold")
    opts = dict(prior=a.prior, mesh=a.mesh, recipe=a.recipe, stride=a.stride, photo=not a.no_photo, name=a.name)
    if a.step == "prior":
        opts.update(res=a.res, views=a.views, seeds=a.seeds, n_sets=a.n_sets, precision=a.precision, budget=a.budget)
    run_worker(a.manifest, a.step, a.fold, a.stage_dir, **opts)


if __name__ == "__main__":
    main()
