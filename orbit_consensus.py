"""Overnight batch entrypoint. External code and executables are never supplied by a workflow.

Every capture takes the same lane; nothing (calibration, masks, priors or shape) is inherited from another capture.
Interpreters and model files come from ``opencamera_config`` and fail with the config key when missing.

Targets (each includes the previous ones):
  ingest     native-size keyframes and capture.json
  consensus  generic foreground masks, shared-camera SfM and a measured silhouette hull (descriptive)
  overnight  DA3 depth windows, temporal tracks, fused consensus field and the frozen Mitsuba posterior + review
  fidelity   consensus target, then the generic fidelity lane (TRELLIS prior, refinement, provenance) on all frames
"""

import argparse
import json
from pathlib import Path

from orbit_batch import Stage, digest, exclusive, run_stage, write_json
from opencamera_config import load_config

NODE = Path(__file__).resolve().parent
TARGETS = ("ingest", "consensus", "overnight", "fidelity")


def read(p):
    return json.loads(Path(p).read_bytes())


def run(capture, output, workspace=None, target="consensus", budget=None, release=None, config=None):
    cfg = config or load_config()
    if workspace is not None:
        cfg = type(cfg)({**cfg.data, "workspace": str(workspace)}, cfg.source)
    budget = int(budget or cfg.gpu_cap_mib)
    capture, output = (Path(p).expanduser().resolve() for p in (capture, output))
    if not capture.is_file() or target not in TARGETS:
        raise ValueError(f"A local capture file and one of {TARGETS} are required")
    key = digest(capture)
    job = output / key
    job.mkdir(parents=True, exist_ok=True)
    py = cfg.python("da3")
    report = {"schema": "orbit_batch_v1", "capture": str(capture), "sha256": key,
              "target": target, "requested_cap_mib": budget, "stages": [], "status": "running",
              "planned_stages": ["ingest", "masks", "poses", "hull", "depth", "temporal", "consensus",
                                 "posterior", "review", "fidelity"],
              "policy": "No shared Comfy endpoint is cleared. Workers unload on exit. "
                        "A capture never inherits another capture's calibration, masks, priors or shape."}
    path = job / "result.json"

    def stage(name, script, args, inputs, products, strategy, gpu=False, interpreter=py):
        desc = Stage(name, NODE / script, tuple(map(str, args)), tuple(inputs), tuple(products),
                     strategy, gpu)
        value = run_stage(job, desc, interpreter, budget, {})
        report["stages"].append({k: value[k] for k in ("key", "cache_hit", "directory", "seconds",
                                                         "peak_device_sample_mib", "status")} | {"name": name})
        if release:
            release()
        write_json(path, report)
        return Path(value["directory"])

    with exclusive(job / "batch.lock"):
        write_json(path, report)
        try:
            frozen = stage("ingest", "orbit_ingest.py", ["--capture", capture],
                           [capture, NODE / "extract_orbit_keyframes.py"], ["capture.json", "frames"],
                           "Sequential CPU decode; native-size JPEG 96, no GPU model")
            if target == "ingest":
                report.update(status="complete_ingest", capture_json=str(frozen / "capture.json"))
                return str(path), report
            bi, palm = cfg.model("birefnet_onnx"), cfg.model("palm_onnx")
            mask_root = stage("generic_masks", "orbit_generic_masks.py",
                              ["--capture-json", frozen / "capture.json", "--biref-model", bi, "--palm-model", palm,
                               "--runner-owns-lock"],
                              [frozen / "capture.json", bi, palm, NODE / "orbit_frames.py"], ["masks.json", "frames"],
                              "Frame-local BiRefNet and palm model on CPU", False, cfg.python("isolation"))
            pred = stage("new_capture", "orbit_bootstrap.py",
                         ["--capture-json", frozen / "capture.json", "--masks", mask_root / "masks.json"],
                         [frozen / "capture.json", mask_root / "masks.json", NODE / "orbit_dataset.py",
                          NODE / "orbit_field.py", *sorted((mask_root / "frames").glob("*.png"))],
                         ["bootstrap.json", "bootstrap.glb", "descriptive.json", "bounds.ply", "fit"],
                         "Shared-camera CPU SfM, CPU silhouette carving, occlusion-tested observations")
            d = pred / "descriptive.json"
            report.update(status="descriptive_hull_only", glb=str(pred / "bootstrap.glb"), dataset=str(d),
                          limitation="Measured silhouette hull only. No angular fold calibration or posterior.")
            if target == "fidelity":
                from orbit_fidelity import prepare_capture, run_lane
                manifest = prepare_capture(job, d, kind="descriptive", budget=budget, release=release, report=report)
                lane = run_lane(job, manifest, fold="ALL", budget=budget, release=release, report=report)
                report.update(status="fidelity_descriptive_all", glb=lane["glb"], mesh=lane["mesh"],
                              prior=lane["prior"], turntable=lane["turntable"], provenance=lane["provenance"],
                              fit_scope=lane["scope"], freeze_sha256=lane["freeze_sha256"], labels=lane["labels"],
                              capture_manifest=str(lane.get("manifest", manifest)),
                              limitation="In-sample refit on every registered frame. Held-out evidence comes only from "
                                         "this capture's own frozen fold benchmark (FidelityBenchmark), which measures "
                                         "the method, not this refit. Prior-only regions are generated, and angles the "
                                         "capture never saw cannot be verified.")
            elif target == "overnight":
                from orbit_settings import PRODUCTION
                rows = read(d)["frames"]
                pairs = [Path(r[k]) for r in rows for k in ("image", "mask")]
                model = cfg.model("da3_small")
                dep = stage("dense_depth", "orbit_dense_depth.py", ["--dataset", d, "--model", model],
                            [d, *pairs, model / "model.safetensors"], ["depth.json", "checkpoint.json"],
                            "DA3-Small in calibrated camera windows", True)
                tr = stage("temporal", "orbit_temporal.py", ["--dataset", d], [d, *pairs],
                           ["temporal.json", "triangulated.npz"], "CPU diffuse tracks and highlight slip")
                inputs = [d, pred / "bounds.ply", dep / "depth.json", tr / "triangulated.npz", NODE / "orbit_field.py",
                          *pairs, *sorted(Path(read(d)["fit_model"]).glob("*.bin"))]
                for n, h in read(dep / "checkpoint.json")["windows"].items():
                    window = dep / (n + ".npz")
                    if digest(window) != h:
                        raise ValueError(f"Depth window changed at {window}")
                    inputs.append(window)
                shape = stage("consensus", "orbit_generic_field.py", ["--dataset", d, "--bounds", pred / "bounds.ply",
                              "--depth", dep / "depth.json", "--tracks", tr / "triangulated.npz"], inputs,
                              ["consensus.glb", "field.json", "field.npz", "dataset.json"],
                              "Measured silhouette, depth and triangulated tracks; fixed weights")
                post = stage("descriptive_posterior", "orbit_posterior.py", ["--mesh", shape / "consensus.glb",
                             "--dataset", shape / "dataset.json", *PRODUCTION, "--runner-owns-gpu"],
                             [shape / "dataset.json", shape / "consensus.glb", *pairs],
                             ["posterior.glb", "posterior.json", "settings.json", "fit_inputs.json"],
                             "Frozen sequential three-seed glossy fit; no cross-validation claim", True,
                             cfg.python("mitsuba"))
                review = stage("review", "orbit_review.py", ["--train", d, "--validation", d, "--descriptive",
                               "--hull", pred / "bootstrap.glb", "--field", shape / "field.npz",
                               "--posterior", post / "posterior.glb"],
                               [d, *pairs, pred / "bootstrap.glb", shape / "field.npz", post / "posterior.glb",
                                NODE / "orbit_field.py"],
                               ["review.json", "turntable.mp4", "comparison.png"], "Descriptive original-frame comparison")
                report.update(status="descriptive_posterior_no_oof", glb=str(post / "posterior.glb"),
                              posterior=str(post / "posterior.json"), comparison=str(review / "comparison.png"),
                              turntable=str(review / "turntable.mp4"), fit_scope="final_descriptive_all",
                              limitation="All-frame descriptive fit with the frozen schedule. No out-of-fold claim; run "
                                         "the fidelity benchmark for held-out evidence.")
        except Exception as exc:
            report.update(status="failed", error=str(exc))
            raise
        finally:
            write_json(path, report)
    return str(path), report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--capture", type=Path, required=True)
    p.add_argument("--job-dir", type=Path, required=True)
    p.add_argument("--workspace", type=Path, help="override the configured workspace")
    p.add_argument("--config", type=Path, help="opencamera3d config JSON (default: see opencamera_config)")
    p.add_argument("--target", choices=TARGETS, default="consensus")
    p.add_argument("--max-vram-mib", type=int)
    a = p.parse_args()
    path, result = run(a.capture, a.job_dir, a.workspace, a.target, a.max_vram_mib, config=load_config(a.config))
    print(result["status"], path)