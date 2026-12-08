"""B3 'TRELLIS.2 prior': per-fold shape priors from TRAIN frames only.  PRIOR-ONLY, never a reference for the capture.

Pipeline per fold (every stage resumable, outputs under <work_dir>/candidates/trellis_prior/<fold><tag>/):
  select -> gen -> align -> fuse -> sheet -> DONE.json
  select : choose sharp, fully visible, angularly diverse TRAIN view-sets, write conditioning PNGs + gen/selection.json
  gen    : TRELLIS.2 (ComfyUI native nodes) in a private worker under the shared GPU lock
  align  : raw object frame -> SfM world frame (similarity, TRAIN-frame silhouette IoU only)
  fuse   : truncated SDF of every aligned output on one grid -> mean / std (spread) -> prior.ply, prior_sdf.npz
  sheet  : 2x3 contact sheet (TRAIN photos vs the aligned prior)

Run:  FID_CAPTURE_MANIFEST=<capture.json> python fid_trellis_prior.py --fold A0 [--views 4 --n-sets 3 --seeds 42,43 --res 1024]
Held-out ('test'/'buffer') frames are never read: every frame id used is asserted to be in folds[fold]['train_frames'].

Precision (--precision): int8 (default, trellis_2_int8_convrot.safetensors) or bf16 (trellis_2_bf16.safetensors from
Comfy-Org/TRELLIS.2). On a 12 GB card BF16 needs the worker to reserve more VRAM for offload (--reserve-vram 3.5 is added
automatically; with 1.0 it ran out of memory). Every checkpoint is verified against its expected sha256 before use.
Locations come from opencamera_config: python.comfy (worker interpreter), comfy_root (ComfyUI source) and
models.comfy_models (model folders); --comfy-python/--comfy-root/--models-dir override them.
TRELLIS.2 code/weights: MIT.  DINOv3 image encoder: Meta DINOv3 licence.
"""
import argparse
import contextlib
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
FID = CAND = None     # set by parent_imports() from the capture manifest (never in the ComfyUI worker)
MODELS = None         # set by main() from models.comfy_models or --models-dir
PRECISIONS = {  # name: (file below diffusion_models/, expected sha256, description, extra worker ComfyUI args)
    "int8": ("trellis_2_int8_convrot.safetensors", "d01952ad137213f6a868f86b6b877026276f84af5eec23069217475a0bad3a31",
             "INT8 ConvRot (ComfyUI-native; compute dtype bf16)", ()),
    "bf16": ("trellis_2_bf16.safetensors", "bf8ebe29f2d73722ca8a17b7aa65ef07650eb26d04799ae600482058f96921b5",
             "BF16 full-precision weights (Comfy-Org/TRELLIS.2)", ("--reserve-vram", "3.5")),
}
DEFAULT_PRECISION = "int8"
ASSETS = {  # key: (comfy folder kind, subfolder, file, expected sha256)
    "trellis": ("diffusion_models", "diffusion_models", PRECISIONS[DEFAULT_PRECISION][0], PRECISIONS[DEFAULT_PRECISION][1]),
    "dino": ("clip_vision", "clip_vision", "dino_v3_L_naf_fp32.safetensors",
             "4ad2ec4e0879a5b5b04cd97325cc37da954a7b6edca5170b86510f17f2b2290f"),
    "shape": ("vae", "vae", "trellis_2_shape_vae_bf16.safetensors",
              "de0cb4949a76c59ee5c091a995a69bcc8c51d5aeda939f0c641a50d2a72341f4"),
}
LABEL = "prior-only (TRELLIS.2 generated shape prior; not evidence about the real object)"
ALL_NOTE = "final_descriptive_all: in-sample, every registered usable frame trains this build and nothing is held out"
EDGE_MARGIN_PX = 12   # a conditioning view must show the whole object at least this far from the frame border


def use_precision(name):
    """Point ASSETS['trellis'] at the checkpoint of `name` (int8 | bf16)."""
    if name not in PRECISIONS:
        raise ValueError(f"unknown TRELLIS.2 precision {name!r}; choose one of {sorted(PRECISIONS)}")
    f, sha, _, _ = PRECISIONS[name]
    ASSETS["trellis"] = ("diffusion_models", "diffusion_models", f, sha)
    return PRECISIONS[name]


def precision_record(name, assets=None):
    """What gets written to run/prior/DONE manifests: precision, checkpoint file and its expected/verified sha256."""
    f, sha, desc, extra = PRECISIONS[name]
    got = (assets or {}).get("trellis", {})
    return {"precision": name, "checkpoint": f, "description": desc, "sha256_expected": sha,
            "sha256_verified": got.get("sha256") if Path(got.get("path", "")).name == f else None,
            "worker_extra_comfy_args": list(extra)}


def fold_label(fold):
    return f"{LABEL} | {ALL_NOTE}" if fold == "ALL" else LABEL


def fold_kind(fold):
    return "final_descriptive_all" if fold == "ALL" else "benchmark_fold"


# ----------------------------------------------------------------------------------------------- small helpers
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def jwrite(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".writing")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    os.replace(tmp, path)


def jread(path):
    with open(path) as f:
        return json.load(f)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def asset_path(key):
    kind, sub, name, _ = ASSETS[key]
    if MODELS is None:
        raise RuntimeError("models directory not resolved (main() sets it from models.comfy_models)")
    return Path(MODELS) / sub / name


def asset_hashes():
    """sha256 of the three model files, cached by (size, mtime) so the multi-GB checkpoint is hashed once."""
    cache_file = CAND / "asset_hashes.json"
    cache = jread(cache_file) if cache_file.is_file() else {}
    out = {}
    for key in ASSETS:
        p = asset_path(key)
        if not p.is_file():
            from fid_env import ConfigError
            raise ConfigError(f"TRELLIS.2 asset {ASSETS[key][2]} is missing at {p}. Install it below models.comfy_models "
                              f"({ASSETS[key][1]}/) or pass --models-dir; see docs/FIDELITY.md")
        st = p.stat()
        c = cache.get(str(p))
        if not c or c["size"] != st.st_size or c["mtime"] != st.st_mtime:
            log(f"hashing {p.name}")
            c = {"size": st.st_size, "mtime": st.st_mtime, "sha256": sha256(p)}
            cache[str(p)] = c
            jwrite(cache_file, cache)
        out[key] = {"path": str(p), "sha256": c["sha256"], "expected_sha256": ASSETS[key][3],
                    "matches_earlier_verified_asset": c["sha256"] == ASSETS[key][3]}
    return out


def verify_assets():
    """Fail closed unless every TRELLIS.2 asset matches its expected sha256."""
    hashes = asset_hashes()
    bad = {k: v for k, v in hashes.items() if not v["matches_earlier_verified_asset"]}
    if bad:
        raise RuntimeError("TRELLIS.2 asset hash mismatch (refusing to generate): "
                           + "; ".join(f"{k}: {v['path']} sha256 {v['sha256']} != expected {v['expected_sha256']}"
                                       for k, v in bad.items()))
    return hashes


# ----------------------------------------------------------------------------------------------- worker (COMFY venv)
def worker(spec_path):
    """Private ComfyUI-native-node TRELLIS.2 run (structure -> 512 shape -> cascade upsample -> decode).
    Mirrors the official 3d_pixal3d_trellis2 template (ModelSamplingSD3 5, RescaleCFG 0.7/0.5, CFGOverride)."""
    spec = jread(spec_path)
    assets = {k: tuple(v) for k, v in spec["assets"].items()}
    models = Path(spec["models_dir"])
    sys.path.insert(0, str(spec["comfy_root"]))
    sys.argv[:] = [sys.argv[0], "--bf16-vae", "--fp16-text-enc", "--disable-dynamic-vram", "--disable-smart-memory",
                   "--reserve-vram", "1.0", *spec.get("comfy_args", [])]
    import comfy.options
    comfy.options.enable_args_parsing()
    import numpy as np
    import torch
    from PIL import Image
    import folder_paths
    import nodes
    import comfy.model_management as mm
    from comfy_extras import nodes_trellis2 as t
    from comfy_extras.nodes_custom_sampler import CFGOverride
    from comfy_extras.nodes_model_advanced import ModelSamplingSD3, RescaleCFG
    from comfy_extras.nodes_save_3d import mesh_item_to_glb_bytes

    for key, (kind, sub, name, _) in assets.items():
        folder_paths.add_model_folder_path(kind, str(models / sub), is_default=True)
    device = mm.get_torch_device()
    if device.type != "cuda":
        raise RuntimeError("CUDA device required")
    total = torch.cuda.get_device_properties(device).total_memory
    if spec.get("allocator_mib"):
        torch.cuda.set_per_process_memory_fraction(min(1.0, spec["allocator_mib"] * 2 ** 20 / total), device)
    torch.cuda.reset_peak_memory_stats(device)
    stages = {}
    t0 = time.monotonic()

    def mark(name):
        torch.cuda.synchronize(device)
        stages[name] = {"t_s": round(time.monotonic() - t0, 2),
                        "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 2 ** 20, 1),
                        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / 2 ** 20, 1)}
        print(f"[worker] {name}: {stages[name]}", flush=True)

    seed, res = int(spec["seed"]), int(spec["res"])
    with torch.inference_mode():
        vision = nodes.CLIPVisionLoader().load_clip(assets["dino"][2])[0]
        if vision.model_type != "dinov3":
            raise RuntimeError("unexpected vision model type")
        images = torch.stack([torch.from_numpy(np.asarray(Image.open(p).convert("RGB"), np.float32) / 255.0)
                              for p in spec["images"]])
        cond = t.Trellis2Conditioning.execute(vision, images)
        all512, all1024 = cond[0][0][0].cpu(), cond[0][0][1]["embeds"].cpu()
        mark("conditioning")
        single = spec["cond_mode"] == "single" or len(images) == 1
        pos = [[all512[:1], {"embeds": all1024[:1]}]]
        neg = [[torch.zeros_like(all512[:1]), {"embeds": torch.zeros_like(all1024[:1])}]]
        vae = nodes.VAELoader().load_vae(assets["shape"][2])[0]
        model = nodes.UNETLoader().load_unet(assets["trellis"][2], "default")[0]
        mark("load_models")

        def multiview(m):
            """Stochastic multi-image conditioning (TRELLIS v1 style): view k = sampler_step % N, cond rows only."""
            state = {"t": None, "n": -1}
            n_views = all512.shape[0]

            def wrapper(apply_model, args):
                c = dict(args["c"])
                ts = args["timestep"]
                tv = float(ts.flatten()[0])
                if tv != state["t"]:
                    state["t"], state["n"] = tv, state["n"] + 1
                k = state["n"] % n_views
                ca, em = c["c_crossattn"].clone(), c["embeds"].clone()
                if ca.shape[0] != len(args["cond_or_uncond"]):
                    raise RuntimeError("unexpected conditioning batch layout")
                for row, flag in enumerate(args["cond_or_uncond"]):
                    if flag == 0:
                        ca[row] = all512[k].to(ca.device, ca.dtype)
                        em[row] = all1024[k].to(em.device, em.dtype)
                c["c_crossattn"], c["embeds"] = ca, em
                return apply_model(args["input"], ts, **c)
            m = m.clone()
            m.set_model_unet_function_wrapper(wrapper)
            return m

        def staged(kind):
            if kind == "structure":
                m = ModelSamplingSD3().patch(model, 5.0)[0]
                m = RescaleCFG().patch(m, 0.7)[0]
                m = CFGOverride.execute(m, 1.0, 0.667, 1.0)[0]
            else:
                m = RescaleCFG().patch(model, 0.5)[0]
                m = CFGOverride.execute(m, 1.0, 0.769, 1.0)[0]
            return m if single else multiview(m)

        ks = nodes.KSampler()
        cfg = spec["cfg"]
        empty = t.EmptyTrellis2LatentStructure.execute(1)[0]
        struct = ks.sample(staged("structure"), seed, spec["steps"][0], cfg, "euler", "normal", pos, neg, empty, 1.0)[0]
        mark("structure_sample")
        voxel = t.VaeDecodeStructureTrellis2.execute(struct, vae, "32")[0]
        n_vox = int(voxel.data.sum().item())
        p1, n1, l1 = t.Trellis2ShapeStage.execute(pos, neg, voxel)
        mark("structure_decode")
        shape512 = ks.sample(staged("shape"), seed, spec["steps"][1], cfg, "euler", "normal", p1, n1, l1, 1.0)[0]
        mark("shape512_sample")
        p2, n2, l2 = t.Trellis2UpsampleStage.execute(p1, n1, shape512, vae, res)
        n_hr = int(l2["coords"].shape[0])
        shape = ks.sample(staged("shape"), seed, spec["steps"][2], cfg, "euler", "simple", p2, n2, l2, 1.0)[0]
        mark("shape_hr_sample")
        mesh = t.VaeDecodeShapeTrellis.execute(shape, vae)[0]
        mark("shape_decode")
        glb = mesh_item_to_glb_bytes(mesh, 0, {"provenance": "TRELLIS.2 generated, prior-only", "seed": seed, "res": res})
        if not glb:
            raise RuntimeError("empty mesh output")
        out = Path(spec["out_dir"]) / "raw.glb"
        tmp = out.with_name("raw.glb.writing")
        tmp.write_bytes(glb)
        os.replace(tmp, out)
        mark("export")
    jwrite(Path(spec["out_dir"]) / "worker_cost.json", {
        "stages": stages, "node_graph_wall_s": round(time.monotonic() - t0, 2),
        "peak_torch_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 2 ** 20, 1),
        "peak_torch_reserved_mib": round(torch.cuda.max_memory_reserved(device) / 2 ** 20, 1),
        "structure_voxels_32": n_vox, "hr_tokens": n_hr, "glb_bytes": len(glb),
        "device": torch.cuda.get_device_name(device), "torch": torch.__version__,
        "vae_dtype": str(vae.vae_dtype), "dino_dtype": str(vision.dtype), "model_dtype": str(model.model.get_dtype()),
        "comfy_args": sys.argv[1:], "single_image_conditioning": single, "precision": spec.get("precision"),
        "checkpoint": assets["trellis"][2]})


# ----------------------------------------------------------------------------------------------- GPU runner (parent)
def gpu_run(spec, folder, cap_mib, timeout_s, use_lock=True, comfy_python=None, lock_wait=6 * 3600):
    """Hold the shared GPU lock only while the private worker runs; sample whole-device VRAM; enforce the cap."""
    import psutil
    import fid_env
    from orbit_batch import gpu_mib
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    python = Path(comfy_python or fid_env.config().python("comfy"))
    ctx = fid_env.gpu_lock(lock_wait) if use_lock else contextlib.nullcontext()
    t_wait = time.monotonic()
    log("waiting for the shared GPU lock")
    with ctx:
        waited = time.monotonic() - t_wait
        baseline = gpu_mib()
        budget = cap_mib - baseline - 450
        if budget < 5500:
            raise RuntimeError(f"whole-device headroom too small: {baseline} MiB in use, cap {cap_mib}")
        spec = dict(spec, allocator_mib=budget)
        spec_path = folder / "worker_spec.json"
        jwrite(spec_path, spec)
        start = time.monotonic()
        peak = baseline
        samples = []
        err = None
        with open(folder / "worker.log", "wb") as logf:
            proc = subprocess.Popen([str(python), "-B", os.path.abspath(__file__), "_worker",
                                     str(spec_path)],
                                    env={**os.environ, "CUDA_VISIBLE_DEVICES": "0", "HF_HUB_OFFLINE": "1",
                                         "TRANSFORMERS_OFFLINE": "1", "PYTHONUNBUFFERED": "1"},
                                    stdout=logf, stderr=subprocess.STDOUT)
            try:
                while True:
                    used = gpu_mib()
                    el = time.monotonic() - start
                    peak = max(peak, used)
                    samples.append((round(el, 1), used))
                    if used > cap_mib or el > timeout_s:
                        err = f"stopped worker: {used} MiB (cap {cap_mib}), {el:.0f}s (timeout {timeout_s})"
                        break
                    try:
                        rc = proc.wait(timeout=0.5)
                        if rc:
                            err = f"worker exit code {rc}; see {folder / 'worker.log'}"
                        break
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if proc.poll() is None:
                    kids = psutil.Process(proc.pid).children(recursive=True)
                    for k in reversed(kids):
                        with contextlib.suppress(psutil.NoSuchProcess):
                            k.kill()
                    proc.kill()
                    proc.wait()
        slot = time.monotonic() - start
    with open(folder / "device_memory.csv", "w") as f:
        f.write("elapsed_s,whole_device_used_mib\n")
        f.writelines(f"{a},{b}\n" for a, b in samples)
    info = {"lock_wait_s": round(waited, 1), "gpu_slot_wall_s": round(slot, 1), "gpu_baseline_mib": baseline,
            "whole_device_cap_mib": cap_mib, "allocator_cap_mib": budget, "sampled_device_peak_mib": peak}
    return err, info


# ----------------------------------------------------------------------------------------------- parent-only imports
def parent_imports():
    """Capture-bound imports (da3/analysis interpreter only; the ComfyUI worker never imports these)."""
    sys.path.insert(0, str(HERE))
    global np, cv2, trimesh, o3d, fc, FID, CAND
    import numpy as np_
    import cv2 as cv2_
    import trimesh as trimesh_
    import open3d as o3d_
    import fid_common as fc_
    np, cv2, trimesh, o3d, fc = np_, cv2_, trimesh_, o3d_, fc_
    FID = fc_.FID
    CAND = FID / "candidates" / "trellis_prior"


def load_folds():
    folds = jread(fc.BENCH / "folds.json")
    import fid_allfold
    return fid_allfold.inject(folds)


def assert_train_only(folds, fold, frames, what):
    F = folds["folds"][fold]
    forbidden = set(F["test_frames_all_stride1"]) | set(F["test_frames"]) | set(F["buffer_frames"])
    frames = {int(i) for i in frames}
    bad = frames & forbidden
    if bad or not frames <= set(F["train_frames"]):
        raise AssertionError(f"{what}: frames outside the TRAIN set of fold {fold}: {sorted(bad)[:10]}")


# ----------------------------------------------------------------------------------------------- view selection
def unit_dir(az, el):
    a, e = np.radians(az), np.radians(el)
    return np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1)


def ang_deg(u, v):
    return np.degrees(np.arccos(np.clip(u @ v.T, -1, 1)))


def select_sets(fold, folds, rig, n_sets, n_views):
    import fid_detail
    fr = folds["frames"]
    usable = set(rig.capture.usable_status)
    pool = [i for i in folds["folds"][fold]["train_frames"]
            if i in rig.E and rig.status(i) in usable and str(i) in fr]
    assert_train_only(folds, fold, pool, "view-selection candidates")
    st = fid_detail.stats(pool, rig)
    pool = [i for i in pool if st[i].get("ok")]
    margin = EDGE_MARGIN_PX
    train = [i for i in pool if st[i]["margin_px"] > margin]  # whole object inside the frame (no truncated silhouettes)
    if len(train) < n_views * n_sets and pool:  # small captures: accept tighter framing rather than fail
        margin = 0
        train = [i for i in pool if st[i]["margin_px"] > 0] or pool
    if len(train) < n_views:
        raise RuntimeError(f"fold {fold}: only {len(train)} usable TRAIN frames with a valid mask; need >= {n_views}")
    lv = np.log(np.array([st[i]["lap_var"] for i in train]) + 1.0)
    ma = np.log(np.array([st[i]["mask_px"] for i in train], float) + 1.0)
    z = lambda a: np.clip((a - a.mean()) / (a.std() + 1e-9), -2, 2)
    q = z(lv) + 0.5 * z(ma)
    feature = next(iter(rig.capture.feature_boxes), None)
    if feature:  # optional bonus when the manifest names a feature region (frames without a box get the minimum)
        fa = np.array([st[i]["feature_px"].get(feature, 0.0) for i in train], float)
        q = q + 0.5 * z(np.log(fa + 1.0))
    az = np.array([fr[str(i)]["az"] for i in train])
    el = np.array([fr[str(i)]["el"] for i in train])
    d = unit_dir(az, el)
    used = np.zeros(len(train), bool)
    near_prev = np.full(len(train), 180.0)
    min_sep = 12.0
    sets = []
    for k in range(n_sets):
        chosen = []
        while len(chosen) < n_views:
            score = q.copy()
            if chosen:
                dmin = ang_deg(d, d[chosen]).min(1)
                score += 3.0 * np.minimum(dmin / 40.0, 1.0)
            score += 1.5 * np.minimum(near_prev / 25.0, 1.0)
            score[used | (near_prev < 4.0)] = -1e9
            if chosen:
                score[chosen] = -1e9
                score[ang_deg(d, d[chosen]).min(1) < min_sep] = -1e9
            j = int(np.argmax(score))
            if score[j] < -1e8:
                if min_sep > 0 and k == 0:  # narrow captures: relax the same-set separation before giving up
                    min_sep = max(0.0, min_sep - 4.0)
                    continue
                break
            chosen.append(j)
        if len(chosen) < n_views:
            if sets:
                log(f"fold {fold}: stopping at {len(sets)} view-set(s); not enough distinct TRAIN frames for set {k}")
                break
            raise RuntimeError(f"fold {fold}: could not fill view-set {k} ({len(chosen)}/{n_views} views)")
        for j in chosen:
            used[j] = True
            near_prev = np.minimum(near_prev, ang_deg(d, d[j:j + 1])[:, 0])
        sets.append({"set": k, "frames": [train[j] for j in chosen],
                     "az": [float(az[j]) for j in chosen], "el": [float(el[j]) for j in chosen],
                     "lap_var": [float(st[train[j]]["lap_var"]) for j in chosen],
                     "mask_px": [int(st[train[j]]["mask_px"]) for j in chosen],
                     **({f"{feature}_px": [float(st[train[j]]["feature_px"].get(feature, 0.0)) for j in chosen]}
                        if feature else {}),
                     "quality_z": [float(q[j]) for j in chosen],
                     "min_pairwise_angle_deg": float(min(ang_deg(d[a:a + 1], d[b:b + 1])[0, 0]
                                                         for a in chosen for b in chosen if a < b)) if len(chosen) > 1 else None})
    return {"fold": fold, "n_candidates": len(train), "n_views": n_views, "n_sets": len(sets),
            "n_sets_requested": n_sets, "sets": sets, "edge_margin_px": margin, "same_set_min_separation_deg": min_sep,
            "feature_bonus": feature,
            "rationale": f"TRAIN frames with a usable mask status ({sorted(usable)}) whose object mask stays > {margin} px "
                         "inside the frame. Greedy per set: quality = z(log Laplacian variance inside the eroded mask) + "
                         "0.5 z(log mask area) (sharp, large views)"
                         + (f" + 0.5 z(log '{feature}' box area) (optional manifest feature box)" if feature else "")
                         + " + up to 3 for angular distance (saturating at 40 deg) on the camera-direction sphere to views "
                         "already in the set (azimuth AND elevation novelty) + up to 1.5 for distance (saturating at 25 deg) to "
                         f"views of earlier sets; frames within {min_sep:g} deg of a view of the same set or 4 deg of a used view "
                         "are excluded, so every set sees different frames. "
                         "Sets therefore differ in azimuth/elevation phase and the spread across runs is an uncertainty signal."}


def centered_camera(K, xy, pad, side):
    """Pure rotation about the optical centre so the contour is centred (same scheme as orbit_generate_observers)."""
    unit = lambda v: v / np.linalg.norm(v)
    lo, hi = xy.min(0), xy.max(0)
    ray = unit(np.linalg.solve(K, [*((lo + hi) / 2), 1.0]))
    right = unit(np.cross([0, 1, 0], ray))
    turn = np.stack((right, np.cross(ray, right), ray))
    H0 = turn @ np.linalg.inv(K)
    pts = np.column_stack((xy, np.ones(len(xy)))) @ H0.T
    focal = (side / 2 - 1) / (np.abs(pts[:, :2] / pts[:, 2:]).max() * pad)
    newK = np.array([[focal, 0, side / 2], [0, focal, side / 2], [0, 0, 1.0]])
    return newK @ H0


def conditioning_image(rig, i, path, side=1024, pad=1.0):
    """Object centred, background removed with rig.mask(i), black background (TRELLIS.2 preprocessing)."""
    mask = rig.mask(i).astype("uint8") * 255
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8))
    image = rig.image(i)
    cnts, _ = cv2.findContours((mask >= 128).astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    xy = np.concatenate(cnts).reshape(-1, 2).astype(float)
    Hm = centered_camera(rig.K, xy, pad, side)
    rgb = cv2.warpPerspective(np.where(mask[..., None] >= 128, image, 0).astype("uint8"), Hm, (side, side), flags=cv2.INTER_CUBIC)
    if not cv2.imwrite(str(path), rgb):
        raise OSError(path)
    return Hm


# ----------------------------------------------------------------------------------------------- stages: select + gen
def fold_dir(fold, tag):
    return CAND / f"{fold}{tag}"


def stage_select(args, fold, folds, rig):
    fd = fold_dir(fold, args.tag)
    sel_path = fd / "gen/selection.json"
    if sel_path.is_file():
        sel = jread(sel_path)
    else:
        sel = select_sets(fold, folds, rig, args.n_sets, args.views)
        sel["head_crops"] = 0
        sel["cond_pad"] = 1.0
        jwrite(sel_path, sel)
    for s in sel["sets"]:
        assert_train_only(folds, fold, s["frames"], f"view-set {s['set']}")
        for i in s["frames"]:
            p = fd / f"gen/view_set_{s['set']}/cond_{i:04d}.png"
            if not p.is_file():
                p.parent.mkdir(parents=True, exist_ok=True)
                conditioning_image(rig, i, p)
    return sel


def stage_gen(args, fold, folds, sel):
    fd = fold_dir(fold, args.tag)
    seeds = [int(s) for s in args.seeds.split(",")]
    which = [int(s) for s in args.sets.split(",")] if args.sets else [s["set"] for s in sel["sets"]]
    runs = []
    for s in sel["sets"]:
        if s["set"] not in which:
            continue
        for seed in seeds:
            out = fd / f"gen/view_set_{s['set']}/seed{seed}"
            if (out / "raw.glb").is_file() and (out / "run.json").is_file():
                had = jread(out / "run.json").get("quantization_offload_mode", {}).get("precision", DEFAULT_PRECISION)
                if had != args.precision:
                    raise RuntimeError(f"{out} holds a {had} generation but --precision {args.precision} was requested; "
                                       "use a different --tag so precisions never share a folder")
                log(f"gen skip (exists) {fold} set{s['set']} seed{seed}")
                runs.append(out)
                continue
            out.mkdir(parents=True, exist_ok=True)
            images = [str(fd / f"gen/view_set_{s['set']}/cond_{i:04d}.png") for i in s["frames"]]
            prec = PRECISIONS[args.precision]
            spec = {"images": images, "seed": seed, "res": args.res, "out_dir": str(out), "cond_mode": args.cond_mode,
                    "steps": [12, 20, 12], "cfg": 7.5,
                    "comfy_args": [*prec[3], *(args.comfy_args.split() if args.comfy_args else [])],
                    "precision": args.precision, "assets": {k: list(v) for k, v in ASSETS.items()},
                    "comfy_root": str(args.comfy_root), "models_dir": str(MODELS)}
            log(f"gen {fold} set{s['set']} seed{seed} res{args.res} {args.precision} frames {s['frames']}")
            err, info = gpu_run(spec, out, args.cap_mib, args.timeout, use_lock=not args.no_lock,
                                comfy_python=args.comfy_python, lock_wait=args.lock_wait)
            if err:
                jwrite(out / "run_failed.json", {"error": err, **info, "spec": spec})
                log(f"GEN FAILED: {err}")
                if args.stop_on_fail:
                    raise RuntimeError(err)
                continue
            cost = jread(out / "worker_cost.json")
            assert_train_only(folds, fold, s["frames"], "run")
            jwrite(out / "run.json", {
                "label": fold_label(fold), "kind": fold_kind(fold), "fold": fold, "view_set": s["set"], "seed": seed, "resolution": args.res,
                "conditioning_frames_train_only": s["frames"], "conditioning_images": [Path(p).name for p in images],
                "cond_mode": args.cond_mode, "steps_structure_shape512_shapehr": spec["steps"], "cfg": spec["cfg"],
                "peak_vram_torch_allocated_mib": cost["peak_torch_allocated_mib"],
                "peak_vram_torch_reserved_mib": cost["peak_torch_reserved_mib"],
                "peak_vram_whole_device_sampled_mib": info["sampled_device_peak_mib"],
                "seconds_node_graph": cost["node_graph_wall_s"], "seconds_gpu_slot": info["gpu_slot_wall_s"],
                "seconds_lock_wait": info["lock_wait_s"],
                "quantization_offload_mode": {
                    "checkpoint": f"{ASSETS['trellis'][2]} ({prec[2]})",
                    "precision": args.precision, "checkpoint_sha256_expected": ASSETS["trellis"][3],
                    "vae_dtype": cost["vae_dtype"], "dino_dtype": cost["dino_dtype"], "model_dtype": cost["model_dtype"],
                    "comfy_args": cost["comfy_args"], "offload": "ComfyUI native model management, smart-memory off, dynamic-vram off",
                    "allocator_cap_mib": info["allocator_cap_mib"], "gpu_baseline_mib_other_apps": info["gpu_baseline_mib"]},
                "stages": cost["stages"], "structure_voxels_32": cost["structure_voxels_32"], "hr_tokens": cost["hr_tokens"],
                "worker": {k: cost[k] for k in ("device", "torch")}})
            runs.append(out)
    return runs


# ----------------------------------------------------------------------------------------------- alignment (CPU)
def rot_to(a, b):
    """Rotation matrix taking unit vector a to unit vector b."""
    from scipy.spatial.transform import Rotation
    v, c = np.cross(a, b), float(a @ b)
    n = np.linalg.norm(v)
    if n < 1e-12:
        if c > 0:
            return np.eye(3)
        ax = np.cross(a, [1.0, 0, 0])
        ax = ax if np.linalg.norm(ax) > 1e-6 else np.cross(a, [0, 1.0, 0])
        return Rotation.from_rotvec(ax / np.linalg.norm(ax) * np.pi).as_matrix()
    return Rotation.from_rotvec(v / n * np.arccos(np.clip(c, -1, 1))).as_matrix()


def axis_rot(axis, deg):
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(np.asarray(axis, float) / np.linalg.norm(axis) * np.radians(deg)).as_matrix()


class Sil:
    """Silhouette IoU of a mesh against TRAIN-frame masks: pixel-centre rays inside each frame's native crop window,
    open3d occlusion test against a decimated proxy (rays are moved into the raw object frame, so the BVH is built once)."""

    def __init__(self, rig, frames, step):
        self.frames, self.step = [int(i) for i in frames], step
        O, D, M = [], [], []
        for i in self.frames:
            x0, y0, x1, y1 = fc.crop_box(rig, i)
            xs = np.arange(x0, x1, step, dtype=np.float32)
            ys = np.arange(y0, y1, step, dtype=np.float32)
            gx, gy = np.meshgrid(xs, ys)
            dc = np.stack([(gx - rig.K[0, 2]) / rig.K[0, 0], (gy - rig.K[1, 2]) / rig.K[1, 1], np.ones_like(gx)], -1).reshape(-1, 3)
            D.append((dc @ rig.E[i][:3, :3]).astype(np.float32))
            O.append(rig.center(i))
            M.append(rig.mask(i)[y0:y1:step, x0:x1:step].reshape(-1))
        self.O, self.D, self.M = np.array(O), np.concatenate(D), np.concatenate(M)
        self.fid = np.repeat(np.arange(len(self.frames)), [len(d) for d in D])

    def iou(self, scene, A, tr):
        Ai = np.linalg.inv(A)
        o_r = ((self.O - tr) @ Ai.T).astype(np.float32)
        rays = np.concatenate([o_r[self.fid], (self.D @ Ai.T.astype(np.float32))], 1)
        hit = scene.test_occlusions(o3d.core.Tensor(np.ascontiguousarray(rays, np.float32))).numpy()
        n = len(self.frames)
        inter = np.bincount(self.fid, weights=(hit & self.M), minlength=n)
        union = np.bincount(self.fid, weights=(hit | self.M), minlength=n)
        return inter / np.maximum(union, 1)


def make_scene(V, F):
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(V, np.float64)), o3d.utility.Vector3iVector(np.asarray(F, np.int32)))))
    return sc


def simplify(V, F, target_faces):
    import fast_simplification
    if len(F) <= target_faces:
        return np.asarray(V, np.float64), np.asarray(F, np.int64)
    V2, F2 = fast_simplification.simplify(np.asarray(V, np.float64), np.asarray(F, np.int64), target_count=int(target_faces), agg=7)
    return np.asarray(V2, np.float64), np.asarray(F2, np.int64)


def o3d_mesh(V, F):
    return o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.asarray(V, np.float64)),
                                     o3d.utility.Vector3iVector(np.asarray(F, np.int32)))


def topo(m):
    return {"watertight": bool(m.is_watertight()), "edge_manifold": bool(m.is_edge_manifold()),
            "vertices": len(m.vertices), "faces": len(m.triangles)}


def prep_raw(path, max_faces):
    """Load raw TRELLIS mesh, weld, drop floaters (<1% of the largest component), decimate to <= max_faces."""
    t0 = time.monotonic()
    m = trimesh.load(str(path), force="mesh", process=False)
    om = o3d_mesh(m.vertices, m.faces)
    del m
    stats = {"raw_as_loaded": topo(om)}
    om.remove_duplicated_vertices()
    om.remove_degenerate_triangles()
    om.remove_duplicated_triangles()
    om.remove_unreferenced_vertices()
    stats["raw_welded"] = topo(om)
    cl, cn, _ = om.cluster_connected_triangles()
    cl, cn = np.asarray(cl), np.asarray(cn)
    keep = cn >= max(0.01 * cn.max(), 50)
    stats["components"] = {"count": int(len(cn)), "kept": int(keep.sum()), "faces_dropped": int(cn[~keep].sum())}
    if (~keep).any():
        om.remove_triangles_by_mask(~keep[cl])
        om.remove_unreferenced_vertices()
    V, F = np.asarray(om.vertices), np.asarray(om.triangles)
    V, F = simplify(V, F, max_faces)
    dm = o3d_mesh(V, F)
    dm.remove_degenerate_triangles()
    dm.remove_unreferenced_vertices()
    stats["decimated"] = topo(dm)
    repaired = False
    if not dm.is_watertight():
        tm = trimesh.Trimesh(np.asarray(dm.vertices), np.asarray(dm.triangles), process=False)
        trimesh.repair.fill_holes(tm)
        trimesh.repair.fix_normals(tm)
        rm = o3d_mesh(tm.vertices, tm.faces)
        stats["decimated_hole_filled"] = topo(rm)
        if rm.is_watertight():
            dm, repaired = rm, True
    V, F = np.asarray(dm.vertices), np.asarray(dm.triangles)
    stats.update(final=topo(dm), final_hole_filled=repaired, seconds=round(time.monotonic() - t0, 1))
    return V, F, stats


def world_basis(folds, up=None):
    up = np.array(folds["up_world"] if up is None else up, float)
    up /= np.linalg.norm(up)
    ref = np.array([1.0, 0, 0]) if abs(up[0]) < 0.9 else np.array([0, 0, 1.0])
    e1 = np.cross(up, ref)
    e1 /= np.linalg.norm(e1)
    return up, e1, np.cross(up, e1)


def fold_hull_info(fold, folds):
    import fid_hull
    hull_path = fc.hull_path(fold)
    if not hull_path.is_file():
        raise FileNotFoundError(f"train-only hull for fold {fold} missing: {hull_path} (run fid_hull.py / fid_allfold.py first)")
    hull = trimesh.load(str(hull_path), process=False)
    hv = np.asarray(hull.vertices)
    n, plane, plane_info = fid_hull.ground_plane(folds)
    has_ground = plane is not None
    up, e1, e2 = world_basis(folds, n if has_ground else None)
    if not has_ground:  # no measured support plane: anchor the init at the hull's lowest point, no plane penalty
        plane = float((hv @ up).min())
    c1, c2 = hv @ e1, hv @ e2
    return {"up": up, "e1": e1, "e2": e2, "plane": float(plane), "has_ground": has_ground, "plane_info": plane_info,
            "top": float((hv @ up).max()), "hc1": float((c1.min() + c1.max()) / 2), "hc2": float((c2.min() + c2.max()) / 2),
            "path": str(hull_path), "centre": hv.mean(0)}


def choose_fit_frames(rig, folds, fold, n):
    """Farthest-point sample of TRAIN frames in camera-direction space (spread around the whole orbit)."""
    usable = set(rig.capture.usable_status)
    cand = [i for i in folds["folds"][fold]["train_frames"] if i in rig.E and rig.status(i) in usable]
    oc = np.array(folds["orbit_center_world"], float)
    d = np.array([rig.center(i) - oc for i in cand])
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    chosen = [int(np.argmax(d @ d.mean(0)))]
    dist = np.degrees(np.arccos(np.clip(d @ d[chosen[0]], -1, 1)))
    while len(chosen) < min(n, len(cand)):
        j = int(np.argmax(dist))
        chosen.append(j)
        dist = np.minimum(dist, np.degrees(np.arccos(np.clip(d @ d[j], -1, 1))))
    frames = [cand[j] for j in chosen]
    assert_train_only(folds, fold, frames, "fit frames")
    return frames


def es_refine(fn, x0, sigma0, iters, rng, lam=6):
    """(1+lambda) evolution strategy with a 1/5-style step multiplier; maximises fn."""
    x, fx, mult = x0.copy(), fn(x0), 1.0
    for _ in range(iters):
        cands = [x + mult * sigma0 * rng.standard_normal(len(x)) for _ in range(lam)]
        fs = [fn(c) for c in cands]
        j = int(np.argmax(fs))
        if fs[j] > fx:
            x, fx, mult = cands[j], fs[j], min(mult * 1.4, 4.0)
        else:
            mult = max(mult * 0.9, 0.03)
    return x, fx


def fit_similarity(Vp, Fp, sils, hull, n_yaw=24, scales=(0.88, 1.0, 1.12), seed=0):
    """Raw object frame -> SfM world: gravity-constrained init (6 upright-axis candidates x yaw x scale, ground plane height
    and hull footprint from TRAIN data), then ES refinement of 7 DOF on TRAIN-frame silhouette IoU at 3 resolutions."""
    from scipy.spatial.transform import Rotation
    sil16, sil8, sil4 = sils
    scene = make_scene(Vp, Fp)
    up, e1, e2, plane = hull["up"], hull["e1"], hull["e2"], hull["plane"]
    H_obj = hull["top"] - plane
    sub = Vp[np.random.default_rng(0).choice(len(Vp), min(len(Vp), 20000), replace=False)]

    def placed(A, h_pct=0.5):
        W = sub @ A.T
        hh, c1, c2 = W @ up, W @ e1, W @ e2
        return up * (plane - np.percentile(hh, h_pct)) + e1 * (hull["hc1"] - (c1.min() + c1.max()) / 2) \
            + e2 * (hull["hc2"] - (c2.min() + c2.max()) / 2)

    cands = []
    for ai, a in enumerate([np.array(v, float) for v in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]):
        R0 = rot_to(a, up)
        h = sub @ a
        hr = np.percentile(h, 99.5) - np.percentile(h, 0.5)
        for yi in range(n_yaw):
            Rb = axis_rot(up, 360.0 * yi / n_yaw) @ R0
            for sc in scales:
                A = sc * H_obj / hr * Rb
                tr = placed(A)
                cands.append({"axis": ai, "yaw_deg": 360.0 * yi / n_yaw, "scale_mult": sc, "A": A, "tr": tr,
                              "iou": float(sil16.iou(scene, A, tr).mean())})
    cands.sort(key=lambda c: -c["iou"])
    top, seen = [], set()
    for c in cands:
        key = (c["axis"], int(c["yaw_deg"] // 45))
        if key not in seen:
            seen.add(key)
            top.append(c)
        if len(top) == 6:
            break
    rng = np.random.default_rng(seed)
    sig = np.array([0.10, 0.10, 0.10, 0.06, 0.08, 0.08, 0.08])
    plane_pen = (lambda A, tr: 0.25 * max(0.0, abs(float(np.percentile((sub @ A.T + tr) @ up, 0.5) - plane)) / H_obj - 0.03)) \
        if hull.get("has_ground", True) else (lambda A, tr: 0.0)

    def make_fn(sil, A0, tr0, c0):
        def fn(x):
            Rd, S = Rotation.from_rotvec(x[:3]).as_matrix(), np.exp(x[3])
            A, tr = S * Rd @ A0, S * Rd @ (tr0 - c0) + c0 + x[4:7]
            return float(sil.iou(scene, A, tr).mean()) - plane_pen(A, tr)
        return fn

    def compose(x, A0, tr0, c0):
        Rd, S = Rotation.from_rotvec(x[:3]).as_matrix(), np.exp(x[3])
        return S * Rd @ A0, S * Rd @ (tr0 - c0) + c0 + x[4:7]

    def stage(c, sil, iters, sigma):
        A0, tr0 = c["A"], c["tr"]
        c0 = (sub @ A0.T + tr0).mean(0)
        x, fx = es_refine(make_fn(sil, A0, tr0, c0), np.zeros(7), sigma, iters, rng)
        A, tr = compose(x, A0, tr0, c0)
        return {**c, "A": A, "tr": tr, "obj": fx}

    fine = [stage(c, sil16, 60, sig) for c in top]
    fine.sort(key=lambda c: -c["obj"])
    mid = [stage(c, sil8, 60, sig * 0.4) for c in fine[:2]]
    mid.sort(key=lambda c: -c["obj"])
    best = stage(mid[0], sil4, 40, sig * 0.15)
    init = {"candidates_scored": len(cands), "top_init": [{k: c[k] for k in ("axis", "yaw_deg", "scale_mult", "iou")} for c in top],
            "after_res16": [round(c["obj"], 4) for c in fine], "after_res8": [round(c["obj"], 4) for c in mid],
            "final_objective": round(best["obj"], 4)}
    return best["A"], best["tr"], scene, init, {"H_obj": H_obj, "plane": plane, "plane_is_ground": bool(hull.get("has_ground", True)),
                                                "sub_hmin": float(np.percentile((sub @ best["A"].T + best["tr"]) @ up, 0.5))}


def iou_stats(v):
    v = np.asarray(v)
    return {"mean": float(v.mean()), "median": float(np.median(v)), "p10": float(np.percentile(v, 10)), "min": float(v.min()),
            "n": int(len(v))}


def raw_outputs(fd):
    outs = []
    for p in sorted((fd / "gen").glob("view_set_*/seed*/raw.glb")):
        if (p.parent / "run.json").is_file():
            outs.append((f"set{p.parent.parent.name.split('_')[-1]}_{p.parent.name}", p))
    return outs


def stage_align(args, fold, folds, rig, sel):
    fd = fold_dir(fold, args.tag)
    outs = raw_outputs(fd)
    adir = fd / "aligned"
    adir.mkdir(exist_ok=True)
    todo = [(n, p) for n, p in outs if args.force_align or not ((adir / f"{n}.ply").is_file() and (adir / f"{n}.align.json").is_file())]
    if todo:
        hull = fold_hull_info(fold, folds)
        fit = choose_fit_frames(rig, folds, fold, args.n_fit)
        log(f"align: building silhouette evaluators ({len(fit)} fit frames)")
        sils = tuple(Sil(rig, fit, s) for s in (16, 8, 4))
        train_all = [i for i in folds["folds"][fold]["train_frames"]
                     if i in rig.E and rig.status(i) in set(rig.capture.usable_status)]
        assert_train_only(folds, fold, train_all, "all-train evaluation frames")
        sil_all = Sil(rig, train_all, 8)
        for name, raw in todo:
            t0 = time.monotonic()
            log(f"align {fold} {name}")
            V, F, mstats = prep_raw(raw, args.max_faces)
            Vp, Fp = simplify(V, F, 40000)
            A, tr, scene, init, extra = fit_similarity(Vp, Fp, sils, hull)
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = A, tr
            iou_fit = sils[2].iou(scene, A, tr)
            iou_all = sil_all.iou(scene, A, tr)
            Vw = V @ A.T + tr
            mesh = trimesh.Trimesh(Vw, F, process=False)
            if mesh.volume < 0:
                mesh.invert()
            mesh.export(str(adir / f"{name}.ply"))
            scale = float(np.cbrt(abs(np.linalg.det(A))))
            rec = {"output": name, "label": fold_label(fold), "raw_glb": str(raw), "raw_sha256": sha256(raw),
                   "raw_frame_note": "trimesh.load(force='mesh') coordinates of raw.glb (glTF Y-up, scene transforms applied)",
                   "similarity_4x4_raw_to_sfm_world": T, "scale": scale, "rotation_3x3": A / scale, "translation": tr,
                   "fit_method": ("gravity/ground-plane constrained init" if hull["has_ground"] else
                                  "gravity constrained init (no ground plane in the manifest: hull bottom as anchor, no plane penalty)")
                                 + " (6 upright axes x 24 yaws x 3 scales, hull footprint of TRAIN data) then (1+6)-ES on "
                                 "rotation/log-scale/translation maximising mean TRAIN-frame silhouette IoU (1/16 -> 1/8 -> 1/4 pixel "
                                 "grids)" + (" minus a mild ground-plane penalty" if hull["has_ground"] else ""),
                   "fit_init": init, "plane_check": extra,
                   "fit_frames": sils[2].frames, "train_iou_fit_frames_1of4px": iou_stats(iou_fit),
                   "train_iou_all_train_frames_1of8px": iou_stats(iou_all), "n_train_frames_evaluated": len(sil_all.frames),
                   "frames_used_are_train_only": True, "mesh": mstats, "aligned_ply": str(adir / f"{name}.ply"),
                   "aligned_ply_sha256": sha256(adir / f"{name}.ply"),
                   "aligned_faces": int(len(F)), "aligned_watertight": bool(mesh.is_watertight),
                   "seconds": round(time.monotonic() - t0, 1)}
            jwrite(adir / f"{name}.align.json", rec)
            log(f"  {name}: fit IoU {rec['train_iou_fit_frames_1of4px']['mean']:.3f}, all-train IoU {rec['train_iou_all_train_frames_1of8px']['mean']:.3f}, "
                f"{len(F)} faces watertight={rec['aligned_watertight']} ({rec['seconds']}s)")
    recs = {n: jread(adir / f"{n}.align.json") for n, _ in outs if (adir / f"{n}.align.json").is_file()}
    rep = {"label": fold_label(fold), "kind": fold_kind(fold), "fold": fold, "train_only": "all frames used for fitting/evaluation asserted to be in folds[fold]['train_frames'] "
           "and not in test_frames_all_stride1/buffer_frames", "outputs": recs}
    jwrite(fd / "align_report.json", rep)
    return {n: round(r["train_iou_fit_frames_1of4px"]["mean"], 4) for n, r in recs.items()}


# ----------------------------------------------------------------------------------------------- fusion (CPU)
def px_units(rig, folds, fold):
    """World units per native pixel at the median TRAIN camera distance from the orbit centre."""
    oc = np.array(folds["orbit_center_world"], float)
    d = [np.linalg.norm(rig.center(i) - oc) for i in folds["folds"][fold]["train_frames"] if i in rig.E]
    return float(np.median(d) / rig.K[0, 0])


def sample_grid(vol, origin, spacing, basis, pts, fill=0.0):
    """Trilinear sample of a (ni,nj,nk) grid at world points.  Lattice node (i,j,k) sits at
    world = origin + spacing * (i*basis[0] + j*basis[1] + k*basis[2])  (basis rows = e1, e2, up_world; orthonormal).
    Points outside the grid get `fill`.  Works on float16 volumes (prior_sdf.npz 'mean'/'std')."""
    import numpy as np
    g = ((np.asarray(pts, np.float64) - np.asarray(origin, np.float64)) @ np.asarray(basis, np.float64).T) / spacing
    dims = np.array(vol.shape)
    ok = np.all((g >= 0) & (g <= dims - 1), axis=1)
    g = np.clip(g, 0, dims - 1 - 1e-6)
    i0 = np.floor(g).astype(np.int64)
    f = g - i0
    out = np.zeros(len(g), np.float64)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                out += w * vol[i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz].astype(np.float64)
    return np.where(ok, out, fill)


def distance_band(scene, pts, chunk=4_000_000):
    out = np.empty(len(pts), np.float32)
    for a in range(0, len(pts), chunk):
        p = o3d.core.Tensor(np.ascontiguousarray(pts[a:a + chunk], np.float32))
        out[a:a + chunk] = scene.compute_distance(p).numpy()
    return out


def shell_distance(scene, dims, u0, sp, T, cs=4, slab=32):
    """Truncated UNSIGNED distance (clipped to T, float16, array index [k,j,i], k = gravity-up axis) to a possibly open shell on the
    lattice u = u0 + sp*(i,j,k).  Exact open3d distance only inside a narrow band found by a coarse nearest-node pre-pass."""
    ni, nj, nk = dims
    cn = [(d + cs - 1) // cs + 1 for d in (ni, nj, nk)]
    cidx = [np.minimum((np.arange(d) + cs // 2) // cs, c - 1) for d, c in zip((ni, nj, nk), cn)]
    g = [u0[a] + np.arange(cn[a]) * cs * sp for a in range(3)]
    cpts = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
    Dc = distance_band(scene, cpts).reshape(cn)                         # [i,j,k] coarse
    margin = T + 0.87 * cs * sp + sp
    D = np.empty((nk, nj, ni), np.float16)
    band = 0
    for k0 in range(0, nk, slab):
        k1 = min(nk, k0 + slab)
        C = Dc[np.ix_(cidx[0], cidx[1], cidx[2][k0:k1])].transpose(2, 1, 0)   # [k,j,i]
        val = np.full(C.shape, T, np.float32)
        idx = np.argwhere(C <= margin)
        if len(idx):
            pts = u0 + sp * np.stack([idx[:, 2], idx[:, 1], idx[:, 0] + k0], 1)
            val[idx[:, 0], idx[:, 1], idx[:, 2]] = np.minimum(distance_band(scene, pts), T)
            band += len(idx)
        D[k0:k1] = val
    return D, band


def solidify(D, sp, close_vox=3):
    """Solid (bool, [k,j,i]) of an open, double-walled shell from its unsigned distance D: rasterise the shell (D <= 0.9 sp), dilate
    by `close_vox` voxels to seal narrow wall cracks, fill every horizontal slice (caps the open underside at the lowest closed
    wall ring and fills the hollow cavity), then erode by close_vox+1 voxels to undo the dilation and the rasterisation.
    Some outputs have a skirt of open arcs below the closed body, or single horizontal slices whose ring has a gap (a hole fill
    fails there): in the slices below the lowest closed run, and in any slice above it whose filled area is < 80% of the convex
    hull of its shell pixels, the convex hull of the shell fragments is used instead."""
    import cv2
    from scipy import ndimage
    st = ndimage.generate_binary_structure(3, 1)
    occ = D <= np.float16(0.9 * sp)
    n_occ = int(occ.sum())
    if close_vox > 0:
        occ = ndimage.binary_dilation(occ, structure=st, iterations=close_vox)
    nk = occ.shape[0]
    filled = np.zeros_like(occ)
    fa, ha = np.zeros(nk), np.zeros(nk)
    for k in range(nk):
        if not occ[k].any():
            continue
        filled[k] = ndimage.binary_fill_holes(occ[k])
        fa[k] = filled[k].sum()
        pts = cv2.findNonZero(occ[k].astype(np.uint8))
        ha[k] = cv2.contourArea(cv2.convexHull(pts))
    closed = (fa >= 0.8 * ha) & (fa >= 0.25 * fa.max())
    k_c = nk
    for k in range(nk - 4):
        if closed[k:k + 5].all():
            k_c = k
            break
    n_hull, n_hull_above = 0, 0
    for k in range(nk):
        if not occ[k].any():
            continue
        if k >= k_c and fa[k] >= 0.8 * ha[k]:
            continue
        lab, nl = ndimage.label(occ[k])
        sizes = np.bincount(lab.ravel())[1:]
        m = np.zeros(occ[k].shape, np.uint8)
        if k < k_c:
            keep = np.nonzero(sizes >= 0.2 * sizes.max())[0] + 1
            pts = cv2.findNonZero(np.isin(lab, keep).astype(np.uint8))
            cv2.fillConvexPoly(m, cv2.convexHull(pts)[:, 0, :], 1)
        else:
            # one hull per component so separate thin parts (limbs, handles, protrusions) are not bridged
            for l in np.nonzero(sizes >= 0.05 * sizes.max())[0] + 1:
                pts = cv2.findNonZero((lab == l).astype(np.uint8))
                cv2.fillConvexPoly(m, cv2.convexHull(pts)[:, 0, :], 1)
        filled[k] = filled[k] | m.astype(bool)
        n_hull += 1
        n_hull_above += int(k >= k_c)
    n_fill = int(filled.sum())
    solid = ndimage.binary_erosion(filled, structure=st, iterations=close_vox + 1, border_value=0)
    return solid, n_occ, n_fill, {"first_closed_slice": int(k_c), "slices_hull_filled": n_hull,
                                  "slices_hull_filled_above_first_closed": n_hull_above, "slices_total": int(nk)}


def shell_solid_sdf(scene, dims, u0, sp, T, close_vox=3):
    """Truncated SDF (+outside / -inside, clipped to +-T) of a possibly OPEN, double-walled TRELLIS shell, plus its solid mask."""
    D, band = shell_distance(scene, dims, u0, sp, T)
    solid, n_occ, n_fill, info = solidify(D, sp, close_vox)
    return np.where(solid, -D, D), solid, band, n_occ, n_fill, info


def largest_component(V, F):
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    n = len(V)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    A = sparse.coo_matrix((np.ones(len(e), np.int8), (e[:, 0], e[:, 1])), shape=(n, n))
    k, lab = connected_components(A, directed=False)
    fl = lab[F[:, 0]]
    cnt = np.bincount(fl, minlength=k)
    keep = fl == int(np.argmax(cnt))
    F2 = F[keep]
    used = np.unique(F2)
    remap = np.full(n, -1, np.int64)
    remap[used] = np.arange(len(used))
    return V[used], remap[F2], {"components": int(k), "faces_dropped": int((~keep).sum())}


def stage_fuse(args, fd_fold, folds, rig, sel):
    from skimage import measure
    fold, fd = fd_fold, fold_dir(fd_fold, args.tag)
    t_start = time.monotonic()
    arep = fd / "align_report.json"
    if not arep.is_file():
        log(f"fuse {fold}: no align_report.json yet")
        return None
    recs = jread(arep)["outputs"]
    inc = {n: r for n, r in recs.items() if r["train_iou_fit_frames_1of4px"]["mean"] >= args.min_iou}
    exc = {n: r["train_iou_fit_frames_1of4px"]["mean"] for n, r in recs.items() if n not in inc}
    if not inc:
        log(f"fuse {fold}: no aligned output reaches fit IoU {args.min_iou}; nothing to fuse")
        return None
    rep_path = fd / "prior_report.json"
    if rep_path.is_file() and not args.force_fuse and sorted(jread(rep_path).get("outputs_fused", [])) == sorted(inc):
        log(f"fuse {fold}: skip (prior_report.json exists for the same {len(inc)} outputs)")
        return jread(rep_path)["fused_prior"]
    names = sorted(inc)
    n = len(names)
    pxu = px_units(rig, folds, fold)
    T = args.trunc_px * pxu
    log(f"fuse {fold}: {n} outputs {names}; excluded {exc}; px={pxu:.5f} units, truncation {T:.4f}")
    # gravity-aligned lattice: lattice coords u = P @ B.T with B rows (e1, e2, up_world); world = u @ B
    up, e1, e2 = world_basis(folds)
    B = np.stack([e1, e2, up])
    meshes, scenes = [], []
    for nm in names:
        m = trimesh.load(inc[nm]["aligned_ply"], process=False)
        V, F = np.asarray(m.vertices, np.float64) @ B.T, np.asarray(m.faces, np.int64)
        meshes.append((V, F))
        scenes.append(make_scene(V, F))
    lo = np.min([V.min(0) for V, _ in meshes], 0)
    hi = np.max([V.max(0) for V, _ in meshes], 0)
    sp = args.grid_px * pxu
    while True:
        u0 = lo - (T + 4 * sp)
        dims = np.ceil((hi + (T + 4 * sp) - u0) / sp).astype(int) + 1
        if float(np.prod(dims, dtype=np.float64)) <= args.max_voxels:
            break
        sp *= 1.03
    ni, nj, nk = [int(v) for v in dims]
    grid_px = sp / pxu
    origin_world = u0 @ B
    log(f"fuse lattice {ni}x{nj}x{nk} = {ni * nj * nk / 1e6:.0f}M voxels, spacing {sp:.5f} ({grid_px:.2f} px), gravity-aligned")
    fields, solids, solid_infos = [], [], []
    band_pts = 0
    t0 = time.monotonic()
    for o, (nm, sc) in enumerate(zip(names, scenes)):
        S, solid, band, n_occ, n_fill, info = shell_solid_sdf(sc, (ni, nj, nk), u0, sp, T, close_vox=args.close_vox)
        fields.append(S)
        solids.append(solid)
        solid_infos.append({"output": nm, **info})
        band_pts += band
        log(f"  fuse {nm}: band {band / 1e6:.0f}M pts, shell voxels {n_occ / 1e6:.1f}M -> filled {n_fill / 1e6:.1f}M -> solid "
            f"{int(solid.sum()) / 1e6:.1f}M, first closed slice {info['first_closed_slice']}/{info['slices_total']}, "
            f"{info['slices_hull_filled']} hull-filled slices ({info['slices_hull_filled_above_first_closed']} above the first closed one) "
            f"({time.monotonic() - t0:.0f}s)")
    pair = {}
    for a in range(n):
        for b in range(a + 1, n):
            pair[f"{names[a]}|{names[b]}"] = float(np.count_nonzero(solids[a] & solids[b]) / max(np.count_nonzero(solids[a] | solids[b]), 1))
    solid_volume = [float(s.sum() * sp ** 3) for s in solids]
    del solids
    mean_v = np.zeros((nk, nj, ni), np.float16)
    std_v = np.zeros((nk, nj, ni), np.float16)
    med_v = np.zeros((nk, nj, ni), np.float16) if args.fuse_stat == "median" else None
    for k0 in range(0, nk, 32):
        k1 = min(nk, k0 + 32)
        S = np.stack([f[k0:k1] for f in fields]).astype(np.float32)
        mean_v[k0:k1] = S.mean(0)
        std_v[k0:k1] = S.std(0)
        if med_v is not None:
            med_v[k0:k1] = np.median(S, 0)
    del fields
    log(f"fuse SDF stage {time.monotonic() - t0:.0f}s")
    fused = med_v if med_v is not None else mean_v
    t0 = time.monotonic()
    vol = fused.astype(np.float32)
    vol[vol == 0] = 1e-6      # exact zeros sit on lattice nodes and give duplicate vertices / non-manifold marching-cubes cells
    Vm, Fm, _, _ = measure.marching_cubes(vol, level=0.0, spacing=(sp, sp, sp), allow_degenerate=False)
    del vol
    Vm = (Vm[:, ::-1].astype(np.float64) + u0) @ B       # array order (k,j,i) -> lattice (i,j,k) -> world
    Fm = Fm.astype(np.int64)
    Vm, Fm, comp = largest_component(Vm, Fm)
    pm = trimesh.Trimesh(Vm, Fm, process=False)
    if pm.volume < 0:
        Fm = Fm[:, ::-1].copy()
        pm = trimesh.Trimesh(Vm, Fm, process=False)
    holes_patched = 0
    if not pm.is_watertight:
        # skimage's marching cubes can leave an isolated triangular hole at an ambiguous cell; trimesh only patches
        # single-triangle/quad holes and leaves the vertices untouched, so the per-vertex spread stays aligned
        nf0 = len(pm.faces)
        trimesh.repair.fill_holes(pm)
        Fm = np.asarray(pm.faces, np.int64)
        holes_patched = len(Fm) - nf0
        pm = trimesh.Trimesh(Vm, Fm, process=False)
        if pm.volume < 0:
            Fm = Fm[:, ::-1].copy()
            pm = trimesh.Trimesh(Vm, Fm, process=False)
    log(f"fuse marching cubes {time.monotonic() - t0:.0f}s: {len(Fm)} faces ({holes_patched} hole-patch faces), watertight={pm.is_watertight}")
    pm.export(str(fd / "prior.ply"))
    edges = np.linalg.norm(Vm[Fm[::7, 0]] - Vm[Fm[::7, 1]], axis=1)
    mean_g = np.ascontiguousarray(mean_v.transpose(2, 1, 0))   # [i,j,k]
    std_g = np.ascontiguousarray(std_v.transpose(2, 1, 0))
    del mean_v, std_v
    spread = sample_grid(std_g, origin_world, sp, B, Vm).astype(np.float32)
    np.save(fd / "prior_vertex_spread.npy", spread)
    arrays = dict(origin=origin_world, spacing=np.float64(sp), basis=B, dims=np.array([ni, nj, nk]), mean=mean_g, std=std_g,
                  truncation=np.float64(T), px_units=np.float64(pxu), n_outputs=np.int64(n), outputs=np.array(names),
                  fused_stat=np.array(args.fuse_stat),
                  convention=np.array("lattice node (i,j,k) at world = origin + spacing*(i*basis[0] + j*basis[1] + k*basis[2]); basis rows = "
                                      "e1, e2, up_world (orthonormal, gravity-aligned; world = SfM frame); arrays are indexed [i,j,k]; "
                                      "sdf: positive outside, negative inside, truncated to +-truncation; std = std over outputs of the "
                                      "truncated sdf (saturates at truncation); sample with fid_trellis_prior.sample_grid; " + fold_label(fold)))
    if med_v is not None:
        arrays["median"] = np.ascontiguousarray(med_v.transpose(2, 1, 0))
    tmp = fd / "prior_sdf.tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, fd / "prior_sdf.npz")
    del mean_g, std_g, med_v, arrays
    # TRAIN-frame silhouette IoU of the fused prior itself
    pscene = make_scene(Vm, Fm)
    fit = choose_fit_frames(rig, folds, fold, args.n_fit)
    train_all = [i for i in folds["folds"][fold]["train_frames"]
                 if i in rig.E and rig.status(i) in set(rig.capture.usable_status)]
    assert_train_only(folds, fold, train_all, "prior evaluation frames")
    I, z = np.eye(3), np.zeros(3)
    iou_fit = Sil(rig, fit, 4).iou(pscene, I, z)
    iou_all = Sil(rig, train_all, 8).iou(pscene, I, z)
    del pscene
    # report
    runs = []
    for nm in names:
        r = recs[nm]
        raw_dir = Path(r["raw_glb"]).parent
        rj = jread(raw_dir / "run.json")
        runs.append({"output": nm, "run_json": rj, "raw_glb": r["raw_glb"], "raw_sha256": r["raw_sha256"],
                     "conditioning_pngs_sha256": {p: sha256(raw_dir.parent / p) for p in rj["conditioning_images"]},
                     "aligned_ply": r["aligned_ply"], "aligned_ply_sha256": r["aligned_ply_sha256"],
                     "aligned_faces": r["aligned_faces"], "aligned_watertight": r["aligned_watertight"],
                     "similarity_4x4_raw_to_sfm_world": r["similarity_4x4_raw_to_sfm_world"]})
    gs = [x["run_json"]["seconds_gpu_slot"] for x in runs]
    nodes = [x["run_json"]["seconds_node_graph"] for x in runs]
    vram_dev = [x["run_json"]["peak_vram_whole_device_sampled_mib"] for x in runs]
    vram_t = [x["run_json"]["peak_vram_torch_allocated_mib"] for x in runs]
    iou_u = lambda v: {k: float(x) for k, x in iou_stats(v).items()}
    precs = sorted({x["run_json"].get("quantization_offload_mode", {}).get("precision", DEFAULT_PRECISION) for x in runs})
    if len(precs) != 1:
        raise RuntimeError(f"fuse {fold}: outputs of different TRELLIS.2 precisions {precs} must not be fused together")
    if precs[0] != args.precision:
        raise RuntimeError(f"fuse {fold}: outputs were generated with {precs[0]} but --precision {args.precision} was given")
    assets = asset_hashes()
    report = {
        "label": fold_label(fold), "kind": fold_kind(fold), "fold": fold, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "capture_id": fc.MANIFEST.capture_id, "manifest_sha256": fc.MANIFEST.sha256,
        "trellis_precision": precision_record(precs[0], assets),
        "train_only_assertion": "every frame used for conditioning, alignment and evaluation is in folds[fold]['train_frames'] and not in "
                                "test_frames / test_frames_all_stride1 / buffer_frames (asserted at run time)",
        "outputs_fused": names, "outputs_excluded_fit_iou_below_min": exc, "min_iou": args.min_iou,
        "n_outputs_aligned": len(recs), "n_outputs_fused": n,
        "spread_meaningful": bool(n >= 2),
        "train_iou_per_output": {nm: round(recs[nm]["train_iou_fit_frames_1of4px"]["mean"], 4) for nm in recs},
        "train_iou_all_train_frames_per_output": {nm: round(recs[nm]["train_iou_all_train_frames_1of8px"]["mean"], 4) for nm in recs},
        "prior_train_iou": {"fit_frames_1of4px": iou_u(iou_fit), "all_train_frames_1of8px": iou_u(iou_all),
                            "worst_10_train_frames_1of8px": {str(train_all[j]): round(float(iou_all[j]), 3) for j in np.argsort(iou_all)[:10]},
                            "note": "silhouette IoU of prior.ply against TRAIN masks only; held-out frames never read"},
        "pairwise_inside_volume_iou_between_outputs": pair,
        "fused_prior": {
            "file": "prior.ply", "vertices": len(Vm), "faces": len(Fm), "watertight": bool(pm.is_watertight),
            "volume_world_units3": float(pm.volume), "area_world_units2": float(pm.area), "marching_cubes_components": comp, "hole_patch_faces": int(holes_patched),
            "grid_px": float(grid_px), "grid_spacing_world": float(sp), "grid_dims_ijk": [ni, nj, nk],
            "grid_origin_world": origin_world, "grid_basis_rows_e1_e2_up": B,
            "grid_note": "gravity-aligned lattice (axes = e1, e2, up_world expressed in SfM world coordinates), see prior_sdf.npz 'convention'",
            "output_solid_volumes_world_units3": solid_volume, "output_solid_info": solid_infos, "close_vox": int(args.close_vox),
            "px_units_world_per_native_px_at_median_camera_distance": pxu,
            "median_edge_world": float(np.median(edges)), "median_edge_px": float(np.median(edges) / pxu),
            "fuse_stat": args.fuse_stat, "truncation_world": float(T), "truncation_px": float(T / pxu),
            "sdf_band_points_evaluated_M": band_pts / 1e6,
            "vertex_spread_world": {"p10": float(np.percentile(spread, 10)), "median": float(np.median(spread)),
                                    "p90": float(np.percentile(spread, 90)), "max": float(spread.max()),
                                    "unit": "std of truncated sdf across outputs, world units"},
            "bbox_min": Vm.min(0), "bbox_max": Vm.max(0)},
        "files_sha256": {k: sha256(fd / k) for k in ("prior.ply", "prior_sdf.npz", "prior_vertex_spread.npy", "align_report.json",
                                                      "gen/selection.json")},
        "runs": runs,
        "peak_vram_whole_device_mib_max": max(vram_dev), "peak_vram_torch_allocated_mib_max": max(vram_t),
        "seconds_per_generation_mean": round(float(np.mean(gs)), 1), "seconds_node_graph_mean": round(float(np.mean(nodes)), 1),
        "seconds_fusion": round(time.monotonic() - t_start, 1),
        "view_selection": sel,
        "model_assets": assets,
        "licence": {"TRELLIS.2": "MIT (code and weights as distributed with ComfyUI native nodes)",
                    "image_encoder": "DINOv3 (Meta DINOv3 licence)", "this_script": "project-internal"},
        "limits": [
            "PRIOR-ONLY: a generative shape guess from 4 train photos; hidden sides (incl. the arcs held out by the fold) are hallucinated. "
            "Detail counts only if later confirmed by photo edges/normals; never use it as ground truth for the real capture.",
            f"TRELLIS.2 precision {precs[0]} ({ASSETS['trellis'][2]}). INT8-ConvRot is the default; BF16 is optional "
            "(--precision bf16, needs --reserve-vram 3.5 offload on 12 GB). Historical duck study (one capture, one fold, "
            "matched inputs): BF16 showed no fidelity advantage and was ~1.28x slower; not re-measured for this capture.",
            "Multi-image conditioning is a custom stochastic per-step view switch (TRELLIS v1 style); TRELLIS.2 was not trained for "
            "multi-view input, so this scheme is unvalidated (compare with --cond-mode single).",
            "No tight part crops were used (the conditioning views are whole-object crops).",
            "Alignment = silhouette-IoU fit to TRAIN masks only (gravity-constrained init + ES; ground-plane penalty only when the "
            "manifest has a ground plane): scale/pose can be wrong by a few "
            "percent, errors along the optical-axis-poorly-constrained directions are possible; train IoU does not measure shape detail.",
            "Aligned outputs are quadric-decimated to <=400k faces (fast_simplification). The raw TRELLIS.2 output is a thin double-walled "
            "shell that is open on the underside and not watertight, so the aligned meshes are NOT watertight; the fused prior takes its "
            f"sign from a solid made per output by rasterising the shell, dilating {args.close_vox} voxels, filling each horizontal slice and eroding "
            "back; where the lower part of an output is a skirt of open arcs, the convex hull of the shell components below the first closed "
            "slice run is filled instead (heuristic, see output_solid_info; can over-fill the lower body; cavity counts as inside; "
            "underside capped flat at the lowest wall rim).",
            "The outputs disagree strongly (see pairwise_inside_volume_iou_between_outputs): the mean SDF is smoother than any single output.",
            f"Fused prior is the {args.fuse_stat} of truncated SDFs (+-{T / pxu:.0f} px) on a {grid_px:.2f}-px gravity-aligned lattice; std (spread) mixes "
            "generative variance with alignment error and saturates at the truncation; it is NOT a calibrated uncertainty.",
            "The prior is not clipped to any support plane; its flat underside sits where TRELLIS's wall ends, not where the real "
            "object touches its support."]}
    jwrite(rep_path, report)
    log(f"fuse {fold}: wrote prior.ply ({len(Fm)} faces, watertight={pm.is_watertight}), prior_sdf.npz, prior_report.json "
        f"(prior train IoU fit {iou_fit.mean():.3f} / all {iou_all.mean():.3f}; {time.monotonic() - t_start:.0f}s)")
    return report["fused_prior"]


# ----------------------------------------------------------------------------------------------- contact sheet
def stage_sheet(args, fold, folds, rig, sel):
    fd = fold_dir(fold, args.tag)
    out = fd / "contact_sheet.png"
    if out.is_file() and not args.force_fuse:
        return
    from fid_render import MeshRender
    pm = trimesh.load(str(fd / "prior.ply"), force="mesh", process=False)
    mr = MeshRender(trimesh.Trimesh(np.asarray(pm.vertices), np.asarray(pm.faces), process=False))
    frames = choose_fit_frames(rig, folds, fold, 8)[:3]
    assert_train_only(folds, fold, frames, "contact sheet")
    top, bot, side = [], [], 512
    for i in frames:
        box = fc.crop_box(rig, i)
        r = mr.render(rig, i, box, step=2)
        photo = cv2.resize(rig.image(i)[box[1]:box[3], box[0]:box[2]], (side, side), interpolation=cv2.INTER_AREA)
        pmask = cv2.resize(rig.mask(i)[box[1]:box[3], box[0]:box[2]].astype(np.uint8), (side, side), interpolation=cv2.INTER_NEAREST)
        hit = cv2.resize(r["hit"].astype(np.uint8), (side, side), interpolation=cv2.INTER_NEAREST)
        n = r["normal"]
        d = np.asarray(rig.E[i][2, :3], float)
        lam = np.abs(n @ d)
        shade = np.clip(0.15 + 0.85 * lam, 0, 1)
        shade = cv2.resize(shade, (side, side), interpolation=cv2.INTER_LINEAR) * hit
        render = np.repeat((255 * shade[..., None]).astype(np.uint8), 3, 2)
        cp = lambda m: cv2.findContours(m.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
        a, b = photo.copy(), render.copy()
        cv2.drawContours(a, cp(hit), -1, (0, 255, 0), 2)
        cv2.drawContours(b, cp(pmask), -1, (0, 0, 255), 2)
        for im, txt in ((a, f"TRAIN photo {i} + prior silhouette (green)"), (b, "aligned prior render + photo mask (red)")):
            cv2.putText(im, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(im, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        top.append(a)
        bot.append(b)
    sheet = np.vstack([np.hstack(top), np.hstack(bot)])
    cv2.putText(sheet, "PRIOR-ONLY (TRELLIS.2 generated), " + ("final_descriptive_all, IN-SAMPLE" if fold == "ALL" else "TRAIN frames only"),
                (8, sheet.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(out), sheet)
    log(f"sheet {fold}: {out}")


# ----------------------------------------------------------------------------------------------- CLI
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fold", required=True, help="fold name or comma list, e.g. A0 or A0,E1")
    ap.add_argument("--views", type=int, default=4, help="conditioning views per view-set")
    ap.add_argument("--n-sets", type=int, default=3, help="number of view-sets defined by the selection")
    ap.add_argument("--sets", default="", help="comma list of view-set ids to generate (default: all)")
    ap.add_argument("--seeds", default="42,43")
    ap.add_argument("--res", type=int, default=1024, help="TRELLIS.2 shape cascade target resolution (1024/1536)")
    ap.add_argument("--cond-mode", choices=["stochastic", "single"], default="stochastic",
                    help="stochastic: sampler step s uses view s %% N (TRELLIS v1 multi-image scheme); single: first view only")
    ap.add_argument("--tag", default="", help="suffix of the output folder (<fold><tag>) for experiments")
    ap.add_argument("--stages", default="select,gen,align,fuse,sheet")
    ap.add_argument("--precision", choices=sorted(PRECISIONS), default=DEFAULT_PRECISION,
                    help="TRELLIS.2 checkpoint: int8 (default, INT8-ConvRot) or bf16 (full weights; adds --reserve-vram 3.5)")
    ap.add_argument("--comfy-python", default=None, help="worker interpreter (default: python.comfy from opencamera_config)")
    ap.add_argument("--comfy-root", default=None, help="ComfyUI source root (default: comfy_root from opencamera_config)")
    ap.add_argument("--models-dir", default=None, help="ComfyUI models dir (default: models.comfy_models from opencamera_config)")
    ap.add_argument("--cap-mib", type=int, default=None, help="whole-device VRAM cap (default: gpu.cap_mib from opencamera_config)")
    ap.add_argument("--lock-wait", type=float, default=6 * 3600, help="seconds to wait for the shared GPU lock")
    ap.add_argument("--timeout", type=float, default=2400.0, help="seconds per generation slot")
    ap.add_argument("--comfy-args", default="", help="extra ComfyUI CLI args for the worker, e.g. '--lowvram'")
    ap.add_argument("--no-lock", action="store_true", help="debug only: skip the shared GPU lock")
    ap.add_argument("--stop-on-fail", action="store_true")
    ap.add_argument("--n-fit", type=int, default=32, help="TRAIN frames used by the silhouette fit")
    ap.add_argument("--min-iou", type=float, default=0.75, help="aligned outputs below this fit-frame IoU are excluded from fusion")
    ap.add_argument("--max-faces", type=int, default=400_000)
    ap.add_argument("--grid-px", type=float, default=1.0, help="fusion voxel size in native pixels at the median camera distance")
    ap.add_argument("--max-voxels", type=float, default=3.2e8)
    ap.add_argument("--trunc-px", type=float, default=16.0, help="SDF truncation in native pixels")
    ap.add_argument("--close-vox", type=int, default=3, help="shell dilation (voxels) used to seal narrow wall cracks before the slice fill")
    ap.add_argument("--fuse-stat", choices=["mean", "median"], default="mean")
    ap.add_argument("--force-align", action="store_true")
    ap.add_argument("--force-fuse", action="store_true")
    return ap.parse_args(argv)


def resolve_runtime(args, need_worker):
    """Fill MODELS / comfy paths / cap from opencamera_config (CLI flags win). Raises ConfigError naming the key."""
    global MODELS
    import fid_env
    cfg = fid_env.config()
    use_precision(args.precision)
    MODELS = Path(args.models_dir) if args.models_dir else cfg.model("comfy_models")
    if not Path(MODELS).is_dir():
        raise fid_env.ConfigError(f"ComfyUI models directory {MODELS} does not exist; set models.comfy_models in "
                                  f"{cfg.where()} or pass --models-dir (docs/FIDELITY.md)")
    if args.cap_mib is None:
        args.cap_mib = fid_env.gpu_cap_mib()
    if need_worker:
        args.comfy_root = Path(args.comfy_root) if args.comfy_root else cfg.comfy_root()
        if not (Path(args.comfy_root) / "comfy_extras" / "nodes_trellis2.py").is_file():
            raise fid_env.ConfigError(f"{args.comfy_root} has no comfy_extras/nodes_trellis2.py (TRELLIS.2 native nodes); "
                                      f"set comfy_root in {cfg.where()} to a ComfyUI with TRELLIS.2 support (docs/FIDELITY.md)")
        args.comfy_python = Path(args.comfy_python) if args.comfy_python else cfg.python("comfy")
        if not Path(args.comfy_python).is_file():
            raise fid_env.ConfigError(f"ComfyUI worker interpreter {args.comfy_python} does not exist; set python.comfy in "
                                      f"{cfg.where()} or pass --comfy-python (docs/FIDELITY.md)")


def main():
    args = parse_args()
    parent_imports()
    stages = set(args.stages.split(","))
    resolve_runtime(args, need_worker="gen" in stages)
    CAND.mkdir(parents=True, exist_ok=True)
    if "gen" in stages:
        verify_assets()
    folds = load_folds()
    rig = fc.Rig()
    for fold in args.fold.split(","):
        if fold not in folds["folds"]:
            raise SystemExit(f"unknown fold {fold!r}; this capture has {sorted(folds['folds'])}")
        t0 = time.monotonic()
        fd = fold_dir(fold, args.tag)
        fd.mkdir(parents=True, exist_ok=True)
        sel = stage_select(args, fold, folds, rig)
        runs = stage_gen(args, fold, folds, sel) if "gen" in stages else []
        summary = {}
        if "align" in stages:
            summary["align"] = stage_align(args, fold, folds, rig, sel)
        if "fuse" in stages:
            summary["fuse"] = stage_fuse(args, fold, folds, rig, sel)
        if "sheet" in stages and (fd / "prior.ply").is_file():
            stage_sheet(args, fold, folds, rig, sel)
        if {"align", "fuse"} <= stages and (fd / "prior_report.json").is_file():
            rep = jread(fd / "prior_report.json")
            jwrite(fd / "DONE.json", {"fold": fold, "kind": fold_kind(fold), "label": fold_label(fold), "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
                                      "capture_id": fc.MANIFEST.capture_id, "manifest_sha256": fc.MANIFEST.sha256,
                                      "trellis_precision": rep.get("trellis_precision"),
                                      "seconds_this_invocation": round(time.monotonic() - t0, 1),
                                      "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}})
        print(summary_line(fold, fd, runs), flush=True)


def summary_line(fold, fd, runs):
    rep = fd / "prior_report.json"
    if not rep.is_file():
        return f"[{fold}] no prior yet ({len(runs)} gen runs present) -- {fold_label(fold)}"
    r = jread(rep)
    f = r["fused_prior"]
    return (f"[{fold}] {r['n_outputs_fused']}/{r['n_outputs_aligned']} outputs fused, prior {f['faces']} faces "
            f"watertight={f['watertight']} grid={f['grid_px']:.2f}px, train IoU per output {r['train_iou_per_output']} "
            f"peak VRAM {r['peak_vram_whole_device_mib_max']} MiB, {r['seconds_per_generation_mean']}s/gen -- {fold_label(fold)}")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "_worker":
        worker(sys.argv[2])
    else:
        main()
