"""Independent monocular estimators + caching CLI for the fidelity benchmark.

Public API (each takes a list of BGR uint8 native-resolution crops, returns a list of arrays):
  marigold_normals(crops)   -> float16 (H,W,3) unit normals, OpenCV camera convention (x right, y down, z forward;
                               visible outward normals have z < 0)
  stablenormal(crops)       -> same (StableNormal-turbo / YOSO v1.8.1)
  moge2_normals(crops)      -> same (RESERVED for later fitting; never mix with the two evaluation estimators)
  da3_depth(crops)          -> float16 (H,W) RELATIVE depth at crop resolution (monocular DA3-Small, scale unknown;
                               larger = farther, Spearman 0.84-0.91 vs posterior z-depth on 4 frames)
  dinov2_features(crops)    -> float16 (h,w,768) patch tokens (crop resized to 518x518 -> 37x37 patches)
  *_raw variants return the model's untransformed output; the axis transform is data-derived
  (see fid_axis_verify.py / benchmark/axis_verification.json) and stored in AXIS below.
  Cached normals also carry `sil_score` (silhouette_score: posterior-free per-frame QC; Marigold sometimes returns an
  inverted/uninformative map, which shows up as a score <= ~0.3).

CLI:
  python fid_estimators.py run --estimator {marigold,stablenormal,moge2,da3,dinov2probe}
         --frames bench|usable|1,2,3 [--limit N] [--offload] [--res N] [--steps N]
  --limit N picks N evenly spaced frames from the selected list.
"""
import argparse
import datetime as dt
import gc
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fid_common import FID, Rig  # noqa: E402
from fid_env import ConfigError, config, gpu_cap_mib, require_model  # noqa: E402

CACHE = FID / "cache"
FOLDS = FID / "benchmark" / "folds.json"

MOGE_FILE = "geometry_estimation/moge_2_vitl_normal_fp16.safetensors"  # below models.comfy_models
DA3_SHA = "364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf"
MARIGOLD_REPO = "prs-eth/marigold-normals-lcm-v0-1"
STABLENORMAL_REPO = "Stable-X/yoso-normal-v1-8-1"
DINO_REPO = "facebook/dinov2-base"

# Config of Ruicheng/moge-2-vitl-normal (model_config stored in its model.pt); the weights come from MOGE_FILE.
MOGE2_CONFIG = {
    "encoder": {"backbone": "dinov2_vitl14", "intermediate_layers": [5, 11, 17, 23], "dim_out": 1024},
    "neck": {"dim_in": [1026, 2, 2, 2, 2], "dim_out": None, "dim_res_blocks": [1024, 256, 128, 64, 32],
             "num_res_blocks": [0, 2, 2, 2, 0], "res_block_in_norm": "none", "res_block_hidden_norm": "none",
             "resamplers": ["conv_transpose", "conv_transpose", "conv_transpose", "bilinear"]},
    "points_head": {"dim_in": [1024, 256, 128, 64, 32], "dim_out": [None, None, None, None, 3],
                    "dim_res_blocks": [1024, 256, 128, 64, 32], "num_res_blocks": [0, 1, 1, 1, 0],
                    "res_block_in_norm": "none", "res_block_hidden_norm": "none",
                    "resamplers": ["conv_transpose", "conv_transpose", "conv_transpose", "bilinear"]},
    "normal_head": {"dim_in": [1024, 256, 128, 64, 32], "dim_out": [None, None, None, None, 3],
                    "dim_res_blocks": [1024, 256, 128, 64, 32], "num_res_blocks": [0, 1, 1, 1, 0],
                    "res_block_in_norm": "none", "res_block_hidden_norm": "none",
                    "resamplers": ["conv_transpose", "conv_transpose", "conv_transpose", "bilinear"]},
    "mask_head": {"dim_in": [1024, 256, 128, 64, 32], "dim_out": [None, None, None, None, 1],
                  "dim_res_blocks": [1024, 256, 128, 64, 32], "num_res_blocks": [0, 1, 1, 1, 0],
                  "res_block_in_norm": "none", "res_block_hidden_norm": "none",
                  "resamplers": ["conv_transpose", "conv_transpose", "conv_transpose", "bilinear"]},
    "scale_head": {"dims": [1024, 1024, 1024, 1]},
    "remap_output": "exp", "num_tokens_range": [1200, 3600],
}

# Data-derived raw -> OpenCV-camera axis transforms: out[..., k] = sign[k] * raw[..., perm[k]].
# Established once (historical axis verification: 48 signed permutations against reference mesh normals,
# cross-checked with a reference-free silhouette test); they are properties of the estimators, not of a capture.
#   marigold     raw = x right, y up,   z toward camera        -> (x, -y, -z)
#   stablenormal raw = x left,  y up,   z toward camera        -> (-x, -y, -z)
#   moge2        raw = already OpenCV (x right, y down, z away) -> identity
AXIS = {
    "marigold": {"perm": (0, 1, 2), "sign": (1, -1, -1)},
    "stablenormal": {"perm": (0, 1, 2), "sign": (-1, -1, -1)},
    "moge2": {"perm": (0, 1, 2), "sign": (1, 1, 1)},
}

SETTINGS = {
    "marigold": {"num_inference_steps": 4, "ensemble_size": 1, "processing_resolution": 1024, "dtype": "float16",
                 "scheduler": "LCM (checkpoint default)", "seed": 0},
    "stablenormal": {"model": "StableNormal-turbo (YOSO one-step), yoso-normal-v1-8-1", "processing_resolution": 1024,
                     "dtype": "float16", "seed": 0},
    "moge2": {"resolution_level": 9, "num_tokens": 3600, "autocast": "float16", "head": "normal_head via forward()"},
    "da3": {"process_res": 504, "process_res_method": "upper_bound_resize", "output": "relative depth, bicubic to crop"},
    "dinov2probe": {"model": DINO_REPO, "input": 518, "patch": 14, "tokens": "37x37 patch tokens (CLS dropped)"},
}


# ----------------------------------------------------------------------------------------------- utilities
def third_party(*subdirs):
    """Put configured estimator source checkouts (models.fidelity_third_party/<subdir>) on sys.path."""
    tp = require_model("fidelity_third_party")
    for s in subdirs:
        p = tp / s
        if not p.is_dir():
            raise ConfigError(f"Missing {s}/ below models.fidelity_third_party ({tp}); see docs/FIDELITY.md")
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def _import_error(exc, key, what):
    return ConfigError(f"{what} could not be imported ({exc}). Check models.{key} in {config().where()} "
                       "(docs/FIDELITY.md lists the estimator checkouts).")


def apply_axis(raw, perm, sign):
    raw = np.asarray(raw, np.float32)
    out = raw[..., list(perm)] * np.asarray(sign, np.float32)
    n = np.linalg.norm(out, axis=-1, keepdims=True)
    return (out / np.maximum(n, 1e-8)).astype(np.float16)


def _rgb(crop):
    if crop.ndim != 3 or crop.shape[2] != 3 or crop.dtype != np.uint8:
        raise ValueError("crops must be BGR uint8 (H,W,3)")
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


def nvidia_mib():
    r = subprocess.run(["nvidia-smi", "--id=0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=10, check=True)
    return int(r.stdout.strip())


class VramMonitor:
    """Samples whole-device memory.used (nvidia-smi) in a thread; flags any sample above the cap."""

    def __init__(self, interval=0.4):
        self.interval, self.peak, self.over, self._stop = interval, 0, False, threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                used = nvidia_mib()
            except Exception:
                used = None
            if used is not None:
                self.peak = max(self.peak, used)
                self.over = self.over or used > gpu_cap_mib()
            self._stop.wait(self.interval)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self.thread.join(timeout=5)


def free_cuda():
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


_MODEL = {"name": None, "obj": None}


def unload():
    _MODEL["name"], _MODEL["obj"] = None, None
    free_cuda()


def _resident(name, loader):
    """One heavy model resident at a time; switching frees the previous one first."""
    if _MODEL["name"] != name:
        unload()
        _MODEL["obj"] = loader()
        _MODEL["name"] = name
    return _MODEL["obj"]


def _seeded(seed):
    import torch
    return torch.Generator("cuda" if torch.cuda.is_available() else "cpu").manual_seed(seed)


# ----------------------------------------------------------------------------------------------- Marigold
def _load_marigold(offload=False):
    import torch
    from diffusers import MarigoldNormalsPipeline
    pipe = MarigoldNormalsPipeline.from_pretrained(MARIGOLD_REPO, variant="fp16", torch_dtype=torch.float16)
    pipe.set_progress_bar_config(disable=True)
    pipe.enable_model_cpu_offload() if offload else pipe.to("cuda")
    return pipe


def marigold_normals_raw(crops, steps=None, res=None, offload=False):
    from PIL import Image
    s = SETTINGS["marigold"]
    pipe = _resident("marigold" + ("-off" if offload else ""), lambda: _load_marigold(offload))
    out = []
    for c in crops:
        r = pipe(Image.fromarray(_rgb(c)), num_inference_steps=steps or s["num_inference_steps"],
                 ensemble_size=1, processing_resolution=res or s["processing_resolution"],
                 match_input_resolution=True, generator=_seeded(s["seed"]))
        p = np.asarray(r.prediction)
        out.append(np.asarray(p[0] if p.ndim == 4 else p, np.float32))
    return out


def marigold_normals(crops, **kw):
    a = AXIS["marigold"]
    return [apply_axis(n, a["perm"], a["sign"]) for n in marigold_normals_raw(crops, **kw)]


# ----------------------------------------------------------------------------------------------- StableNormal
def _load_stablenormal(offload=False):
    import torch
    third_party("StableNormal")
    # The checkpoint's remote code (diffusers 0.28 era) imports diffusers.models.controlnet, moved in 0.3x.
    import importlib
    if "diffusers.models.controlnet" not in sys.modules:
        sys.modules["diffusers.models.controlnet"] = importlib.import_module("diffusers.models.controlnets.controlnet")
    try:
        from nirne.pipeline_yoso_normal import YOSONormalsPipeline
    except ImportError as exc:
        raise _import_error(exc, "fidelity_third_party", "StableNormal (nirne)") from exc
    pipe = YOSONormalsPipeline.from_pretrained(STABLENORMAL_REPO, trust_remote_code=True, variant="fp16",
                                               torch_dtype=torch.float16, t_start=0)
    pipe.set_progress_bar_config(disable=True)
    pipe.enable_model_cpu_offload() if offload else pipe.to("cuda")
    return pipe


def stablenormal_raw(crops, res=None, offload=False):
    from PIL import Image
    s = SETTINGS["stablenormal"]
    pipe = _resident("stablenormal" + ("-off" if offload else ""), lambda: _load_stablenormal(offload))
    r = res or s["processing_resolution"]
    out = []
    for c in crops:
        h, w = c.shape[:2]
        k = r / max(h, w)
        nh, nw = int(round(h * k / 64.0)) * 64, int(round(w * k / 64.0)) * 64  # StableNormal.resize_image rule
        img = Image.fromarray(_rgb(c)).resize((nw, nh), Image.Resampling.LANCZOS)
        res_out = pipe(img, match_input_resolution=False, generator=_seeded(s["seed"]))
        p = np.asarray(res_out.prediction, np.float32)
        p = p[0] if p.ndim == 4 else p
        if p.shape[:2] != (h, w):
            p = cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR)
        out.append(p)
    return out


def stablenormal(crops, **kw):
    a = AXIS["stablenormal"]
    return [apply_axis(n, a["perm"], a["sign"]) for n in stablenormal_raw(crops, **kw)]


# ----------------------------------------------------------------------------------------------- MoGe-2
def _load_moge2():
    import torch
    from safetensors.torch import load_file
    third_party("utils3d-moge", "MoGe")
    try:
        from moge.model.v2 import MoGeModel
    except ImportError as exc:
        raise _import_error(exc, "fidelity_third_party", "MoGe") from exc
    weights = require_model("comfy_models", MOGE_FILE, "MoGe-2 ViT-L normal weights")
    model = MoGeModel(**MOGE2_CONFIG)
    missing, unexpected = model.load_state_dict(load_file(str(weights)), strict=False)
    if missing or unexpected:
        raise RuntimeError(f"MoGe-2 checkpoint mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    return model.to("cuda").eval()


def moge2_normals_raw(crops):
    import torch
    s = SETTINGS["moge2"]
    model = _resident("moge2", _load_moge2)
    out = []
    with torch.inference_mode():
        for c in crops:
            img = torch.from_numpy(_rgb(c)).to("cuda").permute(2, 0, 1).float() / 255.0
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                o = model.forward(img[None], num_tokens=s["num_tokens"])
            out.append(o["normal"][0].float().cpu().numpy())
    return out


def moge2_normals(crops):
    a = AXIS["moge2"]
    return [apply_axis(n, a["perm"], a["sign"]) for n in moge2_normals_raw(crops)]


# ----------------------------------------------------------------------------------------------- DA3-Small
def _load_da3():
    import torch
    from safetensors.torch import load_file
    from orbit_batch import digest
    from depth_anything_3.api import DepthAnything3
    da3_dir = require_model("da3_small")
    if digest(da3_dir / "model.safetensors") != DA3_SHA:
        raise ValueError(f"Unverified DA3-Small checkpoint at {da3_dir} (models.da3_small)")
    model = DepthAnything3(model_name="da3-small")
    missing, extra = model.load_state_dict(load_file(str(da3_dir / "model.safetensors")), strict=False)
    if extra or any(not k.startswith("model.head.scratch.output_conv2_aux.") for k in missing):
        raise ValueError("Checkpoint does not match DA3-Small")
    return model.to("cuda").eval()


def da3_depth(crops, process_res=None):
    import torch
    s = SETTINGS["da3"]
    model = _resident("da3", _load_da3)
    out = []
    with torch.inference_mode():
        for c in crops:
            pred = model.inference([_rgb(c)], process_res=process_res or s["process_res"],
                                   process_res_method=s["process_res_method"], export_dir=None)
            d = np.asarray(pred.depth, np.float32)[0]
            h, w = c.shape[:2]
            if d.shape != (h, w):
                d = cv2.resize(d, (w, h), interpolation=cv2.INTER_CUBIC)
            out.append(d.astype(np.float16))
    return out


# ----------------------------------------------------------------------------------------------- DINOv2
def _load_dino():
    import torch
    from transformers import AutoModel
    return AutoModel.from_pretrained(DINO_REPO, torch_dtype=torch.float16).to("cuda").eval()


def dinov2_features(crops, size=518, batch=4):
    """Patch tokens of facebook/dinov2-base (CLS dropped). Crop is area-resized to size x size (518 = 37 patches of 14)."""
    import torch
    model = _resident("dinov2", _load_dino)
    mean, std = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
    g = size // 14
    out = []
    with torch.inference_mode():
        for i in range(0, len(crops), batch):
            x = np.stack([(cv2.resize(_rgb(c), (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255 - mean) / std
                          for c in crops[i:i + batch]])
            t = torch.from_numpy(x).permute(0, 3, 1, 2).to("cuda", torch.float16)
            h = model(pixel_values=t).last_hidden_state[:, 1:]
            out += [v.reshape(g, g, -1).cpu().numpy().astype(np.float16) for v in h]
    return out


# ----------------------------------------------------------------------------------------------- CLI
KIND = {"marigold": "normals", "stablenormal": "normals", "moge2": "normals",
        "da3": "depth", "dinov2probe": "features"}


def silhouette_score(normals, mask):
    """Posterior-free QC of a normal map in OpenCV convention: mean cosine between the in-plane normal and the outward
    2D silhouette normal, over a band 4..20 px inside the photo mask. ~+0.8 for a correct convex-looking map, near 0
    for an uninformative one, negative if the map is inverted (x,y flipped). Returns (score, n_pixels); the score is
    NaN (never passes a `>=` QC test) when the map has no in-plane normal of magnitude > 0.3 in the band (a flat map)."""
    m = (np.asarray(mask) > 0).astype(np.uint8)
    g = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 3)
    u = -np.stack([cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)], -1)
    u /= np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-8)
    band = (m > 0) & (cv2.erode(m, np.ones((9, 9), np.uint8)) == 0) & (cv2.erode(m, np.ones((41, 41), np.uint8)) == 0)
    nxy = np.asarray(normals, np.float32)[..., :2]
    nn = np.linalg.norm(nxy, axis=-1)
    ok = band & (nn > 0.3)
    if not ok.any():
        return float("nan"), 0
    return float(((nxy[ok] * u[ok]).sum(1) / nn[ok]).mean()), int(ok.sum())


def estimate(name, crops, opts):
    if name == "marigold":
        return marigold_normals(crops, steps=opts.steps, res=opts.res, offload=opts.offload)
    if name == "stablenormal":
        return stablenormal(crops, res=opts.res, offload=opts.offload)
    if name == "moge2":
        return moge2_normals(crops)
    if name == "da3":
        return da3_depth(crops, process_res=opts.res)
    if name == "dinov2probe":
        return dinov2_features(crops)
    raise ValueError(name)


def frame_list(spec, limit):
    """bench | usable | train:<fold> | test:<fold>[:stride] | comma list of frame indices."""
    folds = json.load(open(FOLDS))
    if spec == "bench":
        ids = folds["bench_frames"]
    elif spec == "usable" or spec == "train:ALL":
        ids = folds["usable_frames"]
    elif spec.startswith("train:"):
        ids = folds["folds"][spec.split(":")[1]]["train_frames"]
    elif spec.startswith("test:"):
        parts = spec.split(":")
        ids = folds["folds"][parts[1]]["test_frames"][::int(parts[2]) if len(parts) > 2 else 1]
    else:
        ids = [int(x) for x in spec.split(",") if x.strip()]
    ids = list(ids)
    if limit and limit < len(ids):
        ids = [ids[j] for j in np.unique(np.round(np.linspace(0, len(ids) - 1, limit)).astype(int))]
    return ids, folds


def versions():
    import torch
    out = {"torch": torch.__version__, "numpy": np.__version__, "cv2": cv2.__version__}
    for m in ("diffusers", "transformers", "huggingface_hub", "safetensors"):
        try:
            out[m] = __import__(m).__version__
        except Exception:
            pass
    return out


def save_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def update_log(path, record):
    log = json.load(open(path)) if path.is_file() else {"runs": []}
    log["runs"].append(record)
    tmp = path.with_suffix(".tmp")
    json.dump(log, open(tmp, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    os.replace(tmp, path)


def cmd_run(a):
    import torch
    name = a.estimator
    ids, folds = frame_list(a.frames, a.limit)
    out_dir = CACHE / name
    todo = [i for i in ids if not (out_dir / f"{i:06d}.npz").is_file()]
    print(f"{name}: {len(ids)} frames selected, {len(ids) - len(todo)} cached, {len(todo)} to run", flush=True)
    if not todo:
        return
    from orbit_batch import exclusive, gpu_mib
    rig = Rig()
    cap = gpu_cap_mib()
    t_wait = time.monotonic()
    with exclusive(config().gpu_lock, wait_seconds=a.lock_wait):
        waited = time.monotonic() - t_wait
        base = gpu_mib()
        if base >= cap:
            raise RuntimeError(f"Whole-device VRAM already {base} MiB >= {cap}")
        total = torch.cuda.get_device_properties(0).total_memory / 2**20
        torch.cuda.set_per_process_memory_fraction(min(1.0, (cap - base) / total))
        axis = AXIS.get(name)
        times, wall0, status = [], time.monotonic(), "complete"
        with VramMonitor() as mon:
            t0 = time.monotonic()
            first = frame_crop(rig, folds, todo[0])
            estimate(name, [first], a)  # warm-up / load, result discarded
            load_s = time.monotonic() - t0
            torch.cuda.reset_peak_memory_stats()
            for n, i in enumerate(todo):
                crop = frame_crop(rig, folds, i)
                t1 = time.monotonic()
                res = estimate(name, [crop], a)[0]
                torch.cuda.synchronize()
                times.append(time.monotonic() - t1)
                box = np.array(folds["frames"][str(i)]["crop"], np.int32)
                extra = {"perm": np.array(axis["perm"], np.int8), "sign": np.array(axis["sign"], np.int8)} if axis else {}
                key = {"normals": "normals", "depth": "depth", "features": "tokens"}[KIND[name]]
                arrays = {key: res, "crop_box": box, "frame": np.int32(i), "estimator": name,
                          "settings": json.dumps(SETTINGS[name] | {"steps": a.steps, "res": a.res, "offload": a.offload}),
                          "convention": "OpenCV camera: x right, y down, z forward; visible outward normals z<0" if axis else "",
                          **extra}
                if KIND[name] == "normals":
                    x0, y0, x1, y1 = box
                    s, npx = silhouette_score(res, rig.mask(i)[y0:y1, x0:x1])
                    arrays["sil_score"], arrays["sil_pixels"] = np.float32(s), np.int32(npx)
                if KIND[name] == "depth":
                    arrays["depth_min"], arrays["depth_max"] = np.float32(np.nanmin(res)), np.float32(np.nanmax(res))
                save_npz(out_dir / f"{i:06d}.npz", **arrays)
                if mon.over:
                    status = f"aborted: whole-device VRAM exceeded {cap} MiB (peak {mon.peak})"
                    print(status, flush=True)
                    break
                if n % 20 == 0:
                    print(f"  {n + 1}/{len(todo)} frame {i} {times[-1]:.2f}s vram_peak={mon.peak}", flush=True)
        peak_alloc = torch.cuda.max_memory_allocated() / 2**20
        peak_reserved = torch.cuda.max_memory_reserved() / 2**20
        unload()
        after = gpu_mib()
    t = np.array(times)
    update_log(out_dir / "run_log.json", {
        "estimator": name, "frames_requested": a.frames, "limit": a.limit, "frames_run": len(times),
        "frames_skipped_cached": len(ids) - len(todo), "status": status,
        "sec_per_frame_mean": float(t.mean()) if len(t) else None, "sec_per_frame_median": float(np.median(t)) if len(t) else None,
        "sec_per_frame_p90": float(np.percentile(t, 90)) if len(t) else None,
        "model_load_and_warmup_s": load_s, "wall_s": time.monotonic() - wall0, "gpu_lock_wait_s": waited,
        "peak_vram_whole_device_mib": mon.peak, "baseline_vram_before_mib": base,
        "peak_torch_allocated_mib": peak_alloc, "peak_torch_reserved_mib": peak_reserved,
        "vram_after_free_mib": after, "cap_mib": cap, "settings": SETTINGS[name], "offload": a.offload,
        "versions": versions(), "finished_utc": dt.datetime.now(dt.timezone.utc).isoformat()})
    print(f"{name}: {len(times)} frames, mean {t.mean():.2f}s/frame, peak whole-device {mon.peak} MiB "
          f"(own torch peak {peak_alloc:.0f} MiB), vram after free {after} MiB", flush=True)


def frame_crop(rig, folds, i):
    x0, y0, x1, y1 = folds["frames"][str(i)]["crop"]
    return np.ascontiguousarray(rig.image(i)[y0:y1, x0:x1])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--estimator", required=True, choices=sorted(KIND))
    r.add_argument("--frames", default="bench")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--offload", action="store_true", help="diffusers enable_model_cpu_offload")
    r.add_argument("--res", type=int, default=None, help="processing resolution override")
    r.add_argument("--steps", type=int, default=None, help="Marigold denoising steps override")
    r.add_argument("--lock-wait", type=float, default=4 * 3600)
    a = p.parse_args()
    if a.cmd == "run":
        cmd_run(a)


if __name__ == "__main__":
    main()
