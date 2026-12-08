"""Stream calibrated DA3-Small multi-view windows to disk; no test-time tuning."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from depth_anything_3.api import DepthAnything3
from safetensors.torch import load_file

from orbit_batch import digest, write_json
from orbit_dataset import read


MODEL_SHA = "364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf"


def windows(rows, n):
    """Partition the descriptive trajectory in order, never padding via repeated poses."""
    if len(rows) < 3 or n < 3:
        raise ValueError("DA3 pose-scale alignment needs three distinct views")
    for group in np.array_split(np.arange(len(rows)), max(1, (len(rows)+n-1)//n)):
        if len(group) < 3:
            raise ValueError("Window too short for pose alignment")
        yield [rows[int(i)] for i in group]


def run(dataset, model_path, out, chunk):
    data = read(dataset)
    if data["role"] != "all accepted; not validation":
        raise ValueError("This full-trajectory observer is for descriptive fitting only")
    weights = model_path / "model.safetensors"
    if digest(weights) != MODEL_SHA:
        raise ValueError("Unverified DA3-Small checkpoint")
    config = {"dataset": digest(dataset), "model": MODEL_SHA, "chunk": chunk, "code": digest(Path(__file__))}
    checkpoint = out / "checkpoint.json"
    state = read(checkpoint) if checkpoint.is_file() else {"config": config, "windows": {}}
    if state["config"] != config:
        raise ValueError("Incompatible depth checkpoint")
    model = DepthAnything3(model_name="da3-small")
    missing, extra = model.load_state_dict(load_file(str(weights)), strict=False)
    if extra or any(not k.startswith("model.head.scratch.output_conv2_aux.") for k in missing):
        raise ValueError("Checkpoint does not match DA3-Small")
    model.to("cuda").eval()
    out.mkdir(exist_ok=True, parents=True)
    records = []
    with torch.inference_mode():
        for group in windows(data["frames"], chunk):
            ids = [r["encoded_index"] for r in group]
            key = f"{ids[0]:04d}-{ids[-1]:04d}"
            p = out / (key+".npz")
            if not (p.is_file() and state["windows"].get(key) == digest(p)):
                E = np.array([r["extrinsic"] for r in group], dtype="f")
                K = np.array([r["intrinsic"] for r in group], dtype="f")
                pred = model.inference([r["image"] for r in group], extrinsics=E, intrinsics=K,
                                       align_to_input_ext_scale=len(group) > 1, infer_gs=False,
                                       use_ray_pose=False, ref_view_strategy="first",
                                       process_res=504, process_res_method="upper_bound_resize", export_dir=None)
                d = np.asarray(pred.depth, "f")
                if len(d) != len(ids) or not np.isfinite(d).all() or np.any(d <= 0):
                    raise ValueError(f"Invalid depth at {key}")
                # Cache on the bundle's exact pixel grid. Preserve predicted camera metadata.
                new = np.array([cv2.resize(v, (data["width"],data["height"])) for v in d])
                np.savez_compressed(p, depth=new.astype("f"), encoded_indices=ids, extrinsics=E,
                                    intrinsics=K, processed_intrinsics=pred.intrinsics)
                state["windows"][key] = digest(p)
                write_json(checkpoint, state)
            for j, i in enumerate(ids):
                records.append({"encoded_index": i, "path": str(p.resolve()), "slot": j,
                                "source_indices": ids})
    write_json(out / "depth.json", {"records": records, "model": "DA3-Small", "license": "Apache-2.0",
               "checkpoint_sha256": MODEL_SHA, "config": config,
               "scope": "all accepted cameras; descriptive only; relative depth until scale verified"})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("dataset","model","stage-dir"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--chunk", type=int, choices=range(5, 17), default=12)
    a = p.parse_args()
    run(a.dataset, a.model, a.stage_dir, a.chunk)
