from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from per_capture_surfel_backend import (
    PurePyTorchSurfels,
    SurfelBackendConfig,
    render_surfel_scene,
)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _gpu_used_mib() -> int | None:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used",
             "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True,
        )
        return int(result.stdout.strip().splitlines()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def _load_image_mask(path: str, mask_path: str, width: int, height: int,
                     device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if image is None or mask is None:
        raise RuntimeError(f"Could not load image/mask pair: {path}")
    image = cv2.cvtColor(
        cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA),
        cv2.COLOR_BGR2RGB,
    ).astype(np.float32) / 255.0
    mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    return (
        torch.from_numpy(image).to(device),
        torch.from_numpy((mask >= 128).astype(np.float32)).to(device),
    )


def _frame_weight(frame: dict) -> float:
    sharpness = max(float(frame.get("sharpness_object", 0.0)), 1.0)
    gyro = float(frame.get("gyro_rate_rad_s", 0.0))
    blur_pixels = gyro * 280.0 / 30.0
    return float(min(2.0, sharpness / 40.0) * np.clip(1.0 - blur_pixels / 4.0, 0.1, 1.0))


def _gradient_depth_loss(depth: torch.Tensor, target: torch.Tensor,
                         mask: torch.Tensor) -> torch.Tensor:
    valid = mask > 0
    dx = depth[:, 1:] - depth[:, :-1]
    dy = depth[1:, :] - depth[:-1, :]
    tx = target[:, 1:] - target[:, :-1]
    ty = target[1:, :] - target[:-1, :]
    wx = valid[:, 1:] & valid[:, :-1]
    wy = valid[1:, :] & valid[:-1, :]
    return (
        torch.mean(torch.abs(dx[wx] - tx[wx])) if torch.any(wx) else
        torch.tensor(0.0, device=depth.device)
    ) + (
        torch.mean(torch.abs(dy[wy] - ty[wy])) if torch.any(wy) else
        torch.tensor(0.0, device=depth.device)
    )


def run_fit(bundle_path: Path, mode: str, iterations: int, seed: int,
            output_dir: Path, max_vram_mib: int = 11_000) -> dict:
    if mode not in {"A", "B", "C"}:
        raise ValueError("Surfel fit mode must be A, B or C")
    if iterations < 1 or iterations > 10_000:
        raise ValueError("Surfel iterations must be 1..10000")
    if max_vram_mib < 1024:
        raise ValueError("max_vram_mib must be at least 1024")
    if not torch.cuda.is_available():
        raise RuntimeError("Per-capture surfel fitting requires CUDA")
    _seed_everything(seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    config = SurfelBackendConfig()
    config.validate()
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    if bundle.get("schema_version") != 1:
        raise ValueError("Unsupported fit bundle schema")
    split_guard = Path(bundle["split_guard"])
    guard = json.loads(split_guard.read_text(encoding="utf-8"))
    if guard.get("schema") != "duck_depth_bundle_guard_v1" or \
            guard.get("status") != "pass" or guard.get("tested_overlaps"):
        raise RuntimeError("Fit bundle did not pass the split/leakage guard")
    split_manifest = split_guard.parent / "split_and_transform_evidence.json"
    if not split_manifest.is_file() or \
            hashlib.sha256(split_manifest.read_bytes()).hexdigest() != \
            guard.get("source_split_sha256"):
        raise RuntimeError(
            "Frozen split manifest changed after the fit bundle guard was created")
    approved_fit = set(guard["fit_indices"])
    frame_indices = [int(frame["encoded_index"]) for frame in bundle["frames"]]
    if len(frame_indices) != len(set(frame_indices)):
        raise RuntimeError("Fit bundle contains duplicate encoded frame indices")
    if not set(frame_indices).issubset(approved_fit):
        raise RuntimeError(
            "Fit bundle contains frames outside the frozen approved fit split")
    for frame in bundle["frames"]:
        key = "images/" + Path(frame["name"]).name
        source = Path(frame.get("source_fit_image", ""))
        expected_hash = guard.get("fit_file_sha256", {}).get(key)
        if not source.is_file() or not expected_hash:
            raise RuntimeError(f"Bundle frame has no guarded source image: {key}")
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if digest != expected_hash:
            raise RuntimeError(f"Guard hash mismatch for fit source image: {key}")
    initialization = np.load(bundle["initialization"])
    object_layer = PurePyTorchSurfels(
        torch.from_numpy(initialization["object_centers"]).float().to(device),
        torch.from_numpy(initialization["object_normals"]).float().to(device),
        torch.from_numpy(initialization["object_scales"]).float().to(device),
        torch.from_numpy(initialization["object_opacities"]).float().to(device),
        torch.from_numpy(initialization["object_colors"]).float().to(device),
    )
    background_layer = PurePyTorchSurfels(
        torch.from_numpy(initialization["background_centers"]).float().to(device),
        torch.from_numpy(initialization["background_normals"]).float().to(device),
        torch.from_numpy(initialization["background_scales"]).float().to(device),
        torch.from_numpy(initialization["background_opacities"]).float().to(device),
        torch.from_numpy(initialization["background_colors"]).float().to(device),
        frozen=True,
    )
    if len(object_layer.centers) > config.max_points:
        raise RuntimeError(
            f"Object initialization has {len(object_layer.centers)} surfels; "
            f"backend cap is {config.max_points}")
    fit_frames = bundle["frames"]
    if not fit_frames:
        raise RuntimeError("Fit bundle has no frames")
    images, masks, weights, prior_indices = [], [], [], []
    for frame in fit_frames:
        image, mask = _load_image_mask(
            frame["image"], frame["mask"], config.width, config.height, device)
        images.append(image)
        masks.append(mask)
        weights.append(_frame_weight(frame))
        prior_indices.append(int(frame["depth_prior_index"]))
    extrinsics = torch.asarray([frame["extrinsic"] for frame in fit_frames],
                               dtype=torch.float32, device=device)
    resized_intrinsics = []
    for frame in fit_frames:
        matrix = np.asarray(frame["intrinsic"], dtype=np.float32).copy()
        full_image = cv2.imread(frame["image"], cv2.IMREAD_COLOR)
        if full_image is None:
            raise RuntimeError(f"Cannot inspect full-resolution frame: {frame['image']}")
        full_height, full_width = full_image.shape[:2]
        matrix[0, :] *= config.width / full_width
        matrix[1, :] *= config.height / full_height
        resized_intrinsics.append(matrix)
    intrinsics = torch.asarray(resized_intrinsics, dtype=torch.float32, device=device)
    depth_prior_path = Path(bundle["depth_prior"]) if bundle.get("depth_prior") else None
    depth_priors = None
    normal_priors = None
    if depth_prior_path is not None:
        prior = np.load(depth_prior_path)
        prior_indices_array = np.asarray(prior_indices, dtype=np.int64)
        expected_indices = np.asarray(frame_indices, dtype=np.int64)
        selected_frames = np.asarray(prior["encoded_indices"], dtype=np.int64)[
            prior_indices_array]
        if not np.array_equal(selected_frames, expected_indices):
            raise RuntimeError(
                "DA3 depth prior encoded frame order does not match fit bundle")
        prior_extrinsics = np.asarray(
            prior["extrinsics"], dtype=np.float32)[prior_indices_array]
        prior_intrinsics = np.asarray(
            prior["intrinsics"], dtype=np.float32)[prior_indices_array]
        bundle_extrinsics = np.asarray(
            [frame["extrinsic"] for frame in fit_frames], dtype=np.float32)
        bundle_intrinsics = np.asarray(
            [frame["intrinsic"] for frame in fit_frames], dtype=np.float32)
        if not np.allclose(prior_extrinsics, bundle_extrinsics, atol=2e-5, rtol=0.0):
            raise RuntimeError(
                "DA3 depth prior extrinsics do not match fit bundle poses")
        if not np.allclose(prior_intrinsics, bundle_intrinsics, atol=2e-4, rtol=0.0):
            raise RuntimeError(
                "DA3 depth prior intrinsics do not match fit bundle cameras")
        depth_priors = torch.from_numpy(
            prior["depth"][prior_indices_array]).float().to(device)
        if "normals" not in prior:
            raise RuntimeError("Mode C requires DA3 normal prior data")
        normal_priors = torch.from_numpy(
            prior["normals"][prior_indices_array]).float().to(device)
    elif mode == "C":
        raise RuntimeError("Mode C requires a DA3 depth_prior NPZ")
    optimizer = torch.optim.AdamW(object_layer.parameters(), lr=1e-3)
    initialization_path = Path(bundle["initialization"])
    with np.load(initialization_path) as initial:
        object_bounds_min = torch.from_numpy(
            np.min(initial["object_centers"], axis=0).astype(np.float32)).to(device)
        object_bounds_max = torch.from_numpy(
            np.max(initial["object_centers"], axis=0).astype(np.float32)).to(device)
    plane = bundle.get("ground_plane")
    if plane:
        ground_normal = torch.tensor(
            plane["plane_normal"], dtype=torch.float32, device=device)
        ground_distance = float(plane["plane_distance"])
    else:
        ground_normal = ground_distance = None
    output_dir.mkdir(parents=True, exist_ok=True)
    peak_smi_mib = _gpu_used_mib() or 0
    peak_torch_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    losses = []
    started = time.monotonic()
    for iteration in range(iterations):
        frame_index = iteration % len(fit_frames)
        target = images[frame_index]
        mask = masks[frame_index]
        frame_weight = weights[frame_index]
        result = render_surfel_scene(
            object_layer, background_layer,
            extrinsics[frame_index], intrinsics[frame_index],
            config.width, config.height, config.patch_radius,
        )
        prediction = result["colour"]
        interior = torch.from_numpy(
            cv2.imread(fit_frames[frame_index]["interior_mask"],
                       cv2.IMREAD_GRAYSCALE)
            if fit_frames[frame_index].get("interior_mask") else
            (mask.cpu().numpy() * 255)
        )
        # The interior mask is already undistorted and is the only photometric
        # object region with strong confidence.
        interior = torch.nn.functional.interpolate(
            interior.float()[None, None].to(device), size=(config.height, config.width),
            mode="nearest")[0, 0] >= 128
        photo = torch.mean(torch.abs(prediction[interior] - target[interior])) \
            if torch.any(interior) else torch.mean(torch.abs(prediction - target)) * 0.25
        silhouette = torch.tensor(0.0, device=device)
        if mode in {"B", "C"}:
            silhouette = torch.nn.functional.binary_cross_entropy(
                result["object"]["alpha"].clamp(1e-5, 1 - 1e-5), mask)
            background_inside = torch.mean(
                result["background"]["alpha"][interior]) \
                if torch.any(interior) else torch.tensor(0.0, device=device)
            object_outside = torch.mean(
                result["object"]["alpha"][~interior]) \
                if torch.any(~interior) else torch.tensor(0.0, device=device)
            silhouette = silhouette + 0.25 * background_inside + 0.1 * object_outside
        depth_prior = torch.tensor(0.0, device=device)
        normal_prior = torch.tensor(0.0, device=device)
        depth_weight = 0.03 if iteration < iterations // 3 else (
            0.001 if iteration < 2 * iterations // 3 else 0.0)
        if mode == "C":
            prior = depth_priors[frame_index]
            if prior.shape != result["depth"].shape:
                prior = torch.nn.functional.interpolate(
                    prior[None, None], size=result["depth"].shape,
                    mode="bilinear", align_corners=False)[0, 0]
            depth_prior = _gradient_depth_loss(
                result["depth"], prior, interior.float()) * depth_weight
            target_normal = normal_priors[frame_index]
            if target_normal.shape[:2] != result["normal"].shape[:2]:
                target_normal = torch.nn.functional.interpolate(
                    target_normal.permute(2, 0, 1)[None],
                    size=result["normal"].shape[:2],
                    mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
            object_normal = result["object"]["normal"]
            valid_normal = interior & (torch.sum(object_normal * object_normal, dim=-1) > 1e-5)
            if torch.any(valid_normal):
                agreement = torch.sum(
                    object_normal[valid_normal] *
                    torch.nn.functional.normalize(target_normal[valid_normal], dim=-1),
                    dim=-1).abs()
                normal_prior = torch.mean(1.0 - agreement) * depth_weight
        box_extent = (object_bounds_max - object_bounds_min).clamp_min(1e-5)
        box_penalty = torch.mean(
            torch.relu((object_bounds_min - 0.05 * box_extent)[None, :] - object_layer.centers)
            + torch.relu(object_layer.centers - (object_bounds_max + 0.05 * box_extent)[None, :])
        )
        ground_penalty = torch.tensor(0.0, device=device)
        if plane:
            ground_penalty = torch.mean(torch.relu(
                0.05 - (object_layer.centers @ ground_normal + ground_distance)))
        geometry_prior = 0.05 * (box_penalty + ground_penalty)
        loss = frame_weight * (
            photo + 0.5 * silhouette + depth_prior + normal_prior + geometry_prior)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(object_layer.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        if iteration % 10 == 0 or iteration == iterations - 1:
            torch.cuda.synchronize(device)
            smi = _gpu_used_mib() or peak_smi_mib
            allocated = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            peak_smi_mib = max(peak_smi_mib, smi)
            peak_torch_mib = max(peak_torch_mib, allocated)
            if peak_smi_mib > max_vram_mib:
                raise RuntimeError(
                    f"VRAM gate exceeded: {peak_smi_mib} MiB > {max_vram_mib} MiB")
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite fit loss at iteration {iteration}")
    elapsed = time.monotonic() - started
    state = {
        "backend": config.backend,
        "mode": mode,
        "seed": seed,
        "iterations": iterations,
        "object": object_layer.initialize_from_dict(),
        "background": background_layer.initialize_from_dict(),
        "frames": [frame["encoded_index"] for frame in fit_frames],
    }
    state_path = output_dir / f"surfel_{mode.lower()}_seed{seed}.npz"
    np.savez_compressed(
        state_path,
        **{
            f"object_{key}": value.detach().cpu().numpy()
            for key, value in state["object"].items()
        },
        **{
            f"background_{key}": value.detach().cpu().numpy()
            for key, value in state["background"].items()
        },
        seed=np.asarray(seed),
    )
    result = {
        "status": "success",
        "backend": config.backend,
        "mode": mode,
        "seed": seed,
        "iterations": iterations,
        "elapsed_seconds": elapsed,
        "iterations_per_second": iterations / max(elapsed, 1e-9),
        "peak_vram_smi_mib": peak_smi_mib,
        "peak_vram_allocated_mib": peak_torch_mib,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "loss_median_last_20": float(np.median(losses[-min(20, len(losses)):])),
        "state": str(state_path),
        "fit_frames": len(fit_frames),
        "object_surfel_count": len(object_layer.centers),
        "background_surfel_count": len(background_layer.centers),
    }
    (output_dir / f"fit_{mode.lower()}_seed{seed}.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--mode", choices=("A", "B", "C"), default="A")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-vram-mib", type=int, default=11_000)
    args = parser.parse_args()
    print(json.dumps(run_fit(
        args.bundle, args.mode, args.iterations, args.seed,
        args.output_dir, args.max_vram_mib), indent=2))


if __name__ == "__main__":
    main()
