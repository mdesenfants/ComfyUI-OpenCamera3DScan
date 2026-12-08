from __future__ import annotations

import json
import math
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class SurfelBackendConfig:
    backend: str = "pytorch_surfel_v1"
    width: int = 280
    height: int = 504
    patch_radius: int = 2
    max_points: int = 55_000
    min_point_count: int = 64

    def validate(self) -> None:
        if self.width < 64 or self.height < 64:
            raise ValueError("Surfel render dimensions must be at least 64x64")
        if self.patch_radius < 1 or self.patch_radius > 4:
            raise ValueError("Surfel patch_radius must be 1..4")
        if self.max_points < self.min_point_count:
            raise ValueError("Surfel max_points must cover min_point_count")


class PurePyTorchSurfels(nn.Module):
    """Low-memory differentiable 2D-surfel renderer used when gsplat is unavailable."""

    def __init__(
        self,
        centers: torch.Tensor,
        normals: torch.Tensor,
        scales: torch.Tensor | None = None,
        opacities: torch.Tensor | None = None,
        colors: torch.Tensor | None = None,
        frozen: bool = False,
    ):
        super().__init__()
        if centers.ndim != 2 or centers.shape[1] != 3:
            raise ValueError("Surfel centers must have shape (N, 3)")
        if normals.shape != centers.shape:
            raise ValueError("Surfel normals must match centers")
        count = len(centers)
        if count < 1:
            raise ValueError("A surfel layer must contain at least one point")
        scales = torch.ones((count, 1)) * 0.02 if scales is None else scales
        opacities = torch.full((count,), 0.65) if opacities is None else opacities
        colors = torch.full((count, 3), 0.5) if colors is None else colors
        if scales.shape != (count, 1) or opacities.shape != (count,) or colors.shape != (count, 3):
            raise ValueError("Surfel scales/opacities/colors have inconsistent shapes")
        self.centers = nn.Parameter(centers.clone(), requires_grad=not frozen)
        self.normals = nn.Parameter(
            torch.nn.functional.normalize(normals.clone(), dim=1),
            requires_grad=not frozen,
        )
        self.log_scales = nn.Parameter(
            torch.log(scales.clamp_min(1e-5).clone()), requires_grad=not frozen
        )
        self.logit_opacities = nn.Parameter(
            torch.logit(opacities.clamp(1e-4, 1 - 1e-4).clone()),
            requires_grad=not frozen,
        )
        self.raw_colors = nn.Parameter(
            torch.logit(colors.clamp(1e-4, 1 - 1e-4).clone()),
            requires_grad=not frozen,
        )

    @property
    def scales(self) -> torch.Tensor:
        return self.log_scales.exp().clamp(1e-5, 10.0)

    @property
    def opacities(self) -> torch.Tensor:
        return self.logit_opacities.sigmoid()

    @property
    def colors(self) -> torch.Tensor:
        return self.raw_colors.sigmoid()

    def initialize_from_dict(self) -> dict[str, torch.Tensor]:
        return {
            "centers": self.centers.detach().cpu(),
            "normals": self.normals.detach().cpu(),
            "scales": self.scales.detach().cpu(),
            "opacities": self.opacities.detach().cpu(),
            "colors": self.colors.detach().cpu(),
        }


def _scatter_layer(
    layer: PurePyTorchSurfels,
    extrinsic: torch.Tensor,
    intrinsic: torch.Tensor,
    width: int,
    height: int,
    patch_radius: int,
) -> dict[str, torch.Tensor]:
    device = layer.centers.device
    rotation = extrinsic[:3, :3].to(device)
    translation = extrinsic[:3, 3].to(device)
    camera_points = layer.centers @ rotation.T + translation
    depth = camera_points[:, 2]
    valid = depth > 1e-3
    if not torch.any(valid):
        zeros = torch.zeros((height, width), device=device)
        return {
            "rgb": torch.zeros((height, width, 3), device=device),
            "alpha": zeros,
            "depth": zeros,
            "normal": torch.zeros((height, width, 3), device=device),
            "weight": zeros,
        }
    focal = intrinsic[0, 0].to(device)
    projected_h = camera_points @ intrinsic.to(device).T
    u = projected_h[:, 0] / projected_h[:, 2].clamp_min(1e-5)
    v = projected_h[:, 1] / projected_h[:, 2].clamp_min(1e-5)
    radii = (focal * layer.scales[:, 0] / depth.clamp_min(1e-5)).clamp(0.5, 24.0)
    unit_normals = torch.nn.functional.normalize(layer.normals, dim=1)
    camera_normals = unit_normals @ rotation.T
    facing = (-camera_normals * camera_points).sum(dim=1)
    cosine = (facing / depth.clamp_min(1e-5)).abs().clamp(0.05, 1.0)
    if not torch.any(valid):
        zeros = torch.zeros((height, width), device=device)
        return {
            "rgb": torch.zeros((height, width, 3), device=device),
            "alpha": zeros,
            "depth": zeros,
            "normal": torch.zeros((height, width, 3), device=device),
            "weight": zeros,
        }
    offsets = torch.arange(
        -patch_radius, patch_radius + 1, device=device, dtype=torch.float32
    )
    offset_y, offset_x = torch.meshgrid(offsets, offsets, indexing="ij")
    offset = torch.stack([offset_x.reshape(-1), offset_y.reshape(-1)], dim=1)
    offset_norm = torch.sum(offset * offset, dim=1) / max(1.0, patch_radius * patch_radius)
    normalized = (
        torch.stack([u[valid], v[valid]], dim=1)[:, None, :]
        + offset[None, :, :] * radii[valid, None, None] / max(1.0, patch_radius)
    )
    flattened_u = normalized[..., 0].reshape(-1)
    flattened_v = normalized[..., 1].reshape(-1)
    pixel_x = torch.floor(flattened_u)
    pixel_y = torch.floor(flattened_v)
    pixel_valid = (
        (pixel_x >= 0) & (pixel_x < width) & (pixel_y >= 0) & (pixel_y < height)
    )
    if not torch.any(pixel_valid):
        zeros = torch.zeros((height, width), device=device)
        return {
            "rgb": torch.zeros((height, width, 3), device=device),
            "alpha": zeros,
            "depth": zeros,
            "normal": torch.zeros((height, width, 3), device=device),
            "weight": zeros,
        }
    valid_indices = torch.nonzero(valid, as_tuple=False).reshape(-1)
    point_index = valid_indices[:, None].repeat(1, len(offset)).reshape(-1)
    kernel = torch.exp(-2.5 * offset_norm)[None, :].repeat(len(valid_indices), 1).reshape(-1)
    weight = (
        layer.opacities[point_index]
        * cosine[point_index]
        * kernel
    )[pixel_valid]
    pixel_x = pixel_x[pixel_valid].to(torch.int64)
    pixel_y = pixel_y[pixel_valid].to(torch.int64)
    pixel = pixel_y * width + pixel_x
    point_depth = depth[point_index][pixel_valid]
    minimum_depth = point_depth.min()
    depth_confidence = torch.exp(-(point_depth - minimum_depth) * 0.15)
    weight = weight * depth_confidence
    color = layer.colors[point_index][pixel_valid]
    normal = camera_normals[point_index][pixel_valid]
    size = width * height
    accumulated_weight = torch.zeros(size, device=device).index_add_(0, pixel, weight)
    accumulated_alpha = torch.zeros(size, device=device).index_add_(
        0, pixel, torch.minimum(weight, torch.ones_like(weight)))
    rgb = torch.zeros((size, 3), device=device).index_add_(
        0, pixel, color * weight[:, None])
    depth_map = torch.zeros(size, device=device).index_add_(
        0, pixel, point_depth * weight)
    normal_map = torch.zeros((size, 3), device=device).index_add_(
        0, pixel, normal * weight[:, None])
    divisor = accumulated_weight.clamp_min(1e-8)
    return {
        "rgb": (rgb / divisor[:, None]).reshape(height, width, 3),
        "alpha": accumulated_alpha.clamp(0.0, 1.0).reshape(height, width),
        "depth": (depth_map / divisor).reshape(height, width),
        "normal": (
            torch.nn.functional.normalize(
                normal_map / divisor[:, None], dim=1)
        ).reshape(height, width, 3),
        "weight": accumulated_weight.reshape(height, width),
    }


def render_surfel_scene(
    object_layer: PurePyTorchSurfels,
    background_layer: PurePyTorchSurfels,
    extrinsic: torch.Tensor,
    intrinsic: torch.Tensor,
    width: int,
    height: int,
    patch_radius: int = 2,
) -> dict[str, torch.Tensor]:
    object_output = _scatter_layer(
        object_layer, extrinsic, intrinsic, width, height, patch_radius)
    background_output = _scatter_layer(
        background_layer, extrinsic, intrinsic, width, height, patch_radius)
    object_alpha = object_output["alpha"][..., None]
    rgb = object_output["rgb"] * object_alpha + background_output["rgb"] * (
        1.0 - object_alpha)
    alpha = torch.clamp(
        object_output["alpha"] + background_output["alpha"] *
        (1.0 - object_output["alpha"]), 0.0, 1.0)
    depth = torch.where(
        object_output["weight"] > 0,
        object_output["depth"],
        background_output["depth"],
    )
    normal = torch.where(
        object_output["weight"][..., None] > 0,
        object_output["normal"],
        background_output["normal"],
    )
    confidence = alpha * (1.0 - torch.exp(
        -torch.minimum(object_output["weight"], torch.tensor(10.0,
                       device=object_output["weight"].device))))
    return {
        "colour": rgb,
        "depth": depth,
        "normal": normal,
        "alpha": alpha,
        "confidence": confidence,
        "object": object_output,
        "background": background_output,
    }


def write_backend_manifest(path: Path, config: SurfelBackendConfig,
                           object_state: dict[str, torch.Tensor],
                           background_state: dict[str, torch.Tensor],
                           extra: dict[str, Any]) -> str:
    config.validate()
    output = dict(extra)
    output.update({
        "schema_version": 1,
        "backend": config.backend,
        "config": asdict(config),
        "object": {key: value.detach().cpu().numpy().tolist()
                   for key, value in object_state.items()},
        "background": {key: value.detach().cpu().numpy().tolist()
                       for key, value in background_state.items()},
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    return str(path)


def _accessor(buffer_view: int, component_type: int, item_type: str,
              count: int, minimum: list[float] | None = None,
              maximum: list[float] | None = None, normalized: bool = False) -> dict:
    value = {
        "bufferView": buffer_view,
        "byteOffset": 0,
        "componentType": component_type,
        "count": count,
        "type": item_type,
        "normalized": normalized,
    }
    if minimum is not None:
        value["min"] = minimum
    if maximum is not None:
        value["max"] = maximum
    return value


def export_surfel_point_cloud(state_path: Path, output_prefix: Path) -> tuple[Path, Path]:
    with np.load(state_path) as state:
        object_positions = np.asarray(state["object_centers"], dtype=np.float32)
        object_normals = np.asarray(state["object_normals"], dtype=np.float32)
        object_colors = np.asarray(state["object_colors"], dtype=np.float32)
        object_confidence = np.asarray(state["object_opacities"], dtype=np.float32)
        background_positions = np.asarray(state["background_centers"], dtype=np.float32)
        background_normals = np.asarray(state["background_normals"], dtype=np.float32)
        background_colors = np.asarray(state["background_colors"], dtype=np.float32)
        background_confidence = np.asarray(
            state["background_opacities"], dtype=np.float32)
    positions = np.concatenate([object_positions, background_positions]).astype(np.float32)
    normals = np.concatenate([object_normals, background_normals]).astype(np.float32)
    colors = np.concatenate([object_colors, background_colors]).astype(np.float32)
    confidence = np.concatenate([object_confidence, background_confidence]).astype(np.float32)
    labels = np.concatenate([
        np.zeros(len(object_positions), dtype=np.uint8),
        np.ones(len(background_positions), dtype=np.uint8),
    ])
    ply_path = output_prefix.with_suffix(".ply")
    glb_path = output_prefix.with_suffix(".glb")
    ply_path.parent.mkdir(parents=True, exist_ok=True)
    with ply_path.open("w", encoding="ascii") as handle:
        handle.write("ply\nformat ascii 1.0\n")
        handle.write(f"element vertex {len(positions)}\n")
        handle.write("property float x\nproperty float y\nproperty float z\n")
        handle.write("property float nx\nproperty float ny\nproperty float nz\n")
        handle.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        handle.write("property float confidence\nproperty uchar provenance_label\n")
        handle.write("end_header\n")
        for point, normal, color, value, label in zip(
                positions, normals, np.clip(colors * 255, 0, 255).astype(np.uint8),
                confidence, labels):
            handle.write(
                f"{point[0]} {point[1]} {point[2]} "
                f"{normal[0]} {normal[1]} {normal[2]} "
                f"{color[0]} {color[1]} {color[2]} {value} {label}\n")
    binary = bytearray()
    view_offsets = []
    for array in (positions, normals,
                  np.clip(colors * 255, 0, 255).astype(np.uint8),
                  confidence.astype(np.float32), labels.astype(np.uint8)):
        while len(binary) % 4:
            binary.append(0)
        view_offsets.append((len(binary), int(array.size) * array.dtype.itemsize))
        binary.extend(array.tobytes())
    gltf = {
        "asset": {
            "version": "2.0",
            "generator": "ComfyUI OpenCamera3D observed surfel exporter",
        },
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "weakly observed surfel support"}],
        "meshes": [{"primitives": [{
            "mode": 0,
            "attributes": {
                "POSITION": 0,
                "NORMAL": 1,
                "COLOR_0": 2,
                "_CONFIDENCE": 3,
                "_PROVENANCE_LABEL": 4,
            },
            "extras": {
                "generated_layer": False,
                "object_label": "weakly_observed",
                "background_label": "scene_background",
                "provenance_labels": {
                    "0": "weakly_observed_object",
                    "1": "observed_scene_background",
                },
                "confidence_semantic": "per-point opacity/alpha confidence in [0,1]",
                "confidence_range": [float(confidence.min()), float(confidence.max())],
            },
        }]}],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": offset, "byteLength": length,
             "target": 34962}
            for offset, length in view_offsets
        ],
        "accessors": [
            _accessor(0, 5126, "VEC3", len(positions),
                      np.min(positions, axis=0).tolist(),
                      np.max(positions, axis=0).tolist()),
            _accessor(1, 5126, "VEC3", len(normals)),
            _accessor(2, 5121, "VEC3", len(colors), normalized=True),
            _accessor(3, 5126, "SCALAR", len(confidence),
                      [float(confidence.min())], [float(confidence.max())]),
            _accessor(4, 5121, "SCALAR", len(labels), [0], [1]),
        ],
    }
    json_binary = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_padding = (-len(json_binary)) % 4
    json_binary += b" " * json_padding
    bin_padding = (-len(binary)) % 4
    binary.extend(b"\0" * bin_padding)
    total = 12 + 8 + len(json_binary) + 8 + len(binary)
    with glb_path.open("wb") as handle:
        handle.write(struct.pack("<4sII", b"glTF", 2, total))
        handle.write(struct.pack("<I4s", len(json_binary), b"JSON"))
        handle.write(json_binary)
        handle.write(struct.pack("<I4s", len(binary), b"BIN\0"))
        handle.write(binary)
    return ply_path, glb_path
