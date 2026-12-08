"""ComfyUI nodes for local capture routing and dense reconstruction."""

from __future__ import annotations

import json
import os
import pickle
import shutil
import struct
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

try:
    from comfy_execution.graph_utils import ExecutionBlocker
except ModuleNotFoundError:
    class ExecutionBlocker:
        """Standalone-test stand-in; ComfyUI supplies its engine class at runtime."""

        def __init__(self, message):
            self.message = message

_PKG_DIR = Path(__file__).resolve().parent
if str(_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_PKG_DIR))


def _config():
    from opencamera_config import load_config
    return load_config()


from classify_capture_regime import extract_features, featurize_dataset, predict_features, synthetic_rows, train_bundle
from dense_2dgs import (
    build_2dgs_commands,
    build_da3_colmap_command,
    prepare_2dgs_dataset,
    run_2dgs_training_and_mesh,
    write_dense_solver_manifest,
)
from extract_orbit_keyframes import (
    align_sensor_samples,
    estimate_gravity_tilt_deg,
    estimate_turntable_visual_yaw,
    handheld_orientation,
    score_handheld_frames,
    select_handheld_four,
    resolve_capture,
    select_four_keyframes,
    frame_quality_score,
)
from per_capture_surfel_backend import (
    PurePyTorchSurfels,
    export_surfel_point_cloud,
    render_surfel_scene,
)


def _tensor_from_bgr(frames: list[np.ndarray]) -> torch.Tensor:
    if not frames:
        raise RuntimeError("Refusing to return an empty successful image batch")
    rgb = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 for frame in frames]
    shapes = {item.shape for item in rgb}
    if len(shapes) != 1:
        raise ValueError(f"Selected frames have inconsistent dimensions: {sorted(shapes)}")
    return torch.from_numpy(np.stack(rgb))


def _empty_image_batch() -> torch.Tensor:
    return torch.empty((0, 1, 1, 3), dtype=torch.float32)


def _write_manifest(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return str(path)


def build_da3_command(
    executable: str,
    input_dir: Path,
    export_dir: Path,
    model_dir: str,
    process_res: int,
    num_max_points: int,
) -> list[str]:
    if process_res < 336 or process_res > 1024:
        raise ValueError(f"DA3 process_res must be 336..1024, received {process_res}")
    if num_max_points < 50_000 or num_max_points > 1_000_000:
        raise ValueError(f"DA3 num_max_points must be 50000..1000000, received {num_max_points}")
    if not model_dir.strip():
        raise ValueError("DA3 model_dir must not be blank")
    return [
        executable,
        "auto",
        str(input_dir),
        "--model-dir",
        model_dir,
        "--export-format",
        "glb",
        "--export-dir",
        str(export_dir),
        "--device",
        "cuda",
        "--process-res",
        str(process_res),
        "--num-max-points",
        str(num_max_points),
        "--no-show-cameras",
        "--auto-cleanup",
    ]


def _heuristic_route(features: dict[str, float]) -> dict[str, Any]:
    if features["net_yaw_deg"] < 25.0 and features["peak_gyro_deg"] < 25.0:
        regime = "turntable"
    elif features["net_yaw_deg"] < 240.0 or features["loop_closure_matches"] < 12:
        regime = "interior_sweep"
    elif features["tilt_p95_deg"] > 22.0 or features["duration_sec"] > 20.0:
        regime = "exterior_walk"
    else:
        regime = "orbit"
    return {
        "predicted_regime": regime,
        "snapped_cluster": None,
        "cluster_distance": None,
        "ood_threshold": None,
        "ood_warning": False,
        "confidence": None,
        "probabilities": {},
        "classifier": "heuristic",
    }


def _route_with_fallback(
    diagnosis: dict[str, Any],
    features: dict[str, float],
    capture: Any,
    frame_count: int,
) -> tuple[bool, str, list[str], dict[str, Any]]:
    """Apply explicit, conservative route coverage and uncertainty policy."""
    warnings: list[str] = []
    predicted = str(diagnosis["predicted_regime"])
    confidence = diagnosis.get("confidence")
    confidence_value = float(confidence) if confidence is not None else None
    ood = bool(diagnosis.get("ood_warning"))
    coverage = {
        "frame_count": int(frame_count),
        "physical_duration_sec": float(capture.duration_sec),
        "timestamp_basis": capture.timestamp_basis,
        "imu_available": bool(capture.imu_available),
        "minimum_dense_frames": 8,
        "minimum_timed_dense_duration_sec": 2.0,
    }

    if not capture.imu_available:
        if frame_count < 8:
            raise RuntimeError(
                f"RGB-only capture has {frame_count} frames; dense fallback requires at least 8. "
                "No IMU or capture metadata will be fabricated."
            )
        warnings.append(
            "No synchronized IMU was supplied; automatically selecting the dense 2DGS route "
            "from RGB frames only. Pixel/mobile capture fidelity and classifier calibration are not claimed."
        )
        return False, "rgb_only_dense_fallback", warnings, coverage

    uncertain = ood or (
        confidence_value is not None and confidence_value < 0.55
    )
    timed_dense_supported = (
        frame_count >= 8 and float(capture.duration_sec) >= 2.0
    )
    pixal_supported = frame_count >= 4 and float(capture.duration_sec) >= 2.0

    if uncertain:
        detail = (
            "out-of-distribution cluster distance"
            if ood
            else f"classifier confidence {confidence_value:.3f} below provisional 0.55"
        )
        warnings.append(f"Routing uncertainty: {detail}.")
        if not timed_dense_supported:
            raise RuntimeError(
                f"Automatic dense fallback is not feasible: {detail}; found "
                f"{frame_count} frames over {capture.duration_sec:.3f}s "
                "(requires >=8 frames and >=2.0s)."
            )
        warnings.append(
            "Automatically overriding the predicted object route with dense 2DGS/TSDF; "
            "this fallback is visible in the manifest and must not be interpreted as calibrated class accuracy."
        )
        return False, "uncertain_dense_fallback", warnings, coverage

    if predicted in {"turntable", "orbit"}:
        if predicted == "orbit" and float(features.get("net_yaw_deg", 0.0)) < 120.0:
            if not timed_dense_supported:
                raise RuntimeError(
                    "Orbit prediction lacks coverage: integrated yaw is below 120 degrees and "
                    f"capture cannot support dense fallback ({frame_count} frames, "
                    f"{capture.duration_sec:.3f}s; requires >=8 and >=2.0s)."
                )
            warnings.append(
                "Orbit coverage is insufficient (<120 degrees); automatically selecting dense 2DGS/TSDF."
            )
            return False, "insufficient_orbit_dense_fallback", warnings, coverage
        if not pixal_supported:
            if not timed_dense_supported:
                raise RuntimeError(
                    "Capture cannot support Pixal3D or dense fallback: "
                    f"{frame_count} frames over {capture.duration_sec:.3f}s; Pixal requires "
                    ">=4 frames and >=2.0s, dense requires >=8 frames and >=2.0s."
                )
            warnings.append(
                "Object-route temporal coverage is insufficient; automatically selecting dense 2DGS/TSDF."
            )
            return False, "insufficient_object_dense_fallback", warnings, coverage
        return True, "object_route", warnings, coverage

    if not timed_dense_supported:
        raise RuntimeError(
            f"Dense route coverage is insufficient: {frame_count} frames over "
            f"{capture.duration_sec:.3f}s; requires >=8 frames and >=2.0s."
        )
    return False, "dense_route", warnings, coverage


def _route_override(override: str, diagnosis: dict[str, Any], features: dict[str, float],
                    capture: Any, frame_count: int):
    if override == "auto":
        return _route_with_fallback(diagnosis, features, capture, frame_count)
    if override not in {"pixal3d", "dense"}:
        raise ValueError(f"Unknown route_override: {override}")
    coverage = {
        "frame_count": int(frame_count), "physical_duration_sec": float(capture.duration_sec),
        "timestamp_basis": capture.timestamp_basis, "imu_available": bool(capture.imu_available),
        "minimum_dense_frames": 8, "minimum_timed_dense_duration_sec": 2.0,
    }
    if override == "pixal3d":
        if not capture.imu_available or frame_count < 4 or capture.duration_sec < 2:
            raise RuntimeError("Pixal3D override requires synchronized IMU, at least 4 frames and 2 seconds.")
    elif frame_count < 8 or (capture.imu_available and capture.duration_sec < 2):
        raise RuntimeError("Dense override requires at least 8 frames and, for timed captures, 2 seconds.")
    warnings = [f"Explicit route override '{override}' bypasses classifier routing; "
                "classification and reconstruction suitability are not guaranteed."]
    if override == "pixal3d" and features.get("net_yaw_deg", 0) < 120:
        warnings.append("Low integrated yaw: handheld angular coverage may be insufficient; "
                        "turntable visual coverage cannot be established from IMU alone.")
    return override == "pixal3d", "explicit_override", warnings, coverage


class OpenCamera3DScanRouter:
    """Route a capture and expose serializable diagnostics for the selected branch."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "capture_path": ("STRING", {"default": "input/cup", "multiline": False}),
                "model_path": ("STRING", {"default": "", "multiline": False}),
                "dense_frame_count": ("INT", {"default": 24, "min": 8, "max": 64, "step": 2}),
                "tilt_tol_deg": ("FLOAT", {"default": 15.0, "min": 5.0, "max": 45.0, "step": 1.0}),
                "sample_stride": ("INT", {"default": 2, "min": 1, "max": 8, "step": 1}),
                "manifest_path": ("STRING", {"default": "output/scan_runs/route_manifest.json"}),
            },
            "optional": {
                "route_override": (["auto", "pixal3d", "dense"], {"default": "auto"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING", "BOOLEAN", "BOOLEAN", "STRING", "STRING")
    RETURN_NAMES = (
        "keyframes_4view",
        "keyframes_dense",
        "predicted_regime",
        "is_pixal3d_route",
        "is_dense_route",
        "route_diagnostics",
        "run_manifest_path",
    )
    FUNCTION = "route_and_extract"
    CATEGORY = "3D/OpenCameraScan"

    def route_and_extract(
        self,
        capture_path: str,
        model_path: str,
        dense_frame_count: int,
        tilt_tol_deg: float,
        sample_stride: int,
        manifest_path: str,
        route_override: str = "auto",
    ):
        capture = resolve_capture(Path(capture_path))
        features = (
            extract_features(
                capture.package_root
                if capture.media_kind == "image_sequence"
                else capture.media_path
            )
            if capture.imu_available
            else {}
        )
        diagnosis: dict[str, Any]
        warnings: list[str] = list(capture.warnings)
        if not capture.imu_available:
            diagnosis = {
                "predicted_regime": None,
                "classification_status": "not_classified",
                "snapped_cluster": None,
                "cluster_distance": None,
                "ood_threshold": None,
                "ood_warning": False,
                "confidence": None,
                "probabilities": {},
                "classifier": "rgb_only_fallback",
                "model_path": None,
            }
            if model_path.strip():
                warnings.append(
                    "Classifier model ignored because this RGB-only capture has no synchronized IMU features."
                )
        elif model_path.strip():
            model = Path(model_path).expanduser()
            if not model.is_file():
                raise FileNotFoundError(
                    f"Classifier model was requested but does not exist: {model}; leave model_path blank for heuristic routing"
                )
            with model.open("rb") as handle:
                bundle = pickle.load(handle)
            if not isinstance(bundle, dict) or "model" not in bundle:
                raise ValueError(f"Classifier file has no model bundle: {model}")
            diagnosis, imputed = predict_features(bundle, features)
            diagnosis.update(
                {
                    "classifier": "clustersnap",
                    "model_path": str(model.resolve()),
                    "imputed_features": imputed,
                    "training_metadata": bundle.get("training_metadata", {}),
                }
            )
        else:
            diagnosis = _heuristic_route(features)
            diagnosis["model_path"] = None

        regime = diagnosis.get("predicted_regime")
        if regime is not None and regime not in {
            "turntable",
            "orbit",
            "interior_sweep",
            "exterior_walk",
        }:
            raise ValueError(f"Classifier produced unsupported regime: {regime}")
        reader = capture.open_reader()
        try:
            frame_count = min(reader.frame_count, len(capture.frame_t_ns))
            if frame_count < 1:
                raise RuntimeError("Resolved capture has no frames with aligned timestamps")
            is_pixal3d, route_reason, route_warnings, coverage = _route_override(
                route_override, diagnosis, features, capture, frame_count
            )
            warnings.extend(route_warnings)
            frame_ts = capture.frame_t_ns[:frame_count]
            if capture.imu_available:
                tilt, shake = estimate_gravity_tilt_deg(capture.accel_xyz)
                frame_accel = align_sensor_samples(
                    frame_ts, capture.accel_t_ns, capture.accel_xyz
                )
                frame_gyro = align_sensor_samples(
                    frame_ts, capture.gyro_t_ns, capture.gyro_xyz
                )
                frame_tilt = align_sensor_samples(
                    frame_ts, capture.accel_t_ns, tilt[:, None].repeat(3, axis=1)
                )[:, 0]
                frame_shake = align_sensor_samples(
                    frame_ts, capture.accel_t_ns, shake[:, None].repeat(3, axis=1)
                )[:, 0]
            else:
                tilt = shake = np.empty(0, dtype=np.float64)
                frame_accel = frame_gyro = np.empty((frame_count, 3), dtype=np.float64)
                frame_tilt = frame_shake = np.zeros(frame_count, dtype=np.float64)

            selected_indices: list[int]
            selected_frames: list[np.ndarray]
            selection_details: dict[str, Any] = {}
            if is_pixal3d:
                yaw, elevation = handheld_orientation(capture, frame_ts)
                use_turntable = regime == "turntable" and np.ptp(yaw) < 45.0
                if regime == "turntable" and not use_turntable:
                    warnings.append("Turntable prediction conflicts with substantial gravity-axis "
                                    "gyro rotation; using handheld orientation.")
                if use_turntable:
                    yaw, sharpness, center, scored = estimate_turntable_visual_yaw(
                        reader, frame_count, sample_stride
                    )
                    selected_indices, score = select_four_keyframes(
                        reader, yaw, sharpness, center, scored, frame_shake,
                    )
                else:
                    coverage["handheld_yaw_span_deg"] = round(float(np.ptp(yaw)), 2)
                    sharpness, scored, hand = score_handheld_frames(
                        reader, frame_count, sample_stride, frame_ts
                    )
                    selected_indices, selection_details = select_handheld_four(
                        yaw, elevation, sharpness, np.linalg.norm(frame_gyro, axis=1), scored, hand,
                        tilt_tol_deg,
                    )
                    coverage["selected_cyclic_spacing_deg"] = selection_details["spacing_deg_cyclic"]
                    selection_details["hand_flagged_count"] = int(np.sum(hand))
                    selection_details["tilt_tolerance_deg"] = float(tilt_tol_deg)
                    selection_details["tilt_tolerance_met"] = bool(
                        np.ptp(elevation[selected_indices]) <= tilt_tol_deg
                    )
                    if not selection_details["spacing_90_plus_minus_20_met"]:
                        warnings.append("Handheld candidate search did not find cyclic 90±20 degree spacing.")
                    if not selection_details["tilt_tolerance_met"]:
                        warnings.append("Selected phone elevations exceed the requested tilt tolerance.")
                    if selection_details["quality_thresholds_relaxed"]:
                        warnings.append("Handheld sharpness/gyro thresholds were relaxed due to insufficient candidates.")
                    score = 0.0
                selected_frames = [reader.read(index) for index in selected_indices]
                keyframe_batch = _tensor_from_bgr(selected_frames)
                dense_batch = _empty_image_batch()
                selection_score = score
            else:
                selected_indices = []
                selected_frames = []
                selection_score = 0.0
                bins = np.array_split(np.arange(frame_count), min(dense_frame_count, frame_count))
                for frame_bin in bins:
                    best_index, best_score = None, -np.inf
                    for index in frame_bin[:: max(1, sample_stride)]:
                        frame = reader.read(int(index))
                        sharpness, _ = frame_quality_score(frame)
                        candidate_score = sharpness / (1.0 + frame_shake[int(index)])
                        if candidate_score > best_score:
                            best_index, best_score = int(index), float(candidate_score)
                    if best_index is None:
                        raise RuntimeError("Dense branch found no decodable frame in a temporal bin")
                    selected_indices.append(best_index)
                    selected_frames.append(reader.read(best_index))
                    selection_score += best_score
                if not selected_frames:
                    raise RuntimeError("Dense branch selected no frames")
                keyframe_batch = _empty_image_batch()
                dense_batch = _tensor_from_bgr(selected_frames)
        finally:
            reader.close()

        diagnostics = {
            **diagnosis,
            "features": features,
            "route_decision": {
                "predicted_regime": regime,
                "selected_route": (
                    "pixal3d_4view"
                    if is_pixal3d
                    else "depth_anything_3_dense_mesh"
                ),
                "selected_regime": (
                    ("turntable" if use_turntable else "handheld_orbit")
                    if is_pixal3d else "interior_sweep"
                ),
                "reason": route_reason,
                "route_override": route_override,
                "automatic_fallback": "fallback" in route_reason,
                "warnings": warnings,
                "coverage": coverage,
            },
            "capture": {
                "input": str(Path(capture_path).expanduser().resolve()),
                "source_type": capture.source_type,
                "media_kind": capture.media_kind,
                "frame_count": frame_count,
                "duration_sec": capture.duration_sec,
                "frame_timestamps_ns": [int(value) for value in frame_ts],
                "timestamp_basis": capture.timestamp_basis,
                "imu_available": bool(capture.imu_available),
            },
            "selection": {
                **selection_details,
                "frame_indices": selected_indices,
                "frame_timestamps_ns": [int(frame_ts[index]) for index in selected_indices],
                "score": round(float(selection_score), 6),
                "route": "pixal3d_4view" if is_pixal3d else "depth_anything_3_dense_mesh",
            },
            "imu_alignment": {
                "strategy": (
                    "linear_interpolation_with_edge_clipping"
                    if capture.imu_available
                    else "not_available"
                ),
                "frame_timestamps_ns": [int(value) for value in frame_ts],
                "available": bool(capture.imu_available),
                "gyroscope_xyz": frame_gyro.tolist()
                if capture.imu_available
                else [],
                "accelerometer_xyz": frame_accel.tolist()
                if capture.imu_available
                else [],
            },
        }
        for warning in warnings:
            print(f"OpenCamera 3D route warning: {warning}")
        manifest = {
            "schema_version": 1,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "capture": diagnostics["capture"],
            "route": diagnostics,
            "final_output": (
                "mesh/pixal3d_scan.glb"
                if is_pixal3d
                else "output/scan_runs/dense/dense_mesh.ply"
            ),
        }
        written_manifest = _write_manifest(Path(manifest_path), manifest)
        return (
            keyframe_batch,
            dense_batch,
            regime or "not_classified",
            is_pixal3d,
            not is_pixal3d,
            json.dumps(diagnostics, indent=2, sort_keys=True),
            written_manifest,
        )


class GateImageBatch:
    """ComfyUI lazy gate. Disabled branches do not request or decode upstream images."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "enable": ("BOOLEAN", {"default": True}),
                "images": ("IMAGE", {"lazy": True}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "gate"
    CATEGORY = "3D/OpenCameraScan"

    def check_lazy_status(self, enable, images=None):
        return ["images"] if enable and images is None else []

    def gate(self, enable, images=None):
        if not enable:
            return (ExecutionBlocker(None),)
        if images is None or not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[0] == 0:
            raise RuntimeError("Enabled image gate received no frames")
        return (images,)


class LazyBranchGate:
    """Block an inactive branch before model loaders are evaluated."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "enable": ("BOOLEAN", {"default": True}),
                "value": ("*", {"lazy": True}),
            }
        }

    RETURN_TYPES = ("*",)
    FUNCTION = "gate"
    CATEGORY = "3D/OpenCameraScan"

    def check_lazy_status(self, enable, value=None):
        return ["value"] if enable and value is None else []

    def gate(self, enable, value=None):
        if not enable:
            return (ExecutionBlocker(None),)
        if value is None:
            raise RuntimeError("Enabled lazy gate received no value")
        return (value,)


def _extract_glb_vertices(path: Path) -> tuple[np.ndarray, bool]:
    data = path.read_bytes()
    if len(data) < 20 or data[:4] != b"glTF":
        raise ValueError(f"DA3 output is not a binary glTF file: {path}")
    version, total_length = struct.unpack_from("<II", data, 4)
    if version != 2 or total_length > len(data):
        raise ValueError(f"Invalid GLB header in {path}")
    offset, json_data, binary = 12, None, b""
    while offset + 8 <= len(data):
        length, kind = struct.unpack_from("<II", data, offset)
        chunk = data[offset + 8 : offset + 8 + length]
        offset += 8 + length
        if kind == 0x4E4F534A:
            json_data = json.loads(chunk.rstrip(b" \0").decode("utf-8"))
        elif kind == 0x004E4942:
            binary = chunk
    if json_data is None:
        raise ValueError(f"GLB has no JSON chunk: {path}")
    triangle_mesh = False
    points: list[np.ndarray] = []
    accessors = json_data.get("accessors", [])
    views = json_data.get("bufferViews", [])
    component_sizes = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
    component_codes = {5126: "f"}
    type_widths = {"VEC2": 2, "VEC3": 3, "VEC4": 4, "SCALAR": 1}
    for mesh in json_data.get("meshes", []):
        for primitive in mesh.get("primitives", []):
            position_index = primitive.get("attributes", {}).get("POSITION")
            indices_index = primitive.get("indices")
            if (
                primitive.get("mode", 4) == 4
                and indices_index is not None
                and isinstance(indices_index, int)
                and indices_index < len(accessors)
                and position_index is not None
                and position_index < len(accessors)
                and accessors[position_index].get("count", 0) >= 3
                and accessors[indices_index].get("count", 0) >= 3
            ):
                triangle_mesh = True
            if position_index is None or position_index >= len(accessors):
                continue
            accessor = accessors[position_index]
            if accessor.get("componentType") != 5126 or accessor.get("type") != "VEC3":
                continue
            view = views[accessor["bufferView"]]
            start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
            count, item_width = accessor["count"], type_widths["VEC3"] * component_sizes[5126]
            stride = view.get("byteStride", item_width)
            decoded = np.asarray(
                [
                    struct.unpack_from("<3f", binary, start + row * stride)
                    for row in range(count)
                ],
                dtype=np.float64,
            )
            points.append(decoded)
    if not points and not triangle_mesh:
        raise ValueError(f"DA3 GLB has neither triangle geometry nor readable POSITION point clouds: {path}")
    return (np.concatenate(points, axis=0) if points else np.empty((0, 3))), triangle_mesh


def _ensure_mesh_from_da3_glb(
    source: Path,
    output: Path,
    postprocess_python: Path | None = None,
) -> Path:
    points, has_triangles = _extract_glb_vertices(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    if has_triangles:
        shutil.copy2(source, output.with_suffix(".glb"))
        return output.with_suffix(".glb")
    if len(points) < 100:
        raise RuntimeError(f"DA3 point cloud is too small to mesh: {len(points)} points")
    if postprocess_python is None or not postprocess_python.is_file():
        raise RuntimeError(
            "DA3 exported point geometry, but the isolated runtime Python was not found. "
            "Set da3_executable to <isolated-venv>\\Scripts\\da3.exe."
        )
    points_path = output.with_suffix(".points.npy")
    np.save(points_path, points, allow_pickle=False)
    script = _PKG_DIR / "mesh_point_cloud.py"
    completed = subprocess.run(
        [str(postprocess_python), str(script), str(points_path), str(output)],
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
    )
    points_path.unlink(missing_ok=True)
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()[-4000:]
        raise RuntimeError(f"Open3D meshing failed with exit code {completed.returncode}: {detail}")
    output = output.with_suffix(".ply")
    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError(f"Open3D meshing completed without a non-empty mesh: {output}")
    return output


class DenseReconstructionAdapter:
    """Lazy, serialized DA3-Small inference with a verified triangle-mesh artifact."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "enable": ("BOOLEAN", {"default": False}),
                "images": ("IMAGE", {"lazy": True}),
                "da3_executable": ("STRING", {"default": "da3"}),
                "model_dir": ("STRING", {"default": "depth-anything/DA3-SMALL"}),
                "output_dir": ("STRING", {"default": "output/scan_runs/dense"}),
                "solver_mode": (["2dgs_tsdf", "da3_poisson_fallback"],),
                "wsl_2dgs_runtime": ("STRING", {"default": ""}),
                "process_res": ("INT", {"default": 504, "min": 336, "max": 1024, "step": 56}),
                "num_max_points": ("INT", {"default": 300000, "min": 50000, "max": 1000000, "step": 50000}),
                "iterations": ("INT", {"default": 10000, "min": 1000, "max": 30000, "step": 1000}),
                "resolution_divisor": ("INT", {"default": 4, "min": 1, "max": 8, "step": 1}),
                "mesh_resolution": ("INT", {"default": 512, "min": 512, "max": 1536, "step": 512}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("mesh_path", "run_manifest_path")
    FUNCTION = "reconstruct"
    OUTPUT_NODE = True
    CATEGORY = "3D/OpenCameraScan"

    def check_lazy_status(self, enable, images=None, **_kwargs):
        return ["images"] if enable and images is None else []

    def reconstruct(
        self,
        enable: bool,
        images: torch.Tensor | None,
        da3_executable: str,
        model_dir: str,
        output_dir: str,
        solver_mode: str,
        wsl_2dgs_runtime: str,
        process_res: int,
        num_max_points: int,
        iterations: int,
        resolution_divisor: int,
        mesh_resolution: int,
    ):
        if not enable:
            return ("", "")
        if images is None or images.ndim != 4 or images.shape[0] == 0:
            raise RuntimeError("Dense reconstruction requires a non-empty image batch")
        if not str(da3_executable).strip():
            da3_executable = str(_config().executable("da3", "da3"))
        if not str(model_dir).strip():
            model_dir = str(_config().model("da3_small"))
        executable = shutil.which(da3_executable)
        if executable is None and Path(da3_executable).is_file():
            executable = str(Path(da3_executable).resolve())
        if executable is None:
            raise FileNotFoundError(
                f"Depth Anything 3 CLI not found: {da3_executable}. Leave da3_executable empty to use python.da3 from "
                "opencamera3d.local.json, or see docs/INSTALL.md."
            )
        run_dir = Path(output_dir).expanduser()
        input_dir = run_dir / "frames"
        export_dir = run_dir / "da3"
        input_dir.mkdir(parents=True, exist_ok=True)
        for stale in input_dir.iterdir():
            if stale.is_file():
                stale.unlink()
        export_dir.mkdir(parents=True, exist_ok=True)
        image_count = min(int(images.shape[0]), 24)
        for index in range(image_count):
            rgb = (images[index].detach().cpu().numpy().clip(0.0, 1.0) * 255.0).astype(np.uint8)
            frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            if not cv2.imwrite(str(input_dir / f"frame_{index:03d}.png"), frame):
                raise RuntimeError(f"Failed to stage dense frame {index}")
        if solver_mode == "2dgs_tsdf":
            command = build_da3_colmap_command(
                executable, input_dir, export_dir, model_dir, process_res, num_max_points
            )
        elif solver_mode == "da3_poisson_fallback":
            command = build_da3_command(
                executable, input_dir, export_dir, model_dir, process_res, num_max_points
            )
        else:
            raise ValueError(f"Unknown dense solver mode: {solver_mode}")
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=3600,
                check=False,
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("DA3 dense reconstruction exceeded one hour and was terminated") from exc
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()[-4000:]
            raise RuntimeError(f"DA3 failed with exit code {completed.returncode}: {detail}")
        solver_detail: dict[str, Any]
        if solver_mode == "2dgs_tsdf":
            dataset_dir = run_dir / "2dgs_dataset"
            dataset_info = prepare_2dgs_dataset(export_dir, input_dir, dataset_dir)
            runtime_root = (Path(wsl_2dgs_runtime).expanduser() if wsl_2dgs_runtime.strip()
                            else _config().model("twodgs_runtime", must_exist=False))
            repository = runtime_root / "2d-gaussian-splatting"
            runtime_manifest = runtime_root / "installation.json"
            if not runtime_manifest.is_file():
                raise FileNotFoundError(
                    f"2DGS runtime is not installed: missing {runtime_manifest}. "
                    "Run scripts/setup_2dgs_wsl.ps1 -Apply after reviewing its default preview."
                )
            model_output = run_dir / "2dgs_model"
            train_command, render_command = build_2dgs_commands(
                runtime_root,
                repository,
                dataset_dir,
                model_output,
                iterations,
                resolution_divisor,
                mesh_resolution,
                True,
            )
            mesh_path, two_dgs_detail = run_2dgs_training_and_mesh(
                train_command, render_command, model_output
            )
            solver_detail = {
                "backend": "DA3 pose/depth -> COLMAP -> official 2DGS -> TSDF mesh",
                "dataset": dataset_info,
                **two_dgs_detail,
                "iterations": iterations,
                "resolution_divisor": resolution_divisor,
                "mesh_resolution": mesh_resolution,
            }
        else:
            glb_candidates = sorted(
                export_dir.rglob("scene.glb"),
                key=lambda path: path.stat().st_mtime,
                reverse=True,
            )
            if not glb_candidates:
                glb_candidates = sorted(
                    export_dir.rglob("*.glb"),
                    key=lambda path: path.stat().st_mtime,
                    reverse=True,
                )
            if not glb_candidates:
                raise RuntimeError(
                    f"DA3 completed without a GLB geometry export under {export_dir}"
                )
            runtime_python = Path(executable).with_name("python.exe")
            mesh_path = _ensure_mesh_from_da3_glb(
                glb_candidates[0], run_dir / "dense_mesh.glb", runtime_python
            )
            solver_detail = {
                "backend": "DA3 GLB -> verified triangles or local Open3D Poisson fallback",
                "da3_geometry": str(glb_candidates[0]),
            }
        manifest_path = write_dense_solver_manifest(
            Path(str(run_dir / "dense_manifest.json")),
            {
                "schema_version": 2,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "solver_mode": solver_mode,
                "model": model_dir,
                "frame_count": image_count,
                "process_res": process_res,
                "num_max_points": num_max_points,
                "da3_command": command,
                "final_mesh": str(mesh_path),
                "verified_triangle_geometry": mesh_path.suffix.lower()
                in {".glb", ".ply"},
                **solver_detail,
            },
        )
        return (str(mesh_path), manifest_path)


def _mesh_topology_report(mesh: Any) -> dict[str, int]:
    vertices = mesh.vertices
    faces = mesh.faces
    is_list = isinstance(vertices, list)
    if not is_list and vertices.ndim == 2:
        batches = [(vertices, faces)]
    elif not is_list:
        vertex_counts = getattr(mesh, "vertex_counts", None)
        face_counts = getattr(mesh, "face_counts", None)
        batches = [
            (
                vertices[index]
                if vertex_counts is None
                else vertices[index, : vertex_counts[index]],
                faces[index]
                if face_counts is None
                else faces[index, : face_counts[index]],
            )
            for index in range(len(vertices))
        ]
    else:
        batches = list(zip(vertices, faces))

    report = {
        "batches": len(batches),
        "vertices": 0,
        "faces": 0,
        "degenerate_faces": 0,
        "boundary_edges": 0,
        "nonmanifold_edges": 0,
        "winding_mismatch_edges": 0,
    }
    for vertex_tensor, face_tensor in batches:
        vertex_array = vertex_tensor.detach().cpu().numpy()
        face_array = face_tensor.detach().cpu().numpy().astype(np.int64)
        if len(face_array) == 0:
            raise RuntimeError("Watertight validation received a mesh batch with no faces")
        extent = float(np.linalg.norm(vertex_array.max(axis=0) - vertex_array.min(axis=0)))
        tolerance = max(1e-6, extent * 1e-6)
        _, inverse = np.unique(
            np.round(vertex_array / tolerance).astype(np.int64),
            axis=0,
            return_inverse=True,
        )
        welded_faces = inverse[face_array]
        degenerate = (
            (welded_faces[:, 0] == welded_faces[:, 1])
            | (welded_faces[:, 1] == welded_faces[:, 2])
            | (welded_faces[:, 2] == welded_faces[:, 0])
        )
        welded_faces = welded_faces[~degenerate]
        if len(welded_faces) == 0:
            raise RuntimeError("Watertight validation found only degenerate faces")
        directed = np.concatenate(
            [
                welded_faces[:, [0, 1]],
                welded_faces[:, [1, 2]],
                welded_faces[:, [2, 0]],
            ]
        )
        undirected = np.sort(directed, axis=1)
        _, inverse, counts = np.unique(
            undirected, axis=0, return_inverse=True, return_counts=True
        )
        orientation = np.where(directed[:, 0] < directed[:, 1], 1, -1)
        orientation_sums = np.zeros(len(counts), dtype=np.int8)
        np.add.at(orientation_sums, inverse, orientation)
        winding_mismatch = int(
            np.sum((counts == 2) & (orientation_sums != 0))
        )
        report["vertices"] += int(len(vertex_array))
        report["faces"] += int(len(face_array))
        report["degenerate_faces"] += int(np.sum(degenerate))
        report["boundary_edges"] += int(np.sum(counts != 2))
        report["nonmanifold_edges"] += int(np.sum(counts > 2))
        report["winding_mismatch_edges"] += winding_mismatch
    return report


class ValidateWatertightMesh:
    """Fail before SaveGLB unless welded geometry is a closed, consistently wound mesh."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"mesh": ("MESH",)}}

    RETURN_TYPES = ("MESH", "STRING")
    RETURN_NAMES = ("mesh", "validation_report")
    FUNCTION = "validate"
    CATEGORY = "3D/OpenCameraScan"

    def validate(self, mesh):
        report = _mesh_topology_report(mesh)
        text = json.dumps(report, indent=2, sort_keys=True)
        if (
            report["boundary_edges"]
            or report["nonmanifold_edges"]
            or report["winding_mismatch_edges"]
            or report["degenerate_faces"]
        ):
            raise RuntimeError(
                "Mesh is not watertight; SaveGLB blocked. "
                f"Topology report: {text}"
            )
        return (mesh, text)


def build_surfel_fit_command(
    bundle_path: Path,
    mode: str,
    iterations: int,
    seed: int,
    output_dir: Path,
    max_vram_mib: int,
    executable: str = sys.executable,
) -> list[str]:
    if mode not in {"A", "B", "C"}:
        raise ValueError(f"Unknown per-capture surfel mode: {mode}")
    if iterations < 1 or iterations > 10_000:
        raise ValueError("Per-capture surfel iterations must be 1..10000")
    if max_vram_mib < 1024:
        raise ValueError("Per-capture surfel VRAM cap must be at least 1024 MiB")
    return [
        executable,
        str(_PKG_DIR / "per_capture_surfel_fit.py"),
        str(bundle_path),
        "--mode", mode,
        "--iterations", str(iterations),
        "--seed", str(seed),
        "--output-dir", str(output_dir),
        "--max-vram-mib", str(max_vram_mib),
    ]


class PerCaptureSurfelAdapter:
    """Run the isolated pure-PyTorch observed-layer fit and render one preview."""

    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "bundle_path": ("STRING", {"default": ""}),
                "fit_mode": (["A", "B", "C"], {"default": "B"}),
                "iterations": ("INT", {"default": 1000, "min": 1, "max": 10000, "step": 100}),
                "seed": ("INT", {"default": 17, "min": 0, "max": 999999}),
                "output_dir": ("STRING", {"default": "output/opencamera3d/per_capture_fit"}),
                "max_vram_mib": ("INT", {"default": 11000, "min": 1024, "max": 12200, "step": 256}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("preview", "state_path", "fit_manifest_path", "point_cloud_glb", "diagnostics")
    FUNCTION = "fit"
    CATEGORY = "3D/OpenCameraScan"

    def fit(self, bundle_path, fit_mode, iterations, seed, output_dir, max_vram_mib):
        bundle = Path(bundle_path).expanduser().resolve()
        if not bundle.is_file():
            raise FileNotFoundError(f"Per-capture fit bundle does not exist: {bundle}")
        output = Path(output_dir).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
        command = build_surfel_fit_command(
            bundle, fit_mode, iterations, seed, output, max_vram_mib)
        completed = subprocess.run(
            command, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=1800, check=False,
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip()[-6000:]
            raise RuntimeError(
                f"Per-capture surfel fit failed with exit {completed.returncode}: {detail}"
            )
        manifest_path = output / f"fit_{fit_mode.lower()}_seed{seed}.json"
        if not manifest_path.is_file():
            raise RuntimeError(f"Fit completed without manifest: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        state_path = Path(manifest["state"])
        _, point_glb = export_surfel_point_cloud(
            state_path, output / f"observed_surfel_{fit_mode.lower()}_seed{seed}")
        with np.load(state_path) as state:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            object_layer = PurePyTorchSurfels(
                torch.from_numpy(state["object_centers"]).float().to(device),
                torch.from_numpy(state["object_normals"]).float().to(device),
                torch.from_numpy(state["object_scales"]).float().to(device),
                torch.from_numpy(state["object_opacities"]).float().to(device),
                torch.from_numpy(state["object_colors"]).float().to(device),
                frozen=True,
            )
            background_layer = PurePyTorchSurfels(
                torch.from_numpy(state["background_centers"]).float().to(device),
                torch.from_numpy(state["background_normals"]).float().to(device),
                torch.from_numpy(state["background_scales"]).float().to(device),
                torch.from_numpy(state["background_opacities"]).float().to(device),
                torch.from_numpy(state["background_colors"]).float().to(device),
                frozen=True,
            )
        bundle_json = json.loads(bundle.read_text(encoding="utf-8"))
        frame = bundle_json["frames"][0]
        full_image = cv2.imread(frame["image"], cv2.IMREAD_COLOR)
        if full_image is None:
            raise RuntimeError(f"Could not read bundle preview image: {frame['image']}")
        intrinsic = np.asarray(frame["intrinsic"], dtype=np.float32).copy()
        intrinsic[0, :] *= 280.0 / full_image.shape[1]
        intrinsic[1, :] *= 504.0 / full_image.shape[0]
        rendered = render_surfel_scene(
            object_layer,
            background_layer,
            torch.tensor(frame["extrinsic"], dtype=torch.float32, device=device),
            torch.from_numpy(intrinsic).to(device),
            280,
            504,
            2,
        )
        preview = rendered["colour"].detach().float().cpu().unsqueeze(0)
        if not torch.isfinite(preview).all():
            raise RuntimeError("Per-capture preview contains non-finite values")
        diagnostics = {
            **manifest,
            "backend": "pytorch_surfel_v1",
            "generated_layer": False,
            "source_mode": "observed_original_rgb",
            "preview_size": [504, 280],
            "point_cloud_glb": str(point_glb.resolve()),
        }
        return (
            preview,
            str(state_path.resolve()),
            str(manifest_path.resolve()),
            str(point_glb.resolve()),
            json.dumps(diagnostics, indent=2, sort_keys=True),
        )


class FullSuiteOrbitScan:
    OUTPUT_NODE = True
    CATEGORY = "3D/OpenCameraScan"
    FUNCTION = "scan"
    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("evidence_json", "mesh_path", "scope", "capture_manifest")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "capture_path": ("STRING", {"default": "orbit_capture.zip"}),
            "stop_after": (["overnight", "consensus", "ingest", "fidelity"],),
            "max_vram_mib": ("INT", {"default": 11000, "min": 1024, "max": 11776}),
        }}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # The stage runner, not Comfy's widget cache, verifies input and output file hashes.
        return float("nan")

    def scan(self, capture_path, stop_after, max_vram_mib):
        from orbit_consensus import run
        from opencamera_config import load_config
        import folder_paths
        import comfy.model_management as mm
        def release():
            # Only the current Comfy engine is in scope. Subprocess model memory
            # is released on exit; request no eviction of unrelated loaded models.
            mm.free_memory(0, mm.get_torch_device())
        capture = _input_path(capture_path)
        path, report = run(capture, Path(folder_paths.get_output_directory()) / "orbit_jobs",
                           None, stop_after, max_vram_mib, release, config=load_config())
        return {"ui": {"text": [report["status"], path]},
                "result": (path, report.get("glb", ""), report["status"], report.get("capture_manifest", ""))}


def _input_path(value):
    """Absolute paths are used as given; relative paths resolve against ComfyUI's input directory."""
    path = Path(str(value)).expanduser()
    if not str(value).strip():
        raise ValueError("A capture path is required")
    if not path.is_absolute():
        import folder_paths
        path = Path(folder_paths.get_input_directory()) / path
    return path.resolve()


def _capture_manifest(value, fold, allow_all=True):
    from orbit_fidelity import fold_names
    if not str(value).strip():
        raise ValueError("capture_manifest is empty: paste the capture_manifest path returned by FullSuiteOrbitScan "
                         "(stop_after = fidelity) or one prepared with fidelity/fid_manifest.py (docs/FIDELITY.md).")
    manifest = _input_path(value)
    if not manifest.is_file():
        raise FileNotFoundError(f"Capture manifest not found: {manifest}. Connect FullSuiteOrbitScan's capture_manifest "
                                "output or prepare one with fidelity/fid_manifest.py (docs/FIDELITY.md).")
    valid = [name for name in fold_names(manifest) if allow_all or name != "ALL"]
    if fold not in valid:
        raise ValueError(f"Fold {fold!r} is not defined by {manifest.name}; choose one of {valid}")
    return manifest


def _fidelity_job(kind, manifest):
    import folder_paths
    from orbit_batch import digest
    return Path(folder_paths.get_output_directory()) / "orbit_jobs" / "fidelity" / digest(manifest)[:16] / kind


def _release_engine():
    import comfy.model_management as mm
    mm.free_memory(0, mm.get_torch_device())


class TrellisPriorObserver:
    """Generated shape prior for one capture manifest: several TRELLIS.2 view sets fused with a spread map."""
    OUTPUT_NODE = True
    CATEGORY = "3D/OpenCameraScan"
    FUNCTION = "observe"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("prior_mesh_path", "report")

    @classmethod
    def INPUT_TYPES(cls):
        from orbit_fidelity import DEFAULT_PRECISION, PRECISIONS
        return {"required": {
            "capture_manifest": ("STRING", {"default": ""}),
            "fold": ("STRING", {"default": "ALL"}),
            "views_per_set": ("INT", {"default": 4, "min": 2, "max": 8}),
            "resolution": ([1024, 1536],),
            "seeds": ("STRING", {"default": "42,43"}),
            "max_vram_mib": ("INT", {"default": 11776, "min": 1024, "max": 11776}),
        }, "optional": {
            # INT8 is the measured default; BF16 needs the separately downloaded BF16 weights (docs/INSTALL.md).
            "precision": (list(PRECISIONS), {"default": DEFAULT_PRECISION}),
        }}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def observe(self, capture_manifest, fold, views_per_set, resolution, seeds, max_vram_mib, precision=None):
        from orbit_fidelity import DEFAULT_PRECISION, stage_for
        precision = precision or DEFAULT_PRECISION
        manifest = _capture_manifest(capture_manifest, fold)
        report = {"stages": [], "trellis_precision": precision}
        stage = stage_for(_fidelity_job("prior", manifest), manifest, "prior", fold, max_vram_mib, _release_engine,
                          report, views=views_per_set, res=resolution, seeds=seeds, precision=precision)
        label = ("prior-only: generated detail, not evidence about the real object; "
                 + ("ALL = every registered frame, in-sample" if fold == "ALL" else f"train frames of fold {fold} only")
                 + f"; TRELLIS.2 {precision.upper()}")
        report["label"] = label
        text = json.dumps(report, indent=2, sort_keys=True)
        return {"ui": {"text": [label]}, "result": (str(stage / "prior.ply"), text)}


class FidelityRefine:
    """Normal- and silhouette-driven LargeSteps refinement from a prior, then a watertight GLB with provenance."""
    OUTPUT_NODE = True
    CATEGORY = "3D/OpenCameraScan"
    FUNCTION = "refine"
    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("mesh_path", "glb_path", "scope")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "capture_manifest": ("STRING", {"default": ""}),
            "prior_mesh_path": ("STRING", {"default": ""}),
            "fold": ("STRING", {"default": "ALL"}),
            "recipe": (["b3_ls_e"],),
            "max_vram_mib": ("INT", {"default": 11776, "min": 1024, "max": 11776}),
        }}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def refine(self, capture_manifest, prior_mesh_path, fold, recipe, max_vram_mib):
        from orbit_fidelity import stage_for
        manifest = _capture_manifest(capture_manifest, fold)
        prior = Path(prior_mesh_path).expanduser().resolve()
        if not prior.is_file() or not prior.with_name("prior_vertex_spread.npy").is_file():
            raise FileNotFoundError("Connect the TrellisPriorObserver output; its spread map must sit beside the prior")
        job, report = _fidelity_job("refine", manifest), {"stages": []}
        fit = stage_for(job, manifest, "refine", fold, max_vram_mib, _release_engine, report, recipe=recipe, prior=prior)
        glb = stage_for(job, manifest, "export", fold, max_vram_mib, _release_engine, report,
                        mesh=fit / "fit" / "mesh.ply", prior=prior)
        scope = ("final_descriptive_all: fitted on every registered frame; in-sample, not held-out evidence"
                 if fold == "ALL" else f"fold {fold}: training frames only")
        return {"ui": {"text": [scope]}, "result": (str(fit / "fit" / "mesh.ply"), str(glb / "fidelity.glb"), scope)}


class FidelityBenchmark:
    """Score a mesh on this capture's frozen held-out fidelity benchmark; refuses to run if the benchmark has drifted."""
    OUTPUT_NODE = True
    CATEGORY = "3D/OpenCameraScan"
    FUNCTION = "score"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("score_json_path", "summary")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "capture_manifest": ("STRING", {"default": ""}),
            "mesh_path": ("STRING", {"default": ""}),
            "fold": ("STRING", {"default": ""}),
            "stride": ("INT", {"default": 4, "min": 1, "max": 8}),
            "photo_metrics": ("BOOLEAN", {"default": False}),
            "max_vram_mib": ("INT", {"default": 11776, "min": 1024, "max": 11776}),
        }}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def score(self, capture_manifest, mesh_path, fold, stride, photo_metrics, max_vram_mib):
        from orbit_fidelity import stage_for, summarize
        manifest = _capture_manifest(capture_manifest, fold, allow_all=False)
        mesh = Path(mesh_path).expanduser().resolve()
        if not mesh.is_file():
            raise FileNotFoundError(f"Mesh not found: {mesh}")
        report = {"stages": []}
        stage = stage_for(_fidelity_job("score", manifest), manifest, "score", fold, max_vram_mib, _release_engine,
                          report, mesh=mesh, stride=stride, photo=photo_metrics, name=mesh.stem)
        text = json.dumps({"fold": fold, "stride": stride, "photo_metrics": photo_metrics,
                           "capture_manifest": str(manifest),
                           "note": "A candidate is only valid here if it was fitted without this fold's test frames",
                           "metrics": summarize(stage / "score.json", fold)}, indent=2, sort_keys=True)
        return {"ui": {"text": [text]}, "result": (str(stage / "score.json"), text)}


def _cli_json(stdout: str) -> dict:
    """The indented JSON summary dense_tsdf.py prints last on stdout."""
    text = stdout or ""
    start = 0 if text.startswith("{") else text.rfind("\n{\n") + 1
    if text.startswith("{") or start > 0:
        try:
            return json.loads(text[start:])
        except ValueError:
            pass
    return {}


def build_posed_tsdf_command(python, images_dir, known_cameras, output_dir, masks_dir="", process_res=504,
                             max_views=0, drop_failed_views=True, close="none"):
    command = [str(python), str(_PKG_DIR / "dense_tsdf.py"), "--images", str(images_dir), "--out", str(output_dir),
               "--cameras", str(known_cameras), "--process-res", str(int(process_res)), "--close", str(close)]
    if str(masks_dir).strip():
        command += ["--masks", str(masks_dir)]
    if int(max_views) > 0:
        command += ["--max-views", str(int(max_views))]
    if drop_failed_views:
        command.append("--drop-failed-views")
    return command


class PosedDepthTSDFMesh:
    """DA3-SMALL depth conditioned on known cameras -> Open3D TSDF mesh; fails closed on inconsistent views.

    The permissively licensed dense path (DA3 Apache-2.0, Open3D MIT). It needs cameras from an independent source
    (COLMAP text model or transforms.json); DA3's own camera estimates are not used. See docs/DENSE_BACKENDS.md.
    """
    OUTPUT_NODE = True
    CATEGORY = "3D/OpenCameraScan"
    FUNCTION = "reconstruct"
    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("mesh_path", "run_manifest_path", "summary")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images_dir": ("STRING", {"default": ""}),
            "known_cameras": ("STRING", {"default": ""}),
            "masks_dir": ("STRING", {"default": ""}),
            "output_dir": ("STRING", {"default": "output/scan_runs/dense_tsdf"}),
            "process_res": ("INT", {"default": 504, "min": 336, "max": 1024, "step": 56}),
            "max_views": ("INT", {"default": 0, "min": 0, "max": 1000}),
            "drop_failed_views": ("BOOLEAN", {"default": True}),
            "close": (["none", "poisson"],),
        }}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # Inputs are folders whose contents can change without a widget change.
        return float("nan")

    def reconstruct(self, images_dir, known_cameras, masks_dir, output_dir, process_res, max_views,
                    drop_failed_views, close):
        if not str(images_dir).strip() or not str(known_cameras).strip():
            raise ValueError("images_dir and known_cameras are required: this backend uses cameras from an independent "
                             "source (COLMAP text model or transforms.json), never DA3's own estimates. Without known "
                             "cameras use DenseReconstructionAdapter; see docs/DENSE_BACKENDS.md.")
        images = _input_path(images_dir)
        cameras = _input_path(known_cameras)
        masks = _input_path(masks_dir) if str(masks_dir).strip() else None
        if not images.is_dir():
            raise FileNotFoundError(f"images_dir is not a folder: {images}")
        if not cameras.exists():
            raise FileNotFoundError(f"known_cameras not found (COLMAP text model folder or transforms.json): {cameras}")
        if masks is not None and not masks.is_dir():
            raise FileNotFoundError(f"masks_dir is not a folder: {masks}")
        out = Path(output_dir).expanduser().resolve()
        command = build_posed_tsdf_command(_config().python("da3"), images, cameras, out, masks or "", process_res,
                                           max_views, drop_failed_views, close)
        try:
            _release_engine()
        except ModuleNotFoundError:
            pass
        try:
            completed = subprocess.run(command, capture_output=True, text=True, timeout=7500, check=False,
                                       cwd=str(_PKG_DIR), env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("DA3 + TSDF exceeded the GPU-lock wait plus run timeout and was terminated") from exc
        result = _cli_json(completed.stdout)
        if completed.returncode == 3:
            raise RuntimeError("DA3 + TSDF rejected the views as inconsistent; no mesh was produced (fail closed). "
                               f"Reasons: {result.get('reasons')}. Manifest: {result.get('manifest')}")
        if completed.returncode != 0 or result.get("status") != "complete":
            detail = (completed.stderr or completed.stdout or "").strip()[-4000:]
            raise RuntimeError(f"DA3 + TSDF failed with exit code {completed.returncode}: {detail}")
        mesh = Path(result["final_mesh"])
        if not mesh.is_file() or mesh.stat().st_size == 0:
            raise RuntimeError(f"DA3 + TSDF reported success without a non-empty mesh: {mesh}")
        text = json.dumps(result, indent=2, sort_keys=True)
        return {"ui": {"text": [text]}, "result": (str(mesh.resolve()), str(result["manifest"]), text)}


class TrainCaptureRegimeClassifier:
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "dataset_dir": ("STRING", {"default": "input/scan_dataset"}),
                "model_out_path": ("STRING", {"default": "models/regime_model.pkl"}),
                "training_mode": (["mixed", "real_only", "synthetic"],),
                "samples_per_class": ("INT", {"default": 40, "min": 2, "max": 500, "step": 2}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("model_path", "training_report")
    FUNCTION = "train"
    CATEGORY = "3D/OpenCameraScan"

    def train(self, dataset_dir, model_out_path, training_mode, samples_per_class):
        real_rows = []
        dataset = Path(dataset_dir).expanduser()
        if dataset.exists():
            try:
                real_rows = featurize_dataset(dataset)
            except RuntimeError:
                if training_mode == "real_only":
                    raise
        elif training_mode == "real_only":
            raise FileNotFoundError(f"Real-only training dataset not found: {dataset}")
        rows = real_rows if training_mode == "real_only" else list(synthetic_rows(samples_per_class))
        if training_mode == "mixed":
            rows.extend(real_rows)
        bundle = train_bundle(rows, training_mode)
        output = Path(model_out_path).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("wb") as handle:
            pickle.dump(bundle, handle)
        report = json.dumps(bundle["training_metadata"], indent=2, sort_keys=True)
        return {"ui": {"text": [report]}, "result": (str(output.resolve()), report)}


NODE_CLASS_MAPPINGS = {
    "FullSuiteOrbitScan": FullSuiteOrbitScan,
    "TrellisPriorObserver": TrellisPriorObserver,
    "FidelityRefine": FidelityRefine,
    "FidelityBenchmark": FidelityBenchmark,
    "OpenCamera3DScanRouter": OpenCamera3DScanRouter,
    "GateImageBatch": GateImageBatch,
    "LazyBranchGate": LazyBranchGate,
    "DenseReconstructionAdapter": DenseReconstructionAdapter,
    "PosedDepthTSDFMesh": PosedDepthTSDFMesh,
    "ValidateWatertightMesh": ValidateWatertightMesh,
    "PerCaptureSurfelAdapter": PerCaptureSurfelAdapter,
    "TrainCaptureRegimeClassifier": TrainCaptureRegimeClassifier,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FullSuiteOrbitScan": "Full-suite scan (overnight)",
    "TrellisPriorObserver": "TRELLIS.2 prior observer (capture manifest)",
    "FidelityRefine": "Fidelity refinement + provenance GLB",
    "FidelityBenchmark": "Frozen held-out fidelity benchmark",
    "OpenCamera3DScanRouter": "OpenCamera 3D Scan Router",
    "GateImageBatch": "Gate Image Batch (Lazy)",
    "LazyBranchGate": "Gate Branch Before Model Load",
    "DenseReconstructionAdapter": "Depth Anything 3 Dense Mesh (Lazy)",
    "PosedDepthTSDFMesh": "DA3 + TSDF Mesh from Known Cameras (permissive)",
    "ValidateWatertightMesh": "Validate Watertight Mesh (Fail Closed)",
    "PerCaptureSurfelAdapter": "Per-Capture Surfel Fit and Preview",
    "TrainCaptureRegimeClassifier": "Train Capture Regime Classifier",
}
