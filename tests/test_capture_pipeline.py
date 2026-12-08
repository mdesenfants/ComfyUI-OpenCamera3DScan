from __future__ import annotations

import csv
import json
import pickle
import struct
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import torch

NODE_DIR = Path(__file__).resolve().parents[1]
WORKSPACE = NODE_DIR
if str(NODE_DIR) not in sys.path:
    sys.path.insert(0, str(NODE_DIR))

from classify_capture_regime import (  # noqa: E402
    FEATURE_NAMES,
    ClusterSnapClassifier,
    predict_features,
    synthetic_rows,
    train_bundle,
)
from extract_orbit_keyframes import (  # noqa: E402
    align_sensor_samples,
    handheld_orientation,
    parse_image_timestamp_ns,
    resolve_capture,
    score_handheld_frames,
    select_handheld_four,
)
from per_capture_surfel_backend import (  # noqa: E402
    PurePyTorchSurfels,
    SurfelBackendConfig,
    render_surfel_scene,
    export_surfel_point_cloud,
)
from opencamera_3d_scan_node import (  # noqa: E402
    DenseReconstructionAdapter,
    ExecutionBlocker,
    GateImageBatch,
    OpenCamera3DScanRouter,
    _extract_glb_vertices,
    _ensure_mesh_from_da3_glb,
    _mesh_topology_report,
    build_da3_command,
    _route_with_fallback,
    _route_override,
    PerCaptureSurfelAdapter,
    PosedDepthTSDFMesh,
    build_surfel_fit_command,
)
from dense_2dgs import (  # noqa: E402
    build_2dgs_commands,
    build_da3_colmap_command,
    prepare_2dgs_dataset,
    windows_to_wsl,
)


def write_imu(path: Path, prefix: int, values: tuple[float, float, float]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time", "x", "y", "z"])
        for index in range(400):
            writer.writerow([prefix + index * 10_000_000, *values])


def create_sensor_logger_folder(root: Path) -> Path:
    camera = root / "Camera"
    camera.mkdir(parents=True, exist_ok=True)
    start_ms = 1_700_000_000_000
    for index in reversed(range(4)):
        frame = np.full((72, 96, 3), (20 + index * 20, 40, 60), dtype=np.uint8)
        if cv2.imwrite(str(camera / f"{start_ms + index * 1000}.jpg"), frame) is False:
            raise AssertionError("OpenCV failed to create fixture image")
    write_imu(root / "Gyroscope.csv", start_ms * 1_000_000, (0.0, 0.0, 0.0))
    write_imu(root / "Accelerometer.csv", start_ms * 1_000_000, (0.0, 0.0, 9.81))
    (root / "Metadata.csv").write_text("version,device name\n3,test\n", encoding="utf-8")
    return root


def create_glb(path: Path, indexed: bool) -> Path:
    points = np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype="<f4").tobytes()
    indices = np.asarray([0, 1, 2], dtype="<u2").tobytes()
    if len(points) % 4:
        points += b"\0" * (4 - len(points) % 4)
    binary = points + (indices if indexed else b"")
    document = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
        ],
        "meshes": [
            {
                "primitives": [
                    {
                        "attributes": {"POSITION": 0},
                        "mode": 4,
                    }
                ]
            }
        ],
    }
    if indexed:
        document["bufferViews"].append({"buffer": 0, "byteOffset": 36, "byteLength": 6})
        document["accessors"].append(
            {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"}
        )
        document["meshes"][0]["primitives"][0]["indices"] = 1
    encoded = json.dumps(document, separators=(",", ":")).encode("utf-8")
    encoded += b" " * ((-len(encoded)) % 4)
    binary += b"\0" * ((-len(binary)) % 4)
    payload = (
        struct.pack("<II", len(encoded), 0x4E4F534A)
        + encoded
        + struct.pack("<II", len(binary), 0x004E4942)
        + binary
    )
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(payload)) + payload)
    return path


class CaptureResolutionTests(unittest.TestCase):
    def test_opencamera_video_only_manifest_resolves_without_fabricated_imu(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "capture.avi"
            writer = cv2.VideoWriter(
                str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (48, 48)
            )
            self.assertTrue(writer.isOpened())
            for index in range(8):
                writer.write(
                    np.full((48, 48, 3), index * 20, dtype=np.uint8)
                )
            writer.release()
            (root / "opencamera3d_manifest.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "capture_status": "video_only",
                        "warnings": ["camera timestamp source unavailable"],
                    }
                ),
                encoding="utf-8",
            )
            capture = resolve_capture(video)
            self.assertEqual(capture.source_type, "opencamera_video_only")
            self.assertFalse(capture.imu_available)
            self.assertEqual(
                capture.timestamp_basis, "media_pts_ordinal"
            )
            self.assertEqual(len(capture.frame_t_ns), 8)

    def test_synchronized_opencamera_rejects_frame_timestamp_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "capture.avi"
            writer = cv2.VideoWriter(
                str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (32, 32)
            )
            self.assertTrue(writer.isOpened())
            for index in range(6):
                writer.write(np.zeros((32, 32, 3), dtype=np.uint8))
            writer.release()
            with (root / "capture_gyro.csv").open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                writer_csv = csv.writer(handle)
                writer_csv.writerows(
                    [[0, 0, 0, 1_000_000_000 + index * 100_000_000] for index in range(6)]
                )
            with (root / "capture_accel.csv").open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                writer_csv = csv.writer(handle)
                writer_csv.writerows(
                    [[0, 0, 9.81, 1_000_000_000 + index * 100_000_000] for index in range(6)]
                )
            (root / "capture_timestamps.csv").write_text(
                "\n".join(
                    str(1_000_000_000 + index * 100_000_000)
                    for index in range(5)
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "timestamp/frame mismatch"):
                resolve_capture(video)

    def test_sensor_logger_sequence_and_zip_are_sorted_by_timestamp(self):
        with tempfile.TemporaryDirectory() as directory:
            package = create_sensor_logger_folder(Path(directory) / "capture")
            capture = resolve_capture(package)
            self.assertEqual(capture.media_kind, "image_sequence")
            self.assertEqual(capture.frame_count, 4) if hasattr(capture, "frame_count") else None
            self.assertEqual(len(capture.image_paths), 4)
            timestamps = [parse_image_timestamp_ns(path) for path in capture.image_paths]
            self.assertEqual(timestamps, sorted(timestamps))
            self.assertTrue(np.all(np.diff(capture.frame_t_ns) > 0))

            archive = Path(directory) / "capture.zip"
            with zipfile.ZipFile(archive, "w") as handle:
                for file in package.rglob("*"):
                    if file.is_file():
                        handle.write(file, file.relative_to(package))
            zipped = resolve_capture(archive)
            self.assertEqual(zipped.source_type, "sensor_logger_sequence")
            self.assertEqual(len(zipped.image_paths), 4)

    def test_sensor_logger_video_package_resolves(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "capture.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 64))
            self.assertTrue(writer.isOpened())
            for index in range(12):
                writer.write(np.full((64, 64, 3), 20 + index * 5, dtype=np.uint8))
            writer.release()
            start = 1_700_000_000_000
            write_imu(root / "Gyroscope.csv", start * 1_000_000, (0.0, 0.0, 0.1))
            write_imu(root / "Accelerometer.csv", start * 1_000_000, (0.0, 0.0, 9.81))
            capture = resolve_capture(video)
            self.assertEqual(capture.media_kind, "video")
            self.assertEqual(capture.source_type, "sensor_logger_video")
            self.assertGreaterEqual(len(capture.frame_t_ns), 12)

    def test_timestamp_alignment_interpolates_and_clips(self):
        times = np.asarray([100.0, 200.0, 300.0])
        values = np.asarray([[0.0, 0.0, 0.0], [10.0, 20.0, 30.0], [20.0, 40.0, 60.0]])
        aligned = align_sensor_samples(np.asarray([50.0, 150.0, 350.0]), times, values)
        np.testing.assert_allclose(aligned, [[0, 0, 0], [5, 10, 15], [20, 40, 60]])


class ClassifierTests(unittest.TestCase):
    def test_tiny_uneven_classes_impute_missing_and_nonfinite_values(self):
        rows = []
        for label, count in (("turntable", 1), ("orbit", 2), ("interior_sweep", 3)):
            for row in synthetic_rows(max(count, 1)):
                if row["label"] == label:
                    rows.append(dict(row))
                    if len([item for item in rows if item["label"] == label]) == count:
                        break
        rows[0].pop(FEATURE_NAMES[3])
        rows[1][FEATURE_NAMES[4]] = float("nan")
        bundle = train_bundle(rows, "synthetic")
        self.assertEqual(bundle["training_metadata"]["missing_nonfinite_values_imputed"], 2)
        self.assertIn("synthetic/insufficient", bundle["training_metadata"]["validation"]["protocol"])
        self.assertFalse(bundle["training_metadata"]["validation"]["real_data"])
        diagnosis, imputed = predict_features(bundle, {"duration_sec": 10.0})
        self.assertGreater(len(imputed), 0)
        self.assertIn("snapped_cluster", diagnosis)

    def test_ood_warning_and_diagnostics(self):
        rows = synthetic_rows(8)
        X = np.asarray([[float(row[name]) for name in FEATURE_NAMES] for row in rows])
        y = np.asarray([row["label"] for row in rows])
        classifier = ClusterSnapClassifier(["turntable", "orbit", "interior_sweep", "exterior_walk"]).fit(X, y)
        diagnosis = classifier.predict_with_snap(
            np.asarray([[1_000_000.0] * len(FEATURE_NAMES)], dtype=np.float64)
        )[0]
        self.assertTrue(diagnosis["ood_warning"])
        self.assertIn("probabilities", diagnosis)
        self.assertIn("cluster_distance", diagnosis)
        self.assertIn("ood_threshold", diagnosis)

    def test_pickle_schema_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pkl"
            bundle = train_bundle(synthetic_rows(2), "synthetic")
            with path.open("wb") as handle:
                pickle.dump(bundle, handle)
            with path.open("rb") as handle:
                restored = pickle.load(handle)
            self.assertEqual(restored["schema"]["feature_names"], FEATURE_NAMES)
            self.assertIn("validation", restored["training_metadata"])


class PerCaptureSurfelBackendTests(unittest.TestCase):
    def test_surfel_render_is_finite_and_differentiable(self):
        torch.manual_seed(7)
        centers = torch.tensor([[0., 0., 2.], [0.2, 0., 2.1]], dtype=torch.float32)
        normals = torch.tensor([[0., 0., -1.], [0., 0., -1.]], dtype=torch.float32)
        object_layer = PurePyTorchSurfels(
            centers, normals, torch.full((2, 1), 0.12),
            torch.full((2,), 0.9), torch.tensor([[1., 0.8, 0.1], [0.9, 0.1, 0.2]]),
        )
        background_layer = PurePyTorchSurfels(
            torch.tensor([[0.5, 0., 3.]], dtype=torch.float32),
            torch.tensor([[0., 0., -1.]], dtype=torch.float32),
            torch.tensor([[0.4]]), torch.tensor([0.8]), torch.tensor([[0.2, 0.2, 0.2]]),
            frozen=True,
        )
        extrinsic = torch.eye(4)
        intrinsic = torch.tensor([[50., 0., 32.], [0., 50., 32.], [0., 0., 1.]])
        rendered = render_surfel_scene(
            object_layer, background_layer, extrinsic, intrinsic, 64, 64, 2
        )
        for key in ("colour", "depth", "alpha", "normal", "confidence"):
            self.assertTrue(torch.isfinite(rendered[key]).all())
        loss = rendered["colour"].mean() + rendered["alpha"].mean()
        loss.backward()
        self.assertIsNotNone(object_layer.centers.grad)
        self.assertTrue(torch.isfinite(object_layer.centers.grad).all())
        self.assertFalse(background_layer.centers.requires_grad)

    def test_surfel_config_rejects_invalid_dimensions(self):
        with self.assertRaisesRegex(ValueError, "at least 64"):
            SurfelBackendConfig(width=32).validate()

    def test_surfel_adapter_builds_bounded_subprocess_command(self):
        command = build_surfel_fit_command(
            Path("bundle.json"), "B", 250, 41, Path("output"), 11000, "python"
        )
        self.assertEqual(command[0], "python")
        self.assertIn("per_capture_surfel_fit.py", command[1])
        self.assertIn("--max-vram-mib", command)
        self.assertEqual(command[-1], "11000")
        types = PerCaptureSurfelAdapter.INPUT_TYPES()
        self.assertIn("fit_mode", types["required"])
        with self.assertRaisesRegex(ValueError, "Unknown"):
            build_surfel_fit_command(
                Path("bundle.json"), "D", 250, 41, Path("output"), 11000, "python"
            )

    def test_surfel_state_exports_ply_and_valid_glb(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            state = path / "state.npz"
            np.savez(
                state,
                object_centers=np.asarray([[0., 0., 1.]], np.float32),
                object_normals=np.asarray([[0., 0., -1.]], np.float32),
                object_colors=np.asarray([[1., 0.8, 0.1]], np.float32),
                object_opacities=np.asarray([0.5], np.float32),
                background_centers=np.asarray([[1., 1., 2.]], np.float32),
                background_normals=np.asarray([[0., 0., -1.]], np.float32),
                background_colors=np.asarray([[0.2, 0.2, 0.2]], np.float32),
                background_opacities=np.asarray([0.2], np.float32),
            )
            ply, glb = export_surfel_point_cloud(state, path / "observed")
            self.assertTrue(ply.is_file())
            self.assertGreater(glb.stat().st_size, 100)
            with glb.open("rb") as handle:
                header = handle.read(12)
                json_length, json_type = struct.unpack("<I4s", handle.read(8))
                gltf = json.loads(handle.read(json_length))
            self.assertEqual(header[:4], b"glTF")
            self.assertEqual(json_type, b"JSON")
            self.assertEqual(gltf["bufferViews"][0]["byteLength"], 2 * 3 * 4)
            self.assertEqual(gltf["bufferViews"][1]["byteLength"], 2 * 3 * 4)
            self.assertEqual(gltf["bufferViews"][2]["byteLength"], 2 * 3)
            self.assertEqual(gltf["bufferViews"][3]["byteLength"], 2 * 4)
            self.assertEqual(gltf["bufferViews"][4]["byteLength"], 2)
            attributes = gltf["meshes"][0]["primitives"][0]["attributes"]
            self.assertEqual(attributes["_PROVENANCE_LABEL"], 4)


class RouterTests(unittest.TestCase):
    def test_override_optional_and_old_graph_defaults_to_auto(self):
        types = OpenCamera3DScanRouter.INPUT_TYPES()
        self.assertEqual(types["optional"]["route_override"][0], ["auto", "pixal3d", "dense"])
        self.assertEqual(types["optional"]["route_override"][1]["default"], "auto")

    def test_pixal_override_selects_handheld_for_exterior_prediction(self):
        with tempfile.TemporaryDirectory() as directory:
            capture = create_sensor_logger_folder(Path(directory) / "capture")
            with mock.patch("opencamera_3d_scan_node._heuristic_route", return_value={
                "predicted_regime": "exterior_walk", "classifier": "heuristic",
                "confidence": None, "ood_warning": False,
            }):
                result = OpenCamera3DScanRouter().route_and_extract(
                    str(capture), "", 24, 15., 1, str(Path(directory) / "manifest.json"), "pixal3d"
                )
            diagnostics = json.loads(result[5])
            self.assertTrue(result[3])
            self.assertEqual(diagnostics["predicted_regime"], "exterior_walk")
            self.assertEqual(diagnostics["selection"]["method"], "gravity_projected_gyro_handheld")
            self.assertFalse(diagnostics["selection"]["spacing_90_plus_minus_20_met"])
            self.assertTrue(diagnostics["route_decision"]["warnings"])

    def test_explicit_overrides_validate_coverage_and_preserve_diagnosis(self):
        capture = type("Capture", (), {"duration_sec": 4.0, "timestamp_basis": "sensor_ns",
                                       "imu_available": True})()
        diagnosis = {"predicted_regime": "exterior_walk", "ood_warning": True}
        result = _route_override("pixal3d", diagnosis, {"net_yaw_deg": 350}, capture, 12)
        self.assertTrue(result[0])
        self.assertEqual(result[1], "explicit_override")
        self.assertTrue(result[2])
        self.assertEqual(diagnosis["predicted_regime"], "exterior_walk")
        self.assertFalse(_route_override("dense", diagnosis, {}, capture, 12)[0])
        with self.assertRaisesRegex(RuntimeError, "at least 8"):
            _route_override("dense", diagnosis, {}, capture, 7)
        capture.imu_available = False
        with self.assertRaisesRegex(RuntimeError, "synchronized IMU"):
            _route_override("pixal3d", diagnosis, {}, capture, 12)

    def test_handheld_selection_uses_distinct_sharp_non_hand_views(self):
        yaw = np.array([0., 90., 180., 270., 270., 89.])
        elev = np.full(6, 40.)
        sharp = np.array([1., 1., 1., 1., 100., .1])
        gyro = np.zeros(6)
        hand = np.array([False, False, False, False, True, False])
        indices, info = select_handheld_four(yaw, elev, sharp, gyro, np.ones(6, bool), hand)
        self.assertEqual(set(indices), {0, 1, 2, 3})
        self.assertTrue(info["spacing_90_plus_minus_20_met"])
        self.assertEqual(info["spacing_deg_cyclic"], [90.] * 4)

    def test_handheld_selection_reports_insufficient_angular_coverage(self):
        yaw = np.array([0., 10., 20., 30.])
        indices, info = select_handheld_four(yaw, np.zeros(4), np.ones(4),
                                             np.zeros(4), np.ones(4, bool), np.zeros(4, bool))
        self.assertEqual(len(set(indices)), 4)
        self.assertFalse(info["spacing_90_plus_minus_20_met"])

    def test_handheld_scoring_supplements_coarse_stride_for_four_views(self):
        reader = mock.Mock()
        reader.read.side_effect = lambda _: np.zeros((16, 16, 3), np.uint8)
        timestamps = np.arange(24, dtype=np.int64) * 1_000_000_000
        _, scored, _ = score_handheld_frames(reader, 24, 8, timestamps)
        self.assertGreaterEqual(int(scored.sum()), 4)
        self.assertEqual(reader.read.call_count, 4)

    def test_gyro_is_integrated_about_gravity_not_phone_axis(self):
        t = np.linspace(0, 4e9, 401)
        gyro = np.tile([0., 1., 0.], (401, 1))
        gyro[:41] = 0.
        capture = type("Capture", (), {"accel_xyz": np.tile([0., 9.81, 0.], (401, 1)),
                 "accel_t_ns": t, "gyro_t_ns": t, "gyro_xyz": gyro})()
        yaw, elevation = handheld_orientation(capture, t)
        self.assertGreater(yaw[-1], 200.)
        self.assertAlmostEqual(elevation[-1], 0.)

    def test_router_returns_four_real_frames_and_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            capture = create_sensor_logger_folder(Path(directory) / "capture")
            manifest = Path(directory) / "manifest.json"
            result = OpenCamera3DScanRouter().route_and_extract(
                str(capture), "", 24, 15.0, 1, str(manifest)
            )
            self.assertEqual(result[0].shape[0], 4)
            self.assertEqual(result[1].shape[0], 0)
            diagnostics = json.loads(result[5])
            self.assertEqual(diagnostics["predicted_regime"], "turntable")
            self.assertEqual(diagnostics["selection"]["frame_indices"].__len__(), 4)
            self.assertEqual(
                diagnostics["imu_alignment"]["strategy"],
                "linear_interpolation_with_edge_clipping",
            )
            self.assertEqual(len(diagnostics["imu_alignment"]["gyroscope_xyz"]), 4)
            self.assertTrue(manifest.is_file())

    def test_enabled_empty_gate_is_an_error(self):
        with self.assertRaises(RuntimeError):
            GateImageBatch().gate(True, None)

    def test_disabled_gate_blocks_instead_of_returning_blank_success(self):
        blocked = GateImageBatch().gate(False, None)[0]
        self.assertIsInstance(blocked, ExecutionBlocker)

    def test_rgb_only_sequence_automatically_falls_back_to_dense_with_warning(self):
        with tempfile.TemporaryDirectory() as directory:
            capture = Path(directory) / "rgb"
            capture.mkdir()
            for index in range(8, 0, -1):
                cv2.imwrite(
                    str(capture / f"DSC_{index:03d}.JPG"),
                    np.full((64, 64, 3), index * 20, dtype=np.uint8),
                )
            manifest = Path(directory) / "manifest.json"
            result = OpenCamera3DScanRouter().route_and_extract(
                str(capture), "", 24, 15.0, 1, str(manifest)
            )
            self.assertEqual(result[0].shape[0], 0)
            self.assertEqual(result[1].shape[0], 8)
            diagnostics = json.loads(result[5])
            self.assertIsNone(diagnostics["predicted_regime"])
            self.assertEqual(result[2], "not_classified")
            self.assertEqual(
                diagnostics["classification_status"], "not_classified"
            )
            self.assertTrue(diagnostics["route_decision"]["automatic_fallback"])
            self.assertEqual(
                diagnostics["route_decision"]["reason"], "rgb_only_dense_fallback"
            )
            self.assertEqual(
                diagnostics["capture"]["timestamp_basis"], "ordinal"
            )
            self.assertFalse(diagnostics["capture"]["imu_available"])
            self.assertFalse(diagnostics["imu_alignment"]["available"])
            self.assertEqual(
                diagnostics["imu_alignment"]["gyroscope_xyz"], []
            )
            self.assertTrue(diagnostics["route_decision"]["warnings"])

    def test_rgb_only_insufficient_frames_fails_clearly(self):
        with tempfile.TemporaryDirectory() as directory:
            capture = Path(directory) / "rgb"
            capture.mkdir()
            for index in range(4):
                cv2.imwrite(
                    str(capture / f"frame_{index}.png"),
                    np.zeros((32, 32, 3), dtype=np.uint8),
                )
            with self.assertRaisesRegex(RuntimeError, "requires at least 8"):
                OpenCamera3DScanRouter().route_and_extract(
                    str(capture), "", 24, 15.0, 1, str(Path(directory) / "m.json")
                )

    def test_ood_model_falls_back_to_dense_only_with_timing_coverage(self):
        capture = type(
            "Capture",
            (),
            {
                "duration_sec": 5.0,
                "timestamp_basis": "sensor_ns",
                "imu_available": True,
            },
        )()
        is_pixal, reason, warnings, _ = _route_with_fallback(
            {
                "predicted_regime": "orbit",
                "ood_warning": True,
                "confidence": 0.99,
            },
            {"net_yaw_deg": 360.0},
            capture,
            12,
        )
        self.assertFalse(is_pixal)
        self.assertEqual(reason, "uncertain_dense_fallback")
        self.assertTrue(warnings)

        capture.duration_sec = 1.0
        with self.assertRaisesRegex(RuntimeError, "dense fallback is not feasible"):
            _route_with_fallback(
                {
                    "predicted_regime": "orbit",
                    "ood_warning": True,
                    "confidence": 0.99,
                },
                {"net_yaw_deg": 360.0},
                capture,
                12,
            )


class DenseAdapterTests(unittest.TestCase):
    def test_watertight_validator_welds_uv_seams_but_rejects_open_mesh(self):
        vertices = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )
        faces = torch.tensor(
            [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 4, 3]],
            dtype=torch.int32,
        )
        mesh = type("Mesh", (), {"vertices": vertices, "faces": faces})()
        report = _mesh_topology_report(mesh)
        self.assertEqual(report["boundary_edges"], 0)
        self.assertEqual(report["nonmanifold_edges"], 0)
        self.assertEqual(report["winding_mismatch_edges"], 0)

        open_mesh = type(
            "Mesh",
            (),
            {
                "vertices": vertices[:3],
                "faces": torch.tensor([[0, 1, 2]], dtype=torch.int32),
            },
        )()
        open_report = _mesh_topology_report(open_mesh)
        self.assertGreater(open_report["boundary_edges"], 0)

    def test_da3_command_uses_typer_boolean_flags_and_bounded_limits(self):
        command = build_da3_command(
            r"C:\runtime\da3.exe",
            Path(r"C:\run\frames"),
            Path(r"C:\run\da3"),
            "depth-anything/DA3-SMALL",
            504,
            300000,
        )
        self.assertEqual(command[:2], [r"C:\runtime\da3.exe", "auto"])
        self.assertIn("--no-show-cameras", command)
        self.assertNotIn("--conf-thresh-percentile", command)
        self.assertNotIn("--show-cameras", command)
        self.assertIn("--auto-cleanup", command)
        self.assertEqual(command[command.index("--process-res") + 1], "504")
        with self.assertRaises(ValueError):
            build_da3_command("da3", Path("in"), Path("out"), "model", 128, 300000)

    def test_glb_parser_distinguishes_triangles_from_point_cloud(self):
        with tempfile.TemporaryDirectory() as directory:
            mesh = create_glb(Path(directory) / "mesh.glb", indexed=True)
            points, has_triangles = _extract_glb_vertices(mesh)
            self.assertTrue(has_triangles)
            self.assertEqual(points.shape, (3, 3))

            cloud = create_glb(Path(directory) / "cloud.glb", indexed=False)
            points, has_triangles = _extract_glb_vertices(cloud)
            self.assertFalse(has_triangles)
            self.assertEqual(points.shape, (3, 3))

    def test_dense_adapter_stages_frames_calls_cli_and_writes_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            images = torch.rand((2, 24, 32, 3), dtype=torch.float32)
            command_seen = []

            def fake_run(command, **_kwargs):
                command_seen.extend(command)
                self.assertEqual(_kwargs["env"]["PYTHONIOENCODING"], "utf-8")
                export_dir = Path(command[command.index("--export-dir") + 1])
                create_glb(export_dir / "scene.glb", indexed=True)
                return mock.Mock(returncode=0, stdout="", stderr="")

            final_mesh = output / "dense_mesh.glb"
            with mock.patch("opencamera_3d_scan_node.shutil.which", return_value="da3.exe"), mock.patch(
                "opencamera_3d_scan_node.subprocess.run", side_effect=fake_run
            ) as run_mock, mock.patch(
                "opencamera_3d_scan_node._ensure_mesh_from_da3_glb",
                return_value=final_mesh,
            ):
                mesh_path, manifest_path = DenseReconstructionAdapter().reconstruct(
                    True,
                    images,
                    "da3",
                    "depth-anything/DA3-SMALL",
                    str(output),
                    "da3_poisson_fallback",
                    r"C:\unused\2dgs",
                    504,
                    300000,
                    10000,
                    2,
                    512,
                )
            self.assertEqual(mesh_path, str(final_mesh))
            self.assertTrue(Path(manifest_path).is_file())
            self.assertEqual(run_mock.call_count, 1)
            self.assertIn("--no-show-cameras", command_seen)
            self.assertEqual(len(list((output / "frames").glob("*.png"))), 2)
            manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
            self.assertEqual(manifest["frame_count"], 2)
            self.assertEqual(manifest["model"], "depth-anything/DA3-SMALL")

    def test_point_cloud_postprocess_runs_in_isolated_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "scene.glb"
            source.write_bytes(b"unused")
            runtime_python = root / "python.exe"
            runtime_python.write_bytes(b"")
            points = np.random.default_rng(1).normal(size=(120, 3))

            def fake_run(command, **_kwargs):
                self.assertEqual(Path(command[0]), runtime_python)
                self.assertEqual(Path(command[1]).name, "mesh_point_cloud.py")
                output = Path(command[3]).with_suffix(".ply")
                output.write_bytes(b"ply-data")
                return mock.Mock(returncode=0, stdout="", stderr="")

            with mock.patch(
                "opencamera_3d_scan_node._extract_glb_vertices",
                return_value=(points, False),
            ), mock.patch(
                "opencamera_3d_scan_node.subprocess.run",
                side_effect=fake_run,
            ) as run_mock:
                result = _ensure_mesh_from_da3_glb(
                    source, root / "dense_mesh.glb", runtime_python
                )
            self.assertEqual(result, root / "dense_mesh.ply")
            self.assertEqual(run_mock.call_count, 1)
            self.assertFalse((root / "dense_mesh.points.npy").exists())

    def test_disabled_dense_adapter_never_requests_runtime(self):
        with mock.patch("opencamera_3d_scan_node.subprocess.run") as run_mock:
            result = DenseReconstructionAdapter().reconstruct(
                False,
                None,
                "missing-da3",
                "model",
                "output",
                "2dgs_tsdf",
                r"C:\unused\2dgs",
                504,
                300000,
                10000,
                2,
                512,
            )
        self.assertEqual(result, ("", ""))
        run_mock.assert_not_called()

    def _posed_inputs(self, root):
        (root / "frames").mkdir()
        (root / "transforms.json").write_text("{}", encoding="utf-8")
        return str(root / "frames"), str(root / "transforms.json")

    def test_posed_tsdf_node_runs_cli_with_known_cameras_and_returns_mesh(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images, cameras = self._posed_inputs(root)
            mesh = root / "run" / "dense_tsdf.ply"
            seen = []

            def fake_run(command, **kwargs):
                seen.extend(command)
                self.assertEqual(kwargs["env"]["PYTHONIOENCODING"], "utf-8")
                mesh.parent.mkdir(parents=True)
                mesh.write_bytes(b"ply")
                summary = {"status": "complete", "final_mesh": str(mesh), "manifest": str(mesh.parent / "m.json")}
                return mock.Mock(returncode=0, stdout="log line\n" + json.dumps(summary, indent=2) + "\n", stderr="")

            config = mock.Mock()
            config.python.return_value = root / "python.exe"
            with mock.patch("opencamera_3d_scan_node._config", return_value=config), mock.patch(
                    "opencamera_3d_scan_node._release_engine"), mock.patch(
                    "opencamera_3d_scan_node.subprocess.run", side_effect=fake_run):
                out = PosedDepthTSDFMesh().reconstruct(images, cameras, "", str(root / "run"), 504, 0, True, "none")
            config.python.assert_called_once_with("da3")
            self.assertEqual(Path(seen[1]).name, "dense_tsdf.py")
            self.assertEqual(seen[seen.index("--cameras") + 1], str(Path(cameras).resolve()))
            self.assertIn("--drop-failed-views", seen)
            self.assertNotIn("--masks", seen)
            self.assertNotIn("--max-views", seen)
            self.assertEqual(out["result"][0], str(mesh.resolve()))

    def test_posed_tsdf_node_fails_closed_without_cameras_or_on_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images, cameras = self._posed_inputs(root)
            rejected = json.dumps({"status": "rejected_inconsistent", "reasons": ["scale drift"], "manifest": "m"},
                                  indent=2)
            config = mock.Mock()
            config.python.return_value = root / "python.exe"
            with mock.patch("opencamera_3d_scan_node._config", return_value=config), mock.patch(
                    "opencamera_3d_scan_node._release_engine"), mock.patch(
                    "opencamera_3d_scan_node.subprocess.run",
                    return_value=mock.Mock(returncode=3, stdout=rejected, stderr="")) as run_mock:
                with self.assertRaisesRegex(ValueError, "known_cameras"):
                    PosedDepthTSDFMesh().reconstruct(images, "", "", str(root / "run"), 504, 0, True, "none")
                run_mock.assert_not_called()
                with self.assertRaisesRegex(RuntimeError, "inconsistent.*scale drift"):
                    PosedDepthTSDFMesh().reconstruct(images, cameras, "", str(root / "run"), 504, 0, True, "none")

    def test_da3_colmap_dataset_layout_and_commands(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            exported = root / "da3"
            frames = root / "frames"
            exported.mkdir()
            frames.mkdir()
            for name in ("cameras.bin", "images.bin", "points3D.bin"):
                (exported / name).write_bytes(b"colmap")
            for index in range(3):
                cv2.imwrite(str(frames / f"frame_{index:03d}.png"), np.zeros((8, 8, 3)))
            dataset = root / "dataset"
            info = prepare_2dgs_dataset(exported, frames, dataset)
            self.assertEqual(info["image_count"], 3)
            self.assertIsInstance(info["dataset"], str)
            self.assertTrue((dataset / "sparse" / "0" / "cameras.bin").is_file())
            self.assertTrue((dataset / "images" / "frame_000.png").is_file())
            command = build_da3_colmap_command(
                "da3.exe", frames, exported, "DA3-SMALL", 504, 300000
            )
            self.assertEqual(command[:2], ["da3.exe", "auto"])
            self.assertEqual(
                command[command.index("--export-format") + 1],
                "colmap",
            )
            self.assertIn("--no-show-cameras", command)
            self.assertEqual(
                command[command.index("--conf-thresh-percentile") + 1],
                "92.0",
            )

    def test_2dgs_wsl_commands_are_bounded_and_quote_paths(self):
        train, render = build_2dgs_commands(
            Path(r"C:\Scan Runtime\2dgs"),
            Path(r"C:\Scan Runtime\2dgs\2d-gaussian-splatting"),
            Path(r"C:\Scan Runtime\dense\2dgs_dataset"),
            Path(r"C:\Scan Runtime\dense\2dgs_model"),
            10000,
            2,
            512,
            True,
        )
        self.assertEqual(train[:4], ["wsl.exe", "-d", "Ubuntu-22.04", "--"])
        self.assertEqual(train[4], "bash")
        self.assertTrue(train[5].endswith("/run_2dgs_wsl.sh"))
        self.assertEqual(train[6], "/mnt/c/Scan Runtime/2dgs")
        self.assertEqual(train[10], "train")
        self.assertEqual(train[11], "10000")
        self.assertEqual(render[10], "render")
        self.assertEqual(render[13], "512")
        self.assertEqual(
            windows_to_wsl(Path(r"C:\Users\Test\capture")),
            "/mnt/c/Users/Test/capture",
        )
        with self.assertRaises(ValueError):
            build_2dgs_commands(
                Path("runtime"), Path("repo"), Path("data"), Path("model"), 10, 2, 768
            )


class WorkflowTests(unittest.TestCase):
    def test_pixal_public_object_api_workflow_is_four_view_and_saves_glb(self):
        path = WORKSPACE / "workflows" / "pixal3d_public_object_api.json"
        workflow = json.loads(path.read_text(encoding="utf-8"))
        loads = [
            node
            for node in workflow.values()
            if node.get("class_type") == "LoadImage"
        ]
        self.assertEqual(len(loads), 4)
        conditioning = next(
            node
            for node in workflow.values()
            if node.get("class_type") == "Pixal3DMultiViewConditioning"
        )
        self.assertEqual(
            set(("front", "left", "back", "right")) - conditioning["inputs"].keys(),
            set(),
        )
        saver = next(
            node for node in workflow.values() if node.get("class_type") == "SaveGLB"
        )
        self.assertIn("public_e2e", saver["inputs"]["filename_prefix"])
        remesh = next(
            node
            for node in workflow.values()
            if node.get("class_type") == "RemeshMesh"
        )
        self.assertEqual(remesh["inputs"]["resolution"], 512)
        self.assertEqual(remesh["inputs"]["sign_mode"], "solid")
        self.assertIn(
            "ValidateWatertightMesh",
            [node.get("class_type") for node in workflow.values()],
        )

    def test_unified_workflow_has_lazy_dense_mesh_and_diagnostics(self):
        path = WORKSPACE / "workflows" / "unified_video_to_3d.json"
        workflow = json.loads(path.read_text(encoding="utf-8"))
        types = [node["type"] for node in workflow["nodes"]]
        self.assertIn("OpenCamera3DScanRouter", types)
        self.assertIn("DenseReconstructionAdapter", types)
        self.assertIn("RemeshMesh", types)
        self.assertIn("ValidateWatertightMesh", types)
        self.assertGreaterEqual(types.count("LazyBranchGate"), 4)
        dense = next(node for node in workflow["nodes"] if node["type"] == "DenseReconstructionAdapter")
        self.assertTrue(any(item.get("name") == "images" and item.get("link") is not None for item in dense["inputs"]))
        self.assertEqual(dense["widgets_values"][4], "2dgs_tsdf")
        route = next(node for node in workflow["nodes"] if node["type"] == "OpenCamera3DScanRouter")
        self.assertGreaterEqual(len(route["outputs"]), 7)
        output_names = [item["name"] for item in route["outputs"]]
        self.assertIn("route_diagnostics", output_names)
        self.assertIn("run_manifest_path", output_names)
        self.assertNotIn("SaveImage", types[0: types.index("DenseReconstructionAdapter")])

    def test_single_input_router_pixal_workflow_routes_to_watertight_save(self):
        path = WORKSPACE / "workflows" / "single_input_router_pixal_api.json"
        workflow = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(workflow["1"]["class_type"], "OpenCamera3DScanRouter")
        self.assertEqual(
            len(
                [
                    node
                    for node in workflow.values()
                    if node.get("class_type") == "LoadImage"
                ]
            ),
            0,
        )
        self.assertIn(
            "ValidateWatertightMesh",
            [node.get("class_type") for node in workflow.values()],
        )

    def test_single_input_router_dense_workflow_links_router_to_solver(self):
        path = WORKSPACE / "workflows" / "single_input_router_dense_api.json"
        workflow = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(
            workflow["1"]["class_type"], "OpenCamera3DScanRouter"
        )
        self.assertEqual(
            workflow["2"]["class_type"], "DenseReconstructionAdapter"
        )
        self.assertEqual(workflow["2"]["inputs"]["enable"], ["1", 4])
        self.assertEqual(workflow["2"]["inputs"]["images"], ["1", 1])
        self.assertEqual(workflow["2"]["inputs"]["iterations"], 1000)

    def test_workflow_inputs_match_this_package_node_definitions(self):
        from opencamera_3d_scan_node import NODE_CLASS_MAPPINGS
        checked = 0
        for path in sorted((WORKSPACE / "workflows").glob("*.json")):
            workflow = json.loads(path.read_text(encoding="utf-8"))
            nodes = workflow["nodes"] if "nodes" in workflow else [
                {"type": node["class_type"], "api_inputs": node["inputs"]} for node in workflow.values()]
            for node in nodes:
                cls = NODE_CLASS_MAPPINGS.get(node["type"])
                if cls is None:
                    continue
                spec = cls.INPUT_TYPES()
                required, optional = list(spec.get("required", {})), list(spec.get("optional", {}))
                entries = {**spec.get("required", {}), **spec.get("optional", {})}

                def is_widget(name):
                    kind, options = entries[name][0], (entries[name][1] if len(entries[name]) > 1 else {})
                    return (isinstance(kind, list) or kind in ("STRING", "INT", "FLOAT", "BOOLEAN")) \
                        and not options.get("forceInput")

                with self.subTest(workflow=path.name, node=node["type"]):
                    if "api_inputs" in node:
                        self.assertEqual(set(required) - set(node["api_inputs"]), set())
                        self.assertEqual(set(node["api_inputs"]) - set(required + optional), set())
                    else:
                        widgets = [name for name in required + optional if is_widget(name)]
                        self.assertIn(len(node.get("widgets_values") or []),
                                      (len([name for name in widgets if name in required]), len(widgets)))
                        for item in node.get("inputs", []):
                            self.assertIn(item["name"], required + optional)
                checked += 1
        self.assertGreater(checked, 0)

    def test_fold_benchmark_workflow_shares_one_fold_and_manifest(self):
        workflow = json.loads((WORKSPACE / "workflows" / "orbit_fidelity_fold_benchmark_api.json").read_text(
            encoding="utf-8"))
        fidelity = [n for n in workflow.values()
                    if n["class_type"] in ("TrellisPriorObserver", "FidelityRefine", "FidelityBenchmark")]
        self.assertEqual(len(fidelity), 3)
        self.assertEqual({json.dumps(n["inputs"]["fold"]) for n in fidelity}, {json.dumps(["11", 0])})
        self.assertEqual({json.dumps(n["inputs"]["capture_manifest"]) for n in fidelity}, {json.dumps(["10", 0])})
        self.assertEqual(workflow["1"]["inputs"]["precision"], "int8")


if __name__ == "__main__":
    unittest.main()
