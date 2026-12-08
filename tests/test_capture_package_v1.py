from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
import unittest
import zipfile
from decimal import Decimal
from pathlib import Path

import cv2
import numpy as np

NODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(NODE_DIR))

from extract_orbit_keyframes import VideoReader, resolve_capture
from opencamera_3d_scan_node import OpenCamera3DScanRouter


def create_package(root: Path, synchronized: bool = True) -> tuple[Path, dict]:
    root.mkdir(parents=True)
    video = root / "capture.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (48, 48))
    if not writer.isOpened():
        raise RuntimeError("Cannot create MP4 test fixture")
    for i in range(8):
        writer.write(np.full((48, 48, 3), i * 25, dtype=np.uint8))
    writer.release()
    files = [video.name]
    manifest = {
        "schema_version": 1,
        "capture_status": "synchronized" if synchronized else "video_only",
        "requested_synchronized": synchronized,
        "contains_telemetry": synchronized,
        "camera_timestamp_source": "SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME",
        "warnings": [] if synchronized else ["sensor_missing_or_unavailable"],
        "files": files,
    }
    if synchronized:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
             "-show_entries", "frame=pts_time", "-of", "json", str(video)],
            capture_output=True, text=True, check=True,
        )
        pts = [int(Decimal(f["pts_time"]) * 1_000_000) for f in json.loads(probe.stdout)["frames"]]
        mapped = [2_000_000_000 + (p - pts[0]) * 1000 for p in pts]
        camera = [mapped[0] - 100_000_000, *mapped, mapped[-1] + 100_000_000]
        (root / "capture_timestamps.csv").write_text(
            "\n".join(map(str, camera)) + "\n", encoding="utf-8"
        )
        with (root / "capture_frame_timing.csv").open("w", newline="", encoding="utf-8") as handle:
            writer_csv = csv.writer(handle)
            writer_csv.writerow(["encoded_index", "presentation_timestamp_us", "camera_timestamp_ns",
                                 "camera_relative_ns", "relative_error_ns"])
            writer_csv.writerows([i, p, mapped[i], mapped[i] - mapped[0], 0] for i, p in enumerate(pts))
        for suffix, z in (("accel", 9.81), ("gyro", 0)):
            with (root / f"capture_{suffix}.csv").open("w", newline="", encoding="utf-8") as handle:
                csv.writer(handle).writerows(
                    [0, 0, z, mapped[0] - 100_000_000 + i * 50_000_000] for i in range(19)
                )
        files.extend(["capture_timestamps.csv", "capture_frame_timing.csv", "capture_accel.csv", "capture_gyro.csv"])
        manifest["timing"] = {
            "verified": True, "camera_frame_count": len(camera),
            "encoded_frame_count": len(pts), "max_relative_error_ns": 0,
            "estimated_offset_ns": mapped[0] - pts[0] * 1000,
        }
    write_manifest(root, manifest)
    return video, manifest


def write_manifest(root: Path, manifest: dict) -> None:
    (root / "opencamera3d_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


class CapturePackageV1Tests(unittest.TestCase):
    def setUp(self):
        self.root = NODE_DIR / "tests" / "_generated_capture_fixture"
        if self.root.exists():
            shutil.rmtree(self.root)

    def tearDown(self):
        if self.root.exists():
            shutil.rmtree(self.root)

    def test_synchronized_uses_exact_mapping_not_camera_callback_ordinal(self):
        _, manifest = create_package(self.root)
        capture = resolve_capture(self.root)
        self.assertTrue(capture.imu_available)
        self.assertEqual(capture.frame_t_ns.tolist(), [2_000_000_000 + i * 100_000_000 for i in range(8)])
        archive = self.root / "capture.zip"
        with zipfile.ZipFile(archive, "w") as handle:
            for name in manifest["files"] + ["opencamera3d_manifest.json"]:
                handle.write(self.root / name, "CAPTURE/" + name)
        zipped = resolve_capture(archive)
        np.testing.assert_array_equal(zipped.frame_t_ns, capture.frame_t_ns)

    def test_video_only_and_plain_mp4_route_as_unclassified_dense(self):
        video, _ = create_package(self.root, False)
        for is_plain in (False, True):
            if is_plain:
                (self.root / "opencamera3d_manifest.json").unlink()
            capture = resolve_capture(video)
            self.assertFalse(capture.imu_available)
            result = OpenCamera3DScanRouter().route_and_extract(
                str(video), "", 8, 15.0, 1, str(self.root / "route.json")
            )
            diagnostics = json.loads(result[5])
            self.assertEqual(diagnostics["classification_status"], "not_classified")
            self.assertIsNone(diagnostics["predicted_regime"])
            self.assertEqual(diagnostics["route_decision"]["reason"], "rgb_only_dense_fallback")
            self.assertTrue(diagnostics["route_decision"]["warnings"])
            if not is_plain:
                self.assertIn("sensor_missing_or_unavailable", diagnostics["route_decision"]["warnings"])

    def test_unverified_or_invalid_status_is_rejected(self):
        _, manifest = create_package(self.root)
        for change in ({"capture_status": "unknown"}, {"timing": {"verified": False}}):
            modified = dict(manifest, **change)
            write_manifest(self.root, modified)
            with self.assertRaises(ValueError):
                resolve_capture(self.root)

    def test_manifest_count_mismatch_is_rejected(self):
        _, manifest = create_package(self.root)
        manifest["timing"]["encoded_frame_count"] += 1
        write_manifest(self.root, manifest)
        with self.assertRaisesRegex(ValueError, "count mismatch"):
            resolve_capture(self.root)

    def test_decoded_frame_count_mismatch_is_rejected(self):
        video, _ = create_package(self.root)
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (48, 48))
        self.assertTrue(writer.isOpened())
        for _ in range(6):
            writer.write(np.zeros((48, 48, 3), dtype=np.uint8))
        writer.release()
        with self.assertRaisesRegex(ValueError, "count mismatch"):
            resolve_capture(self.root)

    def test_manifest_offset_and_residual_summary_are_checked(self):
        _, manifest = create_package(self.root)
        manifest["timing"]["estimated_offset_ns"] += 100_000_000
        write_manifest(self.root, manifest)
        with self.assertRaisesRegex(ValueError, "manifest offset"):
            resolve_capture(self.root)
        manifest["timing"]["estimated_offset_ns"] -= 100_000_000
        manifest["timing"]["max_residual_ns"] = 1
        write_manifest(self.root, manifest)
        with self.assertRaisesRegex(ValueError, "maximum residual mismatch"):
            resolve_capture(self.root)

    def test_nonmonotonic_sensor_and_missing_overlap_are_rejected(self):
        create_package(self.root)
        gyro = self.root / "capture_gyro.csv"
        original = gyro.read_text(encoding="utf-8").splitlines()
        gyro.write_text("\n".join([original[1], original[0], *original[2:]]) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "strictly monotonic"):
            resolve_capture(self.root)
        gyro.write_text("\n".join(original[4:]) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "overlap"):
            resolve_capture(self.root)

    def test_timing_map_corruption_is_rejected(self):
        create_package(self.root)
        path = self.root / "capture_frame_timing.csv"
        with path.open(newline="", encoding="utf-8") as handle:
            original = list(csv.reader(handle))
        for column, value, message in ((0, "9", "indices"), (1, "1234", "PTS mismatch"),
                                       (2, "2000000001", "not found"), (3, "1", "relative"),
                                       (4, "1", "residual")):
            rows = [row[:] for row in original]
            rows[2][column] = value
            with path.open("w", newline="", encoding="utf-8") as handle:
                csv.writer(handle).writerows(rows)
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, message):
                resolve_capture(self.root)

    def test_missing_map_and_nonmonotonic_camera_timestamps_are_rejected(self):
        create_package(self.root)
        path = self.root / "capture_timestamps.csv"
        values = path.read_text(encoding="utf-8").splitlines()
        values[2] = values[1]
        path.write_text("\n".join(values) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "strictly monotonic"):
            resolve_capture(self.root)
        (self.root / "capture_frame_timing.csv").unlink()
        with self.assertRaisesRegex(ValueError, "missing required file"):
            resolve_capture(self.root)

    def test_camera_and_sensor_values_are_not_repaired(self):
        create_package(self.root)
        accel = self.root / "capture_accel.csv"
        lines = accel.read_text(encoding="utf-8").splitlines()
        lines[2] = lines[2].replace("9.81", "nan")
        accel.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            resolve_capture(self.root)

    def test_video_only_insufficient_coverage_fails(self):
        video, _ = create_package(self.root, False)
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (48, 48))
        self.assertTrue(writer.isOpened())
        for _ in range(4):
            writer.write(np.zeros((48, 48, 3), dtype=np.uint8))
        writer.release()
        with self.assertRaisesRegex(RuntimeError, "requires at least 8"):
            OpenCamera3DScanRouter().route_and_extract(
                str(video), "", 8, 15.0, 1, str(self.root / "route.json")
            )

    def test_video_only_rejects_stray_telemetry(self):
        create_package(self.root, False)
        (self.root / "capture_gyro.csv").write_text("", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "must not contain telemetry"):
            resolve_capture(self.root)

    def test_video_reader_recovers_when_direct_final_frame_seek_fails(self):
        class FinalFrameSeekFailure:
            def __init__(self):
                self.position = 0
                self.fail_direct_seek = False

            def set(self, _property, value):
                self.position = int(value)
                self.fail_direct_seek = self.position == 6
                return True

            def read(self):
                if self.fail_direct_seek:
                    self.fail_direct_seek = False
                    return False, None
                frame = np.full((2, 2, 3), self.position, dtype=np.uint8)
                self.position += 1
                return True, frame

        reader = VideoReader.__new__(VideoReader)
        reader.path = self.root / "capture.mp4"
        reader.frame_count = 7
        reader._cap = FinalFrameSeekFailure()
        frame = reader.read(6)
        np.testing.assert_array_equal(frame, np.full((2, 2, 3), 6, dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
