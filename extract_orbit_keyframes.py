#!/usr/bin/env python3
"""Capture-package loading and four-view keyframe extraction."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import zipfile
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi"}


class FrameReader(Protocol):
    frame_count: int

    def read(self, index: int) -> np.ndarray: ...

    def close(self) -> None: ...


class VideoReader:
    def __init__(self, path: Path):
        self.path = path
        self._cap = cv2.VideoCapture(str(path))
        self._position = 0
        if not self._cap.isOpened():
            self.close()
            raise RuntimeError(f"Failed to open video: {path}")
        self.frame_count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if self.frame_count <= 0:
            self.close()
            raise RuntimeError(f"Video reports no decodable frames: {path}")

    @property
    def fps(self) -> float:
        value = float(self._cap.get(cv2.CAP_PROP_FPS))
        return value if np.isfinite(value) and value > 0.0 else 30.0

    def read(self, index: int) -> np.ndarray:
        if index < 0 or index >= self.frame_count:
            raise IndexError(f"Frame index {index} outside 0..{self.frame_count - 1}")
        position = getattr(self, "_position", None)
        if position is None or index < position or index - position > 8:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        else:
            for _ in range(index - position):
                if not self._cap.grab():
                    raise RuntimeError(f"Could not skip to frame {index} from {self.path}")
        ok, frame = self._cap.read()
        if not ok or frame is None:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            frame = None
            ok = False
            for _ in range(index + 1):
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    break
        if not ok or frame is None:
            raise RuntimeError(f"Could not decode frame {index} from {self.path}")
        self._position = index + 1
        return frame

    def close(self) -> None:
        self._cap.release()


class ImageSequenceReader:
    def __init__(self, paths: list[Path]):
        if not paths:
            raise RuntimeError("Image sequence contains no JPEG/PNG frames")
        self.paths = paths
        self.frame_count = len(paths)

    def read(self, index: int) -> np.ndarray:
        if index < 0 or index >= self.frame_count:
            raise IndexError(f"Frame index {index} outside 0..{self.frame_count - 1}")
        frame = cv2.imread(str(self.paths[index]), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError(f"Could not decode image frame: {self.paths[index]}")
        return frame

    def close(self) -> None:
        return None


@dataclass(frozen=True)
class ResolvedCapture:
    media_path: Path
    package_root: Path
    media_kind: str
    image_paths: tuple[Path, ...]
    gyro_t_ns: np.ndarray
    gyro_xyz: np.ndarray
    accel_t_ns: np.ndarray
    accel_xyz: np.ndarray
    frame_t_ns: np.ndarray
    source_type: str
    timestamp_basis: str = "sensor_ns"
    warnings: tuple[str, ...] = ()

    def open_reader(self) -> FrameReader:
        if self.media_kind == "image_sequence":
            return ImageSequenceReader(list(self.image_paths))
        return VideoReader(self.media_path)

    @property
    def duration_sec(self) -> float:
        if self.timestamp_basis == "ordinal":
            return 0.0
        if len(self.frame_t_ns) > 1:
            return max(0.0, float(self.frame_t_ns[-1] - self.frame_t_ns[0]) * 1e-9)
        return 0.0

    @property
    def imu_available(self) -> bool:
        return (
            len(self.gyro_t_ns) >= 2
            and len(self.accel_t_ns) >= 2
            and len(self.gyro_xyz) == len(self.gyro_t_ns)
            and len(self.accel_xyz) == len(self.accel_t_ns)
        )


def _validate_sensor_data(t_ns: np.ndarray, values: np.ndarray, source: Path) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(t_ns, dtype=np.float64).reshape(-1)
    xyz = np.asarray(values, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.shape[0] != t.shape[0]:
        raise ValueError(f"Sensor samples must have shape (N, 3) with matching timestamps: {source}")
    valid = np.isfinite(t) & np.all(np.isfinite(xyz), axis=1)
    t, xyz = t[valid], xyz[valid]
    if len(t) < 2:
        raise ValueError(f"Fewer than two finite sensor samples in {source}")
    order = np.argsort(t, kind="stable")
    t, xyz = t[order], xyz[order]
    keep = np.r_[True, np.diff(t) > 0]
    if not np.all(keep):
        t, xyz = t[keep], xyz[keep]
    if len(t) < 2:
        raise ValueError(f"Sensor timestamps are not distinct in {source}")
    return t, xyz


def _load_headerless_imu(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load OpenCamera Sensors CSV (x, y, z, timestamp_ns)."""
    rows: list[list[float]] = []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.reader(handle):
            if len(row) < 4:
                continue
            try:
                rows.append([float(row[0]), float(row[1]), float(row[2]), float(row[3])])
            except ValueError:
                continue
    if not rows:
        raise ValueError(f"No valid OpenCamera IMU rows found in {path}")
    arr = np.asarray(rows, dtype=np.float64)
    return _validate_sensor_data(arr[:, 3], arr[:, :3], path)


def _load_sensor_logger_imu(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load Sensor Logger CSV with flexible time/x/y/z column names."""
    rows: list[list[float]] = []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = {name.strip().lower(): name for name in (reader.fieldnames or [])}
        required = {"time", "x", "y", "z"}
        if not required.issubset(fields):
            missing = ", ".join(sorted(required - fields.keys()))
            raise ValueError(f"Sensor Logger CSV {path} is missing columns: {missing}")
        for row in reader:
            try:
                rows.append(
                    [
                        float(row[fields["x"]]),
                        float(row[fields["y"]]),
                        float(row[fields["z"]]),
                        float(row[fields["time"]]),
                    ]
                )
            except (TypeError, ValueError):
                continue
    if not rows:
        raise ValueError(f"No valid Sensor Logger IMU rows found in {path}")
    arr = np.asarray(rows, dtype=np.float64)
    return _validate_sensor_data(arr[:, 3], arr[:, :3], path)


def load_timestamps_csv(path: Path) -> np.ndarray:
    """Load finite OpenCamera frame timestamps in ascending nanosecond order."""
    values: list[float] = []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.reader(handle):
            if not row:
                continue
            try:
                values.append(float(row[0]))
            except ValueError:
                continue
    result = np.asarray(values, dtype=np.float64)
    result = result[np.isfinite(result)]
    if result.size == 0:
        raise ValueError(f"No valid timestamps found in {path}")
    result.sort(kind="stable")
    keep = np.r_[True, np.diff(result) > 0]
    return result[keep]


def parse_image_timestamp_ns(path: Path) -> int:
    """Parse Sensor Logger numeric camera filenames, normalizing ms/us to ns."""
    token = path.stem
    digits = "".join(ch for ch in token if ch.isdigit())
    if not digits:
        raise ValueError(f"Camera filename has no numeric timestamp: {path.name}")
    value = int(digits)
    if value < 10**11:
        return value * 1_000_000_000
    if value < 10**15:
        return value * 1_000_000
    if value < 10**17:
        return value * 1_000
    return value


def sorted_camera_images(search_root: Path) -> list[Path]:
    camera_roots = sorted(
        [p for p in search_root.rglob("Camera") if p.is_dir()],
        key=lambda p: str(p).casefold(),
    )
    candidates = []
    for root in camera_roots or [search_root]:
        candidates.extend(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    candidates = list(dict.fromkeys(candidates))
    if not candidates:
        return []
    try:
        return sorted(candidates, key=lambda p: (parse_image_timestamp_ns(p), str(p).casefold()))
    except ValueError as exc:
        raise ValueError(f"Image capture filenames must contain timestamps: {exc}") from exc


def sorted_uninstrumented_images(search_root: Path) -> list[Path]:
    """Return a lexically stable RGB-only sequence without inventing sensor timestamps."""
    return sorted(
        [
            path
            for path in search_root.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        ],
        key=lambda path: str(path.relative_to(search_root)).casefold(),
    )


def align_sensor_samples(
    query_t_ns: np.ndarray,
    sensor_t_ns: np.ndarray,
    sensor_values: np.ndarray,
) -> np.ndarray:
    """Linearly align finite three-axis samples to frame timestamps with edge clipping."""
    query, sensor_t, values = (
        np.asarray(query_t_ns, dtype=np.float64),
        np.asarray(sensor_t_ns, dtype=np.float64),
        np.asarray(sensor_values, dtype=np.float64),
    )
    if values.ndim != 2 or values.shape[1] != 3 or len(values) != len(sensor_t):
        raise ValueError("sensor_values must be an (N, 3) array aligned to sensor_t_ns")
    if len(query) == 0 or not np.all(np.isfinite(query)):
        raise ValueError("query_t_ns must contain finite frame timestamps")
    if len(sensor_t) < 2 or not np.all(np.isfinite(sensor_t)) or not np.all(np.diff(sensor_t) > 0):
        raise ValueError("sensor_t_ns must contain at least two sorted distinct timestamps")
    if not np.all(np.isfinite(values)):
        raise ValueError("sensor_values contains NaN or infinity")
    return np.column_stack(
        [np.interp(query, sensor_t, values[:, axis]) for axis in range(3)]
    )


def _safe_extract_zip(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "r") as handle:
        root = destination.resolve()
        for member in handle.infolist():
            target = (destination / member.filename).resolve()
            try:
                target.relative_to(root)
            except ValueError as exc:
                raise ValueError(f"Unsafe path in capture ZIP: {member.filename}") from exc
        handle.extractall(destination)


def _prepare_work_path(input_path: Path) -> tuple[Path, Path]:
    if input_path.is_dir():
        return input_path, input_path
    if input_path.is_file() and input_path.suffix.lower() == ".zip":
        stat = input_path.stat()
        digest_source = f"{input_path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode()
        digest = hashlib.sha256(digest_source).hexdigest()[:12]
        extract_dir = Path.home() / ".cache" / "opencamera_3d_scan" / f"{input_path.stem}_{digest}"
        marker = extract_dir / ".complete"
        if not marker.exists():
            if extract_dir.exists():
                shutil.rmtree(extract_dir)
            _safe_extract_zip(input_path, extract_dir)
            marker.write_text(
                f"{input_path.resolve()}\nsize={stat.st_size}\nmtime_ns={stat.st_mtime_ns}",
                encoding="utf-8",
            )
        return extract_dir, extract_dir
    if input_path.is_file():
        return input_path, input_path.parent
    raise FileNotFoundError(f"Capture path does not exist: {input_path}")


def _synthesize_frame_timestamps(video_path: Path, t_start_ns: float, t_end_ns: float) -> np.ndarray:
    reader = VideoReader(video_path)
    try:
        count = reader.frame_count
        fps = reader.fps
    finally:
        reader.close()
    if count == 1:
        return np.asarray([t_start_ns], dtype=np.float64)
    raw = t_start_ns + np.arange(count, dtype=np.float64) * (1e9 / fps)
    return raw if raw[-1] <= t_end_ns else np.linspace(t_start_ns, t_end_ns, count)


def _read_capture_manifest(search_root: Path, direct_file: bool = False) -> tuple[Path, dict] | None:
    candidates = (
        [search_root / "opencamera3d_manifest.json"]
        if direct_file and (search_root / "opencamera3d_manifest.json").is_file()
        else [] if direct_file else sorted(search_root.rglob("opencamera3d_manifest.json"))
    )
    if len(candidates) > 1:
        raise ValueError("Package contains more than one opencamera3d_manifest.json")
    if not candidates:
        return None
    manifest = json.loads(candidates[0].read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("OpenCamera3D capture manifest must be a JSON object")
    return candidates[0], manifest


def _decoded_video_timing(video: Path) -> tuple[int, list[int]]:
    """Decode every frame and independently read its container presentation timestamp."""
    reader = VideoReader(video)
    reported_count = reader.frame_count
    count = 0
    try:
        while True:
            ok, frame = reader._cap.read()
            if not ok or frame is None:
                break
            count += 1
    finally:
        reader.close()
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
             "-show_entries", "frame=pts_time", "-of", "json", str(video)],
            capture_output=True, text=True, check=True,
        )
        frames = json.loads(result.stdout)["frames"]
        pts = [int((Decimal(frame["pts_time"]) * 1_000_000).to_integral_value()) for frame in frames]
    except (OSError, subprocess.SubprocessError, KeyError, TypeError, ValueError, InvalidOperation) as exc:
        raise ValueError(f"Cannot verify video presentation timestamps; ffprobe must be available on PATH: {exc}") from exc
    if count < 2 or count != len(pts) or count != reported_count:
        raise ValueError(
            f"Decoded video frame count mismatch: {count} decoded, {len(pts)} PTS, "
            f"{reported_count} reported"
        )
    if any(b <= a for a, b in zip(pts, pts[1:])):
        raise ValueError("Video presentation timestamps are not strictly monotonic")
    return count, pts


def _strict_timestamps(path: Path) -> list[int]:
    try:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.reader(handle))
        values = [int(row[0]) for row in rows if len(row) == 1]
        if len(values) != len(rows) or len(values) < 2:
            raise ValueError("expected at least two single-column timestamps")
    except (OSError, ValueError) as exc:
        raise ValueError(f"Invalid camera timestamps in {path}: {exc}") from exc
    if any(b <= a for a, b in zip(values, values[1:])):
        raise ValueError(f"Camera timestamps are not strictly monotonic in {path}")
    return values


def _strict_imu(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows = []
    try:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.reader(handle):
                if len(row) != 4:
                    raise ValueError("expected x,y,z,timestamp_ns")
                xyz = [float(value) for value in row[:3]]
                timestamp = int(row[3])
                if not all(np.isfinite(xyz)):
                    raise ValueError("nonfinite sensor sample")
                rows.append((timestamp, xyz))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Invalid sensor stream {path}: {exc}") from exc
    if len(rows) < 2 or any(b[0] <= a[0] for a, b in zip(rows, rows[1:])):
        raise ValueError(f"Sensor timestamps must be strictly monotonic in {path}")
    return np.asarray([row[0] for row in rows], dtype=np.int64), np.asarray([row[1] for row in rows])


def _resolve_manifest_capture(video: Path, root: Path, manifest: dict) -> ResolvedCapture:
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported OpenCamera3D manifest schema_version")
    status = manifest.get("capture_status")
    if status not in ("synchronized", "video_only"):
        raise ValueError(f"Invalid capture_status: {status!r}")
    warnings = manifest.get("warnings", [])
    if not isinstance(warnings, list) or not all(isinstance(item, str) for item in warnings):
        raise ValueError("Manifest warnings must be an array of strings")
    files = manifest.get("files")
    if files is not None and (not isinstance(files, list) or not all(isinstance(item, str) for item in files)):
        raise ValueError("Manifest files must be an array of paths")
    if files is not None and video.relative_to(root).as_posix() not in files:
        raise ValueError("Manifest does not list the selected video")
    if status == "video_only":
        if manifest.get("contains_telemetry") is True or any(
            p.is_file() for suffix in ("_accel.csv", "_gyro.csv", "_timestamps.csv", "_frame_timing.csv")
            for p in root.rglob("*" + suffix)
        ):
            raise ValueError("Video-only package must not contain telemetry")
        return _rgb_video(video, root, "opencamera_video_only", tuple(warnings))
    if manifest.get("contains_telemetry") is not True:
        raise ValueError("Synchronized capture must declare contains_telemetry=true")
    if manifest.get("requested_synchronized") is not True or files is None:
        raise ValueError("Synchronized capture must declare its request and package files")
    if manifest.get("camera_timestamp_source") not in ("REALTIME", "SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME"):
        raise ValueError("Synchronized capture requires REALTIME camera timestamp source")
    timing = manifest.get("timing")
    if not isinstance(timing, dict) or timing.get("verified") is not True:
        raise ValueError("Synchronized capture manifest does not declare verified encoded frame timing")

    stem = video.stem
    frame_path = video.with_name(stem + "_frame_timing.csv")
    timestamps_path = video.with_name(stem + "_timestamps.csv")
    if not timestamps_path.is_file():
        timestamps_path = video.with_name(stem + "_imu_timestamps.csv")
    gyro_path, accel_path = video.with_name(stem + "_gyro.csv"), video.with_name(stem + "_accel.csv")
    for path in (frame_path, timestamps_path, gyro_path, accel_path):
        if not path.is_file():
            raise ValueError(f"Synchronized capture missing required file: {path.name}")
        if files is not None and path.relative_to(root).as_posix() not in files:
            raise ValueError(f"Manifest does not list required file: {path.name}")
    camera = _strict_timestamps(timestamps_path)
    gyro_t, gyro_xyz = _strict_imu(gyro_path)
    accel_t, accel_xyz = _strict_imu(accel_path)
    count, video_pts = _decoded_video_timing(video)
    header = ["encoded_index", "presentation_timestamp_us", "camera_timestamp_ns",
              "camera_relative_ns", "relative_error_ns"]
    try:
        with frame_path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.reader(handle)
            if next(reader, None) != header:
                raise ValueError("unexpected CSV header")
            rows = [[int(value) for value in row] for row in reader]
        if any(len(row) != 5 for row in rows):
            raise ValueError("expected five integer columns")
    except (OSError, ValueError) as exc:
        raise ValueError(f"Invalid frame timing map {frame_path}: {exc}") from exc
    if len(rows) != count or timing.get("encoded_frame_count") != count:
        raise ValueError("Frame timing/decoded video frame count mismatch")
    if timing.get("camera_frame_count") != len(camera):
        raise ValueError("Manifest camera frame count mismatch")
    if [row[0] for row in rows] != list(range(count)):
        raise ValueError("Frame timing encoded indices must be consecutive starting at zero")
    pts, mapped = [r[1] for r in rows], [r[2] for r in rows]
    if any(b <= a for a, b in zip(pts, pts[1:])) or any(b <= a for a, b in zip(mapped, mapped[1:])):
        raise ValueError("Frame timing PTS and camera timestamps must be strictly monotonic")
    if any(abs(a - b) > 1 for a, b in zip(pts, video_pts)):
        raise ValueError("Frame timing PTS mismatch with video")
    camera_set = set(camera)
    if any(value not in camera_set for value in mapped):
        raise ValueError("Frame timing camera timestamp not found in camera timestamps")
    camera_indices = {value: index for index, value in enumerate(camera)}
    offset = timing.get("estimated_offset_ns")
    if offset is not None and (isinstance(offset, bool) or not isinstance(offset, int)):
        raise ValueError("Manifest estimated offset must be an integer")
    for key, expected in (("matched_count", count), ("extra_encoded_count", 0)):
        if key in timing and timing[key] != expected:
            raise ValueError(f"Manifest {key} mismatch")
    if "match_ratio" in timing and (
        not isinstance(timing["match_ratio"], (int, float))
        or not np.isfinite(timing["match_ratio"]) or timing["match_ratio"] != 1.0
    ):
        raise ValueError("Manifest match ratio does not match the complete frame map")
    errors = []
    offset_errors = []
    for i, row in enumerate(rows):
        relative = mapped[i] - mapped[0]
        error = relative - (pts[i] - pts[0]) * 1000
        if row[3] != relative or row[4] != error:
            raise ValueError("Frame timing camera relative timestamp or residual mismatch")
        camera_index = camera_indices[mapped[i]]
        spacings = []
        if camera_index:
            spacings.append(camera[camera_index] - camera[camera_index - 1])
        if camera_index + 1 < len(camera):
            spacings.append(camera[camera_index + 1] - camera[camera_index])
        if i:
            spacings.append((pts[i] - pts[i - 1]) * 1000)
        if i + 1 < count:
            spacings.append((pts[i + 1] - pts[i]) * 1000)
        spacing = min(spacings)
        if abs(error) * 2 >= spacing:
            raise ValueError("Frame timing residual exceeds half-frame tolerance")
        if offset is not None and abs(mapped[i] - pts[i] * 1000 - offset) * 2 >= spacing:
            raise ValueError("Frame timing residual exceeds tolerance for manifest offset")
        errors.append(abs(error))
        offset_errors.append(abs(mapped[i] - pts[i] * 1000 - offset) if offset is not None else abs(error))
    if "max_relative_error_ns" in timing and timing["max_relative_error_ns"] != max(errors):
        raise ValueError("Manifest maximum residual mismatch")
    ordered_errors = sorted(offset_errors)
    for key in ("median_residual_ns", "p95_residual_ns", "max_residual_ns", "half_frame_tolerance_ns"):
        if key in timing:
            value = timing[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
                raise ValueError(f"Invalid manifest {key}")
            if key == "max_residual_ns" and value != max(ordered_errors):
                raise ValueError("Manifest maximum residual mismatch")
            if key in ("median_residual_ns", "p95_residual_ns"):
                quantile = 0.5 if key == "median_residual_ns" else 0.95
                position = quantile * (count - 1)
                low, high = ordered_errors[int(position)], ordered_errors[int(np.ceil(position))]
                if not low <= value <= high:
                    raise ValueError(f"Manifest {key} mismatch")
            if key == "half_frame_tolerance_ns" and (value == 0 or max(ordered_errors) >= value):
                raise ValueError("Manifest half-frame tolerance is not satisfied")
    for name, sensor in (("Accelerometer", accel_t), ("Gyroscope", gyro_t)):
        if int(sensor[0]) > mapped[0] or int(sensor[-1]) < mapped[-1]:
            raise ValueError(f"{name} timestamps do not overlap and bracket every camera frame")
    return ResolvedCapture(video, root, "video", (), gyro_t, gyro_xyz, accel_t, accel_xyz,
                           np.asarray(mapped, dtype=np.int64), "opencamera_video",
                           "sensor_ns", tuple(warnings))


def _rgb_video(video: Path, root: Path, source: str, warnings: tuple[str, ...] = ()) -> ResolvedCapture:
    reader = VideoReader(video)
    try:
        reported_count, fps = reader.frame_count, reader.fps
        frame_count = 0
        while True:
            ok, frame = reader._cap.read()
            if not ok or frame is None:
                break
            frame_count += 1
    finally:
        reader.close()
    if not frame_count or frame_count != reported_count:
        raise ValueError(
            f"Video frame count mismatch: {frame_count} decoded, {reported_count} reported"
        )
    frame_ts = np.arange(frame_count, dtype=np.float64) * (1e9 / fps)
    empty_t = np.empty(0, dtype=np.float64)
    empty_xyz = np.empty((0, 3), dtype=np.float64)
    return ResolvedCapture(video, root, "video", (), empty_t, empty_xyz, empty_t.copy(),
                           empty_xyz.copy(), frame_ts, source, "media_pts_ordinal", warnings)


def resolve_capture(
    input_path: Path,
) -> ResolvedCapture:
    """Resolve Sensor Logger/OpenCamera ZIP, folder, or video into one capture object."""
    work_path, package_root = _prepare_work_path(Path(input_path).expanduser().resolve())
    search_root = package_root if package_root.is_dir() else package_root.parent
    capture_manifest = _read_capture_manifest(search_root, work_path.is_file())

    if capture_manifest is not None:
        manifest_path, manifest = capture_manifest
        root = manifest_path.parent
        files = manifest.get("files")
        listed_videos = []
        if isinstance(files, list):
            for item in files:
                if not isinstance(item, str) or Path(item).suffix.lower() not in VIDEO_SUFFIXES:
                    continue
                candidate = (root / item).resolve()
                try:
                    candidate.relative_to(root.resolve())
                except ValueError as exc:
                    raise ValueError(f"Unsafe manifest video path: {item}") from exc
                listed_videos.append(candidate)
            if len(listed_videos) != 1:
                raise ValueError("Manifest must list exactly one video")
        video = (
            work_path if work_path.is_file() and work_path.suffix.lower() in VIDEO_SUFFIXES
            else listed_videos[0] if listed_videos
            else next((p for p in sorted(root.rglob("*"))
                       if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES), None)
        )
        if video is None or not video.is_file():
            raise FileNotFoundError("OpenCamera3D manifest package has no video")
        return _resolve_manifest_capture(video, root, manifest)

    sensor_gyro = next(search_root.rglob("Gyroscope.csv"), None)
    sensor_accel = next(search_root.rglob("Accelerometer.csv"), None)
    sensor_logger = sensor_gyro is not None and sensor_accel is not None
    if (sensor_gyro is None) != (sensor_accel is None):
        raise FileNotFoundError(
            "Incomplete Sensor Logger package: both Gyroscope.csv and Accelerometer.csv are required"
        )
    image_paths = sorted_camera_images(search_root) if sensor_logger else []

    if sensor_logger:
        gyro_t, gyro_xyz = _load_sensor_logger_imu(sensor_gyro)
        accel_t, accel_xyz = _load_sensor_logger_imu(sensor_accel)
        if image_paths:
            frame_ts = np.asarray([parse_image_timestamp_ns(p) for p in image_paths], dtype=np.float64)
            if np.any(np.diff(frame_ts) <= 0):
                raise ValueError("Camera image timestamps are not strictly increasing after normalization")
            return ResolvedCapture(
                image_paths[0].parent, search_root, "image_sequence", tuple(image_paths),
                gyro_t, gyro_xyz, accel_t, accel_xyz, frame_ts, "sensor_logger_sequence",
            )
        videos = sorted(
            [p for p in search_root.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES],
            key=lambda p: str(p).casefold(),
        )
        if not videos:
            raise FileNotFoundError(f"No Camera/*.jpg or .mp4/.mov found in Sensor Logger package: {input_path}")
        video = videos[0]
        frame_ts = _synthesize_frame_timestamps(video, gyro_t[0], gyro_t[-1])
        return ResolvedCapture(
            video, search_root, "video", (), gyro_t, gyro_xyz, accel_t, accel_xyz,
            frame_ts, "sensor_logger_video",
        )

    rgb_only_images = sorted_uninstrumented_images(search_root)
    if work_path.is_dir() and rgb_only_images and sensor_gyro is None and sensor_accel is None:
        if len(rgb_only_images) < 2:
            raise ValueError(
                f"RGB-only image directory needs at least two frames: {input_path}"
            )
        ordinal_ns = np.arange(len(rgb_only_images), dtype=np.float64) * 1e9
        empty_t = np.empty(0, dtype=np.float64)
        empty_xyz = np.empty((0, 3), dtype=np.float64)
        return ResolvedCapture(
            rgb_only_images[0].parent,
            search_root,
            "image_sequence",
            tuple(rgb_only_images),
            empty_t,
            empty_xyz,
            empty_t.copy(),
            empty_xyz.copy(),
            ordinal_ns,
            "rgb_only_sequence",
            "ordinal",
        )

    video = (
        work_path
        if work_path.is_file() and work_path.suffix.lower() in VIDEO_SUFFIXES
        else next(
            (
                p
                for p in sorted(search_root.rglob("*"), key=lambda x: str(x).casefold())
                if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES
            ),
            None,
        )
    )
    if video is None:
        raise FileNotFoundError(
            f"No supported video/image package or Sensor Logger CSVs found at {input_path}"
        )

    stem = video.stem
    gyro_candidates = list(video.parent.glob(f"{stem}*_gyro.csv"))
    accel_candidates = list(video.parent.glob(f"{stem}*_accel.csv"))
    if not gyro_candidates or not accel_candidates:
        gyro_candidates = list(search_root.rglob(f"{stem}*_gyro.csv"))
        accel_candidates = list(search_root.rglob(f"{stem}*_accel.csv"))
    if not gyro_candidates and not accel_candidates:
        return _rgb_video(video, search_root, "rgb_only_sequence")
    if not gyro_candidates or not accel_candidates:
        raise FileNotFoundError(
            f"OpenCamera Sensors IMU CSVs missing beside {video}; expected {stem}_gyro.csv and {stem}_accel.csv"
        )
    gyro_t, gyro_xyz = _load_headerless_imu(gyro_candidates[0])
    accel_t, accel_xyz = _load_headerless_imu(accel_candidates[0])
    timestamp_paths = list(video.parent.glob(f"{stem}*_timestamps.csv")) + list(
        search_root.rglob(f"{stem}*_timestamps.csv")
    )
    if not timestamp_paths:
        raise FileNotFoundError(
            f"OpenCamera synchronized capture is missing per-frame timestamps beside {video}; "
            "refusing to synthesize IMU/frame correspondence."
        )
    frame_ts = load_timestamps_csv(timestamp_paths[0])
    video_reader = VideoReader(video)
    try:
        video_frame_count = video_reader.frame_count
    finally:
        video_reader.close()
    if len(frame_ts) != video_frame_count:
        raise ValueError(
            f"OpenCamera timestamp/frame mismatch: {len(frame_ts)} capture timestamps "
            f"for {video_frame_count} encoded video frames"
        )
    if frame_ts[0] > accel_t[-1] or frame_ts[-1] < accel_t[0]:
        raise ValueError("Accelerometer timestamps do not overlap encoded camera frames")
    if frame_ts[0] > gyro_t[-1] or frame_ts[-1] < gyro_t[0]:
        raise ValueError("Gyroscope timestamps do not overlap encoded camera frames")
    if frame_ts[0] < accel_t[0] or frame_ts[-1] > accel_t[-1]:
        raise ValueError("Accelerometer samples do not cover every camera frame timestamp")
    if frame_ts[0] < gyro_t[0] or frame_ts[-1] > gyro_t[-1]:
        raise ValueError("Gyroscope samples do not cover every camera frame timestamp")
    return ResolvedCapture(
        video, search_root, "video", (), gyro_t, gyro_xyz, accel_t, accel_xyz,
        frame_ts, "opencamera_video",
    )


def resolve_capture_package(
    input_path: Path,
) -> tuple[Path, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Backward-compatible tuple API. Use ``resolve_capture`` for the typed source."""
    capture = resolve_capture(input_path)
    return (
        capture.media_path,
        capture.gyro_t_ns,
        capture.gyro_xyz,
        capture.accel_t_ns,
        capture.accel_xyz,
        capture.frame_t_ns,
    )


def estimate_gravity_tilt_deg(accel_xyz: np.ndarray, window: int = 25) -> tuple[np.ndarray, np.ndarray]:
    if len(accel_xyz) == 0:
        raise ValueError("Cannot estimate tilt from an empty accelerometer stream")
    win = min(max(1, window), len(accel_xyz))
    kernel = np.ones(win, dtype=np.float64) / win
    gravity = np.column_stack([np.convolve(accel_xyz[:, axis], kernel, mode="same") for axis in range(3)])
    norms = np.linalg.norm(gravity, axis=1, keepdims=True) + 1e-8
    unit = gravity / norms
    median = np.median(unit, axis=0)
    median /= np.linalg.norm(median) + 1e-8
    tilt = np.degrees(np.arccos(np.clip(unit @ median, -1.0, 1.0)))
    return tilt, np.linalg.norm(accel_xyz - gravity, axis=1)


def angular_distance_deg(a: np.ndarray, b: float) -> np.ndarray:
    return np.abs((np.asarray(a) - b + 180.0) % 360.0 - 180.0)


def frame_quality_score(frame: np.ndarray) -> tuple[float, float]:
    h, w = frame.shape[:2]
    scale = min(1.0, 480.0 / max(h, w))
    small = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    sh, sw = gray.shape
    margin_y, margin_x = max(2, int(sh * 0.06)), max(2, int(sw * 0.06))
    edges = np.abs(cv2.Sobel(gray, cv2.CV_64F, 1, 1, ksize=3))
    center = float(np.mean(edges[margin_y:-margin_y, margin_x:-margin_x])) + 1e-6
    return sharpness, min(2.0, center / (float(np.mean(edges)) + 1e-6))


def handheld_orientation(capture: ResolvedCapture, frame_ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Integrate rotation about gravity; phone pitch is only a proxy for object elevation."""
    accel = capture.accel_xyz
    win = min(25, len(accel))
    kernel = np.ones(win) / win
    gravity = np.column_stack([np.convolve(accel[:, i], kernel, mode="same") for i in range(3)])
    gravity /= np.maximum(np.linalg.norm(gravity, axis=1, keepdims=True), 1e-9)
    gyro_gravity = align_sensor_samples(capture.gyro_t_ns, capture.accel_t_ns, gravity)
    gyro_gravity /= np.maximum(np.linalg.norm(gyro_gravity, axis=1, keepdims=True), 1e-9)
    projected = np.sum(capture.gyro_xyz * gyro_gravity, axis=1)
    magnitude = np.linalg.norm(capture.gyro_xyz, axis=1)
    quiet = magnitude <= np.percentile(magnitude, 10)
    bias = float(np.median(projected[quiet]))
    dt = np.diff(capture.gyro_t_ns, prepend=capture.gyro_t_ns[0]) * 1e-9
    yaw = np.cumsum((projected - bias) * dt) * (180.0 / np.pi)
    frame_yaw = np.interp(frame_ts, capture.gyro_t_ns, yaw)
    if frame_yaw[-1] < frame_yaw[0]:
        frame_yaw = -frame_yaw
    frame_gravity = align_sensor_samples(frame_ts, capture.accel_t_ns, gravity)
    frame_gravity /= np.maximum(np.linalg.norm(frame_gravity, axis=1, keepdims=True), 1e-9)
    elevation = np.degrees(np.arcsin(np.clip(frame_gravity[:, 2], -1, 1)))
    return frame_yaw, elevation


def select_handheld_four(
    yaw: np.ndarray, elevation: np.ndarray, sharpness: np.ndarray,
    gyro_magnitude: np.ndarray, scored: np.ndarray, hand: np.ndarray,
    tilt_tol_deg: float = 15.0,
) -> tuple[list[int], dict]:
    """Select four distinct views, prioritizing cyclic spacing over appearance."""
    available = np.flatnonzero(scored & ~hand)
    if len(available) < 4:
        raise RuntimeError("Handheld selection requires at least four scored, non-hand frames")
    median = max(float(np.median(sharpness[available])), 1e-9)
    sharp_rel = sharpness / median
    valid = available[(sharp_rel[available] >= 0.7) & (gyro_magnitude[available] <= 0.6)]
    relaxed = len(valid) < 4
    if relaxed:
        valid = available
    best_key, best = None, None
    for phase in np.arange(0.0, 90.0, 1.0):
        groups = []
        for offset in (0, 90, 180, 270):
            errors = angular_distance_deg(yaw[valid], phase + offset)
            rank = (np.maximum(errors - 10.0, 0) * 5 + errors * 0.2
                    + 0.3 * np.abs(elevation[valid]) - np.minimum(sharp_rel[valid], 3))
            groups.append(valid[np.argsort(rank)[:min(5, len(valid))]])
        import itertools
        for quartet in itertools.product(*groups):
            if len(set(quartet)) < 4:
                continue
            angles = np.mod(yaw[list(quartet)], 360.0)
            forward = np.mod(np.diff(angles), 360.0)
            if float(np.sum(forward)) > 360.0:
                continue
            gaps = np.append(forward, 360.0 - float(np.sum(forward)))
            error = np.abs(gaps - 90.0)
            feasible = bool(np.all(error <= 20.0))
            selected_elevation = elevation[list(quartet)]
            key = (not feasible, float(np.ptp(selected_elevation)) > tilt_tol_deg,
                   float(np.max(error)) if not feasible else 0.0,
                   float(np.mean(np.abs(selected_elevation))), float(np.max(error)),
                   -float(np.mean(np.minimum(sharp_rel[list(quartet)], 3))))
            if best_key is None or key < best_key:
                best_key, best = key, (list(map(int, quartet)), gaps.tolist())
    if best is None:
        raise RuntimeError("Could not form four distinct cyclic handheld views")
    indices, gaps = best
    return indices, {
        "method": "gravity_projected_gyro_handheld",
        "yaw_deg": [round(float(yaw[i]), 2) for i in indices],
        "elevation_deg": [round(float(elevation[i]), 2) for i in indices],
        "sharpness_relative": [round(float(sharp_rel[i]), 3) for i in indices],
        "gyro_magnitude_rad_s": [round(float(gyro_magnitude[i]), 3) for i in indices],
        "spacing_deg_cyclic": [round(float(x), 2) for x in gaps],
        "spacing_90_plus_minus_20_met": bool(best_key[0] is False),
        "quality_thresholds_relaxed": relaxed,
        "candidate_count": int(len(valid)),
        "limitations": ["Integrated phone yaw can drift and is not measured orbit azimuth.",
                        "Gravity-derived phone depression assumes the subject is centered.",
                        "Skin-colour hand detection is approximate; inspect frames visually."],
    }


def score_handheld_frames(reader: FrameReader, count: int, stride: int,
                          frame_ts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sharpness = np.zeros(count)
    skin = np.zeros(count)
    scored = np.zeros(count, dtype=bool)
    candidate_indices = set(range(0, count, max(1, stride)))
    if count >= 4:
        for supplement in np.linspace(0, count - 1, 4, dtype=int).tolist():
            if len(candidate_indices) >= 4:
                break
            candidate_indices.add(int(supplement))
    for index in sorted(candidate_indices):
        frame = reader.read(index)
        sharpness[index], _ = frame_quality_score(frame)
        small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        mask = ((hsv[:, :, 0] <= 20) & (hsv[:, :, 1] >= 40) &
                (hsv[:, :, 2] >= 70))
        skin[index] = float(np.mean(mask))
        scored[index] = True
    early = scored & (frame_ts < frame_ts[0] + max(1.0, (frame_ts[-1] - frame_ts[0]) * 1e-9 - 3.0) * 1e9)
    baseline = float(np.median(skin[early])) if np.any(early) else 0.0
    hand = scored & (frame_ts >= frame_ts[-1] - 3e9) & (skin > max(0.16, baseline + 0.05))
    return sharpness, scored, hand


def estimate_turntable_visual_yaw(
    reader: FrameReader, total_frames: int, stride: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sharpness = np.zeros(total_frames, dtype=np.float64)
    center_score = np.ones(total_frames, dtype=np.float64)
    scored = np.zeros(total_frames, dtype=bool)
    dx = np.zeros(total_frames, dtype=np.float64)
    sample_indices = list(range(0, total_frames, max(1, stride)))
    previous_gray: np.ndarray | None = None

    for index in sample_indices:
        frame = reader.read(index)
        sharpness[index], center_score[index] = frame_quality_score(frame)
        scored[index] = True
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if previous_gray is not None:
            if gray.shape != previous_gray.shape:
                raise ValueError("Image sequence frames must have consistent dimensions")
            diff = cv2.absdiff(previous_gray, gray)
            _, mask = cv2.threshold(diff, 10, 255, cv2.THRESH_BINARY)
            mask = cv2.dilate(mask, np.ones((7, 7), np.uint8), iterations=1)
            points = cv2.goodFeaturesToTrack(previous_gray, 120, 0.01, 8, mask=mask)
            if points is not None and len(points) >= 4:
                nxt, status, _ = cv2.calcOpticalFlowPyrLK(previous_gray, gray, points, None)
                good = status.reshape(-1) == 1
                if np.any(good):
                    flow = nxt[good, 0, 0] - points[good, 0, 0]
                    median = float(np.median(flow))
                    if abs(median) > 0.4:
                        dx[index] = median
        previous_gray = gray

    valid = np.flatnonzero(scored)
    if len(valid) < 2:
        yaw = np.zeros(total_frames, dtype=np.float64)
        yaw[valid] = np.linspace(0.0, 360.0, len(valid), endpoint=False)
        return yaw, sharpness, center_score, scored
    active = np.abs(dx[valid]) > 0.4
    if np.sum(active) < 2:
        yaw = np.interp(
            np.arange(total_frames),
            valid,
            np.linspace(0.0, 359.99, len(valid)),
        )
        return yaw, sharpness, center_score, scored
    first = int(valid[np.flatnonzero(active)[0]])
    last = int(valid[np.flatnonzero(active)[-1]])
    sign = 1.0 if np.sum(dx[first : last + 1]) >= 0 else -1.0
    cumulative = np.cumsum(np.maximum(0.0, dx * sign))
    span = max(1e-9, cumulative[last] - cumulative[first])
    yaw = np.clip((cumulative - cumulative[first]) / span, 0.0, 1.0) * 359.99
    return yaw, sharpness, center_score, scored


def select_four_keyframes(
    reader: FrameReader,
    yaw_deg: np.ndarray,
    sharpness: np.ndarray,
    center_score: np.ndarray,
    scored_mask: np.ndarray,
    frame_shake: np.ndarray,
    phase_step: int = 2,
    angle_tol_deg: float = 10.0,
) -> tuple[list[int], float]:
    valid = np.flatnonzero(scored_mask)
    if len(valid) == 0:
        raise RuntimeError("No frames were decoded for keyframe selection")
    median_sharp = max(1e-9, float(np.median(sharpness[valid])))
    quality = (sharpness / median_sharp) * center_score / (1.0 + frame_shake)
    best, best_score = [], -np.inf
    for phase in range(0, 90, max(1, phase_step)):
        quartet: list[int] = []
        score = 0.0
        for offset in (0.0, 90.0, 180.0, 270.0):
            errors = angular_distance_deg(yaw_deg[valid], (phase + offset) % 360.0)
            in_window = np.flatnonzero(errors <= angle_tol_deg)
            if len(in_window):
                candidate = valid[in_window]
                weights = np.exp(-0.5 * (errors[in_window] / max(1.0, angle_tol_deg / 2)) ** 2)
                local = quality[candidate] * weights
                winner = int(candidate[int(np.argmax(local))])
                score += float(np.max(local))
            else:
                winner = int(valid[int(np.argmin(errors))])
                score += float(quality[winner]) - 0.1 * float(np.min(errors))
            quartet.append(winner)
        if score > best_score:
            best, best_score = quartet, score
    while len(best) < 4:
        best.append(best[-1] if best else int(valid[0]))
    if len(best) != 4:
        raise RuntimeError("Angular keyframe optimization did not return four frames")
    for index in best:
        reader.read(index)
    return best, best_score


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract a 4-view quartet from a capture package.")
    parser.add_argument("capture", type=Path)
    parser.add_argument("--out", type=Path, default=Path("."))
    parser.add_argument("--mode", choices=["auto", "orbit", "turntable"], default="auto")
    parser.add_argument("--tilt-tol-deg", type=float, default=15.0)
    parser.add_argument("--sample-stride", type=int, default=2)
    args = parser.parse_args()

    capture = resolve_capture(args.capture)
    reader = capture.open_reader()
    try:
        tilt, shake = estimate_gravity_tilt_deg(capture.accel_xyz)
        frame_shake = align_sensor_samples(capture.frame_t_ns, capture.accel_t_ns, shake[:, None].repeat(3, axis=1))[:, 0]
        total = min(reader.frame_count, len(capture.frame_t_ns))
        mode = args.mode
        if mode == "auto":
            auto_yaw, _ = handheld_orientation(capture, capture.frame_t_ns[:total])
            mode = "orbit" if np.ptp(auto_yaw) >= 45.0 else "turntable"

        if mode == "turntable":
            yaw, sharp, center, scored = estimate_turntable_visual_yaw(reader, total, args.sample_stride)
            indices, _ = select_four_keyframes(
                reader, yaw[:total], sharp[:total], center[:total], scored[:total], frame_shake[:total]
            )
        else:
            frame_ts = capture.frame_t_ns[:total]
            yaw, elevation = handheld_orientation(capture, frame_ts)
            sharp, scored, hand = score_handheld_frames(reader, total, args.sample_stride, frame_ts)
            gyro = align_sensor_samples(frame_ts, capture.gyro_t_ns, capture.gyro_xyz)
            indices, info = select_handheld_four(
                yaw, elevation, sharp, np.linalg.norm(gyro, axis=1), scored, hand, args.tilt_tol_deg
            )
            print(json.dumps(info, indent=2))
        args.out.mkdir(parents=True, exist_ok=True)
        for name, index in zip(("front", "left", "back", "right"), indices):
            if not cv2.imwrite(str(args.out / f"{name}.png"), reader.read(index)):
                raise RuntimeError(f"Failed to write keyframe {name}")
    finally:
        reader.close()


if __name__ == "__main__":
    main()
