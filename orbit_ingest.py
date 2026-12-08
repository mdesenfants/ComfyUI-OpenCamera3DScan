"""Freeze display-oriented frames and synchronized sensor observations at native cadence."""

import argparse
import json
import os
from pathlib import Path
import zipfile

import cv2
import numpy as np

from extract_orbit_keyframes import resolve_capture, _safe_extract_zip
from orbit_batch import digest, write_json


def unpack(source, out):
    target = out / "media"
    marker = out / "media.json"
    if marker.is_file():
        files = json.loads(marker.read_text())
        if all((target / name).is_file() and digest(target / name) == sha
               for name, sha in files.items()):
            return target
        raise ValueError("Frozen media changed; do not resume in the corrupted cache")
    with zipfile.ZipFile(source) as archive:
        members = archive.infolist()
        if len(members) > 1024 or sum(i.file_size for i in members) > 16 * 1024**3:
            raise ValueError("Capture exceeds the 1024-member / 16 GiB unpack limit")
    _safe_extract_zip(source, target)
    write_json(marker, {p.relative_to(target).as_posix(): digest(p)
                        for p in target.rglob("*") if p.is_file()})
    return target


def ingest(source: Path, out: Path):
    capture = resolve_capture(unpack(source, out) if source.suffix.lower() == ".zip" else source)
    if capture.media_kind != "video":
        raise ValueError("Full-cadence orbit ingest requires video")
    cap = cv2.VideoCapture(str(capture.media_path), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise RuntimeError("FFmpeg video decoder unavailable")
    if not cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1):
        raise RuntimeError("Cannot enable display rotation")
    rotation = int(cap.get(cv2.CAP_PROP_ORIENTATION_META))
    frames = out / "frames"
    frames.mkdir(exist_ok=True)
    checkpoint = out / "ingest_checkpoint.json"
    old = json.loads(checkpoint.read_text()) if checkpoint.exists() else []
    rows = []
    try:
        for index, timestamp in enumerate(capture.frame_t_ns):
            ok, image = cap.read()
            if not ok:
                raise RuntimeError(f"Decode stopped before timing row {index}")
            filename = f"image_{index:06d}.jpg"
            target = frames / filename
            if index < len(old) and target.is_file() and old[index]["sha256"] == digest(target):
                rows.append(old[index])
                continue
            success, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 96])
            if not success:
                raise RuntimeError(f"Cannot encode cached frame {index}")
            tmp = frames / (filename + ".part")
            tmp.write_bytes(data)
            os.replace(tmp, target)
            row = {"index": index, "file": filename, "sha256": digest(target),
                   "timestamp_ns": int(timestamp), "width": image.shape[1], "height": image.shape[0]}
            if capture.imu_available:
                for name, ts, xyz in (("gyro_rad_s", capture.gyro_t_ns, capture.gyro_xyz),
                                      ("accelerometer_m_s2", capture.accel_t_ns, capture.accel_xyz)):
                    if not ts[0] <= timestamp <= ts[-1]:
                        raise ValueError(f"Uncovered {name} timestamp at frame {index}")
                    row[name] = [float(np.interp(timestamp, ts, xyz[:, i])) for i in range(3)]
            rows.append(row)
            if len(rows) % 32 == 0:
                write_json(checkpoint, rows)
        if cap.read()[0]:
            raise ValueError("More decoded frames than timing rows")
    finally:
        cap.release()
    write_json(checkpoint, rows)
    write_json(out / "capture.json", {"capture_sha256": digest(source), "count": len(rows),
               "display_rotation_clockwise": rotation, "source_type": capture.source_type,
               "time_basis": capture.timestamp_basis, "imu_available": capture.imu_available,
               "warnings": capture.warnings, "cache": "native-size JPEG quality 96; not lossless",
               "frames": rows})


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--capture", type=Path, required=True)
    args.add_argument("--stage-dir", type=Path, required=True)
    opts = args.parse_args()
    ingest(opts.capture, opts.stage_dir)
