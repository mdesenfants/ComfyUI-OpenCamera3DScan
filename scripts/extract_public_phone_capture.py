#!/usr/bin/env python3
"""Range-extract 24 paired Samsung S21 image/IMU records into a Sensor Logger-shaped package."""

from __future__ import annotations

import csv
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image
from remotezip import RemoteZip

URL = (
    "https://huggingface.co/datasets/simorautiainen/"
    "moving-in-messy-apartment-video-with-imu/resolve/main/"
    "data_1714767956.zip"
)
PREFIX = "data_1714767956"
MAX_BYTES = 200_000_000


def read_u64(blob: bytes) -> int:
    if len(blob) != 8:
        raise ValueError(f"Timestamp record has {len(blob)} bytes, expected 8")
    return int(struct.unpack("Q", blob)[0])


def read_xyz(blob: bytes) -> tuple[float, float, float]:
    if len(blob) != 12:
        raise ValueError(f"Sensor record has {len(blob)} bytes, expected 12")
    return tuple(float(value) for value in struct.unpack("fff", blob))


def read_image(blob: bytes) -> Image.Image:
    if len(blob) < 16:
        raise ValueError("Image record is too short")
    width, height, channels, data_size = struct.unpack("iiii", blob[:16])
    data = blob[16 : 16 + data_size]
    trailer = blob[16 + data_size :]
    if width <= 0 or height <= 0 or channels not in {3, 4} or len(data) != data_size:
        raise ValueError(
            f"Invalid image header width={width}, height={height}, channels={channels}, "
            f"data_size={data_size}, actual={len(data)}"
        )
    if len(trailer) > 4:
        raise ValueError(f"Unexpected image trailer length {len(trailer)}")
    array = np.frombuffer(data, dtype=np.uint8).reshape((height, width, channels))
    image = Image.fromarray(array)
    return image.convert("RGB") if image.mode == "RGBA" else image


def extract(output: Path, count: int = 24) -> dict[str, object]:
    if count < 2 or count > 64:
        raise ValueError("count must be 2..64")
    with RemoteZip(URL) as archive:
        selected: dict[tuple[str, int], object] = {}
        for info in archive.infolist():
            base = info.filename.rsplit("/", 1)[-1]
            if not base.endswith(".bin"):
                continue
            stem = base[:-4]
            for prefix in ("image", "gyro", "accel", "timestamp"):
                if stem.startswith(prefix):
                    try:
                        index = int(stem[len(prefix) :])
                    except ValueError:
                        continue
                    if 1 <= index <= count:
                        selected[(prefix, index)] = info
                    break
        expected = {(prefix, index) for prefix in ("image", "gyro", "accel", "timestamp") for index in range(1, count + 1)}
        if set(selected) != expected:
            missing = sorted(expected - set(selected))
            raise RuntimeError(f"Remote ZIP is missing required records, first missing: {missing[:5]}")
        download_bytes = sum(info.file_size for info in selected.values())
        if download_bytes > MAX_BYTES:
            raise RuntimeError(
                f"Refusing ranged extraction of {download_bytes} bytes above {MAX_BYTES}"
            )

        camera_dir = output / "Camera"
        output.mkdir(parents=True, exist_ok=True)
        camera_dir.mkdir(exist_ok=True)
        gyro_rows, accel_rows, evidence = [], [], []
        prior_timestamp = -1
        for index in range(1, count + 1):
            blobs = {
                prefix: archive.read(selected[(prefix, index)].filename)
                for prefix in ("image", "gyro", "accel", "timestamp")
            }
            timestamp = read_u64(blobs["timestamp"])
            if timestamp <= prior_timestamp:
                raise ValueError(
                    f"Frame timestamps are not strictly increasing at frame {index}"
                )
            prior_timestamp = timestamp
            gyro = read_xyz(blobs["gyro"])
            accel = read_xyz(blobs["accel"])
            image = read_image(blobs["image"])
            image.save(camera_dir / f"{timestamp}.jpg", quality=100, subsampling=0)
            gyro_rows.append((timestamp, *gyro))
            accel_rows.append((timestamp, *accel))
            evidence.append(
                {
                    "index": index,
                    "timestamp_ns": timestamp,
                    "image_width": image.width,
                    "image_height": image.height,
                    "source_image_bytes": len(blobs["image"]),
                    "source_image_sha256": hashlib.sha256(blobs["image"]).hexdigest(),
                }
            )

    for filename, rows in (
        ("Gyroscope.csv", gyro_rows),
        ("Accelerometer.csv", accel_rows),
    ):
        with (output / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["time", "x", "y", "z"])
            writer.writerows(rows)
    manifest = {
        "schema_version": 1,
        "source": "simorautiainen/moving-in-messy-apartment-video-with-imu",
        "source_url": URL,
        "source_license": "MIT",
        "device": "Samsung Galaxy S21",
        "conversion": "raw paired binary image + gyroscope + accelerometer + timestamp -> JPEG/CSV",
        "selected_count": count,
        "requested_entries": count * 4,
        "ranged_source_bytes": download_bytes,
        "hardware_frame_sync_claimed": False,
        "notes": [
            "This is a format-conversion fixture, not a native Sensor Logger export.",
            "Each frame carries one paired IMU sample; it is not a 100Hz continuous stream.",
            "No capture-regime label or Pixel 10 behavior is inferred from this data.",
        ],
        "frames": evidence,
    }
    (output / "conversion_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=24)
    args = parser.parse_args()
    print(json.dumps(extract(args.output, args.count), indent=2))
