"""Shared, image-domain helpers for capture datasets (JSON reading and native image/mask pairs)."""

import json
from pathlib import Path

import cv2


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_pair(folder, index, image, mask):
    if image is None or mask is None or mask.shape != image.shape[:2]:
        raise ValueError(f"Image/mask missing or geometry mismatch at {index}")
    folder.mkdir(exist_ok=True, parents=True)
    a, b = folder / f"{index:04d}.jpg", folder / f"{index:04d}.png"
    if not cv2.imwrite(str(a), image, [cv2.IMWRITE_JPEG_QUALITY, 96]) or not cv2.imwrite(str(b), mask):
        raise OSError(f"Could not persist image/mask {index}")
    return {"encoded_index": index, "image": str(a.resolve()), "mask": str(b.resolve())}