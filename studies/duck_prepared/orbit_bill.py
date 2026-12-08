"""Frozen duck-specific appearance proxy on the exact image grid being scored."""

import cv2
import numpy as np


def bill_bbox_xyxy(image_bgr, mask_u8):
    if image_bgr is None or mask_u8 is None or image_bgr.shape[:2] != mask_u8.shape:
        raise ValueError("Missing or mismatched bill-proxy image and mask")
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    orange = (mask_u8 > 127) & (hsv[:, :, 0] <= 16) & (hsv[:, :, 1] > 145) & (hsv[:, :, 2] > 90)
    count, _, stats, _ = cv2.connectedComponentsWithStats(orange.astype("B"), connectivity=8)
    if count < 2:
        return None
    x, y, w, h, area = map(int, stats[1 + np.argmax(stats[1:, 4])])
    return [x, y, x + w, y + h] if area >= 18 else None


def annotate(data):
    missing = []
    for row in data["frames"]:
        if row.get("status", "ok") != "ok":
            continue
        image = cv2.imread(row["image"], cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        mask = cv2.imread(row["mask"], cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
        box = bill_bbox_xyxy(image, mask)
        if box is None:
            row.pop("bill_bbox_xyxy", None)
            missing.append(row["encoded_index"])
        else:
            row["bill_bbox_xyxy"] = box
    data.update(bill_undetected_indices=missing,
                bill_annotation="Frozen orange-component proxy; half-open native xyxy; missing not imputed.")
    return data
