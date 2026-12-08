"""Transfer frozen cameras, original RGB and mask evidence into one pinhole domain."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pycolmap

from orbit_batch import digest, write_json
from orbit_bill import annotate


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def cameras(bundle, width=336):
    original = next(iter(pycolmap.Reconstruction(bundle["fit_model"]).cameras.values()))
    pinhole = next(iter(pycolmap.Reconstruction(bundle["undistorted_model"]).cameras.values()))
    if original.model.name != "SIMPLE_RADIAL" or pinhole.model.name != "PINHOLE":
        raise ValueError("This transfer supports SIMPLE_RADIAL -> PINHOLE only")
    f, cx, cy, k = original.params
    fx, fy, px, py = pinhole.params
    height = round(width * pinhole.height / pinhole.width)
    K = np.array([[fx, 0, px], [0, fy, py], [0, 0, 1.]])
    K[:2] *= np.array([[width / pinhole.width], [height / pinhole.height]])
    # COLMAP uses (0.5, 0.5) for the first pixel center. OpenCV uses (0, 0).
    cv_k = K.copy()
    cv_k[:2, 2] -= .5
    raw_k = np.array([[f, 0, cx-.5], [0, f, cy-.5], [0, 0, 1.]])
    maps = cv2.initUndistortRectifyMap(raw_k, np.array([k, 0, 0, 0]), None,
                                      cv_k, (width, height), cv2.CV_32FC1)
    return (width, height), K, maps


def save_pair(folder, index, image, mask):
    if image is None or mask is None or mask.shape != image.shape[:2]:
        raise ValueError(f"Image/mask missing or geometry mismatch at {index}")
    folder.mkdir(exist_ok=True, parents=True)
    a, b = folder / f"{index:04d}.jpg", folder / f"{index:04d}.png"
    if not cv2.imwrite(str(a), image, [cv2.IMWRITE_JPEG_QUALITY, 96]) or not cv2.imwrite(str(b), mask):
        raise OSError(f"Could not persist image/mask {index}")
    return {"encoded_index": index, "image": str(a.resolve()), "mask": str(b.resolve())}


def prepare(bundle_path, capture_path, stage_dir, dense=None, masks=None, include_uncertain=False):
    b = read(bundle_path)
    ref = Path(b["split_guard"]).parent
    guard = read(b["split_guard"])
    split = read(ref / "split_and_transform_evidence.json")
    capture = read(capture_path)
    if guard["status"] != "pass" or guard["tested_overlaps"] or \
            digest(ref / "split_and_transform_evidence.json") != guard["source_split_sha256"] or \
            split["source_zip_sha256"] != capture["capture_sha256"]:
        raise ValueError("Capture or frozen source guard does not match")
    size, K, maps = cameras(b)
    train, val = [], []
    for r in b["frames"]:
        index = r["encoded_index"]
        key = "images/" + Path(r["source_fit_image"]).name
        if index not in guard["fit_indices"] or \
                digest(Path(r["source_fit_image"])) != guard["fit_file_sha256"][key]:
            raise ValueError(f"Fit frame {index} not present in frozen source guard")
        im = cv2.imread(r["image"])
        m = cv2.imread(r["mask"], 0)
        if im is None or m is None or im.shape[:2] != m.shape:
            raise ValueError(f"Unreadable fit pair {index}")
        row = save_pair(stage_dir / "fit", index, cv2.resize(im, size, interpolation=cv2.INTER_AREA),
                        cv2.resize(m, size, interpolation=cv2.INTER_NEAREST))
        row.update(extrinsic=r["extrinsic"], intrinsic=K.tolist(),
                   gyro_rate_rad_s=r["gyro_rate_rad_s"], depth_prior_index=r["depth_prior_index"])
        train.append(row)
    local = {r["encoded_index"]: r for r in read(ref / "split_localization.json")["validation"]["rows"]}
    eval_masks = {r["encoded_index"]: r for r in read(ref / "split_mask_audit.json")["rows"]
                  if r["split"] == "validation"}
    for index in split["validation_indices"]:
        pose = local.get(index, {})
        mask = eval_masks.get(index, {})
        block = next(i for i, (start, end) in enumerate(split["validation_blocks"])
                     if start <= index <= end)
        row = {"encoded_index": index, "block": block, "status": "ok"}
        if not pose.get("localized") or mask.get("status") != "ok":
            row["status"] = "unlocalized" if not pose.get("localized") else mask.get("status", "missing")
        else:
            path = ref / "splits" / "validation" / "original_images" / f"frame_{index:04d}.jpg"
            im = cv2.remap(cv2.imread(str(path)), *maps, cv2.INTER_LINEAR)
            m = cv2.remap(cv2.imread(mask["mask"], 0), *maps, cv2.INTER_NEAREST)
            E = np.eye(4)
            E[:3, :3] = cv2.Rodrigues(np.array(pose["rvec"]))[0]
            E[:3, 3] = pose["tvec"]
            row.update(save_pair(stage_dir / "validation", index, im, m),
                       extrinsic=E.tolist(), intrinsic=K.tolist(), mask_agreement=mask["agreement_iou"])
        val.append(row)
    if set(r["encoded_index"] for r in train) & set(r["encoded_index"] for r in val):
        raise ValueError("Fit/validation overlap")
    common = {"capture_sha256": capture["capture_sha256"], "width": size[0], "height": size[1],
              "K_convention": "COLMAP corner-origin; pixel centers at (x+.5,y+.5)",
              "ground_plane": b["ground_plane"], "fit_model": b["undistorted_model"],
              "depth_prior": b.get("depth_prior"),"uncertainty_units":"sfm_world_units","metric_scale":None}
    write_json(stage_dir / "train.json", annotate({**common, "role": "fit-only", "fit_scope": "train_only",
                                                   "frames": train}))
    write_json(stage_dir / "validation.json", annotate({**common, "role": "historical validation only", "frames": val}))
    if dense is not None and masks is not None:
        poses, mask_data = read(dense), read(masks)
        mask_rows = {r["encoded_index"]: r for r in mask_data["rows"]}
        all_rows, missing = [], []
        for r in poses["frames"]:
            index = r["encoded_index"]
            mask = mask_rows.get(index, {})
            allowed=("ok","uncertain") if include_uncertain else ("ok",)
            if not r["registered"] or mask.get("status") not in allowed:
                missing.append({"index": index, "pose": r["registered"], "mask": mask.get("status")})
                continue
            image = cv2.imread(str(capture_path.parent / "frames" / capture["frames"][index]["file"]))
            mask_file = (Path(masks).resolve().parent / mask["mask"]).resolve()
            if not mask_file.is_relative_to(Path(masks).resolve().parent):
                raise ValueError(f"Mask path outside frozen mask cache at {index}")
            if digest(mask_file) != mask["mask_sha256"] or mask["source_sha256"] != capture["frames"][index]["sha256"]:
                raise ValueError(f"Mask/source hash mismatch at {index}")
            m = cv2.imread(str(mask_file), 0)
            if m is None or image is None:
                raise ValueError(f"Missing dense pair {index}")
            if m.shape != image.shape[:2]:
                m = cv2.resize(m, image.shape[1::-1], interpolation=cv2.INTER_NEAREST)
            row = save_pair(stage_dir / "descriptive", index, cv2.remap(image, *maps, cv2.INTER_LINEAR),
                            cv2.remap(m, *maps, cv2.INTER_NEAREST))
            row.update(extrinsic=r["extrinsic"], intrinsic=K.tolist(),
                       spent=r["spent"], spent_or_buffer=r["spent_or_buffer"],
                       mask_status=mask["status"],mask_flags=mask.get("flags",[]),
                       gyro_rate_rad_s=float(np.linalg.norm(capture["frames"][index]["gyro_rad_s"])))
            all_rows.append(row)
        write_json(stage_dir / "descriptive.json", annotate({**common, "role": "all accepted; not validation",
                                                    "mask_policy":"ok_or_uncertain" if include_uncertain else "ok",
                                                    "frames": all_rows, "excluded": missing}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("bundle", "capture-json", "stage-dir", "poses", "masks"):
        p.add_argument("--"+name, type=Path, required=name not in ("poses", "masks"))
    p.add_argument("--include-uncertain",action="store_true",help="Descriptive dataset only; retain mask flags")
    a = p.parse_args()
    prepare(a.bundle, a.capture_json, a.stage_dir, a.poses, a.masks,a.include_uncertain)
