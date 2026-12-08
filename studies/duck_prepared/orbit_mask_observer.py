"""Local Stage 1 observer. No network, fitted geometry, or candidate renders at inference.

Run with the isolated Torch Python and --capture-json PATH --stage-dir PATH.
SAM2 uses a fresh color-derived box for every independent chunk. BiRefNet sees
only the current photograph: its masks never seed or correct propagation.
"""
from __future__ import annotations

import argparse
from collections import Counter
import contextlib
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

from orbit_batch import digest, exclusive, gpu_mib, write_json


ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "runtime" / "sam2-observer"
DUCK = ROOT / "android" / "evidence" / "duck"
ISO = DUCK / "isolation"
DUCK_HASH = "3888f98ae0b6cafec3db3705b0d148174b4b8536337523523e8cbad419e4f3bb"
SAM_HASH = "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69"
BI_HASH = "58f621f00f5d756097615970a88a791584600dcf7c45b18a0a6267535a1ebd3c"
SAM_REV = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
SAM_CARD = "https://huggingface.co/facebook/sam2.1-hiera-tiny/tree/de431c4043854a71d8101e17995dfe596bf101a5"
SCRIPT = Path(__file__).resolve()


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def png(p, image):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".writing.png")
    if not cv2.imwrite(str(tmp), image, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
        raise OSError(f"Could not write {p}")
    tmp.replace(p)
    return digest(p)


def photo(capture, row):
    if Path(row["file"]).name != row["file"]:
        raise ValueError("Frame file must be a basename")
    p = capture.parent / "frames" / row["file"]
    if not p.is_file():
        raise FileNotFoundError(p)
    blob = p.read_bytes()
    if hashlib.sha256(blob).hexdigest() != row["sha256"]:
        raise ValueError("Input JPEG digest mismatch")
    img = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None or list(img.shape[:2]) != [row["height"], row["width"]]:
        raise ValueError("Cannot decode frame in declared display domain")
    return img


def thumb(img):
    h, w = img.shape[:2]
    scale = min(1., 768 / max(h, w))
    return cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def color_prompt(img):
    """Single-frame duck-specific identity cue; no prior frame or mask."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    yellow = ((hue >= 11) & (hue <= 42) & (sat >= 100) & (val >= 50)).astype(np.uint8)
    clean = cv2.morphologyEx(yellow, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, centers = cv2.connectedComponentsWithStats(clean, 8)
    h, w = yellow.shape
    cand = []
    for k in range(1, n):
        x, y, bw, bh, area = map(int, stats[k])
        cx, cy = centers[k] / [w, h]
        if not (0.008 <= area / (w*h) <= .34 and .16 < cx < .84 and .12 < cy < .9
                and bw < .95*w and bh < .84*h and .23 < bw/bh < 2.8):
            continue
        compact = area / (bw * bh)
        if compact >= .23:
            cand.append((compact * np.sqrt(area) / (1 + 4*((cx-.5)**2+(cy-.5)**2)), k))
    if not cand:
        return yellow, None, None
    k = max(cand)[1]
    x, y, bw, bh, _ = map(int, stats[k])
    px, py = max(3, round(.10*bw)), max(3, round(.10*bh))
    return yellow, (labels == k).astype(np.uint8), [max(0, x-px), max(0, y-py),
                                                      min(w-1, x+bw+px), min(h-1, y+bh+py)]


def crop_biref(session, img):
    # Crop from photo color only (shared identity cue, not SAM input/output).
    from PIL import Image
    small = thumb(img)
    yellow, seed, box = color_prompt(small)
    h, w = small.shape[:2]
    if box:
        x, y, X, Y = box
        pad = round(.45 * max(X-x, Y-y))
        roi = [max(0, x-pad), max(0, y-pad), min(w, X+pad), min(h, Y+pad)]
    else:
        roi = [0, 0, w, h]
    H, W = img.shape[:2]
    x, y, X, Y = [round(v * s) for v, s in zip(roi, [W/w, H/h]*2)]
    rgb = Image.fromarray(cv2.cvtColor(img[y:Y, x:X], cv2.COLOR_BGR2RGB))
    inp = np.asarray(rgb.resize((1024, 1024), Image.Resampling.LANCZOS)).astype("float32")
    inp /= max(1., inp.max())
    inp -= np.array([.485, .456, .406], np.float32)
    inp /= np.array([.229, .224, .225], np.float32)
    z = session.run(None, {session.get_inputs()[0].name: inp.transpose(2, 0, 1)[None]})[0].squeeze()
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite BiRefNet output")
    a = 1. / (1. + np.exp(-z.clip(-60, 60)))
    if a.max()-a.min() < 1e-5:
        raise ValueError("Flat BiRefNet output")
    a = ((a-a.min())/(a.max()-a.min())*255).astype(np.uint8)
    hard = np.zeros((H, W), np.uint8)
    hard[y:Y, x:X] = np.asarray(Image.fromarray(a).resize((X-x, Y-y), Image.Resampling.LANCZOS)) >= 128
    n, labs, stats, _ = cv2.connectedComponentsWithStats(hard, 8)
    cue = cv2.resize(seed if seed is not None else yellow, (W, H), interpolation=cv2.INTER_NEAREST)
    votes = np.bincount(labs[cue != 0], minlength=n)
    plausible = [k for k in range(1, n) if .003 < stats[k, 4]/(H*W) < .45 and votes[k] > 0]
    if not plausible:
        raise ValueError("BiRefNet found no component overlapping duck color")
    k = max(plausible, key=lambda k: votes[k])
    support = votes[k] / float(stats[k, 4])
    return (labs == k).astype(np.uint8)*255, {"source_crop_xyxy": [x, y, X, Y],
            "color_support": round(support, 4), "status": "ok" if support >= .35 else "uncertain"}


def readable_artifact(root, row, field):
    if not row.get(field):
        return False
    p = (root / row[field]).resolve()
    return p.is_relative_to(root.resolve()) and p.is_file() and digest(p) == row.get(field+"_sha256")


def anchor_worker(args, data):
    import onnxruntime as ort
    if digest(args.biref_model) != BI_HASH:
        raise ValueError("Unrecognized BiRefNet checkpoint")
    so = ort.SessionOptions()
    so.intra_op_num_threads = args.cpu_threads
    so.inter_op_num_threads = 1
    so.enable_mem_pattern = False
    session = ort.InferenceSession(str(args.biref_model), sess_options=so, providers=["CPUExecutionProvider"])
    out = args.stage_dir
    plan = sorted(set(range(0, len(data["frames"]), args.anchor_every)) | {len(data["frames"])-1})
    code = fingerprint([inspect.getsource(f) for f in (photo, thumb, color_prompt,
                                                        crop_biref, anchor_worker, png)])
    key = fingerprint([digest(args.capture_json), BI_HASH, args.anchor_every, code, ort.__version__])
    records = []
    for i in plan:
        p = out / "anchors" / f"{i:06}.json"
        r = load(p) if p.is_file() else {}
        if r.get("key") != key or not readable_artifact(out, r, "mask"):
            r = {"encoded_index": i, "key": key, "depends_on_inclusive": [i, i], "mask": None}
            try:
                mask, stats = crop_biref(session, photo(args.capture_json, data["frames"][i]))
                rel = f"anchors/{i:06}.png"
                r.update(stats, mask=rel, mask_sha256=png(out/rel, mask))
            except Exception as exc:
                r.update(status="missing" if isinstance(exc, FileNotFoundError) else "failed",
                         error=str(exc))
            write_json(p, r)
        records.append(r)
        print(f"BiRefNet {i}: {r['status']}", flush=True)
    write_json(out/"anchors.json", {"key": key, "model_sha256": BI_HASH, "ort": ort.__version__,
                                    "code_sha256": code, "rows": records})


def roles_and_chunks(n, folds, legacy, length):
    indices = set(range(n))
    spent = set(folds["spent_indices"])
    expanded = set(folds["spent_or_buffer_indices"])
    if not spent <= expanded <= indices:
        raise ValueError("Invalid spent/buffer indices")
    roles = [[] for _ in range(n)]
    fold_ids = []
    for f in folds["folds"]:
        fid = f["fold"]
        if fid in fold_ids:
            raise ValueError("Duplicated fold")
        fold_ids.append(fid)
        used = expanded.copy()
        for key in ("train", "validation", "buffer"):
            group = set(f[key])
            if group & used or not group <= indices:
                raise ValueError(f"Overlapping or invalid {key} roles in fold {fid}")
            used |= group
            for i in group:
                roles[i].append(key)
        if used != indices:
            raise ValueError(f"Missing roles in fold {fid}")
    if not fold_ids:
        raise ValueError("No frozen angular folds")
    def blocks(name, margin):
        return {i for a, b in legacy.get(name, []) for i in range(max(0, a-margin), min(n, b+margin+1))}
    if legacy and (blocks("final_test_blocks", 0) != spent or
                   blocks("final_test_blocks", legacy["final_test_buffer_frames"]) != expanded):
        raise ValueError("Spent definitions disagree between fold and legacy manifests")
    v = blocks("validation_blocks", 0)
    vb = blocks("validation_blocks", legacy.get("validation_buffer_frames", 0))
    sigs = [(("spent" if i in spent else "spent_buffer" if i in expanded
              else "legacy_validation" if i in v else "legacy_validation_buffer" if i in vb
              else "unspent"), tuple(roles[i])) for i in range(n)]
    chunks = []
    for i, sig in enumerate(sigs):
        if not i or sig != sigs[i-1] or i-chunks[-1][0] >= length:
            chunks.append([i, i])
        else:
            chunks[-1][1] = i
    return sigs, chunks, fold_ids


def strong_seed(bgr):
    h, s, v = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV))
    H, W = h.shape
    # Saturated yellow separates the duck from the warmly illuminated table;
    # this cue selects the object, it does not define the output silhouette.
    key = ((h >= 17) & (h <= 42) & (s >= 150) & (v >= 55)).astype(np.uint8)
    key = cv2.morphologyEx(key, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labs, stats, centers = cv2.connectedComponentsWithStats(key, 8)
    options = []
    for k in range(1, n):
        x, y, w, h, area = map(int, stats[k])
        cx, cy = centers[k] / [W, H]
        if (.006 <= area / (W*H) <= .37 and .08 < cx < .92 and .10 < cy < .92
                and w < .96*W and h < .83*H and .18 < w/h < 3 and area/(w*h) >= .24):
            options.append((np.sqrt(area)*area/(w*h)/(1+5*((cx-.5)**2+(cy-.5)**2)), k))
    if not options:
        _, seed, box = color_prompt(bgr)
        return seed, box
    k = max(options)[1]
    x, y, w, h, _ = map(int, stats[k])
    return (labs == k).astype(np.uint8), [max(0, x-round(.22*w)), max(0, y-round(.22*h)),
            min(W-1, x+w+round(.22*w)), min(H-1, y+h+round(.22*h))]


def fallback(img):
    small = thumb(img)
    seed, box = strong_seed(small)
    if box is None:
        raise ValueError("No plausible duck-color component")
    x, y, X, Y = box
    roi = small[y:Y+1, x:X+1]
    k = seed[y:Y+1, x:X+1]
    labels = np.zeros_like(k)
    labels[cv2.dilate(k, np.ones((17, 17), np.uint8)) != 0] = cv2.GC_PR_BGD
    labels[cv2.dilate(k, np.ones((7, 7), np.uint8)) != 0] = cv2.GC_PR_FGD
    labels[cv2.erode(k, np.ones((3, 3), np.uint8)) != 0] = cv2.GC_FGD
    cv2.setRNGSeed(17)
    cv2.grabCut(roi, labels, None, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_MASK)
    mask = np.zeros_like(seed)
    mask[y:Y+1, x:X+1] = (labels % 2)*255
    return cv2.resize(mask, img.shape[1::-1], interpolation=cv2.INTER_NEAREST)


class StreamingFrames:
    """Official predictor frame-loader adapter; one decoded image, no whole-video tensor."""
    def __init__(self, path, rows, size):
        self.path, self.rows, self.size = path, rows, size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        import torch
        from PIL import Image
        row = self.rows[i]
        img = photo(self.path, row)
        rgb = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        arr = np.asarray(rgb.resize((self.size, self.size), Image.Resampling.BICUBIC)).astype("float32")
        arr /= 255.
        arr -= np.array([.485, .456, .406], np.float32)
        arr /= np.array([.229, .224, .225], np.float32)
        return torch.from_numpy(arr.transpose(2, 0, 1))


def propagate(predictor, path, rows):
    from unittest.mock import patch
    import torch
    import sam2.sam2_video_predictor as sam_video
    first = photo(path, rows[0])
    small = thumb(first)
    seed, box = strong_seed(small)
    if box is None:
        raise ValueError("No reliable SAM2 seed on chunk start")
    y, x = np.unravel_index(cv2.distanceTransform(seed, cv2.DIST_L2, 5).argmax(), seed.shape)
    H, W = first.shape[:2]
    h, w = small.shape[:2]
    scale = np.array([W/w, H/h], np.float32)
    frames = StreamingFrames(path, rows, predictor.image_size)
    with patch.object(sam_video, "load_video_frames", return_value=(frames, H, W)):
        state = predictor.init_state(video_path="private_lazy_sequence", offload_video_to_cpu=True,
                                     offload_state_to_cpu=True)
    predictor.add_new_points_or_box(state, frame_idx=0, obj_id=1,
                                    points=np.array([[x, y]], np.float32)*scale,
                                    labels=np.array([1], np.int32), box=np.array(box)*np.tile(scale, 2))
    for pos, ids, logits in predictor.propagate_in_video(state, start_frame_idx=0):
        if list(ids) != [1] or logits.shape[-2:] != (H, W):
            raise ValueError("Unexpected SAM2 object or output shape")
        yield pos, (logits[0, 0] > 0).to(torch.uint8).cpu().numpy()*255


def assess(img, mask):
    small = thumb(img)
    m = cv2.resize(mask, small.shape[1::-1], interpolation=cv2.INTER_NEAREST) != 0
    frac = float(m.mean())
    if not .003 < frac < .51:
        raise ValueError(f"Implausible mask coverage: {frac:.4f}")
    seed, box = strong_seed(small)
    hue, sat, value = cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2HSV))
    broad = (hue >= 4) & (hue <= 44) & (sat >= 65) & (value >= 40)
    support = float(broad[m].mean())
    recall = float(m[seed != 0].mean()) if box else None
    if support < .22 or (recall is not None and recall < .16):
        raise ValueError("Mask lacks duck-color support")
    ker = np.ones((5, 5), np.uint8)
    boundary = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_GRADIENT, ker) != 0
    _, cr, cb = cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb))
    # Heuristic skin indicator, not a human detector. Downweight adjacent skin
    # rather than erasing ambiguous beak/hand pixels or treating them as background.
    skin = (hue < 12) & (cr > 130) & (cr < 185) & (cb >= 77) & (cb < 137)
    near = cv2.dilate(m.astype(np.uint8), np.ones((17, 17), np.uint8)) != 0
    skin_near = float(np.sum(near & skin)/max(1, m.sum()))
    touching = bool(m[0].any() or m[-1].any() or m[:,0].any() or m[:,-1].any())
    flags = []
    for flag, condition in (("possible_hand_or_beak", skin_near > .085),
                            ("frame_truncation", touching), ("weak_object_color", support < .61),
                            ("weak_identity_overlap", recall is None or recall < .65)):
        if condition:
            flags.append(flag)
    uncertainty = np.zeros(m.shape, np.uint8)
    uncertainty[m & ~broad] = 85
    uncertainty[boundary] = 170
    uncertainty[skin & near] = 255
    return {"foreground_area_frac": round(frac, 5), "duck_color_fraction": round(support, 4),
            "identity_seed_recall": None if recall is None else round(recall, 4),
            "skin_near_to_foreground_area": round(skin_near, 4), "flags": flags}, uncertainty


def iou(a, b):
    a, b = a != 0, b != 0
    return float(np.sum(a & b)/max(1, np.sum(a | b)))


def chunk_rows(args, data, pair, roles, ids, anchors, model, why_unavailable):
    a, b = pair
    frames, out = data["frames"], args.stage_dir
    sam = propagate(model, args.capture_json, frames[a:b+1]) if model is not None else None
    err = why_unavailable
    try:
        for i in range(a, b+1):
            legacy, foldroles = roles[i]
            row = {"encoded_index": i, "status": "failed", "mask": None, "agreement_status": "not_sampled",
                   "agreement_iou": None, "source_sha256": frames[i]["sha256"], "chunk_inclusive": [a,b],
                   "dependency_range_inclusive": None, "legacy_role": legacy,
                   "train_folds": [f for f,k in zip(ids, foldroles) if k == "train"],
                   "eval_folds": [f for f,k in zip(ids, foldroles) if k == "validation"],
                   "buffer_folds": [f for f,k in zip(ids, foldroles) if k == "buffer"],
                   "trained_on_capture": False}
            ank = anchors.get(i)
            if ank:
                row.update(agreement_status="unavailable", anchor_status=ank["status"],
                           anchor_dependency_range_inclusive=[i,i], anchor_mask=ank.get("mask"))
            try:
                img = photo(args.capture_json, frames[i])
                mask, stats = None, None
                if sam is not None:
                    try:
                        pos, mask = next(sam)
                        if pos != i-a:
                            raise ValueError("Out-of-order propagated frame")
                    except Exception as exc:
                        err = repr(exc)
                        sam.close()
                        sam, mask = None, None
                reason = err
                if mask is not None:
                    try:
                        stats, unc = assess(img, mask)
                    except ValueError as exc:
                        reason = str(exc)
                    else:
                        row.update(method="sam2.1_tiny", dependency_range_inclusive=[a,i])
                if stats is None:
                    mask = fallback(img)
                    stats, unc = assess(img, mask)
                    row.update(method="color_grabcut_fallback", dependency_range_inclusive=[i,i],
                               sam2_failure=reason or "No SAM2 result")
                    stats["flags"].append("fallback_not_sam2")
                if ank and ank.get("mask"):
                    am = cv2.imread(str(out/ank["mask"]), cv2.IMREAD_GRAYSCALE)
                    if am is None or am.shape != mask.shape:
                        raise ValueError("Anchor geometry mismatch")
                    score = iou(mask, am)
                    rel = f"agreement/{i:06}.png"
                    classes = (mask != 0).astype(np.uint8)*85 + (am != 0).astype(np.uint8)*170
                    row.update(agreement_status=("agree" if score >= .8 and ank["status"]=="ok" else "uncertain"),
                               agreement_iou=round(score, 6), agreement_map=rel,
                               agreement_map_sha256=png(out/rel, classes))
                    if row["agreement_status"] != "agree":
                        stats["flags"].append("anchor_disagreement")
                elif ank:
                    stats["flags"].append("missing_anchor")
                rel, urel = f"frames/{i:06}.png", f"uncertainty/{i:06}.png"
                row.update(stats, mask=rel, mask_sha256=png(out/rel, mask), uncertainty=urel,
                           uncertainty_sha256=png(out/urel, unc), status="uncertain" if stats["flags"] else "ok")
            except Exception as exc:
                if sam is not None:
                    # A generator not advanced for a missing input cannot remain aligned.
                    sam.close()
                    sam = None
                    err = "Earlier frame unavailable in this chunk"
                row.update(status="missing" if isinstance(exc, FileNotFoundError) else "failed",
                           mask=None, dependency_range_inclusive=None, error=repr(exc))
            yield row
    finally:
        if sam is not None:
            sam.close()


def qa(args, data, rows):
    out = args.stage_dir
    comparison = {}
    if args.qa_reference:
        for r in load(args.qa_reference)["masks"]:
            i = r["encoded_index"]
            if r["status"] not in ("ok", "repaired_birefnet") or not 0 <= i < len(rows):
                continue
            if rows[i]["legacy_role"] in ("spent", "spent_buffer") or not rows[i]["mask"]:
                continue
            old = cv2.imread(r["mask"], cv2.IMREAD_GRAYSCALE)
            cur = cv2.imread(str(out/rows[i]["mask"]), cv2.IMREAD_GRAYSCALE)
            if old is not None and old.shape == cur.shape:
                comparison[i] = iou(old, cur)
    # Preview distributed anchor views, plus lowest unspent old-mask agreement.
    samples = [r["encoded_index"] for r in rows if r.get("agreement_map") and
               r["legacy_role"] not in ("spent", "spent_buffer")]
    indices = [samples[k] for k in np.linspace(0, len(samples)-1, min(7,len(samples)), dtype=int)]
    if comparison:
        indices.append(min(comparison, key=comparison.get))
    if not indices:
        indices = [r["encoded_index"] for r in rows if r.get("mask")][:4]
    panes = []
    for i in indices:
        r = rows[i]
        img = photo(args.capture_json, data["frames"][i])
        im = cv2.resize(img, (180,320), interpolation=cv2.INTER_AREA)
        for k, col in [("anchor_mask", (240,65,215)), ("mask", (45,245,65))]:
            if r.get(k):
                m = cv2.resize(cv2.imread(str(out/r[k]),0), (180,320), interpolation=cv2.INTER_NEAREST)
                contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(im, contours, -1, col, 1)
        cv2.rectangle(im,(0,0),(179,36),(25,25,25),-1)
        cv2.putText(im,f"#{i} {r['status']}",(4,14),0,.41,(240,240,240),1)
        label = f"BI IoU {r['agreement_iou']:.3f}" if r["agreement_iou"] is not None else "No anchor"
        if i in comparison:
            label += f" old {comparison[i]:.2f}"
        cv2.putText(im,label,(4,30),0,.36,(240,240,240),1)
        panes.append(im)
    if panes:
        while len(panes) % 4:
            panes.append(np.zeros_like(panes[0]))
        png(out/"qa.png", np.vstack([np.hstack(panes[i:i+4]) for i in range(0,len(panes),4)]))
    return {"reference": str(args.qa_reference) if args.qa_reference else None,
            "reference_sha256": digest(args.qa_reference) if args.qa_reference else None,
            "comparison": "Descriptive nonspent accepted historical mask overlap; no selection or initialization.",
            "indices": indices, "overlay": "green: current; magenta: BiRefNet where measured",
            "compared": len(comparison), "median_iou": float(np.median(list(comparison.values()))) if comparison else None,
            "p05_iou": float(np.percentile(list(comparison.values()),5)) if comparison else None,
            "per_frame_iou": comparison}


def run_video(args, data):
    out = args.stage_dir
    if data["capture_sha256"] == DUCK_HASH:
        args.folds_json = args.folds_json or ROOT/"output"/"duck"/"consensus"/"poses"/"folds.json"
        args.legacy_json = args.legacy_json or DUCK/"depth"/"split_and_transform_evidence.json"
        args.qa_reference = args.qa_reference or DUCK/"salvage"/"masks_train"/"mask_evidence.json"
    if not args.folds_json:
        raise ValueError("Supply the capture's frozen angular train/validation/buffer/spent --folds-json")
    roles, chunks, ids = roles_and_chunks(data["count"], load(args.folds_json),
                                         load(args.legacy_json) if args.legacy_json else {}, args.chunk)
    anchor_error = None
    if args.phase == "all":
        cmd = [str(args.biref_python), "-B", str(SCRIPT), "--capture-json", str(args.capture_json),
               "--stage-dir", str(out), "--phase", "anchors", "--runner-owns-lock", "--anchor-every",
               str(args.anchor_every), "--cpu-threads", str(args.cpu_threads), "--biref-model", str(args.biref_model)]
        try:
            subprocess.run(cmd, check=True, env={**os.environ,"CUDA_VISIBLE_DEVICES":"-1"})
        except (OSError, subprocess.SubprocessError) as exc:
            anchor_error = repr(exc)
    anchors = {}
    anchor_spec = None
    if not anchor_error and (out/"anchors.json").exists():
        anchor_spec = load(out/"anchors.json")
        code = fingerprint([inspect.getsource(f) for f in (photo, thumb, color_prompt,
                                                           crop_biref, anchor_worker, png)])
        expected = fingerprint([digest(args.capture_json), BI_HASH, args.anchor_every, code, anchor_spec["ort"]])
        if anchor_spec["key"] != expected:
            raise ValueError("Stale BiRefNet anchors; rerun --phase all")
        for r in anchor_spec["rows"]:
            if r["mask"] and not readable_artifact(out, r, "mask"):
                raise ValueError("Anchor file changed after CPU inference")
            anchors[r["encoded_index"]] = r
    else:
        anchor_error = anchor_error or "No anchors.json; run --phase all or --phase anchors"
    expected_anchors = set(range(0, data["count"], args.anchor_every)) | {data["count"]-1}
    for i in sorted(expected_anchors-anchors.keys()):
        anchors[i] = {"encoded_index":i, "status":"missing", "mask":None}
    vendor = args.runtime/"vendor"
    checkpoint = args.runtime/"sam2.1_hiera_tiny.pt"
    private = out/"private_cache"
    private.mkdir(exist_ok=True)
    for env in ["TORCH_HOME","TORCHINDUCTOR_CACHE_DIR","CUDA_CACHE_PATH","TRITON_CACHE_DIR"]:
        os.environ[env] = str(private/env.lower())
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    sys.path[:0] = [str(args.runtime/"extras"), str(vendor)]
    model, why, training_ctx, cast = None, None, contextlib.nullcontext(), contextlib.nullcontext()
    precision = "none"
    ckhash = digest(checkpoint) if checkpoint.is_file() else None
    code = {p.relative_to(vendor).as_posix():digest(p) for p in (vendor/"sam2").rglob("*")
            if p.suffix in (".py",".yaml") and p.is_file()}
    start = time.monotonic()
    try:
        if ckhash != SAM_HASH:
            raise ValueError("Missing or unexpected official SAM2 tiny checkpoint")
        from sam2.build_sam import build_sam2_video_predictor
        import torch
        torch.set_num_threads(args.cpu_threads)
        if args.device=="cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        model = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_t.yaml", str(checkpoint),
            device=args.device, apply_postprocessing=False)
        training_ctx = torch.inference_mode()
        precision = "float32"
        if args.device=="cuda" and torch.cuda.is_bf16_supported():
            precision = "bf16_autocast"
            cast = torch.autocast("cuda", dtype=torch.bfloat16)
    except Exception as exc:
        why = repr(exc)
        print("SAM2 unavailable:", why, flush=True)
    spec = {"capture_manifest_sha256":digest(args.capture_json), "observer_sha256":digest(SCRIPT),
            "capture_sha256":data["capture_sha256"], "chunk_max":args.chunk, "device":args.device,
            "precision":precision, "anchor_every":args.anchor_every,
            "source_model":SAM_CARD, "sam2_checkpoint_sha256":ckhash, "official_checkpoint_sha256": SAM_HASH,
            "official_code_commit": SAM_REV, "sam2_source_tree":code, "sam2_license":"Apache-2.0",
            "sam2_license_sha256":digest(vendor/"LICENSE") if (vendor/"LICENSE").is_file() else None,
            "birefnet_model_sha256":anchor_spec and anchor_spec["model_sha256"],
            "birefnet_source":"https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-epoch_244.onnx",
            "birefnet_license":"MIT (upstream BiRefNet code and model card); derived rembg ONNX, no separate ONNX-specific terms stated",
            "birefnet_license_url":"https://huggingface.co/ZhengPeng7/BiRefNet",
            "birefnet_anchor_key":anchor_spec and anchor_spec["key"],
            "birefnet_runtime":anchor_spec and anchor_spec["ort"],
            "frozen_roles_sha256":fingerprint([roles,ids]), "folds_path":str(args.folds_json),
            "legacy_path":str(args.legacy_json), "torch":str(torch.__version__) if "torch" in locals() else None,
            "numpy":np.__version__, "opencv":cv2.__version__, "sam_load_failure":why, "anchor_error":anchor_error}
    key = fingerprint(spec)
    rows = []
    manifest = {"schema":"orbit_mask_observer_v1", "status":"running", "key":key, "spec":spec,
        "indexing":"rows[encoded_index]. All ranges inclusive. Paths relative to masks.json.",
        "coordinate_domain":"Display-oriented original camera JPEG, no extra rotation/crop/undistortion. Binary mask and anchor agreement map are original width x height. Uncertainty PNG has same FOV, long side <=768, rounded aspect-preserving other dimension; nearest-neighbor back to source.",
        "uncertainty_legend":{"0":"no heuristic flag (not a probability)","85":"mask color atypical",
                              "170":"two-pixel boundary band at resized resolution","255":"skin-like pixel inside or near foreground; beak ambiguity"},
        "agreement_legend":{"0":"neither","85":"video/fallback only","170":"BiRefNet only","255":"both"},
        "independence":"No fitting or rendered prompts. Frozen fold roles/legacy blocks and buffers split fresh states. Forward masks depend on chunk start through current frame; neither adjacent masks nor agree/disagree pixels are statistically independent. Evaluations requiring a single-frame target should use anchor_mask alone. Both methods share RGB and a duck-color identity heuristic. Nonanchor agreement is unmeasured, never interpolated.",
        "validity":"Nonempty mask is not acceptance. Uncertain masks are not carving truth. Missing/failed rows have null mask. Historical references are read only after inference; spent and spent buffers excluded from QA.",
        "row_count":data["count"], "completed_rows":0, "rows":rows}
    write_json(out/"masks.json",manifest)
    with training_ctx, cast:
        for a,b in chunks:
            p = out/"chunks"/f"{a:06}-{b:06}.json"
            cached = load(p) if p.is_file() else {}
            verified = cached.get("key")==key and [r["encoded_index"] for r in cached.get("rows",())]==list(range(a,b+1))
            if verified:
                for r in cached["rows"]:
                    i = r["encoded_index"]
                    src=args.capture_json.parent/"frames"/data["frames"][i]["file"]
                    if (not src.is_file() or digest(src)!=r["source_sha256"] or r["status"] in ("failed","missing")
                        or any(not readable_artifact(out,r,k) for k in ("mask","uncertainty","agreement_map")
                               if k in r) or r.get("anchor_mask") != anchors.get(i,{}).get("mask")):
                        verified=False
                        break
            if not verified:
                results = list(chunk_rows(args,data,(a,b),roles,ids,anchors,model,why))
                write_json(p,{"key":key,"rows":results})
            else:
                results = cached["rows"]
            rows.extend(results)
            manifest["completed_rows"] = len(rows)
            write_json(out/"progress.json", {"key":key,"completed_rows":len(rows),"total_rows":data["count"]})
            print(f"Mask chunk {a}:{b} {dict(Counter(r.get('method','none') for r in results))}",flush=True)
    manifest.update(status="partial" if any(r["status"] in ("failed","missing") for r in rows) else "complete",
                    counts=dict(Counter(r["status"] for r in rows)), methods=dict(Counter(r.get("method","none") for r in rows)),
                    agreement_counts=dict(Counter(r["agreement_status"] for r in rows)), seconds=round(time.monotonic()-start,2),
                    qa=qa(args,data,rows), peak_torch_allocated_mib=(
                    round(torch.cuda.max_memory_allocated()/2**20,1) if model is not None and args.device=="cuda" else None))
    write_json(out/"masks.json",manifest)
    print({k:manifest[k] for k in ("status","counts","methods","agreement_counts","seconds")}, flush=True)
    if manifest["status"]!="complete":
        raise RuntimeError("Some frame observations missing/failed; see masks.json and chunk checkpoints")


def args_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture-json", type=Path, required=True)
    p.add_argument("--stage-dir", type=Path, required=True)
    p.add_argument("--runtime", type=Path, default=RUNTIME)
    p.add_argument("--biref-python", type=Path, default=ISO/"venv"/"Scripts"/"python.exe")
    p.add_argument("--biref-model", type=Path, default=ISO/"models"/"birefnet-general.onnx")
    p.add_argument("--anchor-every", type=int, default=30)
    p.add_argument("--chunk", type=int, default=24)
    p.add_argument("--cpu-threads", type=int, default=6)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--folds-json", type=Path)
    p.add_argument("--legacy-json", type=Path)
    p.add_argument("--qa-reference", type=Path)
    p.add_argument("--phase", choices=["all", "anchors", "video"], default="all")
    p.add_argument("--lock-wait-seconds", type=float, default=3600.)
    p.add_argument("--vram-cap-mib", type=int, default=11776)
    p.add_argument("--runner-owns-lock", action="store_true", help="Only when invoked beneath orbit_batch.exclusive")
    return p


@contextlib.contextmanager
def wait_lock(path, timeout):
    stop = time.monotonic() + timeout
    with contextlib.ExitStack() as stack:
        while True:
            try:
                stack.enter_context(exclusive(path))
                break
            except (BlockingIOError, PermissionError, OSError) as exc:
                if time.monotonic() >= stop:
                    raise TimeoutError(f"Global GPU lock unavailable after {timeout:g}s") from exc
                time.sleep(min(2, max(.05, stop-time.monotonic())))
        yield


def guarded_video(args):
    out = args.stage_dir
    scratch = out/"private_cache"
    scratch.mkdir(exist_ok=True)
    env = {**os.environ,"PYTHONDONTWRITEBYTECODE":"1","TMP":str(scratch),"TEMP":str(scratch),
           "TMPDIR":str(scratch),"HF_HUB_OFFLINE":"1","HF_HUB_DISABLE_TELEMETRY":"1"}
    cmd = [sys.executable, "-B", "-u", str(SCRIPT), *sys.argv[1:], "--runner-owns-lock"]
    start = time.monotonic()
    peak = None
    status = "failed"
    try:
        if args.device == "cuda" and gpu_mib() >= args.vram_cap_mib:
            raise RuntimeError("Whole-device VRAM already at observer limit before model load")
        with (out/"memory.csv").open("w",encoding="ascii") as log, subprocess.Popen(cmd,env=env) as proc:
            log.write("elapsed_seconds,device_used_mib\n")
            try:
                while True:
                    if args.device == "cuda":
                        used = gpu_mib()
                        peak = max(peak or 0, used)
                        log.write(f"{time.monotonic()-start:.3f},{used}\n")
                        log.flush()
                        if used > args.vram_cap_mib:
                            raise RuntimeError(f"Whole-device VRAM exceeded budget: {used} MiB")
                    try:
                        rc = proc.wait(timeout=.5)
                        break
                    except subprocess.TimeoutExpired:
                        continue
                if rc:
                    raise RuntimeError(f"Observer worker returned {rc}; inspect masks.json/worker log")
                status = "complete"
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
    finally:
        write_json(out/"job.json",{"status":status,"peak_device_sample_mib":peak,
            "cap_mib":args.vram_cap_mib,"seconds":round(time.monotonic()-start,2),"command":cmd,
            "lock":"orbit_batch.exclusive(tempdir/comfy-opencamera-consensus-cuda0.lock)"})


def main():
    args = args_parser().parse_args()
    args.stage_dir = args.stage_dir.resolve()
    args.capture_json = args.capture_json.resolve()
    data = load(args.capture_json)
    if min(args.anchor_every, args.chunk, args.cpu_threads) < 1:
        raise ValueError("Cadences, chunk size and CPU threads must be positive")
    if not 1024 <= args.vram_cap_mib <= 11776 or not 0 <= args.lock_wait_seconds <= 86400:
        raise ValueError("Invalid memory/wait budget")
    if data["count"] < 1 or [r["index"] for r in data["frames"]] != list(range(data["count"])):
        raise ValueError("Capture frame indices must be complete, contiguous and zero-based")
    args.stage_dir.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    lock = Path(tempfile.gettempdir()) / "comfy-opencamera-consensus-cuda0.lock"
    with contextlib.nullcontext() if args.runner_owns_lock else wait_lock(lock,args.lock_wait_seconds):
        if args.phase == "anchors":
            anchor_worker(args, data)
        elif not args.runner_owns_lock:
            guarded_video(args)
        else:
            run_video(args, data)


if __name__ == "__main__":
    main()
