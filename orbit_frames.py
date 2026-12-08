"""Frame I/O, fingerprints, fold-role bookkeeping and the shared GPU lock used by the generic observers."""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from orbit_batch import digest, exclusive

# rembg's ONNX conversion of BiRefNet-general (MIT upstream). Users download it themselves; see docs/INSTALL.md (section 4).
BI_HASH = "58f621f00f5d756097615970a88a791584600dcf7c45b18a0a6267535a1ebd3c"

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
