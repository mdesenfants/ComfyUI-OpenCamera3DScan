"""Sparse, fixed-point optical measurements. Paths are explicit and forward causal."""
from __future__ import annotations

import os
import sqlite3
from functools import lru_cache

import cv2
import numpy as np

from consensus_pose_inputs import MAP, N, SIZE, frame_no


def small(x):
    return (np.asarray(x, dtype=np.float32) + .5)*.5 - .5


def native(x):
    return (x + .5)*2 - .5


def keypoints():
    with sqlite3.connect(f"file:{(MAP/'database.db').as_posix()}?mode=ro", uri=True) as db:
        rows = db.execute("SELECT name,rows,cols,data FROM images JOIN keypoints USING(image_id)")
        return {frame_no(n): small(np.frombuffer(d, np.float32).reshape(r, c)[:, :2]).copy()
                for n, r, c, d in rows}


def lk(a, b, xy, init=None, direct=False):
    p = np.ascontiguousarray(xy.reshape(-1, 1, 2), dtype="f4")
    if not len(p):
        return np.zeros(0, bool), p.reshape(-1, 2)
    args = {"winSize": (21, 21), "maxLevel": 3 if direct else 2,
            "criteria": (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 20, .025)}
    new, sf, _ = cv2.calcOpticalFlowPyrLK(
        a, b, p, None if init is None else np.ascontiguousarray(init, dtype="f4").reshape(-1, 1, 2),
        flags=0 if init is None else cv2.OPTFLOW_USE_INITIAL_FLOW, **args)
    back, sb, _ = cv2.calcOpticalFlowPyrLK(
        b, a, new, p.copy() if direct else None,
        flags=cv2.OPTFLOW_USE_INITIAL_FLOW if direct else 0, **args)
    delta = np.linalg.norm((back-p).reshape(-1, 2), axis=1)
    q = new.reshape(-1, 2)
    good = ((sf[:, 0] > 0) & (sb[:, 0] > 0) & (delta <= (.85 if direct else .65)) &
            np.all(q >= 4, axis=1) & np.all(q < np.array(SIZE)-4, axis=1))
    if direct and good.any():
        ids = np.flatnonzero(good)
        grid = np.stack(np.meshgrid(np.arange(-4, 5, 2), np.arange(-4, 5, 2)), axis=-1).reshape(1,-1,2)
        def patch(im, uv):
            coords = (uv[ids, None] + grid).astype(np.float32)
            samples = cv2.remap(im, coords, None, cv2.INTER_LINEAR).astype(float)
            samples -= samples.mean(axis=1, keepdims=True)
            return samples / np.maximum(1e-6, np.linalg.norm(samples, axis=1, keepdims=True))
        good[ids] = (patch(a, p[:, 0])*patch(b, q)).sum(axis=1) >= .65
    return good, q


class Tracks:
    def __init__(self, path, gray, pts, excluded):
        self.path, self.gray, self.pts = path, gray, pts
        self.blocked = excluded
        path.mkdir(parents=True, exist_ok=True)
        self.sift = cv2.SIFT_create(nfeatures=1200, contrastThreshold=.015)

    def cache_path(self, anchor, direction, mode):
        return self.path / f"{mode}-{anchor:04d}-{direction:+d}.npz"

    def build(self, anchor, end, mode):
        sign = int(np.sign(end-anchor))
        if not sign:
            return
        if mode == "clean":
            for i in range(anchor+sign, end+sign, sign):
                if self.blocked[i]:
                    end = i-sign
                    break
        if end == anchor:
            return
        p = self.cache_path(anchor, sign, mode)
        if p.exists():
            with np.load(p) as f:
                if int(f["end"]) == end:
                    return
        xy = self.pts[anchor].copy()
        ids = np.arange(len(xy))
        obs = np.full((abs(end-anchor), len(xy), 2), np.nan, np.float32)
        for step, i in enumerate(range(anchor+sign, end+sign, sign)):
            good, target = lk(self.gray[i-sign], self.gray[i], xy)
            ids, xy = ids[good], target[good]
            if not len(ids):
                break
            obs[step, ids] = xy
        tmp = p.with_suffix(".writing.npz")
        np.savez_compressed(tmp, end=end, xy=obs)
        os.replace(tmp, p)

    @lru_cache(maxsize=32)
    def load(self, anchor, sign, mode):
        p = self.cache_path(anchor, sign, mode)
        if not p.exists():
            return None
        with np.load(p) as f:
            return f["xy"]

    def temporal(self, anchor, i, mode):
        obs = self.load(anchor, int(np.sign(i-anchor)), mode)
        j = abs(i-anchor)-1
        if obs is None or j < 0 or j >= len(obs):
            return None
        return obs[j]

    @lru_cache(maxsize=140)
    def features(self, i):
        p = self.path / f"sift-{i:04d}.npz"
        if not p.exists():
            kp, desc = self.sift.detectAndCompute(self.gray[i], None)
            xy = np.float32([k.pt for k in kp]).reshape(-1, 2)
            d = np.empty((0, 128), np.uint8) if desc is None else desc.astype("u1")
            t = p.with_suffix(".writing.npz")
            np.savez_compressed(t, xy=xy, d=d)
            os.replace(t, p)
        with np.load(p) as f:
            return f["xy"], f["d"].astype("f4")

    @lru_cache(maxsize=12)
    def index(self, i):
        _, d = self.features(i)
        if len(d) < 8:
            return None
        cv2.setRNGSeed(101+i)
        return cv2.flann_Index(d, {"algorithm": 1, "trees": 4})

    @lru_cache(maxsize=450)
    def direct(self, anchor, query):
        """Only these two images are used. SIFT seeds a homography; LK verifies each map point."""
        p1, d1 = self.features(anchor)
        index = self.index(query)
        allxy = self.pts[anchor]
        empty = np.full_like(allxy, np.nan)
        if index is None or len(d1) < 8:
            return empty
        ids, d = index.knnSearch(d1, 2, params={"checks": 48})
        ratio = d[:, 0] / np.maximum(1e-8, d[:, 1])
        choices = np.flatnonzero(ratio < .78**2)
        choices = sorted(choices, key=lambda x: ratio[x])
        taken, use = set(), []
        for j in choices:
            k = int(ids[j, 0])
            if k not in taken:
                use.append(j)
                taken.add(k)
        if len(use) < 8:
            return empty
        p2 = self.features(query)[0][ids[use, 0]]
        cv2.setRNGSeed(97)
        h, mask = cv2.findHomography(p1[use], p2, cv2.RANSAC, 3.0, maxIters=1000)
        if h is None or mask.sum() < 7 or not np.isfinite(h).all():
            return empty
        init = cv2.perspectiveTransform(allxy[:, None], h)[:, 0]
        eligible = np.flatnonzero(np.all(init >= 0, axis=1) & np.all(init < SIZE, axis=1))
        good, q = lk(self.gray[anchor], self.gray[query], allxy[eligible], init[eligible], True)
        empty[eligible[good]] = q[good]
        return empty


def requested_reach(models):
    reach = {}
    for model in models:
        if model is None:
            continue
        anchors = sorted(model)
        for k, a in enumerate(anchors):
            lo = max(a-112, anchors[k-2] if k >= 2 else 0)
            hi = min(a+112, anchors[k+2] if k+2 < len(anchors) else N-1)
            left, right = reach.get(a, (a, a))
            reach[a] = (min(lo, left), max(hi, right))
    return reach
