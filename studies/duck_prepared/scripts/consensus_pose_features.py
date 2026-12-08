"""Offline CPU ALIKED/LightGlue fallback. No network downloads or model training."""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

import consensus_pose_inputs as ci


def weights():
    import torch
    d=Path(torch.hub.get_dir())/"checkpoints"
    files=[d/"aliked-n16.pth",d/"aliked_lightglue_v0-1_arxiv.pth"]
    if not all(p.is_file() for p in files):
        raise FileNotFoundError("CPU fallback requires locally cached ALIKED and LightGlue weights; no download attempted")
    return {p.name:ci.digest(p) for p in files}


def portrait_jpegs(out,video_hash):
    p=out/"cache"/("portrait-clahe96-"+video_hash[:16])
    p.mkdir(parents=True,exist_ok=True)
    if (p/"complete.json").exists():return p
    raw=cv2.VideoCapture(str(ci.VIDEO));raw.set(cv2.CAP_PROP_ORIENTATION_AUTO,0)
    eq=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8))
    for i in range(ci.N):
        ok,frame=raw.read()
        if not ok or frame.shape[:2]!=(1080,1920):raise ValueError("Invalid source decode")
        dest=p/f"frame_{i:04d}.jpg"
        image=cv2.rotate(frame,cv2.ROTATE_90_CLOCKWISE)
        l,a,b=cv2.split(cv2.cvtColor(image,cv2.COLOR_BGR2LAB))
        image=cv2.cvtColor(cv2.merge([eq.apply(l),a,b]),cv2.COLOR_LAB2BGR)
        if not cv2.imwrite(str(dest),image,[cv2.IMWRITE_JPEG_QUALITY,96]):raise OSError(str(dest))
    if raw.read()[0]:raise ValueError("Unexpected additional frame(s)")
    raw.release()
    # This proves identical decode, rotation and processing for the retained map.
    for src in ci.TRAIN.glob("*.jpg"):
        if ci.digest(src)!=ci.digest(p/src.name):raise ValueError(f"Anchor source mismatch: {src}")
    ci.save(p/"complete.json",{"source_video_sha256":video_hash,"native_portrait_jpeg_count":ci.N,
                               "all_84_anchor_JPEGs_byte_identical":True})
    return p


def init_worker(threads):
    global EXTRACTOR
    import torch
    from lightglue import ALIKED
    weights()
    torch.set_num_threads(threads)
    cv2.setNumThreads(1)
    EXTRACTOR=ALIKED(max_num_keypoints=3072).eval().cpu()


def extract_one(args):
    import torch
    from lightglue.utils import load_image
    jpg,d,i=args
    p=d/f"f{i:04d}.npz"
    if p.exists():return
    with torch.inference_mode():
        features=EXTRACTOR.extract(load_image(jpg/f"frame_{i:04d}.jpg").cpu())
    tmp=p.with_suffix(".writing.npz")
    np.savez_compressed(tmp,**{k:v[0].detach().numpy() for k,v in features.items()})
    os.replace(tmp,p)


def prepare(out,ids,workers=2,threads=3):
    import hashlib,json
    modelhash=weights()
    video_hash=ci.digest(ci.VIDEO)
    key=hashlib.sha256((video_hash+json.dumps(modelhash,sort_keys=True)+ci.digest(__file__)).encode()).hexdigest()
    jpeg=portrait_jpegs(out,video_hash)
    d=out/"cache"/("aliked-cpu-"+key[:16]);d.mkdir(parents=True,exist_ok=True)
    remaining=[(jpeg,d,i) for i in ids if not (d/f"f{i:04d}.npz").exists()]
    if remaining:
        with ProcessPoolExecutor(max_workers=workers,initializer=init_worker,initargs=(threads,)) as pool:
            for j,_ in enumerate(pool.map(extract_one,remaining,chunksize=1)):
                if j%75==0:print(f"CPU ALIKED: {j+1}/{len(remaining)}",flush=True)
    ci.save(d/"model.json",{"weight_sha256":modelhash,"fit_or_adaptation":False,"device":"CPU",
                            "decode":"native portrait + CLAHE LAB L + JPEG q96; 84/84 map source JPEGs exact"})
    return d


class Matcher:
    def __init__(self,d,db_pts,threads=4):
        import torch
        from lightglue import LightGlue
        self.d,self.db_pts=d,db_pts
        weights();torch.set_num_threads(threads)
        self.net=LightGlue(features="aliked",depth_confidence=.9,width_confidence=.95,flash=False).eval().cpu()

    @lru_cache(maxsize=96)
    def feat(self,i):
        import torch
        with np.load(self.d/f"f{i:04d}.npz") as f:
            return {k:torch.from_numpy(f[k])[None] for k in f.files}

    @lru_cache(maxsize=96)
    def crosswalk(self,i):
        # CPU and GPU keypoint orders are not guaranteed identical. Use a
        # mutual pixel-nearest crosswalk, and decline ambiguous points.
        xy=self.feat(i)["keypoints"][0].numpy()
        db=(self.db_pts[i]+.5)*2.-.5
        dist,j=cKDTree(xy).query(db)
        _,back=cKDTree(db).query(xy)
        good=(dist<.8)&(back[j]==np.arange(len(db)))
        return np.where(good,j,-1).astype(int)

    @lru_cache(maxsize=750)
    def pair(self,a,i):
        import torch
        p=self.d/f"m{a:04d}-{i:04d}.npz"
        if p.exists():
            with np.load(p) as f:return f["uv"]
        with torch.inference_mode():
            match=self.net({"image0":self.feat(a),"image1":self.feat(i)})
        j=self.crosswalk(a)
        target=match["matches0"][0].numpy()
        linked=target[np.maximum(j,0)]
        good=(j>=0)&(linked>=0)
        uv=np.full((len(j),2),np.nan,dtype="f4")
        uv[good]=self.feat(i)["keypoints"][0].numpy()[linked[good]]
        t=p.with_suffix(".writing.npz");np.savez_compressed(t,uv=uv);os.replace(t,p)
        return uv
