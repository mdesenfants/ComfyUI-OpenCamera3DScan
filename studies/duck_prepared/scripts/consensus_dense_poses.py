"""Stage 0 CPU dense localization for the retained Pixel capture (no network or GPU)."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

import consensus_pose_base as base
import consensus_pose_audit as audit
import consensus_pose_features as features
import consensus_pose_inputs as ci
import consensus_pose_recovery as recovery
import consensus_pose_tracks as tracks


def expected_key(expected):
    k=base.hexkey(json.dumps(expected,sort_keys=True)+ci.digest(ci.__file__))
    tk=base.hexkey(k+ci.digest(tracks.__file__))
    return base.hexkey(tk+ci.digest(base.__file__)+cv2.__version__+ci.pc.__version__)


def verify(out, expected):
    p=ci.load(out/"poses.json");s=ci.load(out/"stats.json");folds=ci.load(out/"folds.json")
    if p["source_hashes"]!=expected:raise ValueError("Original input hashes do not match")
    if p["content_key"]!=expected_key(expected):
        raise ValueError("Base implementation or library version changed; start a new --out")
    kp=tracks.keypoints();imu=ci.imu()
    sc=base.Scene(ci.BASE,kp,imu[3]);K,_,_=base.shared_calibration(sc)
    if [r["encoded_index"] for r in p["frames"]]!=list(range(ci.N)):raise ValueError("Incomplete frame accounting")
    def replay(path,rows,scene,K,stored,allowed=None,strict_query=False):
        obs=recovery.obsfile(path)
        if allowed is not None:
            allowed=set(allowed)
            for i,a,method in np.unique(obs[:,[0,4,5]].astype(int),axis=0):
                if a not in allowed:raise ValueError(f"Forbidden reference {a} -> {i}")
                if method==1 and not set(range(min(i,a),max(i,a)+1)).issubset(allowed):
                    raise ValueError(f"Temporal track crosses excluded region: {a} -> {i}")
                if strict_query and (method not in (2,3) or i in allowed):
                    raise ValueError("Fold query used temporal context or was in the training map")
        res=base.reprojection_summary(rows,obs,scene,K)
        if stored!=res:raise ValueError(f"Reprojection replay differs for {path}")
        return res
    replay(out/"observations_all.npz",p["frames"],sc,K,s["all_view"])
    clean=np.flatnonzero(~ci.split_sets(imu[2])[1]).tolist()
    replay(out/"observations_tuning.npz",[r["tuning_pose"] for r in p["frames"] if r["tuning_pose"] is not None],
           sc,K,s["spent_clean_shared_map"],clean)
    for r in p["frames"]:
        if (r["tuning_pose"] is None)!=(r["encoded_index"] not in clean):
            raise ValueError("Nonspent scope mismatch")
    summaries=[]
    for f in folds["folds"]:
        if not f.get("pose_file"):continue
        fo=ci.load(f["pose_file"])
        fs=base.Scene(f["dense_BA"]["model"],kp,imu[3],set(f["sparse_BA"]["registered_anchor_indices"]))
        if set(f["dense_BA"]["added_dense_train_indices"]+f["sparse_BA"]["input_anchor_indices"])-set(f["train"]):
            raise ValueError("OOF training leakage")
        rs=replay(Path(f["pose_file"]).parent/"validation_observations.npz",fo["validation"],fs,fs.K,
                  f["validation_summary"],f["train"],True)
        summaries.append([f["fold"],rs["registered"],rs["frames"]])
    outdoc={"source_sha256_verified":True,"fit_world_and_K_verified":True,"native_and_pinhole_reprojection_replayed":True,
            "spent_and_fold_observation_paths_audited":True,"shared_registered":s["all_view"]["registered"],
            "accounted":ci.N,"fold_local_registered_queries":summaries}
    ci.save(out/"verification.json",outdoc)
    audit.run(out)
    print(json.dumps(outdoc,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ci.DEFAULT_OUT)
    parser.add_argument("--threads",type=int,default=5)
    parser.add_argument("--feature-workers",type=int,default=3)
    parser.add_argument("--verify-only",action="store_true")
    parser.add_argument("--merge-only",action="store_true",help="Publish verified optical+clean union without CPU descriptor fallback")
    args=parser.parse_args();out=args.out.resolve()
    cv2.setNumThreads(max(args.threads,1));cv2.ocl.setUseOpenCL(False)
    inputs=ci.source_audit()
    if args.verify_only:
        verify(out,inputs);return
    if not (out/"stats.json").is_file() or not ci.load(out/"stats.json").get("folds_complete"):
        sys.argv=[str(Path(base.__file__)),"--out",str(out),"--threads",str(args.threads)]
        base.main()
    metadata=ci.load(out/"poses.json")
    if metadata["source_hashes"]!=inputs or metadata["content_key"]!=expected_key(inputs):
        raise ValueError("Stale base inputs or implementation; use a new --out")
    initial=recovery.snapshot(out)
    if args.merge_only:
        if (out/"recovery.json").exists():raise ValueError("Full recovery already published; refusing downgrade")
        recovery.run(out,args.threads,None,"merge");verify(out,inputs);return
    rows=ci.load(initial/"poses.json")["frames"]
    clean=[r["encoded_index"] for r in rows if not r["spent_or_buffer"]]
    spent=[r["encoded_index"] for r in rows if r["spent_or_buffer"] and not r["registered"]]
    anchor=[ci.frame_no(x.name) for x in ci.TRAIN.glob("*.jpg")]
    needed=list(dict.fromkeys(anchor+clean[::4]+clean+spent))
    f=features.prepare(out,needed,workers=args.feature_workers,threads=max(1,args.threads//2))
    key=base.hexkey(ci.load(initial/"poses.json")["content_key"]+ci.digest(recovery.__file__)+f.name)
    if not (out/"recovery.json").is_file() or ci.load(out/"recovery.json")["content_key"]!=key:
        recovery.run(out,args.threads,f)
    verify(out,inputs)


if __name__=="__main__":
    main()
