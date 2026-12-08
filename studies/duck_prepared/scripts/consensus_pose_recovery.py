"""Second, conservative registration pass. Keep the initial experiment immutable."""
from __future__ import annotations

import json
import os
import shutil
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc
from scipy.spatial import cKDTree

import consensus_pose_base as base
import consensus_pose_inputs as ci
import consensus_pose_features as cf
import consensus_pose_tracks as ct


def snapshot(out):
    dest=out/"initial";dest.mkdir(exist_ok=True)
    if not (dest/"complete.json").exists():
        for n in ("poses.json","observations_all.npz","observations_tuning.npz","source_hashes.json","stats.json","folds.json"):
            shutil.copyfile(out/n,dest/n)
        folds=ci.load(dest/"folds.json")
        for f in folds["folds"]:
            if not f.get("pose_file"):continue
            name=f"fold{f['fold']}"
            shutil.copytree(out/name,dest/name,dirs_exist_ok=True)
            f["pose_file"]=str(dest/name/"poses.json")
        ci.save(dest/"folds.json",folds)
        ci.save(dest/"complete.json",{"source_content_key":ci.load(dest/"poses.json")["content_key"],
                                      "description":"Unmodified first optical pass; summary/observations preserved."})
    return dest


def obsfile(p):
    with np.load(p) as f:return f["observations"]


def choose_descriptive(a,b):
    """Selection on localization measurements only; never used for fold scoring."""
    if not b or not b["registered"]:return False
    if not a["registered"]:return True
    if a["method"]=="frozen_sfm_anchor":return False
    return b["residuals"]["withheld_points"]["median_px"]<a["residuals"]["withheld_points"]["median_px"]


def fix_failed(r):
    if not r["registered"]:
        for k,v in (("unique_points",0),("check_points",0),("fit_points",0),("ransac_inliers",0),("anchors",[])):
            r["support"].setdefault(k,v)
        for k in ("fit_inliers","withheld_points","other_anchor_withheld_points"):
            r["residuals"].setdefault(k,None)
    return r


def shared_merge(out, initial, scene, K, recovered=None):
    report=ci.load(initial/"poses.json")
    obs=obsfile(initial/"observations_all.npz");cleanobs=obsfile(initial/"observations_tuning.npz")
    stats=ci.load(initial/"stats.json")
    rec={} if recovered is None else recovered
    ar,tr,tc,ac,lanes=[],[],[],[],{}
    for r in report["frames"]:
        i=r["encoded_index"]
        ca=r["tuning_pose"]
        t=cleanobs[cleanobs[:,0]==i]
        a=obs[obs[:,0]==i]
        re,reobs=rec.get(i,(None,None))
        if ca is not None and not ca["registered"] and re:
            if re["registered"] or re["support"].get("unique_points",0)>ca["support"].get("unique_points",0):
                ca,t=re,reobs
        if ca is not None:
            ca=fix_failed(ca)
            tc.append(ca);tr.append(t)
        selected="initial_descriptive"
        take=None
        if choose_descriptive(r,ca):
            take,a=ca,t;selected="spent_clean_verified"
        elif not r["registered"] and re and (
                re["registered"] or re["support"].get("unique_points",0)>r["support"].get("unique_points",0)):
            take,a=re,reobs;selected="direct_cpu_descriptor"
        if take:
            # Do not keep metrics from superseded trials on a different pose.
            r={**{k:v for k,v in r.items() if k not in ("primary_anchor","direct_attempted","direct_candidate_groups",
                                                        "temporal_only_reason")},**take}
        r["descriptive_selection"]=selected;r["tuning_pose"]=ca
        if re and not re["registered"]:
            r["descriptor_attempt"]={"reason":re["reason"],"support":re["support"],"residuals":re["residuals"]}
        ar.append(fix_failed(r));ac.append(a)
        lanes[selected]=lanes.get(selected,0)+1
    full=np.concatenate(ac);clean=np.concatenate(tr)
    report["frames"]=ar
    report["observation_columns"][5]="method: 0=map,1=temporal,2=SIFT two-image,3=direct CPU ALIKED+LightGlue"
    report["recovery"]={"shared_clean_source_selection":lanes,"initial_directory":str(initial),
                        "selection":"among passing optical descriptive and spent-clean predictions, lower withheld median for descriptive display only. Descriptor fallback only for failures. No changes to gate thresholds."}
    base.save_obs(out/"observations_all.npz",full);base.save_obs(out/"observations_tuning.npz",clean)
    ci.save(out/"poses.json",report)
    stats["all_view"]=base.reprojection_summary(ar,full,scene,K)
    stats["spent_clean_shared_map"]=base.reprojection_summary(tc,clean,scene,K)
    stats["initial_registered"]=ci.load(initial/"stats.json")["all_view"]["registered"]
    stats["recovery_selection_counts"]=lanes
    ci.save(out/"stats.json",stats)
    return report,stats


class Direct:
    def __init__(self,features,out,threads):
        import torch
        from lightglue import LightGlue
        self.path=features
        torch.set_num_threads(threads)
        cf.weights()
        self.net=LightGlue(features="aliked",depth_confidence=.9,width_confidence=.95,flash=False).eval().cpu()
        self.out=out;out.mkdir(parents=True,exist_ok=True)

    @lru_cache(maxsize=160)
    def features(self,i):
        import torch
        with np.load(self.path/f"f{i:04d}.npz") as f:return {k:torch.from_numpy(f[k])[None] for k in f.files}

    @lru_cache(maxsize=1000)
    def global_feature(self,i):
        d=self.features(i)["descriptors"][0].numpy().mean(axis=0)
        return d/max(1e-8,np.linalg.norm(d))

    @lru_cache(maxsize=400)
    def match(self,a,i):
        import torch
        p=self.out/f"pair-{a:04d}-{i:04d}.npz"
        if p.exists():
            with np.load(p) as f:return f["matches"]
        with torch.inference_mode():
            v=self.net({"image0":self.features(a),"image1":self.features(i)})
        j=v["matches0"][0].numpy()
        tmp=p.with_suffix(".writing.npz");np.savez_compressed(tmp,matches=j);os.replace(tmp,p)
        return j


class MapQueries:
    def __init__(self,scene,direct,dense=False):
        self.s,self.d=scene,direct
        self.lookup={};self.native=set(scene.anchors)
        if dense:
            model=pc.Reconstruction(scene.path)
            for im in model.images.values():
                i=ci.frame_no(im.name)
                if i in self.s.anchors:continue
                keep=[p for p in im.points2D if p.has_point3D()]
                xy=np.float64([p.xy for p in keep])
                ids=np.int64([p.point3D_id for p in keep])
                self.s.anchors[i]=(base.extrinsic(im),np.arange(len(ids)),ids,xy)
        self.ids=sorted(self.s.anchors)
        self.audit={}

    def crosswalk(self,a):
        if a in self.lookup:return self.lookup[a]
        xy=self.d.features(a)["keypoints"][0].numpy()
        _,_,pid,uv=self.s.anchors[a]
        if not len(xy) or not len(uv):
            self.lookup[a]=(np.array([],int),np.array([],int))
            return self.lookup[a]
        dist,j=cKDTree(xy).query(uv)
        _,back=cKDTree(uv).query(xy)
        # Sparse training anchors must match the original learned detector. Dense
        # train rows are measured LK sites, so near-but-not-identical keypoints are a proxy.
        tol=.8 if a in self.native else 2.5
        good=(dist<tol)&(back[j]==np.arange(len(uv)))
        self.audit[a]={"mapped":int(good.sum()),"map_observations":len(pid),"max_accepted_delta_px":float(max(dist[good],default=0.)),
                       "tolerance_px":tol,"mutual_xy":True}
        self.lookup[a]=(pid[good],j[good])
        return self.lookup[a]

    def refs(self,i):
        available=np.array([a for a in self.ids if (self.d.path/f"f{a:04d}.npz").exists()],int)
        if not len(available):return []
        # Candidate order uses TRAIN references and this one query only; no
        # neighboring validation frames provide features, rankings or geometry.
        dist=abs(available-i)
        bytime=available[np.argsort(dist,kind="stable")]
        byrot=available[np.argsort(base.angle(self.s.rot[available].transpose(0,2,1)@self.s.rot[i]),kind="stable")]
        sparse=np.array([a for a in self.native if a in available],int)
        if not len(sparse):return []
        sparse=sparse[np.argsort(abs(sparse-i),kind="stable")]
        desc=self.d.global_feature(i)
        # Restrict appearance retrieval to stable sparse references and a bounded
        # temporal shortlist of dense training frames.
        more=sorted(set(sparse.tolist()+bytime[:12].tolist()))
        ranked=sorted(more,key=lambda a:-float(np.dot(self.d.global_feature(a),desc)))
        return list(dict.fromkeys(map(int,[sparse[0],bytime[0],byrot[0],ranked[0],*sparse[1:3],*bytime[1:3],
                                           *ranked[1:4],*byrot[1:3]])))[:8]

    def register(self,i):
        if i in self.s.anchors:raise ValueError("Query accidentally admitted as training map")
        refs=self.refs(i);pairs=[];pair_stats=[]
        qxy=self.d.features(i)["keypoints"][0].numpy()
        for a in refs:
            pid,key=self.crosswalk(a)
            if not len(pid):continue
            match=self.d.match(a,i)
            sx=self.d.features(a)["keypoints"][0].numpy()
            m=match[key];good=m>=0
            fit=match>=0
            held=((pid.astype(np.uint64)*2654435761 % (2**32)) % 5 == 0)
            fit[key[held]]=False
            before=int(good.sum())
            good_idx=np.flatnonzero(good)
            good[:]=False
            if fit.sum()>=12 and len(good_idx):
                # Reject cross-view descriptor confusions before PnP. Exclude
                # the PnP-check landmarks when estimating this two-view model too.
                cv2.setRNGSeed(101+i)
                F,mask=cv2.findFundamentalMat(sx[fit],qxy[match[fit]],cv2.USAC_MAGSAC,2.,.999,2000)
                if F is not None and F.shape==(3,3) and mask is not None and mask.sum()>=10:
                    u=np.column_stack([sx[key[good_idx]],np.ones(len(good_idx))])
                    v=np.column_stack([qxy[m[good_idx]],np.ones(len(good_idx))])
                    fu=u@F.T;fv=v@F
                    sampson=np.abs((fu*v).sum(axis=1))/np.maximum(1e-10,np.sqrt(
                        (fu[:,:2]**2+fv[:,:2]**2).sum(axis=1)))
                    good[good_idx[sampson<=2.5]]=True
            pair_stats.append({"anchor":a,"raw_mapped_matches":before,"two_view_verified":int(good.sum())})
            pairs.extend((int(p),int(j),int(a)) for p,j in zip(pid[good],m[good]))
        # One world landmark ↔ one query keypoint even when many anchors match.
        assignments={}
        for p,j,a in pairs:assignments.setdefault((p,j),[]).append(a)
        ranking=sorted(assignments,key=lambda pj:(-len(assignments[pj]),min(abs(a-i) for a in assignments[pj]),pj))
        usedp,usedq,groups=set(),set(),{}
        for p,j in ranking:
            if p in usedp or j in usedq:continue
            usedp.add(p);usedq.add(j)
            for a in assignments[(p,j)]:
                groups.setdefault(a,[]).append([p,*qxy[j],a,3])
        row,ev=base.solve(self.s,i,[np.array(g) for g in groups.values()])
        row["descriptor_references"]=refs
        row["descriptor_one_to_one"]=True
        row["descriptor_two_view_pairs"]=pair_stats
        if row["registered"]:row["method"]="pnp_frozen_landmarks_cpu_lightglue"
        return fix_failed(row),np.column_stack([np.full(len(ev),i),ev])


def get_row(cache,i,queries):
    p=cache/f"q{i:04d}.npz"
    if not p.exists():
        cache.mkdir(parents=True,exist_ok=True)
        row,obs=queries.register(i)
        base.checkpoint(p,[row],[obs])
    with np.load(p) as f:return json.loads(str(f["rows"]))[0],f["obs"]


def enrich_angular(out,records,folds):
    b=ci.load(ci.BUNDLE)
    n=np.array(b["ground_plane"]["plane_normal"])
    origin=np.median(np.load(b["initialization"])["object_centers"],axis=0)
    x=np.cross(n,np.eye(3)[np.argmin(abs(n))]);x/=np.linalg.norm(x);y=np.cross(n,x)
    az={}
    for r in records:
        t=r["tuning_pose"]
        if t and t["registered"]:
            w=np.array(t["extrinsic"]);v=-w[:3,:3].T@w[:3,3]-origin
            az[r["encoded_index"]]=float(np.degrees(np.arctan2(v@y,v@x))%360)
    audit=[]
    for f in folds["folds"]:
        train=[az[i] for i in f["train"] if i in az]
        if not train:continue
        delta={str(i):float(np.min(np.abs((np.array(train)-az[i]+180)%360-180))) for i in f["validation"] if i in az}
        audit.append({"fold":f["fold"],"audited_queries":len(delta),"query_count":len(f["validation"]),
                      "nearest_train_camera_center_azimuth_deg":delta,
                      "within_8deg_of_measured_train":sum(v<8 for v in delta.values())})
    ci.save(out/"viewpoint_audit.json",{"basis":"Post hoc descriptive azimuth about fit-hull median, projected on fit ground plane. Uses spent-clean registrations only. Not a fold-training input.",
                    "limit":"Heading sectors are inertial angular blocks, NOT guaranteed independent positions or azimuths. Near top-down, small lateral translation changes camera-center azimuth substantially.",
                    "folds":audit,"measured_azimuth_deg":az})
    folds["physical_angular_audit"]=str(out/"viewpoint_audit.json")


def run(out,threads,features,mode="full"):
    initial=snapshot(out);poses0=ci.load(initial/"poses.json");folds=ci.load(initial/"folds.json")
    data=ci.imu();kp=ct.keypoints();scene=base.Scene(ci.BASE,kp,data[3]);K,_,_=base.shared_calibration(scene)
    report,stats=shared_merge(out,initial,scene,K)
    enrich_angular(out,report["frames"],folds)
    if mode=="merge":
        print("Verified clean union",stats["all_view"]["registered"],flush=True);return
    key=base.hexkey(poses0["content_key"]+ci.digest(__file__)+features.name)
    d=out/"cache"/("rescue-"+key[:16])
    match=Direct(features,d/"pairs",threads)
    exports=[]
    # Interleave the five folds so a bounded/interrupted run still gives every
    # independent map a localization attempt. Publish checkpoints, never zeros as scores.
    for f in folds["folds"]:
        name=f"fold{f['fold']}"
        initial_fold=ci.load(initial/name/"poses.json")
        s=base.Scene(f["dense_BA"]["model"],kp,data[3],set(f["sparse_BA"]["registered_anchor_indices"]))
        q=MapQueries(s,match,dense=True)
        if set(q.ids)-set(f["train"]):raise ValueError("Held-out frame used as descriptor source")
        exports.append((name,f,initial_fold,s,q,{}))
    for step in range(max(len(f["validation"]) for _,f,*_ in exports)):
        for name,f,orig,s,q,rr in exports:
            if step>=len(f["validation"]):continue
            i=f["validation"][step]
            row,obs=get_row(d/name,i,q)
            if not set(row["descriptor_references"]).issubset(f["train"]):raise ValueError("OOF source leak")
            rr[i]=(row,obs)
        if step%35==0:
            print("fold descriptor checks",step,[(name,sum(r["registered"] for r,o in rr.values()),len(rr)) for name,*_,rr in exports],flush=True)
            ci.save(out/"partial_fold_registration.json",{"status":"partial CPU descriptor checks, not a reconstruction score",
                    "folds":[{"fold":f["fold"],"attempted":len(rr),"possible":len(f["validation"]),
                              "accepted":[r for r,o in rr.values() if r["registered"]]}
                             for name,f,orig,s,q,rr in exports]})
    for name,f,orig,s,q,rr in exports:
        rows=[];obs=[]
        first=obsfile(initial/name/"validation_observations.npz")
        for r in orig["validation"]:
            i=r["encoded_index"];a,ao=rr[i]
            if r["registered"]:
                rows.append(r);obs.append(first[first[:,0]==i])
            else:
                a["initial_attempt_reason"]=r["reason"];rows.append(a);obs.append(ao)
        obs=np.concatenate(obs)
        orig.update(validation=rows,descriptor_crosswalk_audit=q.audit,
                    recovery="CPU LightGlue vs verified training anchor keypoints and optionally dense BA training observations; one-to-one query/landmark association; no query-to-query links")
        fp=out/name/"poses.json";ci.save(fp,orig);base.save_obs(out/name/"validation_observations.npz",obs)
        f.update(pose_file=str(fp),validation_summary=base.reprojection_summary(rows,obs,s,s.K),initial_registered_queries=ci.load(initial/"folds.json")["folds"][f["fold"]]["validation_summary"]["registered"])
    ci.save(out/"folds.json",folds)
    ci.save(out/"partial_fold_registration.json",{"status":"complete; see verified fold rows and observations in folds.json",
             "coverage":[f["validation_summary"]["registered"] for f in folds["folds"]]})
    print("INDEPENDENT FOLDS VERIFIED",[(f["fold"],f["validation_summary"]["registered"]) for f in folds["folds"]],flush=True)
    queries=MapQueries(scene,match)
    recovered={}
    candidates=[r for r in poses0["frames"] if r["encoded_index"] not in scene.anchors and (
        not r["registered"] or (r["tuning_pose"] and not r["tuning_pose"]["registered"]))]
    for r in sorted(candidates,key=lambda x:(x["spent_or_buffer"],x["encoded_index"])):
        i=r["encoded_index"]
        recovered[i]=get_row(d/"shared",i,queries)
        if len(recovered)%60==0:print("shared descriptor checks",len(recovered),len(candidates),flush=True)
    report,stats=shared_merge(out,initial,scene,K,recovered)
    enrich_angular(out,report["frames"],folds)
    stats["independently_registered_fold_queries"]=sum(f["validation_summary"]["registered"] for f in folds["folds"])
    stats["descriptor_recovery_content_key"]=key
    stats["descriptor_model"]=ci.load(features/"model.json")
    stats["completed_unix_seconds"]=time.time()
    ci.save(out/"folds.json",folds);ci.save(out/"stats.json",stats)
    ci.save(out/"recovery.json",{"initial":str(initial),"shared_crosswalk":queries.audit,
        "content_key":key,"final_registered":stats["all_view"]["registered"],
        "fold_results":[(f["fold"],f["validation_summary"]["registered"],len(f["validation"])) for f in folds["folds"]],
        "spent_use":"Descriptor query images standalone; every reference exclusively historical fit. Spent query features never enter any shared-clean or OOF map or tracking path."})
