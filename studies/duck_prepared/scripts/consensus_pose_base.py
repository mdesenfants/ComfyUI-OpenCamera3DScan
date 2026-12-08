"""CPU Stage 0: register native-rate Pixel frames to the historical fit-only world.

Run from the workspace: runtime\\da3-venv\\Scripts\\python.exe scripts\\consensus_dense_poses.py
--verify-only reprojects the published evidence without running LK, PnP, or BA.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc
from scipy.spatial.transform import Rotation

import consensus_pose_inputs as ci
import consensus_pose_tracks as ct


def hexkey(s):
    return hashlib.sha256(s.encode()).hexdigest()


def extrinsic(image):
    w = np.eye(4)
    w[:3] = image.cam_from_world().matrix()
    return w


def quant(a):
    return None if len(a) == 0 else {"count": len(a), "median_px": float(np.median(a)),
                                     "p95_px": float(np.percentile(a, 95)),
                                     "fraction_le_5px": float(np.mean(np.asarray(a) <= 5.))}


def angle(m):
    return np.degrees(np.arccos(np.clip((np.trace(m, axis1=-2, axis2=-1)-1)/2, -1, 1)))


def wk(f, x, y):
    return np.array([[f,0,x], [0,f,y], [0,0,1.]], dtype=float)


class Scene:
    def __init__(self, path, pts, rotations, anchor_indices=None):
        self.path = Path(path)
        r = pc.Reconstruction(self.path)
        self.xyz = {int(k): np.asarray(p.xyz).copy() for k,p in r.points3D.items()}
        cam = next(iter(r.cameras.values()))
        if cam.model_name != "SIMPLE_RADIAL" or (cam.width, cam.height) != (1080,1920):
            raise RuntimeError("Unexpected source camera model")
        f,x,y,k = cam.params
        self.K, self.D = wk(f,x,y), np.array([k,0.,0.,0.])
        self.anchors = {}
        self.rot = rotations
        for im in r.images.values():
            idx = ci.frame_no(im.name)
            if anchor_indices is not None and idx not in anchor_indices:
                continue
            features = np.asarray([p.xy for p in im.points2D])
            if not np.allclose(ct.small(features), pts[idx], atol=1e-4):
                raise RuntimeError(f"Original ALIKED index mapping mismatch for {idx}")
            pid = np.array([p.point3D_id if p.has_point3D() else -1 for p in im.points2D], np.int64)
            valid = np.flatnonzero(pid >= 0)
            self.anchors[idx] = (extrinsic(im), valid, pid[valid], features[valid])
        self.ids = np.array(sorted(self.anchors), dtype=int)
        # A held-out subset of short anchor pairs tests whether the gyro conjugation
        # is trustworthy; we never borrow the earlier full-video calibration.
        a, b = self.ids[:-1], self.ids[1:]
        a,b = a[(b-a)<=24], b[(b-a)<=24]
        self.X = None
        self.gyro_report = {"supported": False, "pairs": len(a)}
        if len(a) >= 8:
            vis = Rotation.from_matrix([self.anchors[j][0][:3,:3] @ self.anchors[i][0][:3,:3].T
                                        for i,j in zip(a,b)]).as_rotvec()
            dev = Rotation.from_matrix(rotations[b].transpose(0,2,1) @ rotations[a]).as_rotvec()
            test = np.arange(len(a)) % 3 == 2
            X,_ = Rotation.align_vectors(vis[~test], dev[~test])
            d = (Rotation.from_rotvec(vis[test]).inv() * X * Rotation.from_rotvec(dev[test]) * X.inv())
            errs = np.degrees(d.magnitude())
            good = bool(np.median(errs) < 1.5 and np.percentile(errs,95) < 3.5)
            self.X = X.as_matrix() if good else None
            self.gyro_report = {"supported": good, "fit_pairs": int((~test).sum()), "heldout_pairs": int(test.sum()),
                                "heldout_median_deg": float(np.median(errs)), "heldout_p95_deg": float(np.percentile(errs,95)),
                                "camera_from_device": X.as_matrix().tolist(), "role": "rotation sanity veto, never translation or interpolation"}

    def gyro_error(self, w, a, i):
        if self.X is None:
            return None
        pred = self.X @ self.rot[i].T @ self.rot[a] @ self.X.T @ self.anchors[a][0][:3,:3]
        return float(angle(w[:3,:3] @ pred.T))

    def points(self, ids):
        return np.array([self.xyz[int(p)] for p in ids], dtype=float)


def project(scene, w, obs, pinhole=None):
    if not len(obs):
        return np.zeros(0), np.zeros(0)
    p = scene.points(obs[:,0])
    q, _ = cv2.projectPoints(p, cv2.Rodrigues(w[:3,:3])[0], w[:3,3], scene.K, scene.D)
    uv = obs[:,1:3]
    z = p@w[2,:3] + w[2,3]
    if pinhole is not None:
        uv = cv2.undistortPoints(np.ascontiguousarray(uv[:,None]), scene.K, scene.D, P=pinhole)[:,0]
        cam = p@w[:3,:3].T + w[:3,3]
        q = (cam@pinhole.T)[:,:2] / cam[:,2:]
    return np.linalg.norm(q.reshape(-1,2)-uv, axis=1), z


# Measurement table: point_id, native portrait x,y, anchor, measurement method
# (0 original BA observation, 1 causal LK path, 2 direct two-image match).
def measured(scene, bank, i, a, xy, kind):
    if xy is None:
        return np.empty((0,5))
    _, valid, pid, _ = scene.anchors[a]
    xy = xy[valid]
    keep = np.isfinite(xy).all(axis=1)
    return np.column_stack([pid[keep], ct.native(xy[keep]), np.full(keep.sum(), a), np.full(keep.sum(), kind)])


def original(scene, i):
    w, _, pid, xy = scene.anchors[i]
    obs = np.column_stack([pid, xy, np.full(len(pid),i), np.zeros(len(pid))])
    errs,z = project(scene,w,obs)
    if np.mean(z>0)<.95:
        raise ValueError(f"Anchor {i} cheirality failed")
    row = {"encoded_index": i, "registered": True, "method": "frozen_sfm_anchor", "extrinsic": w.tolist(),
           "confidence": 1.0, "reason": "retained_fit_map_anchor", "support": {"unique_points": len(obs), "anchors":[i]},
           "residuals":{"original_ba_observations":quant(errs)}, "gyro_error_deg":None,
           "verification":"in-map BA observations, not an independent localization"}
    return row,np.column_stack([obs,np.zeros(len(obs))])


def failed(i, reason, support=None, residuals=None):
    return {"encoded_index": i, "registered": False, "extrinsic": None, "confidence": 0.0, "method": "failed",
            "reason": reason, "support": support or {}, "residuals": residuals or {}, "gyro_error_deg":None,
            "verification":None}


def solve(scene, i, groups):
    # Keep one measurement per unique landmark, preferring the nearest measured
    # source. Preserve validation measurements from a separate source if possible.
    groups = sorted([g for g in groups if len(g)], key=lambda g: (abs(i-g[0,3]), g[0,4], -len(g)))
    if not groups:
        return failed(i, "no_verified_2d_3d_correspondences"), np.empty((0,6))
    allm = np.concatenate(groups)
    _, unique = np.unique(allm[:,0].astype(int), return_index=True)
    obs = allm[np.sort(unique)]
    # Fixed split on landmark ID, before RANSAC and independently of the measured residuals.
    check = ((obs[:,0].astype(np.uint64)*2654435761 % (2**32)) % 5 == 0)
    support = {"anchors": sorted(set(allm[:,3].astype(int).tolist())), "unique_points": len(obs),
               "raw_observations": len(allm), "fit_points":int((~check).sum()), "check_points":int(check.sum()),
               "source_types":sorted(set(allm[:,4].astype(int).tolist()))}
    fit, val = obs[~check],obs[check]
    if len(fit)<10:
        return failed(i,"too_few_disjoint_fit_points",support), np.empty((0,6))
    world, uv = scene.points(fit[:,0]), np.ascontiguousarray(fit[:,1:3], dtype=np.float64)
    cv2.setRNGSeed(101+i)
    try:
        ok,rv,tv,idx = cv2.solvePnPRansac(world,uv,scene.K,scene.D,flags=cv2.SOLVEPNP_AP3P,
                                          iterationsCount=420, reprojectionError=3.5,confidence=.999)
    except cv2.error:
        ok,idx = False,None
    support["ransac_inliers"] = 0 if idx is None else len(idx)
    if not ok or idx is None or len(idx)<6:
        return failed(i,"pnp_ransac_no_consensus",support), np.empty((0,6))
    idx = idx.ravel()
    rv,tv = cv2.solvePnPRefineLM(world[idx],uv[idx],scene.K,scene.D,rv,tv)
    w = np.eye(4); w[:3,:3] = cv2.Rodrigues(rv)[0]; w[:3,3] = tv.ravel()
    err,z = project(scene,w,fit)
    good = (z>0)&(err<=3.5)
    vv, vz = project(scene,w,val)
    inlier = fit[good]
    span = cv2.contourArea(cv2.convexHull(inlier[:,1:3].astype("f4"))) / (1080*1920) if len(inlier)>=3 else 0.
    cells = len(set(map(tuple,np.floor(inlier[:,1:3] / np.array([1080/4,1920/6])).astype(int))))
    support.update(inliers=len(inlier), inlier_fraction=float(good.mean()), hull_area_fraction=span, occupied_4x6_cells=cells)
    # Stronger corroboration when available: use a DISTINCT anchor's target
    # measurements of withheld landmarks, not a second fit of the primary tracks.
    main = Counter(inlier[:,3].astype(int)).most_common(1)[0][0] if len(inlier) else int(obs[0,3])
    extra = allm[(allm[:,3]!=main) & np.isin(allm[:,0],val[:,0])]
    if len(extra):
        _, u = np.unique(extra[:,0],return_index=True)
        extra = extra[np.sort(u)]
    ve, ez = project(scene,w,extra)
    residuals = {"fit_inliers":quant(err[good]),"all_fit_candidates":quant(err),"withheld_points":quant(vv),
                 "other_anchor_withheld_points":quant(ve)}
    gyro = scene.gyro_error(w, int(main), i)
    reason = None
    if good.sum()<10 or good.mean()<.35: reason = "insufficient_ransac_support"
    elif np.mean(z>0)<.85: reason="negative_depth"
    elif span<.0018 or cells<3: reason="spatially_concentrated_inliers"
    elif len(vv)<4: reason="insufficient_withheld_landmarks"
    elif np.mean((vv<=5.) & (vz>0))<.60 or np.median(vv)>3.8: reason="withheld_reprojection_failed"
    elif len(ve)>=7 and np.mean((ve<=6.) & (ez>0))<.45: reason="second_anchor_disagrees"
    elif gyro is not None and gyro>4.+min(4.,abs(i-main)*.03): reason="gyro_rotation_inconsistent"
    if reason:
        row = failed(i,reason,support,residuals)
        row["gyro_error_deg"] = gyro
        return row,np.empty((0,6))
    confidence = min(1., good.sum()/35.)*.25 + .25*good.mean() + .30*np.mean(vv<=5.) + .20*(len(ve)>=7 and np.median(ve)<=4.)
    row = {"encoded_index":i,"registered":True,"extrinsic":w.tolist(),"confidence":float(confidence),
           "method":"pnp_frozen_landmarks","reason":"pnp_passed_checks","support":support,"residuals":residuals,
           "primary_anchor":int(main),"gyro_error_deg":gyro,
           "verification":"disjoint withheld landmark IDs"+("; alternate anchor measurements available" if len(ve) else "")}
    # The independent landmark check never feeds refinement or dense BA.
    evidence = np.concatenate([np.column_stack([fit,np.where(good,1,2)]),
                               np.column_stack([val,np.full(len(val),3)]),
                               np.column_stack([extra,np.full(len(extra),4)])])
    return row,evidence


def nearest(scene, i, limit=5):
    ranked_time = scene.ids[np.argsort(abs(scene.ids-i),kind="stable")]
    ranked_angle = scene.ids[np.argsort(angle(scene.rot[scene.ids].transpose(0,2,1) @ scene.rot[i]),kind="stable")]
    # Alternating origins allows loop views that are far away in time.
    return list(dict.fromkeys(int(a) for pair in zip(ranked_time[:limit],ranked_angle[:limit]) for a in pair))[:limit]


def register(scene, bank, i, prefix, mode, eval_query=False):
    if i in scene.anchors:
        if eval_query:
            raise RuntimeError("Held-out query is a map anchor")
        return original(scene,i)
    groups, candidates = [], []
    if not eval_query:
        for sign in (-1,1):
            ids = scene.ids[scene.ids<i][::-1] if sign==-1 else scene.ids[scene.ids>i]
            for a in ids[:2]:
                a = int(a)
                l,h = sorted([a,i])
                if prefix[h+1]-prefix[l] or h-l>112:
                    continue
                groups.append(measured(scene,bank,i,a,bank.temporal(a,i,mode),1))
    row, evidence = solve(scene,i,groups)
    # Frozen fallback: direct two-image localization, no chain through an
    # excluded sector. Always try an independent view on a one-source PnP.
    if not row["registered"] or len(row["support"].get("anchors",[]))<2:
        temporal = row
        for a in nearest(scene,i,limit=7):
            g = measured(scene,bank,i,a,bank.direct(a,i),2)
            if len(g)>=4:
                candidates.append(g)
            if len(candidates)>=3:
                break
        if candidates:
            alternative, other = solve(scene,i,groups+candidates)
            if alternative["registered"] or not row["registered"]:
                row,evidence = alternative,other
            elif alternative["reason"] in ("second_anchor_disagrees","gyro_rotation_inconsistent","withheld_reprojection_failed"):
                row,evidence=alternative,other
        row["direct_attempted"] = True
        row["direct_candidate_groups"] = len(candidates)
        row["temporal_only_reason"] = temporal["reason"]
    return row,evidence


def checkpoint(p, rows, obs):
    t = p.with_suffix(".writing.npz")
    arr = np.concatenate(obs) if obs else np.empty((0,7))
    np.savez_compressed(t, rows=json.dumps(rows,allow_nan=False), obs=arr)
    os.replace(t,p)


def lane(name, scene, bank, ids, allowed, mode, cache, eval_query=False):
    d = cache / name
    d.mkdir(parents=True,exist_ok=True)
    forbidden = np.ones(ci.N, dtype=int)
    forbidden[allowed] = 0
    prefix = np.r_[0,np.cumsum(forbidden)]
    allrows, obs = [], []
    for k in range(0,len(ids),24):
        path = d / f"{k:04d}.npz"
        chunk = ids[k:k+24]
        if not path.exists():
            rows, coords = [], []
            for i in chunk:
                if i not in allowed and not eval_query:
                    raise ValueError("Nontrain target used in a protected lane")
                row, measurement = register(scene,bank,i,prefix,mode,eval_query)
                rows.append(row)
                if len(measurement):
                    coords.append(np.column_stack([np.full(len(measurement),i),measurement]))
            checkpoint(path,rows,coords)
        with np.load(path) as f:
            rows = json.loads(str(f["rows"]))
            if [r["encoded_index"] for r in rows] != chunk:
                raise ValueError(f"Stale lane cache: {name}")
            allrows.extend(rows)
            obs.append(f["obs"])
        if k%120 == 0:
            print(f"{name}: {min(k+24,len(ids))}/{len(ids)}",flush=True)
    return allrows,np.concatenate(obs) if obs else np.empty((0,7))


def source_camera(scene):
    return {"model":"SIMPLE_RADIAL","width":1080,"height":1920,"intrinsic":scene.K.tolist(),
            "opencv_distortion_k1_k2_p1_p2":scene.D.tolist(),"raw_width":1920,"raw_height":1080,
            "raw_to_portrait":"disable orientation auto; rotate 90 degrees clockwise","opencv_resize_scale_for_lk":.5}


def reprojection_summary(rows, obs, scene, pinhole):
    vals,fit,anchors,other=[],[],[],[]
    for r in rows:
        if not r["registered"]:
            if r["extrinsic"] is not None:
                raise ValueError("Unregistered row has pose")
            continue
        i = r["encoded_index"]
        ob = obs[obs[:,0]==i,1:]
        if not len(ob):
            raise ValueError(f"Registered frame {i} lacks replayable observations")
        e,z = project(scene,np.array(r["extrinsic"]),ob,pinhole)
        for role,collector in [(0,anchors),(1,fit),(3,vals),(4,other)]:
            es = e[ob[:,-1]==role]
            collector.extend(es.tolist())
        if r["method"] != "frozen_sfm_anchor":
            # Match stored raw residuals as an independent cache/export integrity check.
            raw,z = project(scene,np.array(r["extrinsic"]),ob)
            for key,role in [("fit_inliers",1),("withheld_points",3)]:
                measured = np.median(raw[ob[:,-1]==role])
                if abs(measured-r["residuals"][key]["median_px"])>1e-5:
                    raise ValueError(f"Measurement replay mismatch for {i}")
    return {"frames":len(rows),"registered":sum(r["registered"] for r in rows),"anchors":sum(r["method"]=="frozen_sfm_anchor" for r in rows),
            "failed_by_reason":dict(Counter(r["reason"] for r in rows if not r["registered"])),
            "pinhole_pooled_fit_inliers":quant(fit),"pinhole_pooled_withheld_unique_landmarks":quant(vals),
            "pinhole_pooled_alternate_anchor_withheld":quant(other),"pinhole_original_BA_observations":quant(anchors)}


def save_obs(p,obs):
    t=p.with_suffix(".writing.npz")
    np.savez_compressed(t, observations=obs)
    os.replace(t,p)


def shared_calibration(scene):
    und=pc.Reconstruction(ci.UND)
    c=next(iter(und.cameras.values()))
    fx,fy,cx,cy=c.params
    K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
    fit=ci.load(ci.BUNDLE)
    diffs=[]
    for f in fit["frames"]:
        w=scene.anchors[f["encoded_index"]][0]
        diffs.append(np.max(np.abs(w-np.array(f["extrinsic"]))))
        if not np.allclose(K,f["intrinsic"]):
            raise ValueError("Wrong pinhole K")
    if len(scene.ids)!=72 or max(diffs)>2e-6 or len(scene.xyz)!=2678:
        raise ValueError("Not the established fit-only map or world")
    return K,c,{"matched_fit_bundle_frames":len(diffs),"max_abs_world_to_camera_delta":float(max(diffs)),
                "source_model":str(ci.BASE),"pinhole_model":str(ci.UND),"fit_bundle":str(ci.BUNDLE),
                "landmarks":len(scene.xyz),"registered_anchors":len(scene.ids)}


def dense_ba(scene, train, obs, allowed, path, threads):
    result=path/"result.json"
    if result.exists():
        return ci.load(result)
    path.mkdir(parents=True,exist_ok=True)
    rec=pc.Reconstruction(scene.path)
    cid=next(iter(rec.cameras))
    added=[]
    for row in train:
        i=row["encoded_index"]
        if not row["registered"] or i in scene.anchors:
            continue
        a=obs[(obs[:,0]==i)&(obs[:,-1]==1)]
        if i not in allowed or not len(a) or not set(a[:,4].astype(int)).issubset(allowed):
            raise ValueError("Nontraining observation in dense BA")
        imid=10000+i
        im=pc.Image(name=f"dense_{i:04d}.jpg",keypoints=np.ascontiguousarray(a[:,2:4]),camera_id=cid,image_id=imid)
        rec.add_image_with_trivial_frame(im,pc.Rigid3d(np.asarray(row["extrinsic"])[:3]))
        for j,o in enumerate(a):
            rec.add_observation(int(o[1]),pc.TrackElement(imid,j))
        added.append(i)
    opts=pc.BundleAdjustmentOptions()
    opts.refine_focal_length=False
    opts.refine_extra_params=False
    opts.refine_principal_point=False
    opts.ceres.use_gpu=False
    opts.print_summary=False
    opts.ceres.solver_options.num_threads=threads
    opts.ceres.solver_options.max_num_iterations=40
    opts.ceres.loss_function_type=pc.LossFunctionType.HUBER
    opts.ceres.loss_function_scale=1.5
    before=rec.compute_mean_reprojection_error()
    pc.bundle_adjustment(rec,opts)
    if not rec.is_valid():
        raise RuntimeError("Invalid dense training BA")
    rec.update_point_3d_errors()
    after=rec.compute_mean_reprojection_error()
    rec.write(path)
    data={"model":str(path),"added_dense_train_indices":added,"camera_count":len(rec.images),
          "train_only":True,"shared_map_initialization":False,"intrinsics":"held fixed at independently estimated fold intrinsics",
          "mean_landmark_error_before_px":before,"mean_landmark_error_after_px":after,
          "source_anchor_indices":scene.ids.tolist(),"observations":rec.compute_num_observations(),
          "method":"CPU Ceres Huber joint 3D points + train cameras; no validation or spent pixels/paths"}
    ci.save(result,data)
    return data


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ci.DEFAULT_OUT)
    parser.add_argument("--threads",type=int,default=5)
    parser.add_argument("--verify-only",action="store_true")
    args=parser.parse_args()
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(max(1,args.threads));cv2.ocl.setUseOpenCL(False)
    start=time.monotonic()
    sources=ci.source_audit()
    k=hexkey(json.dumps(sources,sort_keys=True)+ci.digest(ci.__file__))
    tk=hexkey(k+ci.digest(ct.__file__))
    sk=hexkey(tk+ci.digest(__file__)+cv2.__version__+pc.__version__)
    ts,pts,yaw,rot,g,acc,bias=ci.imu()
    spent,exclude,folds=ci.split_sets(yaw)
    kp=ct.keypoints()
    scene=Scene(ci.BASE,kp,rot)
    K,cam,align=shared_calibration(scene)
    if args.verify_only:
        poses=ci.load(out/"poses.json")
        if poses["content_key"]!=sk or poses["source_hashes"]!=sources:
            raise RuntimeError("Published pose inputs/implementation have changed")
        with np.load(out/"observations_all.npz") as f:
            actual=reprojection_summary(poses["frames"],f["observations"],scene,K)
        if actual!=ci.load(out/"stats.json")["all_view"]:
            raise ValueError("Published statistics do not replay")
        print(json.dumps(actual,indent=2))
        return
    ci.save(out/"source_hashes.json",sources)
    gray=ci.decode(out,sources["sha256"][str(ci.VIDEO.relative_to(ci.ROOT))])
    bank=ct.Tracks(out/"cache"/("tracks-"+tk[:16]),gray,kp,exclude)
    clean=np.flatnonzero(~exclude).tolist()
    for f in folds:
        f["sparse_BA"]=ci.fold_map(out,f,k,args.threads)
    models=[Scene(f["sparse_BA"]["model"],kp,rot) if f["sparse_BA"]["model"] else None for f in folds]
    folddoc={"schema":"duck-dense-folds-v1","stage":"roles_frozen","basis":"gravity-projected gyro integral modulo 360, heading proxy; groups angular revisits, not equal-time bins",
             "fold_count":ci.N_FOLDS,"angular_buffer_deg":ci.BUFFER_DEG,"spent_indices":np.flatnonzero(spent).tolist(),
             "spent_or_buffer_indices":np.flatnonzero(exclude).tolist(),"folds":folds}
    ci.save(out/"folds.json",folddoc)
    reach=ct.requested_reach([scene.anchors]+[m.anchors for m in models if m])
    cache=out/"cache"/("solve-"+sk[:16])
    allidx=list(range(ci.N))
    for mode in ("clean","all"):
        for a,(l,h) in sorted(reach.items()):
            bank.build(a,l,mode);bank.build(a,h,mode)
        if mode=="clean":
            train,trainobs=lane("spent_clean",scene,bank,clean,clean,"clean",cache)
    # Descriptive lanes never feed the tuning or fold solvers.
    descriptive,obs=lane("descriptive",scene,bank,allidx,allidx,"all",cache)
    tlookup={r["encoded_index"]:r for r in train}
    for i,r in enumerate(descriptive):
        r.update(spent=bool(spent[i]),spent_or_buffer=bool(exclude[i]),tuning_pose=tlookup.get(i),
                 camera_timestamp_ns=int(ts[i]),presentation_timestamp_us=int(pts[i]),
                 gyro_rad_s_bias_corrected=g[i].tolist(),accelerometer_m_s2=acc[i].tolist(),
                 gyro_heading_deg=float((yaw[i]-yaw[0])%360),gyro_world_from_device=rot[i].tolist())
    report={"schema":"duck-dense-poses-v1","content_key":sk,"source_hashes":sources,
            "frame_count":ci.N,"width":cam.width,"height":cam.height,"intrinsic":K.tolist(),
            "world":"fit_bundle world; OpenCV/COLMAP world to camera; positive Z; arbitrary SfM units",
            "source_camera":source_camera(scene),"fit_alignment":align,"gyro_validation":scene.gyro_report,
            "gyro_bias_rad_s":bias.tolist(),"confidence_definition":"heuristic in [0,1] from inlier count/fraction, withheld agreement and second-source support; not a calibrated probability",
            "residual_units":"per-frame residuals in original portrait distorted pixels; stats reproject through fit_bundle pinhole",
            "interpretation":"primary pose is descriptive only; tuning_pose excludes entire historical spent blocks + buffers and any temporal path touching them but shares the 72-anchor map. NEVER use either as independent angular OOF.",
            "observation_columns":["encoded_index","point3D_id","portrait_x","portrait_y","anchor_index","method(0=map,1=temporal,2=two_image)","role(0=BA,1=fit_inlier,2=fit_outlier,3=withheld,4=other_anchor_withheld)"],
            "frames":descriptive}
    save_obs(out/"observations_all.npz",obs);save_obs(out/"observations_tuning.npz",trainobs)
    ci.save(out/"poses.json",report)
    stats={"all_view":reprojection_summary(descriptive,obs,scene,K),
           "spent_clean_shared_map":reprojection_summary(train,trainobs,scene,K),
           "decoded_frames":len(gray),"spent_or_buffer":int(exclude.sum()),"spent":int(spent.sum()),
           "all_906_accounted":len(descriptive)==ci.N,"interpolated_registrations":0,"device":"CPU; OpenCL and BA GPU disabled",
           "elapsed_this_invocation_seconds":time.monotonic()-start,"folds_complete":False}
    ci.save(out/"stats.json",stats)
    print("SHARED MAP COMPLETE",json.dumps(stats["all_view"]),flush=True)
    for f,m in zip(folds,models):
        if m is None:
            f["status"]="independent_fold_map_unavailable"
            continue
        name=f"fold{f['fold']}"
        allowed=f["train"]
        rr,measure=lane(name+"-train",m,bank,allowed,allowed,"clean",cache)
        ba=dense_ba(m,rr,measure,allowed,cache/(name+"-dense-BA"),args.threads)
        f["dense_BA"]=ba
        refined=Scene(ba["model"],kp,rot,set(m.ids))
        val,vo=lane(name+"-query",refined,bank,f["validation"],allowed,"clean",cache,eval_query=True)
        fold_dir=out/name;fold_dir.mkdir(exist_ok=True)
        save_obs(fold_dir/"validation_observations.npz",vo)
        r=pc.Reconstruction(ba["model"])
        trainposes={ci.frame_no(x.name):extrinsic(x).tolist() for x in r.images.values()}
        training=[{"encoded_index":x["encoded_index"],"registered":x["encoded_index"] in trainposes,
                   "extrinsic":trainposes.get(x["encoded_index"]),"before_BA":x} for x in rr]
        fp=fold_dir/"poses.json"
        ci.save(fp,{"world":"independent fold-local arbitrary gauge. Not interchangeable with fit_bundle. No alignment through validation or shared-map geometry.",
                    "source_camera":source_camera(refined),"train":training,"validation":val,
                    "validation_policy":"individually relocalized query vs training anchor images only; never track through another validation image; disjoint landmark residuals are localization checks, not independent geometry scores",
                    "source_map":ba["model"],"gyro_validation":refined.gyro_report})
        f.update(status="independent_fold_local_BA",pose_file=str(fp),
                 validation_summary=reprojection_summary(val,vo,refined,refined.K),
                 training_registered=len(trainposes))
        ci.save(out/"folds.json",folddoc)
    folddoc["stage"]="complete"
    folddoc["independence_audit"]={"map_inputs":"per-fold DB physically stripped of excluded images, features, priors and pair edges; pairwise features extracted per image; camera re-initialized from nominal focal, not shared BA",
                                 "trajectory":"train paths must be wholly train; each validation query direct vs train anchors only; dense BA uses only unique train PnP fit inliers + original sparse train tracks",
                                 "spent":"six complete time blocks plus 8-frame margins always removed before any training/fold localization",
                                 "limit":"fold products have independent gauge and radial intrinsics; shared fit_bundle is not evaluation-safe for rotating CV. No shape/photometric OOF performance claimed."}
    ci.save(out/"folds.json",folddoc)
    stats.update(folds_complete=all(f.get("status")=="independent_fold_local_BA" for f in folds),
                 independently_registered_fold_queries=sum(f.get("validation_summary",{}).get("registered",0) for f in folds),
                 total_fold_queries=len(clean),elapsed_this_invocation_seconds=time.monotonic()-start)
    ci.save(out/"stats.json",stats)
    print(json.dumps(stats,indent=2))


if __name__=="__main__":
    main()
