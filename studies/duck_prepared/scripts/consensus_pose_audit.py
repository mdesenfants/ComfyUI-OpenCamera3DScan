"""Post-fit fold geometry audit; read-only with respect to the fitted cameras."""
import sqlite3
from pathlib import Path

import numpy as np
import pycolmap as pc

import consensus_pose_base as base
import consensus_pose_inputs as ci


def residuals(rec):
    cam=next(iter(rec.cameras.values()))
    f,x,y,k=cam.params
    ks=base.wk(f,x,y)
    xyz={int(i):p.xyz.copy() for i,p in rec.points3D.items()}
    errors=[]
    for im in rec.images.values():
        pts=[p for p in im.points2D if p.has_point3D()]
        w=base.extrinsic(im)
        p=np.array([xyz[int(z.point3D_id)] for z in pts])@w[:3,:3].T+w[:3,3]
        u=p[:,:2]/p[:,2:]
        uv=u*(1+k*(u*u).sum(axis=1,keepdims=True))*f+ks[:2,2]
        errors.extend(np.linalg.norm(uv-np.array([z.xy for z in pts]),axis=1))
    return np.asarray(errors)


def center(w):
    return -w[:3,:3].T@w[:3,3]


def fit_similarity(source,target):
    a,b=source.mean(axis=0),target.mean(axis=0)
    s,t=source-a,target-b
    u,sv,vt=np.linalg.svd(s.T@t)
    d=np.ones(3);d[-1]=np.sign(np.linalg.det(vt.T@u.T))
    R=vt.T@np.diag(d)@u.T
    scale=float((sv*d).sum()/(s*s).sum())
    shift=b-scale*R@a
    err=np.linalg.norm(scale*source@R.T+shift-target,axis=1)
    return {"scale":scale,"rotation":R.tolist(),"translation":shift.tolist(),
            "center_error_map_units_median":float(np.median(err)),"center_error_map_units_p95":float(np.percentile(err,95)),
            "center_error_relative_to_center_cloud_radius_p95":float(np.percentile(err,95)/np.sqrt((t*t).sum()/len(t)))}


def run(out):
    folds=ci.load(out/"folds.json")
    shared=pc.Reconstruction(ci.BASE);shared_center={ci.frame_no(x.name):x.projection_center() for x in shared.images.values()}
    data=[]
    for f in folds["folds"]:
        if not f.get("pose_file"):continue
        allowed=set(f["train"]);sparse=pc.Reconstruction(f["sparse_BA"]["model"])
        dense=pc.Reconstruction(f["dense_BA"]["model"])
        fp=ci.load(f["pose_file"])
        raw={ci.frame_no(im.name):im for im in sparse.images.values()}
        full={ci.frame_no(im.name):im for im in dense.images.values()}
        if set(full)-allowed or set(full)&set(f["validation"]):raise ValueError("Nontrain camera in BA")
        # Rebuild pre-BA observations from the dense model's immutable 2D
        # measurements, paired with pre-BA camera and point positions.
        xyz={i:p.xyz.copy() for i,p in sparse.points3D.items()}
        train={r["encoded_index"]:r["before_BA"] for r in fp["train"]}
        f0,x,y,k=next(iter(sparse.cameras.values())).params
        pre=[]
        for i,im in full.items():
            obs=[p for p in im.points2D if p.has_point3D()]
            w=np.array(train[i]["extrinsic"])
            p=np.array([xyz[m.point3D_id] for m in obs])@w[:3,:3].T+w[:3,3]
            uv=p[:,:2]/p[:,2:]
            uv=uv*(1+k*(uv*uv).sum(axis=1,keepdims=True))*f0+np.array([x,y])
            pre.extend(np.linalg.norm(uv-np.array([z.xy for z in obs]),axis=1))
        post=residuals(dense); pre=np.array(pre)
        both=sorted(set(raw)&set(shared_center))
        sim=fit_similarity(np.array([full[i].projection_center() for i in both]),
                           np.array([shared_center[i] for i in both])) if len(both)>=4 else None
        checkpoint=Path(f["dense_BA"]["model"]).parent/f"fold{f['fold']}-train"
        lineages=set();observation_count=0
        for path in checkpoint.glob("*.npz"):
            with np.load(path) as a:
                ob=a["obs"]
                observation_count+=len(ob)
                lineages.update(map(tuple,np.unique(ob[:,[0,4,5]].astype(int),axis=0)))
        if not observation_count:raise ValueError("Missing canonical train observation checkpoints")
        for i,a,method in lineages:
            if i not in allowed or a not in allowed:raise ValueError("Invalid training reference")
            if method==1 and not set(range(min(i,a),max(i,a)+1)).issubset(allowed):
                raise ValueError("Training consumed an excluded temporal path")
        dbpath=Path(f["sparse_BA"]["model"]).parents[1]/"filtered.db"
        with sqlite3.connect(f"file:{dbpath.as_posix()}?mode=ro",uri=True) as db:
            actual={j:ci.frame_no(n) for j,n in db.execute("SELECT image_id,name FROM images")}
            if set(actual.values())!=set(f["sparse_BA"]["input_anchor_indices"]) or set(actual.values())-allowed:
                raise ValueError("Fold DB includes nontrain frame")
            count=0
            for pid, in db.execute("SELECT pair_id FROM two_view_geometries WHERE rows>0"):
                l,r=divmod(pid,ci.PAIR_BASE)
                if l not in actual or r not in actual:raise ValueError("Forbidden edge in fold training DB")
                count+=1
        data.append({"fold":f["fold"],"train_cameras":len(full),"shared_world_similarity":sim,
                     "common_train_anchors_for_similarity":both,
                     "pre_joint_BA_all_observations":base.quant(pre),"post_joint_BA_all_observations":base.quant(post),
                     "pooled_mean_pre_px":float(pre.mean()),"pooled_mean_post_px":float(post.mean()),
                     "train_only":True,"audited_training_measurements_including_checks":observation_count,
                     "audited_distinct_source_paths":len(lineages),"audited_nonzero_train_DB_pair_edges":count,
                     "filtered_database_sha256":ci.digest(dbpath),"independent_BA_file_sha256":{
                         p.name:ci.digest(p) for p in Path(f["dense_BA"]["model"]).glob("*.bin")}})
    ci.save(out/"fold_geometry_audit.json",{"scope":"Post-fit only. Sim3 uses TRAIN anchor centers in each fold to express visualization in fit_bundle world. Its reference is shared BA, so do not feed it into a strict OOF fit or use the shared intrinsic as fold calibration.",
                    "mapping":"X_fit = scale * rotation @ X_fold + translation. Fold-local radial camera stays fold-local; this does not change independent held-out evidence.",
                    "residuals":"Pre/post computed on the same dense observations from raw pixel coordinates; ignore cached sparse point.error averages as pre-dense-BA evidence.",
                    "folds":data})
    # Pure measured positions: do not fill unknown center azimuths with interpolated poses.
    angles=ci.load(out/"viewpoint_audit.json")["measured_azimuth_deg"]
    plan=[]
    for f in folds["folds"]:
        lo,hi=f["sector_deg"];m=(lo+hi)/2
        validation=[int(i) for i,a in angles.items() if lo<=a<hi]
        buffer=[int(i) for i,a in angles.items() if int(i) not in validation and abs((a-m+180)%360-180)<=((hi-lo)/2+ci.BUFFER_DEG)]
        train=sorted(set(map(int,angles))-set(validation)-set(buffer))
        plan.append({"fold":f["fold"],"sector_deg":[lo,hi],"train":train,"buffer":sorted(buffer),"validation":sorted(validation)})
    ci.save(out/"physical_azimuth_roles.json",{"status":"diagnostic measured-center partition, NOT the executed inertial-heading folds; NO independent estimates claimed for this alternative",
                    "measured_nonspent_frames":len(angles),"unknown_nonspent_indices":sorted(set(range(ci.N))-set(folds["spent_or_buffer_indices"])-set(map(int,angles))),
                    "spent_or_buffer_indices":folds["spent_or_buffer_indices"],"folds":plan})
