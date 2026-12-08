"""Rebuild geometry in each independent fold's own gauge; never transplant a duck hull."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc
import trimesh

from orbit_batch import digest, write_json
from orbit_bill import annotate
from orbit_bootstrap import ground_plane
from orbit_dataset import read, save_pair
from orbit_field import colour, evaluate, export, extract_fields, surface


def build(fold, capture_path, mask_path, out, resolution, eval_masks=None):
    fp=read(Path(fold["pose_file"]))
    cap,md=read(capture_path),read(mask_path)
    if eval_masks:
        reference=read(eval_masks)
        if (reference.get("schema")!="orbit_generic_foreground_v1"
                or reference["spec"]["temporal"] or reference["spec"]["capture_sha256"]!=cap["capture_sha256"]):
            raise ValueError("Secondary evaluation masks must be frozen independent single-frame observations")
    if "independent" not in fp["world"] or not fold["dense_BA"]["train_only"]:
        raise ValueError("Fold is not an independent training-only world frame")
    cam=fp["source_camera"]
    K=np.array(cam["intrinsic"])
    size=(336,round(336*cam["height"]/cam["width"]))
    small=K.copy()
    small[:2]*=[[size[0]/cam["width"]],[size[1]/cam["height"]]]
    raw=K.copy();raw[:2,2]-=.5
    kout=small.copy();kout[:2,2]-=.5
    maps=cv2.initUndistortRectifyMap(raw,np.array(cam["opencv_distortion_k1_k2_p1_p2"]),
                                     None,kout,size,cv2.CV_32FC1)
    valid_poses={r["encoded_index"] for r in fp["validation"] if r["registered"]}
    counts={"requested":len(fold["validation"]),"registered":len(valid_poses),"scorable":0}
    if not valid_poses:
        return {**counts,"status":"no_independently_localized_validation_view","metrics":None,
                "bill_measured":0,"missing_indices":fold["validation"]}
    rec=pc.Reconstruction(str(fp["source_map"]))
    imap={int(Path(im.name).stem.split("_")[-1]):im for im in rec.images.values()}
    if set(imap)&set(fold["validation"]+fold["buffer"]):
        raise ValueError("Excluded view found in fold map")
    fg_bg={}
    datasets={}
    for role,which in (("train","train_folds"),("validation","eval_folds")):
        allowed=set(fold[role])
        rows=[]
        for r in fp[role]:
            i=r["encoded_index"]
            secondary=role=="validation" and eval_masks is not None
            mask=(reference if secondary else md)["rows"][i]
            if not r["registered"] or mask["status"]!="ok":
                continue
            if i not in allowed or mask["source_sha256"]!=cap["frames"][i]["sha256"]:
                raise ValueError("Mask role or source mismatch")
            if secondary:
                if mask["mask_pixel_dependencies_inclusive"]!=[i,i] or mask["dependency_range_inclusive"]!=[i,i]:
                    raise ValueError("Non-independent secondary reference")
            elif fold["fold"] not in mask[which]:
                continue
            a,b=mask["dependency_range_inclusive"]
            if not set(range(a,b+1))<=allowed:
                raise ValueError("Mask temporal context crosses fold boundary")
            source=capture_path.parent/"frames"/cap["frames"][i]["file"]
            mask_root=(eval_masks if secondary else mask_path).parent.resolve()
            mask_file=(mask_root/mask["mask"]).resolve()
            if not mask_file.is_relative_to(mask_root) or digest(mask_file)!=mask["mask_sha256"]:
                raise ValueError("Mask failed content binding")
            m=cv2.imread(str(mask_file),0);im=cv2.imread(str(source))
            if m is None or im is None or m.shape!=im.shape[:2]:
                raise ValueError("Invalid source or mask dimensions")
            if role=="train" and i in imap:
                for pt in imap[i].points2D:
                    if pt.has_point3D():
                        x,y=np.floor(pt.xy).astype(int)
                        if 0<=x<m.shape[1] and 0<=y<m.shape[0]:
                            v=fg_bg.setdefault(pt.point3D_id,[0,0]);v[0]+=int(m[y,x]>127);v[1]+=1
            row=save_pair(out/role,i,cv2.remap(im,*maps,cv2.INTER_LINEAR),
                          cv2.remap(m,*maps,cv2.INTER_NEAREST))
            row.update(extrinsic=r["extrinsic"],intrinsic=small.tolist(),block=fold["fold"],
                       split=role,gyro_rate_rad_s=float(np.linalg.norm(cap["frames"][i]["gyro_rad_s"])))
            rows.append(row)
        datasets[role]=rows
    train,val=datasets["train"],datasets["validation"]
    counts.update(train_accepted=len(train),scorable=len(val))
    if not val or len(train)<12:
        return {**counts,"status":"unscorable_mask_or_insufficient_training","metrics":None}
    fg=np.array([rec.points3D[j].xyz for j,(yes,n) in fg_bg.items() if n>=3 and yes/n>=.85])
    bg=np.array([rec.points3D[j].xyz for j,(yes,n) in fg_bg.items() if n>=3 and yes/n<=.05])
    if len(fg)<20:
        return {**counts,"status":"insufficient_train_only_foreground_landmarks","metrics":None}
    lo,hi=np.percentile(fg,[2,98],axis=0);scale=np.linalg.norm(hi-lo)
    try:
        plane=ground_plane(bg,fg,scale)
    except ValueError as exc:
        return {**counts,"status":"unverified_ground_plane","reason":str(exc),"metrics":None}
    bound=trimesh.creation.box(extents=hi-lo+.35*scale);bound.apply_translation((lo+hi)/2)
    data={"role":"fit-only","fit_scope":"train_only","K_convention":"COLMAP corner-origin",
          "width":size[0],"height":size[1],"fit_model":fp["source_map"],"raw_radial":True,
          "frames":train,"ground_plane":plane,"capture_sha256":cap["capture_sha256"],
          "uncertainty_units":"sfm_world_units","metric_scale":None}
    vdata={**data,"role":"validation","frames":val,
           "mask_reference":"secondary single-frame BiRefNet" if eval_masks else "primary SAM2"}
    write_json(out/"train.json",annotate(data));write_json(out/"validation.json",annotate(vdata))
    _,origin,step,fields,_,_=extract_fields(data,bound,resolution)
    # Equal fixed weights here: this fold's validation cannot choose its weights.
    field=np.mean(np.stack(list(fields.values())),axis=0)
    m=surface(field,origin,step)
    c,views,labels,mad=colour(m,train,plane,step)
    v=np.asarray(m.vertices)
    from scipy.ndimage import map_coordinates
    unc=map_coordinates(np.std(np.stack(list(fields.values())),axis=0),((v-origin)/step).T,order=1)
    export(m,out/"consensus.glb",c,{"_VIEW_COUNT":views,"_PROVENANCE":labels,"_UNCERTAINTY":unc,"_COLOR_MAD":mad})
    h=surface(fields["silhouette"],origin,step)
    hc,hv,hl,hm=colour(h,train,plane,step)
    export(h,out/"hull.glb",hc,{"_VIEW_COUNT":hv,"_PROVENANCE":hl,"_COLOR_MAD":hm,
                                "_UNCERTAINTY":np.zeros(len(h.vertices))})
    controls={n:evaluate(surface(f,origin,step),vdata) for n,f in fields.items()}
    report={**counts,"status":"conditional_fold_evaluated","metrics":evaluate(m,vdata,c),
            "controls":controls,"mesh":str((out/"consensus.glb").resolve()),
            "bill_measured":sum("bill_bbox_xyxy" in r for r in val),
            "missing_indices":sorted(set(fold["validation"])-{r["encoded_index"] for r in val}),
            "uncertainty_units":"sfm_world_units","scope":"Angular holdout; independent fold gauge; "
            "weights fixed equal, no shared-map hull, no imported previous DA3."}
    write_json(out/"fold.json",report)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("folds","capture-json","masks","stage-dir"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--resolution",type=int,choices=range(32,113),default=72)
    p.add_argument("--eval-masks",type=Path)
    a=p.parse_args()
    folds=read(a.folds)
    if folds["stage"]!="complete":
        raise ValueError("Fold camera job is not complete")
    rows=[{"fold":f["fold"],**build(f,a.capture_json,a.masks,a.stage_dir/f"fold{f['fold']}",a.resolution,a.eval_masks)}
          for f in folds["folds"]]
    write_json(a.stage_dir/"oof.json",{"folds_sha256":digest(a.folds),"folds":rows,
               "training_masks_sha256":digest(a.masks),"reference_masks_sha256":digest(a.eval_masks or a.masks),
               "requested":sum(r["requested"] for r in rows),"scorable":sum(
                   len(r["metrics"]) if r["metrics"] else 0 for r in rows),
               "notes":"Missing independent camera or mask is missing evidence, never score 0 or success."})
