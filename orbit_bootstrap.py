"""Initialize a new capture without borrowing geometry, identity or scale from another scan."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pycolmap as pc
import trimesh

from orbit_batch import digest, write_json
from orbit_dataset import read, save_pair
from orbit_field import colour, export, extract_fields, surface


def ground_plane(background, object_points, scale):
    if len(background) < 60 or len(object_points) < 20:
        raise ValueError("Insufficient independent foreground/background SfM landmarks for support plane")
    rng = np.random.default_rng(17)
    best = None
    for _ in range(1200):
        a,b,c = background[rng.choice(len(background),3,replace=False)]
        n = np.cross(b-a,c-a)
        if np.linalg.norm(n) < 1.e-7:
            continue
        n /= np.linalg.norm(n)
        off = -a@n
        d = object_points@n+off
        if np.median(d)<0:
            n,off,d = -n,-off,-d
        if np.quantile(d,.1) < -.05*scale or np.quantile(d,.15) > .35*scale:
            continue
        inside = abs(background@n+off)<.025*scale
        if best is None or inside.sum()>best[0]:
            best = (int(inside.sum()),n,off)
    if best is None or best[0] < max(45,.12*len(background)):
        raise ValueError("No supported plane adjacent to the foreground; refusing to invent an underside")
    return {"plane_normal":best[1].tolist(),"plane_distance":float(best[2]),"clip_margin":0.,
            "inliers":best[0],"units":"sfm_world_units","gravity_check":"not independently calibrated"}


def bootstrap(capture_path, masks_path, out, resolution):
    cap, masks = read(capture_path), read(masks_path)
    if masks.get("status") != "complete" or len(masks["rows"])!=cap["count"]:
        raise ValueError("Complete frame-accounted foreground observations required")
    images = capture_path.parent / "frames"
    out.mkdir(exist_ok=True,parents=True)
    db = out / "features.db"
    options=pc.FeatureExtractionOptions()
    options.num_threads=6
    options.max_image_size=1280
    options.sift.max_num_features=4096
    reader=pc.ImageReaderOptions()
    reader.camera_model="SIMPLE_RADIAL"
    pc.extract_features(db,images,camera_mode=pc.CameraMode.SINGLE,reader_options=reader,
                        extraction_options=options,device=pc.Device.cpu)
    matching=pc.FeatureMatchingOptions()
    matching.num_threads=6
    pairing=pc.SequentialPairingOptions()
    pairing.overlap=12
    pc.match_sequential(db,matching_options=matching,pairing_options=pairing,device=pc.Device.cpu)
    dest=out/"sparse"; dest.mkdir(exist_ok=True)
    options=pc.IncrementalPipelineOptions()
    options.num_threads=6
    if hasattr(options,"ba_use_gpu"):
        options.ba_use_gpu=False
    if not (out/"map.json").exists():
        maps=pc.incremental_mapping(db,images,dest,options)
        if not maps:
            raise RuntimeError("CPU sequential SfM registered no connected component")
        key=max(maps,key=lambda k: maps[k].num_reg_images())
        write_json(out/"map.json",{"model":str((dest/str(key)).resolve())})
    model=Path(read(out/"map.json")["model"])
    rec=pc.Reconstruction(str(model))
    if len(rec.cameras)!=1 or len(rec.images)<12:
        raise ValueError(f"Too few common-camera registrations ({len(rec.images)})")
    cam=next(iter(rec.cameras.values()))
    f,cx,cy,k=cam.params
    K=np.array([[f,0.,cx],[0.,f,cy],[0.,0.,1.]])
    W,H=336,round(336*cam.height/cam.width)
    small=K.copy(); small[:2]*=[[W/cam.width],[H/cam.height]]
    in_k=K.copy();in_k[:2,2]-=.5
    out_k=small.copy();out_k[:2,2]-=.5
    maps=cv2.initUndistortRectifyMap(in_k,np.array([k,0.,0.,0.]),None,out_k,(W,H),cv2.CV_32FC1)
    count={};rows=[]
    for im in sorted(rec.images.values(),key=lambda i:i.name):
        i=int(Path(im.name).stem.split("_")[-1]); mask=masks["rows"][i]
        if mask["source_sha256"]!=cap["frames"][i]["sha256"]:
            raise ValueError(f"Source mismatch at {i}")
        if mask["status"]!="ok":
            continue
        target=(masks_path.parent/mask["mask"]).resolve()
        if not target.is_relative_to(masks_path.parent.resolve()) or digest(target)!=mask["mask_sha256"]:
            raise ValueError(f"Foreground mask cache corrupted at {i}")
        m=cv2.imread(str(target),0)
        if m is None or m.shape!=(cam.height,cam.width):
            raise ValueError(f"Mask not on original pixel grid at {i}")
        for pt in im.points2D:
            if not pt.has_point3D():
                continue
            x,y=np.floor(pt.xy).astype(int)
            if 0<=x<cam.width and 0<=y<cam.height:
                v=count.setdefault(pt.point3D_id,[0,0]); v[0]+=int(m[y,x]>127);v[1]+=1
        image=cv2.imread(str(images/im.name))
        E=np.eye(4);E[:3]=im.cam_from_world().matrix()
        row=save_pair(out/"fit",i,cv2.remap(image,*maps,cv2.INTER_LINEAR),
                      cv2.remap(m,*maps,cv2.INTER_NEAREST))
        row.update(extrinsic=E.tolist(),intrinsic=small.tolist(),
                   gyro_rate_rad_s=float(np.linalg.norm(cap["frames"][i].get("gyro_rad_s",[0,0,0]))))
        rows.append(row)
    if len(rows)<12:
        raise ValueError("Fewer than 12 registered views with usable foreground masks")
    fg=np.array([rec.points3D[j].xyz for j,(yes,n) in count.items() if n>=3 and yes/n>=.85])
    bg=np.array([rec.points3D[j].xyz for j,(yes,n) in count.items() if n>=3 and yes/n<=.05])
    if len(fg)<20:
        raise ValueError("Insufficient foreground landmarks to determine object bounds")
    lo,hi=np.percentile(fg,[2,98],axis=0)
    scale=np.linalg.norm(hi-lo)
    if not scale>0:
        raise ValueError("Degenerate object bounds")
    plane=ground_plane(bg,fg,scale)
    proxy=trimesh.creation.box(extents=hi-lo+.35*scale)
    proxy.apply_translation((lo+hi)/2)
    data={"role":"all accepted; not validation","fit_model":str(model),"capture_sha256":cap["capture_sha256"],
          "width":W,"height":H,"frames":rows,"ground_plane":plane,"raw_radial":True,
          "K_convention":"COLMAP corner-origin","uncertainty_units":"sfm_world_units","metric_scale":None,
          "imu_available":cap["imu_available"],
          "angular_weight":"measured gyro" if cap["imu_available"] else "Neutral speed weight only; no gyro measured",
          "excluded_indices":sorted(set(range(cap["count"]))-{r["encoded_index"] for r in rows})}
    write_json(out/"descriptive.json",data)
    _,origin,step,fields,_,_=extract_fields(data,proxy,resolution)
    mesh=surface(fields["silhouette"],origin,step)
    c,views,label,mad=colour(mesh,rows,plane,step)
    export(mesh,out/"bootstrap.glb",c,{"_VIEW_COUNT":views,"_PROVENANCE":label,"_COLOR_MAD":mad,
                                       "_UNCERTAINTY":np.zeros(len(views))})
    proxy.export(out/"bounds.ply")
    write_json(out/"bootstrap.json",{"capture_sha256":cap["capture_sha256"],"total":cap["count"],
               "registered":len(rec.images),"accepted":len(rows),"glb":str((out/"bootstrap.glb").resolve()),
               "scope":"descriptive raw-capture hull; no OOF calibration or multi-observer uncertainty",
               "watertight":bool(mesh.is_watertight),"unsupported_colour":int((views==0).sum())})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("capture-json","masks","stage-dir"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--resolution",type=int,choices=range(32,113),default=72)
    a=p.parse_args()
    bootstrap(a.capture_json,a.masks,a.stage_dir,a.resolution)
