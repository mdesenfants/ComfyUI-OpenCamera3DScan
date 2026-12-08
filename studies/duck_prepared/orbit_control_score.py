"""Render matched controls, with the trained shared light and no held-out adjustments."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from orbit_batch import digest, write_json
from orbit_production import APPROVED_SETTINGS, read
from orbit_posterior import crop_reference, fetch, load_frames, read_mesh, scenes, sensor_for


def score(dataset, fit, hull, accepted, out):
    import mitsuba as mi

    p=read(fit/"posterior.json"); spec=read(fit/"fit_inputs.json"); settings=read(fit/"settings.json")
    evidence=read(accepted)
    if (p["fit_scope"]!="train_only" or digest(fit/"settings.json")!=APPROVED_SETTINGS
            or evidence["optimized_heldout_parameters"]!=0 or evidence["fit_inputs_key"]!=spec["key"]
            or evidence["evaluation_dataset_sha256"]!=digest(dataset) or p["glb_sha256"]!=evidence["mesh_sha256"]):
        raise ValueError("Controls require the unchanged, scored, production train-only fit")
    prior=Path(spec["mesh"]); post=fit/"posterior.glb"
    if digest(prior)!=spec["mesh_sha256"] or digest(post)!=p["glb_sha256"]:
        raise ValueError("Training prior or fitted geometry changed")
    rows,*_=load_frames(dataset,"",evaluation=True)
    if set(spec["accepted_indices"]) & {r["i"] for r in rows} or [r["i"] for r in rows]!=[r["encoded_index"] for r in evidence["frames"]]:
        raise ValueError("Control/held-out frame selection mismatch")
    n,spp=settings["levels_crop_px_spp"][-1]
    mi.set_variant(settings["variant"])
    vertices=np.asarray(read_mesh(prior)[0].vertices)
    crop_reference(rows,vertices)
    train=read(spec["dataset"])
    center=np.median(vertices,axis=0); up=np.asarray(train["ground_plane"]["plane_normal"])
    up=up/np.linalg.norm(up)
    def direction(e):
        delta=-(e[:3,:3].T@e[:3,3])-center
        axis=delta-(delta@up)*up
        return axis/np.linalg.norm(axis) if np.linalg.norm(axis)>1e-8 else None
    dirs=[d for r in train["frames"] if (d:=direction(np.asarray(r["extrinsic"]))) is not None]
    stats={}
    for label,path in (("hull",hull),("consensus",prior),("posterior",post)):
        mesh,color=read_mesh(path)
        scene,params,mask_scene,mask_params=scenes(mi,mesh,color,np.array(p["lights"]["direction_world"]))
        for key,value in (("object.bsdf.roughness.value",mi.Float(p["material"]["roughness"])),
                          ("object.bsdf.specular",mi.Float(p["material"]["disney_specular"])),
                          ("ambient.radiance.value",mi.Color3f(p["lights"]["ambient"])),
                          ("key.irradiance.value",mi.Color3f(p["lights"]["key_irradiance"]))):
            params[key]=value
        params.update(); records=[]
        for j,r in enumerate(rows):
            rgb,mask,valid,xy,k,bill=fetch(r,n)
            sensor,_=sensor_for(mi,r,k,n,np.zeros(2),p["focal_scale"],float(np.linalg.norm(mesh.extents)))
            pred=mi.render(scene,params=params,sensor=sensor,seed=11473+j,spp=spp).numpy()
            vis=mi.render(mask_scene,params=mask_params,sensor=sensor,seed=11473+j,spp=spp).numpy()[:,:,0]>.5
            target=(mask>.5)&valid; vis &= valid
            a,b=[t&~cv2.erode(t.astype("B"),np.ones((3,3),"B")).astype(bool) for t in (target,vis)]
            ranges=[cv2.distanceTransform((~x).astype("B"),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[y]
                    for x,y in ((a,b),(b,a))] if a.any() and b.any() else []
            iou=float(np.count_nonzero(target&vis)/max(1,np.count_nonzero(target|vis)))
            delta=np.abs(rgb-pred)
            item={"encoded_index":r["i"],"iou":iou,
                  "contour_p95_crop_px":float(np.percentile(np.concatenate(ranges),95)) if ranges else None,
                  "masked_linear_rgb_l1":float(delta[target].mean()) if target.any() else None,
                  "bill_short_axis_crop_px":bill}
            d=direction(r["e"])
            item["nearest_train_camera_azimuth_deg"]=float(np.degrees(np.arccos(
                np.clip(np.max(np.asarray(dirs)@d),-1,1)))) if dirs and d is not None else None
            if bill is not None:
                # xy contains pre-warp coordinates of the crop pixel in the unwarped input frame.
                src=cv2.imread(str(r["mask"]),cv2.IMREAD_GRAYSCALE);h,w=src.shape
                x0,y0,x1,y1=r["bill"];xx=xy[:,:,0]*w;yy=xy[:,:,1]*h
                inside=target&(xx>=x0)&(xx<x1)&(yy>=y0)&(yy<y1)
                item["bill_masked_linear_rgb_l1"]=float(delta[inside].mean()) if inside.any() else None
            records.append(item)
        stats[label]={"mesh_sha256":digest(path),"frames":records}
    write_json(out/"controls.json",{"scope":"Fixed train material/light, neutral pose/exposure, same crop, spp and seeds. "
               "Color originates from each mesh. Bill box is an appearance proxy, not a landmark.",
               "optimized_heldout_parameters":0,"score_fit_sha256":digest(accepted),"methods":stats})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("dataset","fit","hull","heldout","stage-dir"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args();score(a.dataset,a.fit,a.hull,a.heldout,a.stage_dir)
