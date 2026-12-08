"""Illustrative matched-camera shape and detail comparison. Never feed these legacy controls into folds."""

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import trimesh

import orbit_generate_observers as gen

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"custom_nodes"/"ComfyUI_OpenCamera3DScan"))
from orbit_batch import digest, write_json
from orbit_field import load, ray_scene, trace
from orbit_review import raster
from orbit_posterior import read_mesh


def register(out):
    frames,hull,_,_,up,_=gen.training()
    ids=set(load(ROOT/"output"/"duck"/"consensus"/"generators"/"selection.json")["optimizer_ids"])
    rasters=gen.training_rasters([r for r in frames if r["encoded_index"] in ids],96)
    out.mkdir(parents=True,exist_ok=True)
    rec={}
    for name,file in (("2DGS","observed_2dgs.glb"),("Pixal","baseline_pixal_preview.glb")):
        path=ROOT/"output"/"duck"/"viewer"/file
        raw=trimesh.load_scene(path,process=False).to_geometry()
        mesh=trimesh.Trimesh(raw.vertices,raw.faces,process=True)
        mat,stats=gen.fit_similarity(mesh,hull,up,rasters)
        scale=np.cbrt(np.linalg.det(mat[:3,:3]))
        if not scale>0 or not np.allclose((mat[:3,:3]/scale).T@(mat[:3,:3]/scale),np.eye(3),atol=1e-6):
            raise ValueError(f"{name} alignment is not a proper similarity")
        mesh.apply_transform(mat);dst=out/(name+".glb");mesh.export(dst)
        rec[name]={"source":str(path),"source_sha256":digest(path),"aligned":str(dst.resolve()),
                   "aligned_sha256":digest(dst),"matrix":mat.tolist(),"train_fit":stats}
    write_json(out/"registrations.json",{"methods":rec,"fit_ids":sorted(ids),"scope":"Legacy models may include "
               "spent imagery. Silhouette-only train alignment; descriptive illustrations, never independent evaluation."})


def shape(mesh,scene,row,w,h):
    result=trace(scene,row,w,h);fg=np.isfinite(result["t_hit"].numpy())
    normals=result["primitive_normals"].numpy()[fg]
    light=-np.asarray(row["extrinsic"])[2,:3]
    # Historical exports use different triangle winding; compare two-sided shape cues, not winding.
    value=.28+.64*np.abs(normals@light)
    im=np.full((h,w,3),38,"B");im[fg]=(np.array([223,197,135])*value[:,None]).clip(0,255)
    return im


def assemble(out,posterior):
    base=ROOT/"output"/"duck"/"consensus";doc=load(base/"dense_union_annotated"/"train.json")
    row=next(r for r in doc["frames"] if r["encoded_index"]==300);w,h=doc["width"],doc["height"]
    src=cv2.cvtColor(cv2.imread(row["image"]),cv2.COLOR_BGR2RGB)
    controls=load(out/"registrations.json")["methods"]
    hull=Path(load(ROOT/"android"/"evidence"/"duck"/"depth"/"fit_bundle"/"fit_bundle.json")["ground_plane"]["output"])
    files=[("Hull",hull),*( (k,Path(v["aligned"])) for k,v in controls.items()),
           ("Consensus",base/"descriptive_rescued/consensus.glb")]
    if posterior:files.append(("Posterior",posterior))
    sources=[("Original RGB",src)]
    for name,file in files:
        mesh=trimesh.load_scene(file,process=False).to_geometry()
        sources.append((name+" shape",shape(mesh,ray_scene(mesh),row,w,h)))
    appearance=posterior or base/"descriptive_rescued/consensus.glb"
    m,lin=read_mesh(appearance)
    srgb=np.clip(255*np.where(lin<.0031308,12.92*lin,1.055*lin**(1/2.4)-.055),0,255)
    sources.append(("Fit color",raster(m,ray_scene(m),srgb,row,w,h)[0]))
    x,y,bw,bh=cv2.boundingRect(cv2.imread(row["mask"],0))
    boxes={"Whole":(x-10,y-10,x+bw+10,y+bh+10),"Bill":row["bill_bbox_xyxy"],
           "Eye + tuft":(83,188,162,256),"Tail / rump":(193,261,283,379)}
    tile=142;head=46;label=86
    sheet=np.full((head+tile*len(boxes)+32,label+tile*len(sources),3),238,"B")
    for j,(name,im) in enumerate(sources):
        x0=label+j*tile
        cv2.putText(sheet,name,(x0+2,29),cv2.FONT_HERSHEY_SIMPLEX,.49,(20,20,20),1,cv2.LINE_AA)
        for i,(part,(l,t,r,b)) in enumerate(boxes.items()):
            if j==0:cv2.putText(sheet,part,(3,head+i*tile+tile//2),cv2.FONT_HERSHEY_SIMPLEX,.44,(20,20,20),1)
            crop=im[max(0,t):min(h,b),max(0,l):min(w,r)]
            factor=(tile-3)/max(crop.shape[:2]); thumb=cv2.resize(crop,None,fx=factor,fy=factor)
            dy=head+i*tile+(tile-thumb.shape[0])//2;dx=x0+(tile-thumb.shape[1])//2
            sheet[dy:dy+thumb.shape[0],dx:dx+thumb.shape[1]]=thumb
    cv2.putText(sheet,"Training frame 300. Shared neutral geometry light. Fit color is source appearance, not predicted illumination.",
                (8,sheet.shape[0]-10),cv2.FONT_HERSHEY_SIMPLEX,.43,(25,25,25),1,cv2.LINE_AA)
    suffix="posterior" if posterior else "consensus"
    if not cv2.imwrite(str(out/(suffix+"_details.png")),sheet[:,:,::-1]):raise OSError("Could not save detail sheet")
    write_json(out/(suffix+"_details.json"),{"source":row["image"],"source_sha256":digest(Path(row["image"])),
               "boxes":boxes,"models":{k:digest(f) for k,f in files},"scope":"Training-view appearance/shape "
               "illustration. Eye/tuft and tail/rump boxes chosen on source image only; no anatomical 3D annotations."})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True);p.add_argument("--register",action="store_true")
    p.add_argument("--posterior",type=Path)
    a=p.parse_args()
    if a.register:register(a.out)
    assemble(a.out,a.posterior)
