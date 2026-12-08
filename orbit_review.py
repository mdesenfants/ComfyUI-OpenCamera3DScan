"""Render matched camera comparisons and a local turntable, using actual mesh triangles."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import trimesh

from orbit_field import colour, load, ray_scene, trace
from orbit_batch import write_json


def raster(mesh, scene, rgb, camera, w, h):
    hit = trace(scene, camera, w, h)
    fg = np.isfinite(hit["t_hit"].numpy())
    bary = hit["primitive_uvs"].numpy()[fg]
    weights = np.column_stack((1-bary.sum(1), bary))
    ids = hit["primitive_ids"].numpy()[fg]
    img = np.full((h, w, 3), 38, "B")
    img[fg] = np.einsum("ni,nij->nj", weights, rgb[mesh.faces[ids]]).clip(0,255)
    return img, fg


def inspect(train, val, field, hull_path, out, glb=None, descriptive=False):
    out.mkdir(exist_ok=True, parents=True)
    data, test = load(train), load(val)
    if descriptive:
        for i,row in enumerate(test["frames"]):
            row["block"]=3*i//len(test["frames"])
    with np.load(field) as f:
        m = trimesh.Trimesh(f["xyz"], f["faces"], process=False)
        c = f["srgb"]
        uncertainty, support = f["_UNCERTAINTY"], f["_DEPTH_SUPPORT"]
        pitch = float(f["pitch"])
    h = trimesh.load_mesh(hull_path, process=False)
    h = trimesh.Trimesh(h.vertices, h.faces, process=True)
    if h.volume < 0:
        h.invert()
    h = trimesh.Trimesh(h.vertices.copy(), h.faces.copy(), process=False)
    ch = colour(h, data["frames"], data["ground_plane"], pitch)[0]
    models = [(h, ray_scene(h), ch, "Starting hull"), (m, ray_scene(m), c, "Consensus")]
    if glb:
        from orbit_posterior import read_mesh
        p,lin = read_mesh(glb)
        cp = ((np.where(lin <= .0031308,12.92*lin,1.055*lin**(1/2.4)-.055))*255).clip(0,255)
        models.append((p, ray_scene(p), cp, "Posterior"))
    error_colors = cv2.applyColorMap(np.uint8(255*np.clip(uncertainty/max(pitch*2,.0001),0,1)),
                                     cv2.COLORMAP_TURBO).reshape(-1,3)[:,::-1]
    error_colors[support < .5] = [170,166,171]
    W,H=test["width"],test["height"]
    panels, ids = [], []
    for block in sorted(set(r["block"] for r in test["frames"])):
        valid = [r for r in test["frames"] if r["block"] == block and r.get("status","ok")=="ok"]
        if not valid:
            continue
        row = valid[len(valid)//2]
        ids.append(row["encoded_index"])
        ref = cv2.imread(row["image"])[:,:,::-1]
        mask = cv2.imread(row["mask"], 0)
        x,y,w,hb = cv2.boundingRect(mask)
        side=int(max(w,hb)*1.25)
        def tile(img):
            x0,x1=max(0,int(x+w/2-side/2)),min(W,int(x+w/2+side/2))
            y0,y1=max(0,int(y+hb/2-side/2)),min(H,int(y+hb/2+side/2))
            crop = img[y0:y1,x0:x1]
            canvas = np.full((side,side,3),38,"B")
            canvas[:crop.shape[0],:crop.shape[1]]=crop
            return cv2.resize(canvas,(188,188),interpolation=cv2.INTER_AREA)
        panels.append([tile(ref)])
        masks=[]
        for mesh,scene,rgb,_ in models:
            im,fg=raster(mesh,scene,rgb,row,W,H)
            panels[-1].append(tile(im))
            masks.append(fg)
        a,_ = raster(m,models[1][1],error_colors,row,W,H)
        panels[-1].append(tile(a))
        overlay = ref.copy()
        for arr, col in ((mask>0,[255,255,255]), (masks[0],[255,70,200]), (masks[-1],[30,245,230])):
            contours=cv2.findContours(arr.astype("B"),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
            cv2.drawContours(overlay,contours,-1,col,1)
        panels[-1].append(tile(overlay))
    names = ["Original frame"]+[m[3] for m in models]+["Spread / grey: no depth","Contours: ref/hull/fit"]
    if not panels:
        raise ValueError("No views with a valid mask and pose to compare")
    sheet=np.full((38+len(ids)*208,len(names)*188,3),244,"B")
    for j,title in enumerate(names):
        cv2.putText(sheet,title,(j*188+4,23),cv2.FONT_HERSHEY_SIMPLEX,.45,(22,22,22),1,cv2.LINE_AA)
    for i,strip in enumerate(panels):
        y=38+i*208
        sheet[y:y+188]=np.concatenate(strip,axis=1)
        name="Descriptive" if descriptive else "Validation"
        cv2.putText(sheet,f"{name} frame {ids[i]}",(4,y+202),cv2.FONT_HERSHEY_SIMPLEX,.4,(22,22,22),1)
    if not cv2.imwrite(str(out/"comparison.png"),sheet[:,:,::-1]):
        raise OSError("Could not save comparison sheet")
    mesh,scene,rgb,_ = models[-1]
    center=np.asarray(mesh.bounds).mean(0)
    up=np.asarray(data["ground_plane"]["plane_normal"])
    up=up/np.linalg.norm(up)
    E=np.array(data["frames"][0]["extrinsic"])
    front=-E[:3,:3].T@E[:3,3]-center
    front-=up*np.dot(front,up)
    front/=np.linalg.norm(front)
    right=np.cross(front,up)
    video=cv2.VideoWriter(str(out/"turntable.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),15,(360,360))
    if not video.isOpened():
        raise OSError("Video encoder unavailable")
    try:
        for phi in np.linspace(0,2*np.pi,75,endpoint=False):
            origin=center+max(mesh.extents)*1.8*(.8*(front*np.cos(phi)+right*np.sin(phi))+.6*up)
            z=center-origin
            z/=np.linalg.norm(z)
            x=np.cross(z,up)
            x/=np.linalg.norm(x)
            R=np.stack((x,np.cross(z,x),z))
            ext=np.eye(4);ext[:3,:3]=R;ext[:3,3]=-R@origin
            im,_=raster(mesh,scene,rgb,{"intrinsic":[[420,0,180],[0,420,180],[0,0,1]],
                                        "extrinsic":ext},360,360)
            video.write(np.ascontiguousarray(im[:,:,::-1]))
    finally:
        video.release()
    check=cv2.VideoCapture(str(out/"turntable.mp4"))
    try:
        if int(check.get(cv2.CAP_PROP_FRAME_COUNT)) != 75 or not check.read()[0]:
            raise RuntimeError("Turntable did not decode as expected")
    finally:
        check.release()
    write_json(out/"review.json",{("descriptive_frame_indices" if descriptive else "validation_frame_indices"):ids,
               "turntable_frames":75,"labels":names,"scope":("Descriptive fit views, not independent. " if descriptive else
               "Conditional comparison. ")+"Silhouette refs are automatic, not ground truth. "
               "Source-projected sRGB, no novel lighting. Turntable is illustrative only."})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("train","validation","field","hull","stage-dir","posterior"):
        p.add_argument("--"+name,type=Path,required=name!="posterior")
    p.add_argument("--descriptive",action="store_true")
    a=p.parse_args()
    inspect(a.train,a.validation,a.field,a.hull,a.stage_dir,a.posterior,a.descriptive)
