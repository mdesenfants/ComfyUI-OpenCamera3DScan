"""Statistical prior for an unprepared capture, without borrowing another object's calibration."""

import argparse
from pathlib import Path

import numpy as np
import trimesh
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree

from orbit_batch import digest, write_json
from orbit_field import colour, export, extract_fields, load, surface
from orbit_settings import APPROVED_SETTINGS


def posterior_surface(field,origin,step):
    # A lattice crossing arbitrarily near a corner can collapse when GLB rounds positions to float32.
    for conditioned in (False,True):
        sdf=(np.where(field>0,1.,-1.)*np.clip(np.abs(field),.1*step,step)) if conditioned else field
        raw=surface(sdf,origin,step)
        mesh=trimesh.Trimesh(np.float32(raw.vertices),raw.faces,process=False)
        if (mesh.is_watertight and mesh.is_winding_consistent and mesh.volume>0 and
                mesh.area_faces.min()>64*np.finfo(np.float32).eps*step**2):
            return mesh,conditioned
    raise ValueError("Generic field has no usable closed surface at GLB precision")


def build(dataset,bounds,depth,tracks,out):
    data=load(dataset)
    if data["role"]!="all accepted; not validation" or not data["raw_radial"]:
        raise ValueError("Expected this capture's frozen raw-camera map")
    axes,origin,step,fields,scale,ds=extract_fields(data,trimesh.load_mesh(bounds),72,depth)
    with np.load(tracks,allow_pickle=False) as traj:
        xyz=traj["xyz"]
    # Track and silhouette cues share images; do not reward duplicate adjacent tracks.
    if len(xyz)>=8:
        offsets=RegularGridInterpolator(axes,fields["silhouette"],bounds_error=False,fill_value=np.nan)(xyz)
        keep=np.abs(offsets)<3*step
        if keep.sum()>=8:
            g=np.stack(np.meshgrid(*axes,indexing="ij"),axis=-1).reshape(-1,3)
            distance,idx=cKDTree(xyz[keep]).query(g,k=4)
            w=np.exp(-.5*(distance/(2*step))**2)
            correction=np.sum(w*offsets[keep][idx],axis=1)/np.maximum(1,w.sum(1))
            ft=fields["silhouette"]-correction.reshape(fields["silhouette"].shape)
            name="triangulated_track_pull"
            fields[name]=(fields[name]+ft)/2 if name in fields else ft
    fields_array=np.stack(list(fields.values()))
    mean=np.mean(fields_array,axis=0);std=np.std(fields_array,axis=0)
    mesh,conditioned=posterior_surface(mean,origin,step);v=np.asarray(mesh.vertices)
    interp=lambda a:RegularGridInterpolator(axes,a,bounds_error=False,fill_value=0)(v)
    rgb,count,label,mad=colour(mesh,data["frames"],data["ground_plane"],step)
    attrs={"_UNCERTAINTY":interp(std),"_VIEW_COUNT":count,"_PROVENANCE":label,"_COLOR_MAD":mad,
           "_DEPTH_SUPPORT":interp(ds.astype("f"))}
    out.mkdir(exist_ok=True,parents=True)
    export(mesh,out/"consensus.glb",rgb,attrs)
    np.savez_compressed(out/"field.npz",mean=mean,variance=std**2,axes_origin=origin,pitch=step,
                        xyz=v,faces=mesh.faces,srgb=rgb,**attrs)
    write_json(out/"field.json",{"observers":list(fields),"weights":"Fixed equal group weights; no validation calibration",
               "capture_sha256":data["capture_sha256"],"accepted":len(data["frames"]),"depth_alignment":scale,
               "watertight":bool(mesh.is_watertight),"temporal_triangulations":len(xyz),"unsupported_color":int((count==0).sum()),
               "float32_crossing_conditioned":conditioned,
               "crossing_condition":"If needed, retain the inside/outside sign of each grid sample and "
                   "bound its magnitude to [0.1, 1] voxel for mesh extraction only; evidence fields unchanged.",
               "uncertainty_units":"sfm_world_units","metric_scale":None})
    # No tuning takes place on the new capture. Verification in orbit_posterior recomputes the exact hash.
    data.update(fit_scope="final_descriptive_all",frozen_settings_sha256=APPROVED_SETTINGS,
                source_dataset_sha256=digest(dataset))
    write_json(out/"dataset.json",data)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("dataset","bounds","depth","tracks","stage-dir"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();build(a.dataset,a.bounds,a.depth,a.tracks,a.stage_dir)
