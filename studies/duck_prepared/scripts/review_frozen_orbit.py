"""Verify the frozen final GLB before copying it into the local viewer and rendering its review."""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"custom_nodes"/"ComfyUI_OpenCamera3DScan"))
from orbit_batch import digest, write_json
from orbit_posterior import read_mesh
from orbit_production import APPROVED_SETTINGS, read, reusable_fit
from orbit_review import inspect
from compare_orbit_meshes import assemble


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    a=p.parse_args();root=a.root.resolve();stage=root/"posterior-final-descriptive"
    spec=read(stage/"fit_inputs.json");data=Path(spec["dataset"]);prior=Path(spec["mesh"]);file=stage/"posterior.glb"
    if not reusable_fit(stage,data,prior,"final_descriptive_all") or digest(stage/"settings.json")!=APPROVED_SETTINGS:
        raise ValueError("Invalid production fit")
    receipt=read(stage/"posterior.json");settings=read(stage/"settings.json")
    indices=spec["accepted_indices"]
    def frame_ids(rows):
        return sorted(r["encoded_index"] for r in rows)
    if (frame_ids(read(data)["frames"])!=sorted(indices) or len(indices)!=len(set(indices))
            or frame_ids(read(stage/"mean_fit_frames.json")["frames"])!=sorted(indices)
            or frame_ids(read(stage/"baseline_fit_frames.json")["frames"])!=sorted(indices)
            or [m["seed"] for m in receipt["members"]]!=settings["seeds"]):
        raise ValueError("Frame coverage or member identity mismatch")
    for member in receipt["members"]:
        epochs=member["epochs"];folder=stage/f"seed-{member['seed']}"
        if [[r["crop_px"],r["spp"]] for r in epochs]!=settings["levels_crop_px_spp"]:
            raise ValueError("Member did not complete the frozen schedule")
        for i,row in enumerate(epochs,1):
            step=read(folder/f"epoch-{i:03}.json")
            with np.load(folder/f"epoch-{i:03}.npz",allow_pickle=False) as ckpt:
                if (str(ckpt["key"].item())!=spec["key"] or step["summary"]!=row
                        or frame_ids(step["frames"])!=sorted(indices)):
                    raise ValueError(f"Unverified checkpoint: {folder}, epoch {i}")
    mesh,_=read_mesh(file);old,_=read_mesh(prior)
    if not mesh.is_watertight or not np.array_equal(old.faces,mesh.faces):
        raise ValueError("Posterior is not a closed mesh with the inherited topology")
    for k in old.vertex_attributes:
        if not np.array_equal(mesh.vertex_attributes[k],old.vertex_attributes[k]):
            raise ValueError(f"{k} was not preserved")
    spread=mesh.vertex_attributes["_ENSEMBLE_RMS"].ravel()
    rays=mesh.vertex_attributes["_FIT_VIEWS"].ravel()
    if (not np.isfinite(spread).all() or np.any(spread<0) or not np.isfinite(rays).all()
            or np.any(rays<0) or np.any(rays>len(indices)) or np.any(rays!=np.floor(rays))):
        raise ValueError("Invalid support or ensemble attributes")
    bundle=read(ROOT/"android"/"evidence"/"duck"/"depth"/"fit_bundle"/"fit_bundle.json")
    out=root/"review_final_descriptive"
    inspect(data,data,root/"descriptive_rescued"/"field.npz",Path(bundle["ground_plane"]["output"]),out,file,True)
    assemble(root/"legacy_comparison",file)
    viewer=ROOT/"output"/"duck"/"viewer"/"posterior_final_descriptive.glb"
    if viewer.exists() and digest(viewer)!=digest(file):
        raise ValueError("Existing viewer mesh belongs to a different run; publish a version instead")
    if not viewer.exists():shutil.copyfile(file,viewer)
    if digest(viewer)!=digest(file):
        raise ValueError("Viewer copy failed checksum")
    write_json(out/"verified.json",{"glb_sha256":digest(file),"count":len(mesh.vertices),"faces":len(mesh.faces),
               "watertight":bool(mesh.is_watertight),"inherited_attributes_equal":True,
               "checked_fit_frames":len(indices),"checked_seeds":settings["seeds"],
               "checked_levels_px_spp":settings["levels_crop_px_spp"],
               "unsupported_vertices":int((rays==0).sum()),"rms_spread_mean_sfm_units":float(spread.mean()),
               "viewer_file":str(viewer),"matched_sheet":str(root/"legacy_comparison"/"posterior_details.png")})


if __name__=="__main__":
    main()
