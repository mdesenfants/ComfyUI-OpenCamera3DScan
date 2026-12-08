"""Fit and score one previously built fold. No optimizer receives validation data."""

import argparse
from pathlib import Path
import subprocess
import sys

NODE=Path(__file__).resolve().parents[1]/"custom_nodes"/"ComfyUI_OpenCamera3DScan"
sys.path.insert(0,str(NODE))
from orbit_batch import Stage, digest, run_stage, write_json
from orbit_production import APPROVED_SETTINGS, PRODUCTION, read, run_frozen


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--fold",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--budget",type=int,default=11776)
    a=p.parse_args()
    base=a.fold.resolve();job=a.output.resolve()
    if read(base/"fold.json")["status"]!="conditional_fold_evaluated":
        raise ValueError("No independently scorable prior")
    tr,va,prior=base/"train.json",base/"validation.json",base/"consensus.glb"
    train=read(tr)
    if train["ground_plane"]["units"]!="sfm_world_units" or train["fit_scope"]!="train_only":
        raise ValueError("Unknown fold units or fit scope")
    if "uncertainty_units" not in train:
        # Preserve the original seal. This version only names the already unscaled fold-map units.
        original=tr
        tr=job/"units_declared"/"train.json"
        train.update(uncertainty_units="sfm_world_units",metric_scale=None)
        if tr.is_file() and read(tr)!=train:
            raise ValueError("Existing versioned training declaration differs")
        if not tr.exists():
            write_json(tr,train)
        write_json(job/"input_lineage.json",{"original_train_sha256":digest(original),"new_train_sha256":digest(tr),
                   "change":"Only units/metric_scale declaration; frames, intrinsics, pixels and mesh unchanged."})
    fit=job/"train_only"
    if not (fit/"settings.json").exists():
        subprocess.run([sys.executable,str(NODE/"orbit_posterior.py"),"--freeze-only","--dataset",str(tr),
                       "--mesh",str(prior),"--stage-dir",str(fit),*PRODUCTION],check=True)
    run_frozen(tr,prior,fit,a.budget)
    inputs=[va,fit/"posterior.glb",fit/"posterior.json",fit/"fit_inputs.json",fit/"settings.json",prior,
            *[Path(r[k]) for r in read(va)["frames"] for k in ("image","mask")]]
    def stage(name,script,args,files,product):
        desc=Stage(name,NODE/script,tuple(map(str,args)),tuple(files),(product,),"Frozen evaluation; no nuisance fit",True)
        result=run_stage(job,desc,Path(sys.executable),a.budget,{})
        return Path(result["directory"])/product
    result=stage("score","orbit_posterior.py",["--score-fit",fit,"--dataset",va,"--mesh",fit/"posterior.glb",
                 "--runner-owns-gpu"],inputs,"heldout.json")
    controls=stage("controls","orbit_control_score.py",["--dataset",va,"--fit",fit,"--hull",base/"hull.glb",
                   "--heldout",result],[*inputs,result,base/"hull.glb",NODE/"orbit_posterior.py"],"controls.json")
    write_json(job/"result.json",{"scope":"conditional train-only fold; not the descriptive all-view fit",
               "training_frames":len(train["frames"]),"heldout":str(result),"matched_controls":str(controls),
               "settings_sha256":APPROVED_SETTINGS,"heldout_sha256":digest(result),"controls_sha256":digest(controls)})
    print(result,controls)


if __name__=="__main__":
    main()
