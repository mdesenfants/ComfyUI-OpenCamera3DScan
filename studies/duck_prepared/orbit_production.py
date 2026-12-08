"""Coordinate the frozen production fit. Heavy workers are launched by orbit_batch, never in-process."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from orbit_batch import digest, exclusive, gpu_mib, write_json


PRODUCTION = ["--epochs","3","--seeds","17","41","73","--base-resolution","80","--resolution","160",
              "--base-spp","2","--spp","6","--variant","cuda_ad_rgb"]
APPROVED_SETTINGS = "54dc16385b0aaefeb0f2ad0bd8c411b7cd9eb9024b7bb111768c72a2b20153d3"
NODE = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_bytes())


def reusable_fit(folder, requested_dataset, requested_mesh, scope):
    """Keep the original input key. A regenerated path alone is not a new experiment."""
    if not (folder/"posterior.json").is_file():
        return False
    r,s=read(folder/"posterior.json"),read(folder/"fit_inputs.json")
    if (digest(folder/"settings.json")!=APPROVED_SETTINGS or r["settings_sha256"]!=APPROVED_SETTINGS
            or r["inputs_key"]!=s["key"] or digest(folder/"posterior.glb")!=r["glb_sha256"]):
        raise ValueError(f"Existing posterior receipt/hash mismatch: {folder}")
    original=Path(s["dataset"]);prior=Path(s["mesh"])
    if digest(original)!=s["dataset_sha256"] or digest(prior)!=s["mesh_sha256"]:
        raise ValueError("Existing posterior's frozen dataset or prior has changed")
    if r["fit_scope"]!=scope or digest(requested_mesh)!=s["mesh_sha256"]:
        return False
    a,b=read(original),read(requested_dataset)
    if scope=="final_descriptive_all" and (a["frozen_settings_sha256"]!=APPROVED_SETTINGS
            or b["frozen_settings_sha256"]!=APPROVED_SETTINGS):
        raise ValueError("Descriptive dataset not bound to the approved settings")
    if {k:v for k,v in a.items() if k!="frames"}!={k:v for k,v in b.items() if k!="frames"}:
        return False
    if len(a["frames"])!=len(b["frames"]):
        return False
    hashes=hashlib.sha256(bytes.fromhex(s["mesh_sha256"])+bytes.fromhex(s["dataset_sha256"]))
    accepted=set(s["accepted_indices"])
    for x,y in zip(a["frames"],b["frames"]):
        if {k:v for k,v in x.items() if k not in ("image","mask")}!={k:v for k,v in y.items() if k not in ("image","mask")}:
            return False
        if x["encoded_index"] not in accepted:
            continue
        for k in ("image","mask"):
            p=original.parent/x[k];q=requested_dataset.parent/y[k]
            sha=digest(p);hashes.update(bytes.fromhex(sha))
            if p.resolve()!=q.resolve() and digest(q)!=sha:
                return False
    if hashes.hexdigest()!=s["input_sha256"] or hashlib.sha256((hashes.hexdigest()+APPROVED_SETTINGS).encode()).hexdigest()!=s["key"]:
        raise ValueError("Referenced RGB/masks no longer reproduce the completed fit key")
    return True


def bind_descriptive(dataset, freeze, pose_file, masks, out):
    data, poses, mask = read(dataset),read(pose_file),read(masks)
    if digest(freeze)!=APPROVED_SETTINGS or data["role"]!="all accepted; not validation":
        raise ValueError("Descriptive stage must inherit the approved, exact production settings")
    if mask["spec"]["capture_sha256"]!=data["capture_sha256"]:
        raise ValueError("Mask capture digest mismatch")
    source={r["encoded_index"]:r for r in poses["frames"]}
    allowed={"ok","uncertain"} if data.get("mask_policy")=="ok_or_uncertain" else {"ok"}
    wanted={r["encoded_index"] for r in mask["rows"] if r["status"] in allowed and source[r["encoded_index"]]["registered"]}
    rows=data["frames"]
    if len(wanted)!=len(rows) or wanted!={r["encoded_index"] for r in rows}:
        raise ValueError("Descriptive fit does not contain exactly the joint usable trajectory")
    for r in rows:
        pose=source[r["encoded_index"]]
        if r["extrinsic"]!=pose["extrinsic"] or any(r[k]!=pose[k] for k in ("spent","spent_or_buffer")):
            raise ValueError(f"Descriptive pose or spent label changed at {r['encoded_index']}")
        if r.get("mask_status","ok")!=mask["rows"][r["encoded_index"]]["status"]:
            raise ValueError(f"Descriptive mask-quality label changed at {r['encoded_index']}")
    data.update(fit_scope="final_descriptive_all",frozen_settings_sha256=digest(freeze),
                uncertainty_units="sfm_world_units",metric_scale=None)
    write_json(out/"dataset.json",data)


def run_frozen(dataset, mesh, out, budget):
    """Run an already sealed fit in its existing evidence folder; do not generate a new seal."""
    spec=read(out/"fit_inputs.json")
    if not 1024<=budget<=11776 or digest(out/"settings.json")!=APPROVED_SETTINGS or spec["settings_sha256"]!=APPROVED_SETTINGS:
        raise ValueError("Invalid budget or changed production freeze")
    if str(dataset.resolve())!=spec["dataset"] or str(mesh.resolve())!=spec["mesh"] or (
            digest(dataset)!=spec["dataset_sha256"] or digest(mesh)!=spec["mesh_sha256"]):
        raise ValueError("Inputs differ from original production seal")
    if (out/"posterior.json").is_file():
        prior=read(out/"posterior.json")
        if prior["inputs_key"]!=spec["key"] or digest(out/"posterior.glb")!=prior["glb_sha256"]:
            raise ValueError("Completed posterior hash mismatch")
        return
    lock=Path(tempfile.gettempdir())/"comfy-opencamera-consensus-cuda0.lock"
    start=time.monotonic()
    with exclusive(lock,7200):
        peak=gpu_mib()
        if peak>=budget:
            raise RuntimeError("Shared device has no admissible budget")
        with (out/"worker.log").open("a",encoding="utf-8") as log,(out/"device-memory.csv").open("a") as mem:
            cmd=[sys.executable,"-u",str(NODE/"orbit_posterior.py"),"--dataset",str(dataset),"--mesh",str(mesh),
                 "--stage-dir",str(out),"--runner-owns-gpu",*PRODUCTION]
            proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
            try:
                while True:
                    used=gpu_mib(); peak=max(peak,used)
                    mem.write(f"{time.monotonic()-start:.3f},{used}\n");mem.flush()
                    if used>budget:
                        raise RuntimeError(f"Device memory {used} MiB exceeds {budget}")
                    try:
                        if proc.wait(.5):
                            raise RuntimeError(f"Posterior worker failed; see {out/'worker.log'}")
                        break
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if proc.poll() is None:
                    proc.terminate();proc.wait()
                write_json(out/"device-memory.json",{"sampled_peak_mib":peak,"cap_mib":budget,
                           "seconds_including_queue":time.monotonic()-start})


def pose_stage(workspace, out):
    root=workspace/"output"/"duck"/"consensus"/"poses"
    worker=workspace/"scripts"/"consensus_dense_poses.py"
    # Prefer the verified independent maps already computed for this exact scan.
    # If absent, reconstruct in the new job, never in a pre-existing partial source directory.
    if not (root/"recovery.json").is_file():
        root=out/"pose_cache"
        subprocess.run([sys.executable,str(worker),"--out",str(root)],check=True)
    check=read(root/"verification.json")
    if not all(check[k] for k in ("source_sha256_verified","native_and_pinhole_reprojection_replayed",
                                  "spent_and_fold_observation_paths_audited")):
        raise ValueError("Pose rescue has not passed independent replay")
    for rel,sha in read(root/"source_hashes.json")["sha256"].items():
        path=(workspace/rel).resolve()
        if not path.is_relative_to(workspace.resolve()) or digest(path)!=sha:
            raise ValueError(f"Pose map input changed: {rel}")
    files=[root/n for n in ("poses.json","observations_all.npz","verification.json","folds.json")]
    for f in read(root/"folds.json")["folds"]:
        pf=Path(f["pose_file"])
        files.extend([pf,*sorted(Path(read(pf)["source_map"]).glob("*.bin"))])
    write_json(out/"poses_receipt.json",{"root":str(root.resolve()),"inputs":{str(p):digest(p) for p in files}})


def production(stage, report, workspace, frozen, data, field, hull, budget):
    cache=workspace/"output"/"duck"/"consensus"
    bundle=workspace/"android"/"evidence"/"duck"/"depth"/"fit_bundle"/"fit_bundle.json"
    mi=workspace/"runtime"/"mitsuba-venv"/"Scripts"/"python.exe"
    worker="orbit_posterior.py"
    controls=[NODE/"orbit_batch.py",NODE/"orbit_bill.py",NODE/"orbit_dataset.py",NODE/"orbit_field.py"]
    pose_cache=cache/"poses"
    ins=list((workspace/"scripts").glob("consensus_*py"))+[bundle,frozen/"capture.json"]
    for name in ("source_hashes.json","poses.json","observations_all.npz","folds.json","verification.json","recovery.json"):
        if (pose_cache/name).is_file():
            ins.append(pose_cache/name)
    pose=stage("pose_receipt","orbit_production.py",["--workspace",workspace,"--action","poses"],ins,
               ["poses_receipt.json"],"Verified CPU SfM, LK/descriptor PnP and fold-local BA")
    receipt=read(pose/"poses_receipt.json")
    for file,h in receipt["inputs"].items():
        if digest(Path(file))!=h:
            raise ValueError(f"Pose receipt no longer describes {file}")
    pose_cache=Path(receipt["root"]); folds=pose_cache/"folds.json"
    # Role masks and group-prompt checkpoints are a separate observer. If not installed,
    # rebuild from the input; never silently replace the primary with a single-frame mask.
    masks=cache/"masks"/"masks.json"
    if not masks.is_file():
        runtime=workspace/"runtime"/"sam2-observer"
        iso=workspace/"android"/"evidence"/"duck"/"isolation"
        legacy=bundle.parent.parent/"split_and_transform_evidence.json"
        args=["--capture-json",frozen/"capture.json","--runtime",runtime,"--folds-json",folds,
              "--legacy-json",legacy,"--biref-python",iso/"venv"/"Scripts"/"python.exe",
              "--biref-model",iso/"models"/"birefnet-general.onnx","--runner-owns-lock"]
        masks=stage("perception","orbit_mask_observer.py",args,
                    [frozen/"capture.json",folds,legacy,iso/"models"/"birefnet-general.onnx",runtime/"sam2.1_hiera_tiny.pt"],
                    ["masks.json","frames"],"SAM2 GPU, unconditioned CPU BiRefNet anchors",True)/"masks.json"
    md=read(masks)
    if md["status"]!="complete" or md["spec"]["capture_sha256"]!=report["sha256"]:
        raise ValueError("Incomplete or cross-capture mask evidence")
    mask_files=[masks.parent/r["mask"] for r in md["rows"] if r["status"]=="ok"]
    for r in md["rows"]:
        if r["status"]=="ok" and digest(masks.parent/r["mask"])!=r["mask_sha256"]:
            raise ValueError(f"Mask digest mismatch at {r['encoded_index']}")
    geo=[bundle,frozen/"capture.json",pose_cache/"poses.json",masks,*controls,*mask_files]
    dense=stage("accepted_trajectory","orbit_dataset.py",["--bundle",bundle,"--capture-json",frozen/"capture.json",
                "--poses",pose_cache/"poses.json","--masks",masks],geo,
                ["descriptive.json","descriptive"],"Native mask and pose to calibrated pinhole; retains spent flags")
    d=dense/"descriptive.json"
    pairs=[Path(r[k]) for r in read(d)["frames"] for k in ("image","mask")]
    model=workspace/"runtime"/"models"/"DA3-SMALL"
    depth=stage("dense_depth","orbit_dense_depth.py",["--dataset",d,"--model",model],
                [d,model/"model.safetensors",*pairs],["depth.json","checkpoint.json"],"DA3-Small multi-view windows",True)
    win=[depth/(n+".npz") for n in read(depth/"checkpoint.json")["windows"]]
    if any(digest(p)!=h for p,h in zip(win,read(depth/"checkpoint.json")["windows"].values())):
        raise ValueError("Cached DA3 window changed")
    temporal=stage("temporal","orbit_temporal.py",["--dataset",d],[d,*pairs],["temporal.json","triangulated.npz"],
                   "CPU LK triangulation and highlight-slip observations")
    fargs=["--train",data/"train.json","--validation",data/"validation.json","--hull",hull,
           "--dense",d,"--depth-manifest",depth/"depth.json","--observations",pose_cache/"observations_all.npz"]
    fin=[data/"train.json",data/"validation.json",d,*pairs,hull,depth/"depth.json",*win,pose_cache/"observations_all.npz",
         Path(read(bundle)["depth_prior"]),*controls,*sorted(Path(read(bundle)["undistorted_model"]).glob("*.bin"))]
    proposals=cache/"generators"/"proposals.json"
    if proposals.is_file():
        fargs+=["--generators",proposals]
        fin += [proposals,*[Path(r["aligned_mesh_path"]) for r in read(proposals)["proposals"] if r.get("fusion_eligible")]]
    field=stage("full_field","orbit_field.py",fargs,fin,["consensus.glb","consensus.json","field.npz"],
                "Calibrated silhouette, relative depth, landmark triangulations and grouped generated priors")
    prior=cache/"pilot_corrected"/"consensus.glb"
    if digest(prior)!="d0813a266d891f090d1a73fc616397dd88cd5570aed207d9a672886a0e623d7d":
        raise ValueError("The coordinator-approved posterior prior is absent or changed")
    trial=stage("production_freeze",worker,["--freeze-only","--dataset",data/"train.json","--mesh",
                prior,*PRODUCTION],[prior,data/"train.json",*controls],
                ["settings.json","fit_inputs.json"],"Seal the schedule and training input hashes; CPU only",False,mi)
    if digest(trial/"settings.json")!=APPROVED_SETTINGS:
        raise ValueError("Production implementation/runtime differs from approved freeze; do not reseal")
    broad=stage("descriptive_trajectory","orbit_dataset.py",["--bundle",bundle,"--capture-json",frozen/"capture.json",
                "--poses",pose_cache/"poses.json","--masks",masks,"--include-uncertain"],
                [*geo,*[masks.parent/r["mask"] for r in md["rows"] if r["status"]=="uncertain"]],
                ["descriptive.json","descriptive"],"Retain labelled uncertain masks in final descriptive fit only")
    src=broad/"descriptive.json"
    final=stage("frozen_dataset","orbit_production.py",["--action","bind","--dataset",src,"--settings",trial/"settings.json",
                "--poses",pose_cache/"poses.json","--masks",masks],[src,trial/"settings.json",pose_cache/"poses.json",masks],
                ["dataset.json"],"Verify original roles and exact accepted-set equality")
    pairs=[Path(r[k]) for r in read(src)["frames"] for k in ("image","mask")]
    post=cache/"posterior-final-descriptive"
    if not reusable_fit(post,final/"dataset.json",prior,"final_descriptive_all"):
        post=stage("descriptive_posterior",worker,["--dataset",final/"dataset.json","--mesh",prior,
                   *PRODUCTION,"--runner-owns-gpu"],[final/"dataset.json",prior,trial/"settings.json",*pairs],
                   ["posterior.glb","posterior.json","settings.json","fit_inputs.json"],
                   "Frozen all-eligible descriptive fit; no test or OOF claim",True,mi)
    else:
        report["reused_descriptive_fit_inputs_key"]=read(post/"fit_inputs.json")["key"]
    fold_inputs=[folds,frozen/"capture.json",masks,*map(Path,receipt["inputs"]),*controls,*mask_files]
    evalargs=["--folds",folds,"--capture-json",frozen/"capture.json","--masks",masks]
    evaluation=stage("fold_priors","orbit_fold_eval.py",evalargs,fold_inputs,["oof.json"],"Independent training gauges")
    report["primary_coverage"]=str(evaluation/"oof.json")
    heldout_ids=sorted({r["encoded_index"] for f in read(folds)["folds"]
                        for r in read(f["pose_file"])["validation"] if r["registered"]})
    if heldout_ids and not read(evaluation/"oof.json")["scorable"]:
        iso=workspace/"android"/"evidence"/"duck"/"isolation"
        bi=iso/"models"/"birefnet-general.onnx"
        palm=workspace/"runtime"/"sam2-observer"/"generic"/"palm_detection_mediapipe_2023feb.onnx"
        ref=stage("secondary_reference","orbit_generic_masks.py",["--capture-json",frozen/"capture.json",
                  "--frame-independent","--indices",*heldout_ids,"--biref-model",bi,"--palm-model",palm,"--runner-owns-lock"],
                  [frozen/"capture.json",folds,bi,palm,NODE/"orbit_mask_observer.py"],["masks.json"],
                  "Frozen CPU single-frame reference on every localizable holdout",False,iso/"venv"/"Scripts"/"python.exe")/"masks.json"
        reference=read(ref)
        evalargs+=["--eval-masks",ref]
        evaluation=stage("secondary_fold_priors","orbit_fold_eval.py",evalargs,
                         [*fold_inputs,ref,*[ref.parent/r["mask"] for r in reference["rows"] if r["status"]=="ok"]],
                         ["oof.json"],"Secondary frozen single-frame references; primary failures retained")
    scored=[]; comparisons=[]
    for row in read(evaluation/"oof.json")["folds"]:
        if row["status"]!="conditional_fold_evaluated":
            continue
        i=row["fold"]; folder=evaluation/f"fold{i}"
        tr,va,prior=folder/"train.json",folder/"validation.json",folder/"consensus.glb"
        fit_inputs=[tr,prior,trial/"settings.json",*[Path(r[k]) for r in read(tr)["frames"] for k in ("image","mask")]]
        fit=cache/"production-oof"/f"fold{i}"/"train_only"
        if not reusable_fit(fit,tr,prior,"train_only"):
            fit=stage(f"fit_fold{i}",worker,["--dataset",tr,"--mesh",prior,*PRODUCTION,"--runner-owns-gpu"],
                      fit_inputs,["posterior.glb","posterior.json","settings.json","fit_inputs.json"],
                      "Three sequential, epoch-checkpointed train-only members",True,mi)
        if digest(fit/"settings.json")!=APPROVED_SETTINGS:
            raise ValueError("Held-out fit used different settings")
        val_inputs=[va,fit/"posterior.glb",fit/"posterior.json",fit/"settings.json",fit/"fit_inputs.json",prior,
                    *[Path(r[k]) for r in read(va)["frames"] for k in ("image","mask")]]
        evidence=stage(f"score_fold{i}",worker,["--score-fit",fit,"--dataset",va,"--mesh",fit/"posterior.glb",
                       "--runner-owns-gpu"],val_inputs,["heldout.json"],"Held-out inference; zero nuisance fitting",True,mi)
        scored.append(str(evidence/"heldout.json"))
        comparison=stage(f"controls_fold{i}","orbit_control_score.py",["--dataset",va,"--fit",fit,"--heldout",
                         evidence/"heldout.json","--hull",folder/"hull.glb"],
                         [*val_inputs,folder/"hull.glb",evidence/"heldout.json",NODE/worker],["controls.json"],
                         "Same camera, material, illumination, crop and mask for all methods",True,mi)
        comparisons.append(str(comparison/"controls.json"))
    report.update(glb=str(post/"posterior.glb"),fit_scope="final_descriptive_all",temporal=str(temporal/"temporal.json"),
                  source_pose_receipt=str(pose/"poses_receipt.json"),consensus=str(field/"consensus.json"),
                  frozen_settings_sha256=APPROVED_SETTINGS,heldout=scored,fold_coverage=str(evaluation/"oof.json"),
                  matched_controls=comparisons,posterior=str(post/"posterior.json"))
    return field,post


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--action",choices=("poses","bind","fit"),required=True)
    p.add_argument("--budget",type=int,default=11776)
    for name in ("workspace","dataset","settings","poses","masks","mesh","stage-dir"):
        p.add_argument("--"+name,type=Path,required=name=="stage-dir")
    a=p.parse_args()
    if a.action=="poses":
        pose_stage(a.workspace.resolve(),a.stage_dir)
    elif a.action=="bind":
        bind_descriptive(a.dataset,a.settings,a.poses,a.masks,a.stage_dir)
    else:
        run_frozen(a.dataset,a.mesh,a.stage_dir,a.budget)
