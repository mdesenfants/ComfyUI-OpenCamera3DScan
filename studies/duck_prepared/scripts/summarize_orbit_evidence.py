"""Publish comparable descriptive and conditional OOF evidence without mixing their denominators."""

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"custom_nodes"/"ComfyUI_OpenCamera3DScan"))
from orbit_batch import digest, write_json
from orbit_production import APPROVED_SETTINGS, read


def metrics(rows):
    result={"count":len(rows)}
    for key in ("iou","contour_p95_crop_px","linear_rgb_rmse","masked_linear_rgb_l1","bill_masked_linear_rgb_l1"):
        vals=[r[key] for r in rows if r.get(key) is not None]
        if not vals:
            continue
        low=key=="iou"
        result[key]={"count":len(vals),"mean":float(np.mean(vals)),"median":float(np.median(vals)),
                     ("p05" if low else "p95"):float(np.percentile(vals,5 if low else 95)),
                     "worst":float(min(vals) if low else max(vals))}
    return result


def summarize(root,out):
    folder=root/"posterior-final-descriptive"
    fit=read(folder/"posterior.json");fi=read(folder/"fit_inputs.json");data=read(fi["dataset"])
    if (fit["inputs_key"]!=fi["key"] or fit["fit_scope"]!="final_descriptive_all" or
            fit["settings_sha256"]!=APPROVED_SETTINGS or digest(folder/"posterior.glb")!=fit["glb_sha256"]):
        raise ValueError("Descriptive stage is incomplete or unbound")
    poses=read(root/"poses"/"verification.json")
    primary=read(root/"oof_rescue"/"oof.json")
    secondary=read(root/"oof_rescue_independent_masks"/"oof.json")
    before=read(folder/"baseline_fit_frames.json")["frames"]
    after=read(folder/"mean_fit_frames.json")["frames"]
    rows={r["encoded_index"]:r for r in data["frames"]}
    if len(after)!=len(rows) or set(rows)!={r["encoded_index"] for r in after}:
        raise ValueError("Final fit did not account for every eligible frame")
    scope={}
    for status in ("all","ok","uncertain","spent_or_buffer"):
        def member(r):
            d=rows[r["encoded_index"]]
            return status=="all" or (d["spent_or_buffer"] if status=="spent_or_buffer" else d["mask_status"]==status)
        scope[status]={"initial":metrics([r for r in before if member(r)]),
                       "fitted":metrics([r for r in after if member(r)]),
                       "zero_iou_after":sum(r["iou"]==0 for r in after if member(r))}
    folds=[];pooled={};bins={}
    for coverage in secondary["folds"]:
        i=coverage["fold"]
        row={k:coverage[k] for k in ("fold","requested","registered","scorable","status")}
        row["primary_scorable"]=primary["folds"][i]["scorable"]
        if coverage["status"]=="conditional_fold_evaluated":
            result=read(root/"production-oof"/f"fold{i}"/"result.json")
            path=Path(result["heldout"]);cp=Path(result["matched_controls"])
            if digest(path)!=result["heldout_sha256"] or digest(cp)!=result["controls_sha256"]:
                raise ValueError(f"Corrupted score artifact for fold {i}")
            held,control=read(path),read(cp)
            if held["settings_sha256"]!=APPROVED_SETTINGS or held["optimized_heldout_parameters"]!=0 or (
                    control["score_fit_sha256"]!=digest(path)):
                raise ValueError("OOF score not bound to sealed train-only fit")
            row.update(heldout=str(path),controls=str(cp),actual_ids=[r["encoded_index"] for r in held["frames"]],
                       zero_adjustment_worker_metrics=metrics(held["frames"]),
                       bill_measured=coverage["bill_measured"])
            for name,m in control["methods"].items():
                pooled.setdefault(name,[]).extend(m["frames"])
                for r in m["frames"]:
                    angle=r["nearest_train_camera_azimuth_deg"]
                    b=("unknown" if angle is None else "<15deg" if angle<15 else "15-45deg" if angle<45 else ">=45deg")
                    bins.setdefault(name,{}).setdefault(b,[]).append(r)
        folds.append(row)
    memory=read(folder/"device-memory.json")
    s={"final_descriptive":{"glb":str((folder/"posterior.glb").resolve()),"sha256":fit["glb_sha256"],
          "prior_sha256":fi["mesh_sha256"],"fit_inputs_key":fi["key"],"settings_sha256":APPROVED_SETTINGS,
          "units":fit["uncertainty_units"],"source_frames":poses["accounted"],"registered":poses["shared_registered"],
          "accepted":len(rows),"excluded":len(data["excluded"]),"spent_in_fit":sum(r["spent"] for r in rows.values()),
          "bill_undetected_indices":data["bill_undetected_indices"],"fit_readouts":scope,
          "vertices":fit["vertices"],"faces":fit["faces"],"watertight":fit["watertight_reloaded"],
          "unsupported_vertices":fit["vertices_without_fit_rays"],"ensemble_spread":fit["shape_rms_spread_world"],
          "runtime_seconds":fit["wall_seconds_this_invocation"],"device_memory":memory},
       "conditional_oof":{"requested":secondary["requested"],"primary_covered":primary["scorable"],
          "secondary_covered":sum(len(r.get("actual_ids",[])) for r in folds),"folds":folds,
          "matched":{k:metrics(v) for k,v in pooled.items()},
          "by_nearest_train_azimuth":{k:{b:metrics(z) for b,z in v.items()} for k,v in bins.items()},
          "limitations":"Only localized, verifiable secondary-reference views were scored. Independent fold training maps, "
          "zero held-out nuisance optimization. Source folds use inertial heading, not physical pose azimuth; nearest-view "
          "separation uses the fold's training geometry. Held-out masks are not manually labelled anatomy."},
       "claim":"Training readouts describe the fit, not independent fidelity. Missing masks/cameras are not zero IoU, "
               "and mesh closure or bill footprint does not establish recovered bill geometry."}
    write_json(out,s)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();summarize(a.root.resolve(),a.output.resolve())
