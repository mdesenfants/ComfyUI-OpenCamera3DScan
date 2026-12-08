"""Generic single-object foreground observer. Offline CPU, no object-color prompts.

Run with the isolated onnxruntime Python: orbit_generic_masks.py --capture-json
PATH --stage-dir NEW_DIR [--folds-json PATH | --frame-independent]. Accepted PNGs
are native display-domain masks. Rejections never become background masks.
"""
from __future__ import annotations

import argparse
from collections import Counter
import contextlib
from pathlib import Path
import sys
import tempfile
import time

import cv2
import numpy as np

from orbit_batch import digest, exclusive, write_json
from orbit_frames import BI_HASH, fingerprint, load, photo, png, roles_and_chunks, wait_lock


PALM_HASH = "78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c"
PALM_REV = "48b10fa505aeb51fbd127fc60a5c660040e823b7"
PALM_NAME = "palm_detection_mediapipe_2023feb.onnx"
SCHEMA = "orbit_generic_foreground_v1"


def ort_session(path, threads):
    import onnxruntime as rt
    opts = rt.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.enable_mem_pattern = False
    session = rt.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError(f"Unexpected execution providers: {session.get_providers()}")
    return session


def foreground_prob(session, img):
    from PIL import Image
    rgb = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    inp = np.asarray(rgb.resize((1024, 1024), Image.Resampling.LANCZOS)).astype("float32")
    inp /= max(1., inp.max())
    inp -= np.array([.485,.456,.406], np.float32)
    inp /= np.array([.229,.224,.225], np.float32)
    z = session.run(None, {session.get_inputs()[0].name:inp.transpose(2,0,1)[None]})[0].squeeze()
    if z.shape != (1024,1024) or not np.isfinite(z).all():
        raise ValueError("Invalid BiRefNet logits")
    # Do not stretch an almost-empty or uniform saliency map into a confident mask.
    prob = 1/(1+np.exp(-np.clip(z,-60,60)))
    return cv2.resize(prob,img.shape[1::-1],interpolation=cv2.INTER_LINEAR)


def choose_component(prob):
    h,w = prob.shape
    raw = (prob >= .5).astype(np.uint8)
    n, labels, stats, centers = cv2.connectedComponentsWithStats(raw,8)
    candidates = []
    for k in range(1,n):
        x,y,bw,bh,area = map(int,stats[k])
        frac = area/(h*w)
        if frac < .0025:
            continue
        cx,cy = map(float,centers[k]/[w,h])
        offset = float(np.hypot(cx-.5,cy-.5))
        confidence = float(np.mean(prob[y:y+bh,x:x+bw][labels[y:y+bh,x:x+bw]==k] >= .85))
        score = np.sqrt(frac)*(.55+.45*confidence)/(1+1.6*offset)
        candidates.append((float(score), k, {"bbox_xyxy":[x,y,x+bw,y+bh], "center":[cx,cy],
                           "area_fraction":frac, "confident_fraction":confidence,
                           "center_offset":offset, "box_fraction":area/(bw*bh)}))
    if not candidates:
        return None,None,["no_salient_component"]
    candidates.sort(key=lambda c:(-c[0],c[1]))
    score,k,best = candidates[0]
    reasons = []
    if not .0075 <= best["area_fraction"] <= .70:
        reasons.append("implausible_foreground_area")
    if best["center_offset"] > .43:
        reasons.append("off_center")
    if best["confident_fraction"] < .72 or best["box_fraction"] < .10:
        reasons.append("weak_or_fragmented_saliency")
    x,y,X,Y = best["bbox_xyxy"]
    margin = max(1, round(.002*min(h,w)))
    if min(x,y,w-X,h-Y) < margin:
        reasons.append("border_or_truncation")
    if len(candidates)>1 and (candidates[1][0] >= .53*score or
            max(c[2]["area_fraction"] for c in candidates[1:]) >= .27*best["area_fraction"]):
        reasons.append("competing_salient_components")
    best.update(components=len(candidates),
                second_score_ratio=(candidates[1][0]/score if len(candidates)>1 else 0.))
    return ((labels==k).astype(np.uint8)*255 if not reasons else None),best,reasons


def palm_boxes(session, img):
    h,w = img.shape[:2]
    side = 192
    ratio = side/max(h,w)
    rh,rw = max(1,round(h*ratio)),max(1,round(w*ratio))
    y,x = (side-rh)//2,(side-rw)//2
    canvas = np.zeros((side,side,3), np.float32)
    rgb = cv2.cvtColor(cv2.resize(img,(rw,rh)),cv2.COLOR_BGR2RGB)
    canvas[y:y+rh,x:x+rw] = rgb/255.
    outputs = session.run(None,{session.get_inputs()[0].name:canvas[None]})
    deltas = next(a for a in outputs if a.shape==(1,2016,18))[0,:,:4]
    logits = next(a for a in outputs if a.shape==(1,2016,1))[0,:,0]
    if not np.isfinite(deltas).all() or not np.isfinite(logits).all():
        raise ValueError("Invalid palm detector outputs")
    scores = 1/(1+np.exp(-np.clip(logits,-60,60)))
    hit = scores >= .55
    if not hit.any():
        return []
    # MediaPipe palm SSD: two centers per cell at stride 8, six at stride 16.
    anchors = []
    for grid, repeats in ((24,2),(12,6)):
        yy,xx = np.mgrid[:grid,:grid]
        anchors.append(np.repeat((np.c_[xx.ravel(),yy.ravel()]+.5)*(side/grid),repeats,axis=0))
    center = (np.vstack(anchors)[hit]+deltas[hit,:2]-[x,y])/[rw/w,rh/h]
    dims = deltas[hit,2:]/[rw/w,rh/h]
    rects = np.concatenate((center-dims/2,dims),axis=1)
    keep = cv2.dnn.NMSBoxes(rects.tolist(),scores[hit].tolist(),.55,.3)
    return [([float(v) for v in rects[j]],float(scores[hit][j])) for j in np.asarray(keep).ravel()]


def hand_contact(mask, boxes):
    h,w = mask.shape
    for (x,y,bw,bh),_ in boxes:
        # A palm box alone omits the fingers. Grow it before checking proximity.
        l,t = max(0,int(x-.45*bw)),max(0,int(y-.45*bh))
        r,b = min(w,int(np.ceil(x+1.45*bw))),min(h,int(np.ceil(y+1.45*bh)))
        if r>l and b>t and np.count_nonzero(mask[t:b,l:r]) >= max(4,.005*(r-l)*(b-t)):
            return True
    return False


def raw_observation(sessions,img):
    mask,desc,reasons = choose_component(foreground_prob(sessions[0],img))
    if mask is None:
        return mask,desc,reasons,{}
    boxes = palm_boxes(sessions[1],img)
    h,w = mask.shape
    x,y,X,Y = desc["bbox_xyxy"]
    pad = round(.55*max(X-x,Y-y))
    x,y,X,Y = max(0,x-pad),max(0,y-pad),min(w,X+pad),min(h,Y+pad)
    if x or y or X<w or Y<h:
        for (u,v,bw,bh),score in palm_boxes(sessions[1],img[y:Y,x:X]):
            boxes.append(([x+u,y+v,bw,bh],score))
    diag = {"palm_detections_full_and_crop":len(boxes),
            "max_palm_score":round(max((s for _,s in boxes), default=0.),4)}
    if hand_contact(mask,boxes):
        return None,desc,["possible_hand_contact"],diag
    return mask,desc,[],diag


def temporal(a,b):
    drift = float(np.linalg.norm(np.asarray(a["center"])-b["center"]))
    ratio = b["area_fraction"]/a["area_fraction"]
    return {"center_shift":round(drift,5),"area_ratio":round(ratio,5),
            "consistent":drift <= .18 and .48 <= ratio <= 2.08}


def safe_stage(out, cap):
    out, cap = out.resolve(), cap.resolve()
    if out == cap.parent or out.is_relative_to(cap.parent/"frames"):
        raise ValueError("Choose a new, separate generic stage; refusing the capture's input directories")
    if (out/"masks.json").exists() and load(out/"masks.json").get("schema") != SCHEMA:
        raise ValueError("Refusing to overwrite an unrelated masks.json")


def run(args):
    import onnxruntime as rt
    cap, out = args.capture_json.resolve(),args.stage_dir.resolve()
    data = load(cap)
    safe_stage(out, cap)
    n = data["count"]
    fr = data["frames"]
    if n < 1 or len(fr)!=n or [r["index"] for r in fr] != list(range(n)):
        raise ValueError("Require one contiguous zero-based capture row per frame")
    wanted = set(range(n)) if args.indices is None else set(args.indices)
    if not wanted or not wanted <= set(range(n)):
        raise ValueError("Sample indices must belong to this capture")
    roles, fids = [("unassigned",())]*n, []
    if args.folds_json:
        roles,_,fids = roles_and_chunks(n,load(args.folds_json),
                                        load(args.legacy_json) if args.legacy_json else {},n)
    elif args.legacy_json:
        raise ValueError("--legacy-json also requires --folds-json")
    model_sha,palm_sha = digest(args.biref_model),digest(args.palm_model)
    if (model_sha,palm_sha)!=(BI_HASH,PALM_HASH):
        raise ValueError("Unrecognized local BiRefNet-general or palm checkpoint")
    spec = {"capture_manifest_sha256":digest(cap),"capture_sha256":data["capture_sha256"],
            "observer_sha256":digest(Path(__file__)),
            "shared_io_sha256":digest(Path(__file__).with_name("orbit_frames.py")),
            "birefnet_sha256":model_sha, "birefnet_license":"MIT upstream; rembg ONNX conversion",
            "palm_sha256":palm_sha,"palm_license":"Apache-2.0",
            "palm_source":f"https://github.com/opencv/opencv_zoo/tree/{PALM_REV}/models/palm_detection_mediapipe",
            "ort":rt.__version__,"numpy":np.__version__,"opencv":cv2.__version__,"threads":args.cpu_threads,
            "provider":"CPUExecutionProvider","temporal":not args.frame_independent,"roles_sha256":fingerprint([roles,fids]),
            "indices":sorted(wanted) if len(wanted)!=n else "all"}
    key = fingerprint(spec)
    manifest = {"schema":SCHEMA,"status":"running","spec":spec,"key":key,"row_count":n,
                "coordinate_domain":"Original full display-oriented JPEG. Native-size binary PNG, no crop, no extra rotation.",
                "dependencies":"Network and component selection use this photograph only. Optional status gate compares raw single-frame proposals on i-1 and i, never recursively filtered history. Resets on any fold role change or unsampled gap. Without a roles manifest, no split independence is claimed for neighbor-gated rows.",
                "agreement":"No second segmentation model; no BiRefNet/SAM agreement is claimed.",
                "limitations":"One dominant, central, untruncated salient object. Palm detector can miss hands/gloves. Missed saliency, occlusions or indistinguishable adjacent objects can still produce wrong masks. Rejects are null, not empty silhouettes.",
                "rows":[]}
    out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    with exclusive(out/"generic.lock"):
        safe_stage(out,cap)
        write_json(out/"masks.json",manifest)
        start = time.monotonic()
        sessions = None
        previous = None
        for i,src in enumerate(fr):
            deps = [i-1,i] if (not args.frame_independent and i>0 and i in wanted and i-1 in wanted and
                                 roles[i-1]==roles[i]) else [i,i]
            row = {"encoded_index":i,"status":"not_sampled","source_sha256":src["sha256"],
                   "mask":None,"mask_sha256":None,"agreement_status":"not_measured","agreement_iou":None,
                   "method":"unconditioned_birefnet_general_cpu","dependency_range_inclusive":None,
                   "mask_pixel_dependencies_inclusive":None, "legacy_role":roles[i][0],
                   "train_folds":[f for f,k in zip(fids,roles[i][1]) if k=="train"],
                   "eval_folds":[f for f,k in zip(fids,roles[i][1]) if k=="validation"],
                   "buffer_folds":[f for f,k in zip(fids,roles[i][1]) if k=="buffer"]}
            if i in wanted:
                cp = out/"checkpoints"/f"{i:06}.json"
                try:
                    image = photo(cap,src)
                    ck = load(cp) if cp.exists() else {}
                    old = ck.get("row",{})
                    proposal_key = fingerprint([key,i,previous if deps[0]!=i else None])
                    mask_path = out/"frames"/f"{i:06}.png"
                    if (ck.get("key")==proposal_key and old.get("source_sha256")==src["sha256"] and
                        (old.get("status")=="rejected" and old.get("mask") is None or
                         old.get("status")=="ok" and old.get("mask")==f"frames/{i:06}.png"
                         and mask_path.is_file() and digest(mask_path)==old.get("mask_sha256"))):
                        row,previous = old,ck["raw_single_frame_descriptor"]
                    else:
                        if sessions is None:
                            sessions = [ort_session(p,args.cpu_threads) for p in (args.biref_model,args.palm_model)]
                        mask,desc,reasons,diag = raw_observation(sessions,image)
                        # The next frame compares against this unconditioned descriptor, even
                        # when the temporal gate rejects this row. No recursive dependencies.
                        raw = desc if mask is not None else None
                        if not reasons and deps[0]!=i and previous is not None:
                            diag["temporal_comparison"]=temporal(previous,raw)
                            if not diag["temporal_comparison"]["consistent"]:
                                reasons.append("temporal_identity_discontinuity")
                        previous = raw
                        row.update(status="rejected" if reasons else "ok",reasons=reasons,
                                   dependency_range_inclusive=deps if raw is not None else [i,i],
                                   descriptor=desc,diagnostics=diag)
                        if not reasons:
                            row.update(mask=f"frames/{i:06}.png",mask_sha256=png(mask_path,mask),
                                       mask_pixel_dependencies_inclusive=[i,i])
                        else:
                            mask_path.unlink(missing_ok=True)
                        write_json(cp,{"key":proposal_key,"raw_single_frame_descriptor":raw,"row":row})
                # ORT's provider-specific inference errors derive directly from
                # Exception on some builds. Never silently omit the failed row.
                except Exception as exc:
                    previous=None
                    row.update(status="missing" if isinstance(exc,FileNotFoundError) else "failed",
                               mask=None,mask_sha256=None,error=repr(exc),dependency_range_inclusive=[i,i])
            else:
                previous=None
            manifest["rows"].append(row)
            if i in wanted:
                print(f"{i}: {row['status']} {row.get('reasons',row.get('error',''))}",flush=True)
        counts = Counter(r["status"] for r in manifest["rows"])
        status = ("partial_failure" if counts["failed"] or counts["missing"] else "no_accepted_foreground"
                  if not counts["ok"] else "sampled" if len(wanted)!=n else "complete")
        manifest.update(status=status,counts=dict(counts),seconds=round(time.monotonic()-start,2))
        write_json(out/"masks.json",manifest)
        return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture-json",type=Path,required=True)
    p.add_argument("--stage-dir",type=Path,required=True)
    p.add_argument("--biref-model",type=Path,help="default: models.birefnet_onnx from opencamera_config")
    p.add_argument("--palm-model",type=Path,help="default: models.palm_onnx from opencamera_config")
    p.add_argument("--folds-json",type=Path)
    p.add_argument("--legacy-json",type=Path)
    p.add_argument("--frame-independent",action="store_true",help="Disable neighbor-based acceptance for arbitrary future splits")
    p.add_argument("--indices",type=int,nargs="+",help="Explicit smoke-test sample; all remaining frame rows are not_sampled")
    p.add_argument("--cpu-threads",type=int,default=6)
    p.add_argument("--lock-wait-seconds",type=float,default=3600.)
    p.add_argument("--runner-owns-lock",action="store_true",help="Only beneath an already locked orbit_batch stage")
    args = p.parse_args()
    if args.biref_model is None or args.palm_model is None:
        from opencamera_config import load_config
        cfg = load_config()
        args.biref_model = args.biref_model or cfg.model("birefnet_onnx")
        args.palm_model = args.palm_model or cfg.model("palm_onnx")
    if not 1<=args.cpu_threads<=64 or not 0<=args.lock_wait_seconds<=86400:
        p.error("Invalid thread or lock-wait budget")
    safe_stage(args.stage_dir,args.capture_json)
    guard = Path(tempfile.gettempdir())/"comfy-opencamera-consensus-cuda0.lock"
    with contextlib.nullcontext() if args.runner_owns_lock else wait_lock(guard,args.lock_wait_seconds):
        manifest=run(args)
    print({"status":manifest["status"],"counts":manifest["counts"],"seconds":manifest["seconds"]})
    return 0 if manifest["status"] in ("complete","sampled") else 2


if __name__=="__main__":
    sys.exit(main())
