"""Short-lived highlight observations and separately triangulated diffuse feature tracks."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from orbit_batch import write_json
from orbit_dataset import read


def saliency(im, mask):
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV).astype("f")
    inside=cv2.erode(mask,np.ones((3,3),np.uint8))>127
    y=hsv[:,:,2]
    chroma=hsv[:,:,1]
    # Local brightness excess with reduced chroma, not a measured BRDF decomposition.
    excess=(y-cv2.GaussianBlur(y,(0,0),5))*(1-chroma/255)
    return inside & (excess>6) & (y>145)


def triangulate(observations):
    if len(observations)<5:
        return None
    # Final measurement checks the fit, it does not contribute to the DLT.
    A = np.stack([a for (_,xy,P,_) in observations[:-1]
                  for a in ((xy[0]+.5)*P[2]-P[0], (xy[1]+.5)*P[2]-P[1])])
    _,_,V=np.linalg.svd(A,full_matrices=False)
    if abs(V[-1,3])<1.e-8:
        return None
    point=V[-1]/V[-1,3]
    rays=np.array([p[3]-point[:3] for p in observations])
    rays/=np.maximum(np.linalg.norm(rays,axis=1,keepdims=True),1.e-8)
    if np.min(rays@rays.T)>np.cos(np.deg2rad(3)):
        return None
    projections=np.array([p[2]@point for p in observations])
    if np.any(projections[:,2]<=0):
        return None
    err=np.linalg.norm(projections[:,:2]/projections[:,2:]-.5-np.array([p[1] for p in observations]),axis=1)
    if np.percentile(err[:-1],90)>1.5 or err[-1]>2:
        return None
    return (*point[:3],len(observations),err[-1],observations[0][0],observations[-1][0])


def observe(dataset,out):
    data=read(dataset)
    out.mkdir(exist_ok=True,parents=True)
    high=out/"highlights";high.mkdir(exist_ok=True)
    active={}; nextid=0; previous=None; lastid=None
    points=[]; counts=0; motion=[]; frame_records=[]
    for row in data["frames"]:
        i=row["encoded_index"]
        im=cv2.imread(row["image"]);mask=cv2.imread(row["mask"],0)
        gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        highlight=saliency(im,mask)
        if not cv2.imwrite(str(high/f"{i:04d}.png"),highlight.astype("B")*255):
            raise OSError("Cannot persist highlight observation")
        measured={}
        if previous is not None and i==lastid+1 and active:
            ids=list(active)
            a=np.array([active[j][-1][1] for j in ids],np.float32).reshape(-1,1,2)
            b,status,_=cv2.calcOpticalFlowPyrLK(previous,gray,a,None,winSize=(17,17),maxLevel=3)
            back,reverse,_=cv2.calcOpticalFlowPyrLK(gray,previous,b,None,winSize=(17,17),maxLevel=3)
            keep=(status.ravel()>0)&(reverse.ravel()>0)&(np.linalg.norm(back-a,axis=2).ravel()<.75)
            for j,xy,good in zip(ids,b[:,0],keep):
                x,y=np.rint(xy).astype(int)
                if good and 0<=x<gray.shape[1] and 0<=y<gray.shape[0] and mask[y,x]>127 and not highlight[y,x]:
                    measured[j]=xy
            ys,xs=np.where(last_high)
            if len(xs)>2 and highlight.any():
                # Flow transports material pixels; moving bright components need not follow it.
                src=np.column_stack((xs,ys))[::max(1,len(xs)//96)].astype("f").reshape(-1,1,2)
                dst,ok,_=cv2.calcOpticalFlowPyrLK(previous,gray,src,None,winSize=(15,15),maxLevel=2)
                xy=np.rint(dst[ok.ravel()>0,0]).astype(int)
                xy=xy[(xy[:,0]>=0)&(xy[:,0]<gray.shape[1])&(xy[:,1]>=0)&(xy[:,1]<gray.shape[0])]
                if len(xy):
                    dist=cv2.distanceTransform((~highlight).astype("B"),cv2.DIST_L2,5)
                    motion.append({"from":lastid,"to":i,"count":len(xy),
                                   "median_highlight_slip_px":float(np.median(dist[xy[:,1],xy[:,0]]))})
        for j in set(active)-set(measured):
            candidate=triangulate(active.pop(j));counts+=1
            if candidate is not None:
                points.append(candidate)
        eligible=cv2.erode(mask,np.ones((5,5),np.uint8))
        eligible[highlight]=0
        for xy in measured.values():
            cv2.circle(eligible,tuple(np.rint(xy).astype(int)),5,0,-1)
        if len(active)<175:
            new=cv2.goodFeaturesToTrack(gray,maxCorners=220-len(active),qualityLevel=.006,
                                        minDistance=5,mask=eligible)
            for xy in ([] if new is None else new[:,0]):
                active[nextid]=[];measured[nextid]=xy;nextid+=1
        E=np.array(row["extrinsic"]);P=np.array(row["intrinsic"])@E[:3]
        center=-E[:3,:3].T@E[:3,3]
        for j,xy in measured.items():
            active[j].append((i,xy,P,center))
        frame_records.append({"i":i,"highlight_pixels":int(highlight.sum()),"diffuse_tracks":len(active)})
        previous,last_high,lastid=gray,highlight,i
    for track in active.values():
        candidate=triangulate(track);counts+=1
        if candidate is not None:
            points.append(candidate)
    a=np.asarray(points,"f").reshape(-1,7)
    np.savez_compressed(out/"triangulated.npz",xyz=a[:,:3],track_length=a[:,3],
                        last_frame_reprojection_px=a[:,4],first_frame=a[:,5],last_frame=a[:,6])
    write_json(out/"temporal.json",{"scope":data["role"],"tracks":counts,"accepted_3d":len(a),
               "frames":frame_records,"highlight_slip":motion,"triangulated":str((out/"triangulated.npz").resolve()),
               "limitations":"LK diffuse tracks, not CoTracker3. Bright residual motion is an appearance cue, "
                             "not a rigid landmark or independently measured curvature. Last-view error is a track check."})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--stage-dir",type=Path,required=True)
    a=p.parse_args()
    observe(a.dataset,a.stage_dir)
