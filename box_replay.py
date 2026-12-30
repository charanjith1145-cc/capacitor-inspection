"""Offline one-box reference tracking + multi-frame count verification.

One manually calibrated reference per physical box/video; not a generic
multi-box detector. All stop requests are simulation only. No repo imports.
"""
from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import dataclass, asdict
import json, math, time, hashlib
from pathlib import Path
import cv2
import numpy as np

EXPECTED = 50
# Frame numbers use 1-based indexing. Quad corners clockwise, TL, TR, BR, BL.
# Sample-specific calibration, not ground truth for number of capacitors.
PRESETS = {
    '15.01.19': (119, [[5,193],[472,182],[473,535],[5,535]], False),
    '15.01.21': (160, [[12,39],[427,45],[443,843],[10,843]], False),
    '15.01.22': (337, [[119,151],[705,72],[754,358],[161,452]], True),
    '15.01.50': (220, [[87,174],[558,195],[551,428],[72,403]], True),
    '15.02.02': (190, [[252,211],[684,220],[695,432],[245,430]], True),
    '15.02.18 (1)': (250, [[253,192],[630,215],[633,410],[242,385]], True),
    '15.02.18': (350, [[322,212],[717,217],[727,422],[317,421]], True),
}
PRESET_SHA256 = {'15.01.19': '495f6d693a037810bd946e8266b920ed536711e966e0b787ada5e7aebc8afafc', '15.01.21': 'd77b7b4a0b2bd71d6abd47f3735379ec2355f5262912634465e07546f3e8c8c8', '15.01.22': '1db8585665bd0ae4a7c4450a2143b56c27df90dbc17b83c5293564cd9ea4952f', '15.01.50': '3dc3e6fb41de8bd4dfd76474e85f1490c8aab90431d937942d925b8655d57a1b', '15.02.02': 'bf390b0d650de547c3ddb471950fa61dba712fbfb3a46de8ac71707b7e6ffbf5', '15.02.18 (1)': '4ab5c202821b44df203f3016368a9cefaf1cf2afa3a5ac742b2302800ea467f5', '15.02.18': '675b8f1ae97bb9b08403b85a896c2b42f8041cd7265df2e00be124363294c2b1'}
# Reject measurements near frame edges, even if matches predict an opening.
class ReferenceTracker:
    def __init__(self, reference, quad, complete):
        self.quad = np.asarray(quad, dtype=np.float32)
        self.complete = bool(complete)
        if self.quad.shape != (4,2) or not cv2.isContourConvex(self.quad) or cv2.contourArea(self.quad)<1000:
            raise ValueError('Invalid reference quadrilateral')
        h,w = reference.shape[:2]
        if self.quad.min()<0 or self.quad[:,0].max()>=w or self.quad[:,1].max()>=h:
            raise ValueError('Reference quad outside image')
        self.orb=cv2.ORB_create(nfeatures=2500, fastThreshold=9, edgeThreshold=12)
        mask=np.zeros((h,w),np.uint8)
        cv2.fillConvexPoly(mask,np.rint(self.quad).astype(np.int32),255)
        self.kp,self.desc=self.orb.detectAndCompute(cv2.cvtColor(reference,cv2.COLOR_BGR2GRAY),mask)
        if self.desc is None or len(self.kp)<25:
            raise ValueError('Reference lacks enough features')
        self.matcher=cv2.BFMatcher(cv2.NORM_HAMMING)
        self.area=cv2.contourArea(self.quad)
        # Rectify into reference-size coordinates, preserving aspect ratio.
        self.width=(np.linalg.norm(self.quad[1]-self.quad[0])+np.linalg.norm(self.quad[2]-self.quad[3]))/2
        self.height=(np.linalg.norm(self.quad[3]-self.quad[0])+np.linalg.norm(self.quad[2]-self.quad[1]))/2
        dest=np.float32([[0,0],[self.width,0],[self.width,self.height],[0,self.height]])
        self.rectify=cv2.getPerspectiveTransform(self.quad,dest)

    def locate(self, frame):
        h,w=frame.shape[:2]
        k,d=self.orb.detectAndCompute(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),None)
        if d is None or len(k)<2: return None,'NO_MATCH',0
        pairs=self.matcher.knnMatch(self.desc,d,k=2)
        good=[a for pair in pairs if len(pair)==2 for a,b in [pair] if a.distance<.75*b.distance]
        # Enforce distinct target feature IDs.
        good=sorted(good,key=lambda a:a.distance)
        unique={}
        for a in good: unique.setdefault(a.trainIdx,a)
        good=list(unique.values())
        if len(good)<18: return None,'NO_MATCH',0
        src=np.float32([self.kp[a.queryIdx].pt for a in good])
        dst=np.float32([k[a.trainIdx].pt for a in good])
        H,inl=cv2.findHomography(src,dst,cv2.RANSAC,3.0)
        if H is None or inl is None: return None,'NO_MATCH',0
        inl=inl.ravel().astype(bool); n=int(inl.sum())
        if n<14 or n/len(good)<.45: return None,'NO_MATCH',n
        # Require evidence from a broad part of the opening, not a wire fragment.
        spread=cv2.contourArea(cv2.convexHull(src[inl]))/self.area
        q=cv2.perspectiveTransform(self.quad[None],H)[0]
        area=cv2.contourArea(q)
        if not np.isfinite(q).all() or not cv2.isContourConvex(q) or not .45<area/self.area<2.3 or spread<.12:
            return None,'GEOMETRY_UNCERTAIN',n
        side=np.linalg.norm(q-np.roll(q,1,axis=0),axis=1)
        if side.min()<25 or side.max()>2*max(h,w):return None,'GEOMETRY_UNCERTAIN',n
        margin=5
        full=(self.complete and spread>=.25 and q[:,0].min()>=margin and q[:,1].min()>=margin
              and q[:,0].max()<w-margin and q[:,1].max()<h-margin)
        return (q,H),('FULL' if full else 'PARTIAL'),n

@dataclass
class Candidate:
    x: float
    y: float
    r: float
    confidence: float
    supported: bool

def detect(model, frame, quad, imgsz, conf):
    from evidence import extract,dedup
    kept,_=dedup(extract(model,frame,quad,imgsz,conf),strict=True)
    # The unvalidated blue-wire alternative is deliberately NOT used here.
    return [Candidate(c.x,c.y,c.r,c.confidence,c.supported) for c in kept]

def one_to_one(a,b,tol):
    """Match rectified centers, no repeated use of a capacitor in one frame."""
    if len(a)==0 or len(b)==0:return []
    d=np.linalg.norm(np.asarray(a)[:,None]-np.asarray(b)[None,:],axis=2)
    order=np.argsort(d,axis=None); used_a=set();used_b=set();pairs=[]
    for q in order:
        i,j=np.unravel_index(q,d.shape)
        if d[i,j]>tol:break
        if i not in used_a and j not in used_b:
            used_a.add(i);used_b.add(j);pairs.append((int(i),int(j)))
    return pairs

def verify(observations, min_agree=3, span=.5):
    """A 'PASS' is experimental, not proof of physical ground truth.
    Find an actually observed 50-lid spatial configuration, require repeats
    and compare every other full observation for persistent extra locations.
    Lower counts alone cannot establish an empty slot: request review.
    """
    if not observations:
        return dict(status='UNCERTAIN',count=None,reason='No verified full-opening observations',agree=0)
    hist=Counter(o['supported'] for o in observations)
    clean=[o for o in observations if o['raw']==o['supported']==EXPECTED]
    best=None
    for anchor in clean:
        # Tolerance is local lid radius fraction, not a fixed 50-slot grid.
        tol=max(3.,anchor['radius']*.65)
        comparable=[o for o in clean if len(one_to_one(anchor['points'],o['points'],tol))==EXPECTED]
        if len(comparable)<min_agree or comparable[-1]['time']-comparable[0]['time']<span:continue
        # A repeating alternative/extra lid outside the anchor cannot be ignored.
        extra=[]
        for o in observations:
            pairs=one_to_one(anchor['points'],o['all_points'],tol)
            used={j for _,j in pairs}
            extra.extend((o['frame'],p) for j,p in enumerate(o['all_points']) if j not in used)
        conflict=False
        for f,p in extra:
            matched={g for g,q in extra if np.linalg.norm(np.asarray(p)-q)<=tol}
            if len(matched)>=2:conflict=True;break
        if conflict:continue
        if best is None or len(comparable)>best:best=len(comparable)
    if best is not None:
        return dict(status='PASS',count=50,reason='Repeated clean spatially matching 50-lid configurations; no recurring extra candidate',agree=best)
    # A consistent non-50 count is reported as evidence, never treated as physical
    # proof just from missed detections. Both mismatch and uncertainty request stop.
    most,n=hist.most_common(1)[0]
    return dict(status='UNCERTAIN',count=None,reason=f'No repeatable clean 50-lid configuration (modal evidence {most}, {n}/{len(observations)} full samples)',agree=0)

def run(source, model, frame_no, quad, complete, args):
    cap=cv2.VideoCapture(str(source))
    if not cap.isOpened():raise RuntimeError('Cannot open video')
    fps=float(cap.get(cv2.CAP_PROP_FPS));total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not 1<=fps<=240:raise ValueError('Unknown frame rate')
    cap.set(cv2.CAP_PROP_POS_FRAMES,frame_no-1);ok,ref=cap.read()
    if not ok:raise ValueError('Cannot read reference frame')
    tracker=ReferenceTracker(ref,quad,complete)
    cap.set(cv2.CAP_PROP_POS_FRAMES,0)
    obs=[]; frame=0;states=Counter();tracked=0;track_times=[];infer_times=[];last=[]
    started=None;last_match=None;first_full=None;last_full=None
    # Reference is tied to one physical box; it never creates another ID for
    # that same box after an exit or tracking dropout. Not multi-box production tracking.
    try:
        while True:
            ok,im=cap.read()
            if not ok:break
            frame+=1
            if (frame-1)%args.track_stride:continue
            t=time.perf_counter();location,state,inliers=tracker.locate(im);track_times.append((time.perf_counter()-t)*1000)
            states[state]+=1;cs=[]
            if location is not None:
                tracked+=1;last_match=frame
                if started is None:started=frame
            if state=='FULL':
                if first_full is None:first_full=frame
                last_full=frame
                if not obs or frame-obs[-1]['frame']>=args.stride:
                    q,H=location;t=time.perf_counter();cs=detect(model,im,q,args.imgsz,args.confidence)
                    infer_times.append((time.perf_counter()-t)*1000)
                    matrix=tracker.rectify@np.linalg.inv(H)
                    points=cv2.perspectiveTransform(np.float32([[c.x,c.y] for c in cs])[None],matrix)[0] if cs else np.zeros((0,2),np.float32)
                    # Map radii to reference-plane scale.
                    scale=math.sqrt(tracker.area/max(1,cv2.contourArea(q)))
                    supported=[c for c in cs if c.supported]
                    o=dict(frame=frame,time=(frame-1)/fps,raw=len(cs),supported=len(supported),
                        points=[p.tolist() for p,c in zip(points,cs) if c.supported],all_points=points.tolist(),
                        radius=float(np.median([c.r*scale for c in supported])) if supported else 0.)
                    obs.append(o);last=cs
                    if args.verbose:print(f'Frame {frame}: box 1 FULL | raw={len(cs)} supported={len(supported)}',flush=True)
            if not args.no_window:
                v=im.copy()
                if location is not None:cv2.polylines(v,[np.rint(location[0]).astype(np.int32)],True,(0,255,0) if state=='FULL' else (0,160,255),2)
                for c in cs:cv2.circle(v,(round(c.x),round(c.y)),max(1,round(c.r)),(0,255,0) if c.supported else (0,160,255),2)
                cv2.putText(v,f'Reference box 1 | {state} | frame {frame} | REPLAY ONLY',(5,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,255,255),2)
                if cs:cv2.putText(v,f'Raw {len(cs)}, supported {sum(c.supported for c in cs)}',(5,48),0,.55,(0,255,255),2)
                cv2.imshow('Box tracking - offline preview',v)
                if cv2.waitKey(1)&255 in (ord('q'),27):
                    result=dict(status='UNCERTAIN',count=None,reason='Replay interrupted',agree=0);break
        else: result=None
    finally:
        cap.release()
        if not args.no_window:cv2.destroyAllWindows()
    if 'result' not in locals() or result is None:result=verify(obs,args.agree_frames,args.agree_span)
    if not tracked:result=dict(status='UNCERTAIN',count=None,reason='No reliable reference match in source',agree=0)
    if not complete:result=dict(status='UNCERTAIN',count=None,reason='Reference does not show complete opening; no count verified',agree=0)
    if frame<total-2:result=dict(status='UNCERTAIN',count=None,reason='Replay ended early or frame decode failed',agree=0)
    # One record for the known reference; no invented identities for unseen boxes.
    report=dict(source=Path(source).name,box_id=1,expected=EXPECTED,simulation=True,stop_requested=result['status']!='PASS',
        **result,reference_frame=frame_no,reference_complete=complete,frames=frame,tracked_frames=tracked,
        first_match=started,last_match=last_match,first_full=first_full,last_full=last_full,
        full_samples=len(obs),geometry_states=dict(states),raw_histogram=dict(Counter(o['raw'] for o in obs)),
        supported_histogram=dict(Counter(o['supported'] for o in obs)),
        clean_50_frames=[o['frame'] for o in obs if o['raw']==o['supported']==50],
        tracker_ms_median=round(float(np.median(track_times)),2) if track_times else None,
        inference_ms_median=round(float(np.median(infer_times[1:] or infer_times)),2) if infer_times else None)
    return report,obs

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True,type=Path);p.add_argument('--weights',required=True,type=Path)
    p.add_argument('--preset',choices=PRESETS)
    p.add_argument('--reference-frame',type=int);p.add_argument('--quad',type=float,nargs=8)
    p.add_argument('--partial-reference',action='store_true')
    p.add_argument('--imgsz',type=int,choices=(1280,960,640),default=1280)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--confidence',type=float,default=.6)
    p.add_argument('--stride',type=int,default=6,help='Minimum frames between detector calls')
    p.add_argument('--track-stride',type=int,default=2,help='Run lightweight tracker every N video frames')
    p.add_argument('--agree-frames',type=int,default=3);p.add_argument('--agree-span',type=float,default=.5)
    p.add_argument('--output',type=Path,default=Path('box_replay_result.json'))
    p.add_argument('--no-window',action='store_true');p.add_argument('--verbose',action='store_true')
    a=p.parse_args()
    if not a.source.is_file() or not a.weights.exists():p.error('Missing video or weights')
    if min(a.stride,a.track_stride,a.threads)<1 or a.agree_frames<3 or a.agree_span<.5 or not 0<a.confidence<=1:p.error('Invalid configuration')
    if a.preset:
        # A renamed exact copy is OK; a different clip needs independent calibration.
        with a.source.open('rb') as stream:
            digest=hashlib.file_digest(stream,'sha256').hexdigest()
        if digest != PRESET_SHA256[a.preset]:p.error('Video differs from this calibrated preset; use the correct source or custom reference-frame and quad')
        f,q,complete=PRESETS[a.preset]
    elif a.reference_frame and a.quad:
        f,q,complete=a.reference_frame,np.array(a.quad).reshape(4,2),not a.partial_reference
    else:p.error('Choose matching video preset or give reference-frame and quad')
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(a.threads);cv2.setNumThreads(min(2,a.threads))
    model=YOLO(str(a.weights),task='segment')
    report,obs=run(a.source,model,f,q,complete,a)
    a.output.write_text(json.dumps({'result':report,'observations':obs},indent=2))
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
