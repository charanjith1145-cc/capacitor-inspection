"""Experimental automatic opening detection and single-lane box inspection.

Offline video only. Separate opening model plus existing capacitor model.
No PLC, relay, machine control, or original repository imports.
"""
from __future__ import annotations
import argparse,json,math,time
from pathlib import Path
from collections import Counter
from dataclasses import dataclass,field
import cv2,numpy as np
from box_replay import detect,verify,ReferenceTracker

@dataclass
class Opening:
    quad: np.ndarray
    confidence: float
    full: bool
    reason: str
    center: tuple
    edge: tuple # left, top, right, bottom
    bounds: tuple

def order_quad(points):
    p=np.array(points,dtype=np.float32).reshape(4,2)
    center=p.mean(axis=0)
    p=p[np.argsort(np.arctan2(p[:,1]-center[1],p[:,0]-center[0]))]
    p=np.roll(p,-int(np.argmin(p.sum(axis=1))),axis=0)
    return p

def openings(model,frame,conf=.55,full_conf=.65,imgsz=416):
    r=model.predict(frame,imgsz=imgsz,conf=conf,device='cpu',verbose=False,iou=.5,max_det=6)[0]
    h,w=frame.shape[:2];out=[]
    if r.masks is None or r.boxes is None:return out
    for p,score,b in zip(r.masks.xy,r.boxes.conf.tolist(),r.boxes.xyxy.tolist()):
        if len(p)<4:continue
        p=np.float32(p);area=cv2.contourArea(p)
        if area<.008*w*h:continue
        hull=cv2.convexHull(p);poly=cv2.approxPolyDP(hull,.025*cv2.arcLength(hull,True),True)
        q=order_quad(poly.reshape(4,2) if len(poly)==4 else cv2.boxPoints(cv2.minAreaRect(p)))
        qa=cv2.contourArea(q); sides=np.linalg.norm(q-np.roll(q,1,axis=0),axis=1)
        a=(sides[1]+sides[3])/2;z=(sides[0]+sides[2])/2
        ratio=max(a,z)/max(1,min(a,z))
        # Segmentation masks are substantially tighter than this model's predicted box rectangles.
        l=min(float(p[:,0].min()),float(q[:,0].min()));t=min(float(p[:,1].min()),float(q[:,1].min()))
        rr=max(float(p[:,0].max()),float(q[:,0].max()));bb=max(float(p[:,1].max()),float(q[:,1].max()))
        edge=(l<=.025*w,t<=.025*h,rr>=.975*w,bb>=.975*h)
        full=(not any(edge) and score>=full_conf and qa>=.045*w*h and
            1.55<=ratio<=2.65 and area/max(1,qa)>=.72 and cv2.isContourConvex(q))
        reason='FULL' if full else ('EDGE' if any(edge) else 'GEOMETRY_OR_CONFIDENCE')
        out.append(Opening(q,float(score),bool(full),reason,tuple(q.mean(axis=0)),edge,(l,t,rr,bb)))
    kept=[]
    for op in sorted(out,key=lambda x:-x.confidence):
        # Only merge spatially overlapping opening polygons, not adjacent boxes.
        duplicate=False
        for other in kept:
            overlap,_=cv2.intersectConvexConvex(op.quad,other.quad)
            if overlap/max(1,min(cv2.contourArea(op.quad),cv2.contourArea(other.quad)))>.55:
                duplicate=True;break
        if not duplicate:kept.append(op)
    return kept

def observation(model,frame,opening,frame_id,fps,cap_size,cap_conf):
    q=opening.quad.copy()
    # Preserve TL-oriented rectangle for mostly horizontal/vertical boxes.
    w=(np.linalg.norm(q[1]-q[0])+np.linalg.norm(q[2]-q[3]))/2
    h=(np.linalg.norm(q[3]-q[0])+np.linalg.norm(q[2]-q[1]))/2
    # Keep reference plane stable across time; normalise longest side to 1000.
    if h>w:dest=np.float32([[0,500],[0,0],[1000,0],[1000,500]])
    else:dest=np.float32([[0,0],[1000,0],[1000,500],[0,500]])
    H=cv2.getPerspectiveTransform(q,dest)
    # Small expansion compensates for approximate learned opening boundaries,
    # without counting out-of-box lids far away. Require all centers within.
    center=q.mean(axis=0); count_quad=(center+(q-center)*1.035).astype(np.float32)
    cs=detect(model,frame,count_quad,cap_size,cap_conf)
    pts=cv2.perspectiveTransform(np.float32([[c.x,c.y] for c in cs])[None],H)[0] if cs else np.empty((0,2),np.float32)
    scale=math.sqrt(500000/max(1,cv2.contourArea(q)))
    supported=[c for c in cs if c.supported]
    return dict(frame=frame_id,time=(frame_id-1)/fps,raw=len(cs),supported=len(supported),
        points=[p.tolist() for p,c in zip(pts,cs) if c.supported],all_points=pts.tolist(),
        radius=float(np.median([c.r*scale for c in supported])) if supported else 0.),cs

@dataclass
class Track:
    id:int
    first:int
    last:int
    center:tuple
    origin:tuple
    edge:tuple
    shape:tuple
    observations:list=field(default_factory=list)
    missed:int=0
    matched:int=1
    ambiguous:bool=False
    full_seen:int=0
    max_travel:float=0.
    exit_seen:bool=False
    result:dict|None=None
    reference:object|None=None

class Lifecycle:
    """One lane, separated boxes; no new ID until observed exit and clear gap.

    The detector's absence is only a proxy for a clear gap, not an independent
    sensor. Missing detections away from exit are NOT a new box.
    """
    def __init__(self,gap=5):
        self.gap=gap;self.track=None;self.records=[];self.next_id=1;self.faults=[]

    @property
    def stopped(self):
        return bool(self.faults) or any(r["stop_requested"] for r in self.records)

    def final(self,frame,why):
        t=self.track
        if not t or t.result is not None:return
        v=verify(t.observations,3,.5)
        if t.ambiguous:v=dict(status='UNCERTAIN',count=None,agree=0,reason='Ambiguous identity or multiple simultaneous openings')
        if not t.exit_seen:
            v=dict(status='UNCERTAIN',count=None,agree=0,reason='Box exit not verified')
        t.result=dict(box_id=t.id,first_frame=t.first,last_match=t.last,decision_frame=frame,decision_trigger=why,
           expected=50,simulation=True,stop_requested=v['status']!='PASS',**v,
           full_samples=len(t.observations),matched_frames=t.matched,full_geometry_frames=t.full_seen,
           clean_50_frames=[o['frame'] for o in t.observations if o['raw']==o['supported']==50],
           supported_histogram=dict(Counter(o['supported'] for o in t.observations)))
        self.records.append(t.result)

    def update(self,frame,found,shape):
        if self.stopped:return None
        h,w=shape[:2];t=self.track
        if not found:
            if t:
                t.missed+=1
                if t.exit_seen and t.missed>=self.gap:
                    self.final(frame,'observed_exit_and_gap');self.track=None
            return None
        # Suppress overlapping masks for one physical opening at detector NMS;
        # a second non-overlapping high confidence detection is ambiguous.
        multi=len(found)>1
        o=found[0]
        if t is None:
            self.track=Track(self.next_id,frame,frame,o.center,o.center,o.edge,(h,w))
            self.next_id+=1;t=self.track
        else:
            dist=math.hypot((o.center[0]-t.center[0])/w,(o.center[1]-t.center[1])/h)
            if dist>.27 and t.missed<self.gap:t.ambiguous=True
            if dist>.34 and t.missed>=self.gap:t.ambiguous=True
            t.last=frame;t.center=o.center;t.edge=o.edge;t.missed=0;t.matched+=1
        if multi:t.ambiguous=True
        if t.result is not None and t.ambiguous and 'Identity became ambiguous after decision' not in self.faults:
            self.faults.append('Identity became ambiguous after decision')
        dx=(o.center[0]-t.origin[0])/w;dy=(o.center[1]-t.origin[1])/h
        t.max_travel=max(t.max_travel,math.hypot(dx,dy))
        # An entry edge is not an exit. Require appreciable travel toward exit.
        t.exit_seen=bool((dx>.18 and o.edge[2]) or (dx<-.18 and o.edge[0]) or
                         (dy>.18 and o.edge[3]) or (dy<-.18 and o.edge[1]))
        if o.full:t.full_seen+=1
        # Finalize once a previously fully visible box moves toward the exit,
        # but keep ID latched until a following observed gap.
        if t.exit_seen and t.full_seen>=2 and not o.full:self.final(frame,'exit_edge')
        return t

    def finish(self,frame):
        if self.track:self.final(frame,'end_of_video')
        if not self.records:self.faults.append('No box opening reliably detected')
        return self.records

def run(source,box_model,cap_model,args,display=False,on_frame=None):
    cap=cv2.VideoCapture(str(source))
    if not cap.isOpened():raise ValueError('Video cannot be opened')
    fps=cap.get(cv2.CAP_PROP_FPS);total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not 1<=fps<=240:raise ValueError('Invalid FPS')
    lifecycle=Lifecycle(args.clear_gap);frame=0;stats=Counter();box_ms=[];cap_ms=[];timeline=[];last_infer=-999
    active_id=None
    try:
        while True:
            ok,im=cap.read()
            if not ok:break
            frame+=1
            if lifecycle.stopped:
                stats["frames_after_stop_not_inspected"]+=1
                continue
            if (frame-1)%args.track_stride:continue
            start=time.perf_counter();found=openings(box_model,im,args.box_conf,args.full_conf,args.box_imgsz);box_ms.append((time.perf_counter()-start)*1000)
            stats['detector_calls']+=1
            if not found:stats['no_detection']+=1
            elif len(found)>1:stats['multiple']+=1
            elif found[0].full:stats['full']+=1
            else:stats['partial_or_uncertain']+=1
            t=lifecycle.update(frame,found,im.shape)
            cs=[];o=None;sample=None
            if t and found:o=found[0]
            if t and t.id!=active_id:active_id=t.id;last_infer=-999
            if t and o and o.full and not t.ambiguous and t.result is None and frame-last_infer>=args.count_stride:
                # Automatically initialize a feature reference from the first
                # geometrically qualified opening, rather than a manual preset.
                # Never combine positions from different reference planes.
                aligned=None
                if t.reference is None:
                    try:
                        t.reference=ReferenceTracker(im,o.quad,True)
                        aligned=o.quad
                    except ValueError:pass
                else:
                    loc,ref_state,ref_n=t.reference.locate(im)
                    if loc is not None and ref_state=='FULL':
                        q,_=loc
                        intersection,_=cv2.intersectConvexConvex(q,o.quad)
                        union=cv2.contourArea(q)+cv2.contourArea(o.quad)-intersection
                        if intersection/max(1,union)>=.72:aligned=q
                if aligned is None:
                    stats['alignment_rejected']+=1
                else:
                    refined=Opening(aligned,o.confidence,True,'ALIGNED',o.center,o.edge,o.bounds)
                    start=time.perf_counter();sample,cs=observation(cap_model,im,refined,frame,fps,args.cap_imgsz,args.cap_conf);cap_ms.append((time.perf_counter()-start)*1000)
                    t.observations.append(sample);last_infer=frame
                    stats['capacitor_calls']+=1
                if args.verbose and sample:print(f'Frame {frame}: ID {t.id} raw {sample["raw"]} supported {sample["supported"]}',flush=True)
            timeline.append(dict(frame=frame,id=t.id if t else None,detections=len(found),full=o.full if o else False,
                confidence=round(o.confidence,3) if o else None,quad=o.quad.tolist() if o else None,
                raw=sample['raw'] if sample else None,supported=sample['supported'] if sample else None))
            if display or on_frame:
                v=im.copy()
                for op in found:cv2.polylines(v,[np.rint(op.quad).astype(np.int32)],True,(60,210,60) if op.full else (0,170,255),2)
                for c in cs:cv2.circle(v,(round(c.x),round(c.y)),round(c.r),(60,210,60) if c.supported else (0,170,255),2)
                label=('NO BOX' if t is None else f'ID {t.id} | '+(t.result['status'] if t.result else ('FULL' if o and o.full else 'WAIT/UNCERTAIN')))
                cv2.putText(v,label+' | OFFLINE SIMULATION',(6,24),0,.6,(0,255,255),2)
                if sample:cv2.putText(v,f'YOLO {sample["raw"]} | supported {sample["supported"]}',(6,48),0,.6,(0,255,255),2)
                if on_frame:
                    on_frame(v,dict(frame=frame,total=total,box_id=t.id if t else None,
                         geometry=o.reason if o else 'NO_BOX',sample=sample,
                         records=[dict(r) for r in lifecycle.records],faults=list(lifecycle.faults),
                         stop_requested=lifecycle.stopped,capacitor_calls=stats['capacitor_calls'],
                         box_ms=round(box_ms[-1],2) if box_ms else None,
                         capacitor_ms=round(cap_ms[-1],2) if sample and cap_ms else None))
                if display:
                    cv2.imshow('Automatic box inspection - simulation',v)
                    if cv2.waitKey(1)&255 in (ord('q'),27):break
    finally:
        cap.release()
        if display:cv2.destroyAllWindows()
    records=lifecycle.finish(frame)
    if frame<total-2:
        lifecycle.faults.append('Replay interrupted or incomplete decode')
        for r in records:r.update(status='UNCERTAIN',count=None,stop_requested=True,reason='Replay ended early')
    report=dict(source=Path(source).name,simulation=True,frames=frame,unique_ids=len(records),
       stop_requested=not records or bool(lifecycle.faults) or any(r['stop_requested'] for r in records),faults=lifecycle.faults,
       **dict(stats),box_detector_ms_median=round(float(np.median(box_ms[1:] or box_ms)),2) if box_ms else None,
       capacitor_ms_median=round(float(np.median(cap_ms[1:] or cap_ms)),2) if cap_ms else None,records=records)
    return report,timeline

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True,type=Path)
    p.add_argument('--box-weights',required=True,type=Path)
    p.add_argument('--cap-weights',required=True,type=Path)
    p.add_argument('--box-imgsz',type=int,default=416)
    p.add_argument('--cap-imgsz',type=int,default=1280)
    p.add_argument('--box-conf',type=float,default=.55)
    p.add_argument('--full-conf',type=float,default=.65)
    p.add_argument('--cap-conf',type=float,default=.60)
    p.add_argument('--track-stride',type=int,default=3)
    p.add_argument('--count-stride',type=int,default=6)
    p.add_argument('--clear-gap',type=int,default=5)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--no-window',action='store_true')
    p.add_argument('--verbose',action='store_true')
    p.add_argument('--output',type=Path,default=Path('automatic_box_results.json'))
    args=p.parse_args()
    if not args.source.is_file() or not args.box_weights.exists() or not args.cap_weights.exists():p.error('Missing video or model')
    if min(args.track_stride,args.count_stride,args.clear_gap,args.threads)<1 or not 0<args.box_conf<=args.full_conf<=1 or not 0<args.cap_conf<=1:p.error('Invalid settings')
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(args.threads);cv2.setNumThreads(min(2,args.threads))
    b=YOLO(str(args.box_weights),task='segment');c=YOLO(str(args.cap_weights),task='segment')
    if 'box_opening' not in b.names.values() or 'capacitor_body' not in c.names.values():p.error('Wrong model classes')
    r,t=run(args.source,b,c,args,not args.no_window)
    args.output.write_text(json.dumps({'result':r,'timeline':t},indent=2),encoding='utf-8');print(json.dumps(r,indent=2))
if __name__=='__main__':main()
