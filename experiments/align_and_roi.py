"""Speed-independent checks: why views fail alignment, and ROI vs full-frame verdicts."""
import json,sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import cv2,numpy as np
sys.path[:0]=[str(Path(__file__).parent),str(Path(__file__).parents[1])]
from harness import ROOT,VIDEOS,load_models
import auto_box_replay as A
from box_replay import ReferenceTracker
from roi import RoiModel
box,cap=load_models()
NAMES=('white_50_confirmed','blue_underfilled')
base=json.loads((ROOT/'experiments/baseline.json').read_text())
for name in NAMES:
    v=cv2.VideoCapture(str(ROOT/VIDEOS[name]));ref=None;why=Counter()
    for t in base[name]['timeline']:
        if not t['full']:continue
        v.set(1,t['frame']-1);im=v.read()[1];q=np.float32(t['quad'])
        if ref is None:ref=ReferenceTracker(im,q,True)
        loc,state,_=ref.locate(im)
        if loc is None:why[state]+=1;continue
        if state!='FULL':why['reference_says_partial']+=1;continue
        i,_=cv2.intersectConvexConvex(loc[0],q)
        why['aligned' if i/max(1,cv2.contourArea(loc[0])+cv2.contourArea(q)-i)>=.72 else 'low_overlap']+=1
    print('alignment',name,dict(why),flush=True)
original=A.observation
def cropped(model,frame,opening,*rest):
    r=RoiModel(model);c=opening.quad.mean(axis=0);r.quad=(c+(opening.quad-c)*1.035).astype(np.float32)
    return original(r,frame,opening,*rest)
A.observation=cropped
args=SimpleNamespace(clear_gap=5,track_stride=3,count_stride=3,box_conf=.55,full_conf=.65,box_imgsz=416,cap_imgsz=1280,cap_conf=.6,verbose=False)
for name in NAMES:
    report,_=A.run(ROOT/VIDEOS[name],box,cap,args,False);cap.save()
    for mode,r in (('full',base[name]['result']['records'][0]),('roi ',report['records'][0])):
        print(name,mode,r['status'],'clean50',len(r['clean_50_frames']),dict(sorted({int(k):v for k,v in r['supported_histogram'].items()}.items())),flush=True)
