import json,sys,numpy as np
sys.path[:0]=['.','experiments']
from harness import load_models,VIDEOS,ROOT
import variant_occlusion; variant_occlusion.apply()
import auto_box_replay as A
from box_replay import one_to_one
from types import SimpleNamespace
obs=[]
orig=A.observation
def spy(*a):
    o,cs=orig(*a);obs.append(o);return o,cs
A.observation=spy
box,cap=load_models()
args=SimpleNamespace(clear_gap=5,track_stride=3,count_stride=3,box_conf=.55,full_conf=.65,box_imgsz=416,cap_imgsz=1280,cap_conf=.6,verbose=False)
r,_=A.run(ROOT/VIDEOS[sys.argv[1]],box,cap,args,False)
print(r['records'][0]['reason'])
clean=[o for o in obs if o['raw']==o['supported']==50]
print('raw hist',sorted(__import__('collections').Counter(o['raw'] for o in obs).items()))
print('clean frames',[o['frame'] for o in clean],'radius',[round(o['radius'],1) for o in clean])
for an in clean:
    tol=max(3,an['radius']*.65)
    comp=[o['frame'] for o in clean if len(one_to_one(an['points'],o['points'],tol))==50]
    extra=[]
    for o in obs:
        used={j for _,j in one_to_one(an['points'],o['all_points'],tol)}
        extra+=[(o['frame'],[round(v) for v in p]) for j,p in enumerate(o['all_points']) if j not in used]
    print(an['frame'],'tol',round(tol,1),'agree',len(comp),'extras',extra[:12],len(extra))
import cv2
an=np.float32(clean[-2]['points'])
print('--- offsets vs anchor',clean[-2]['frame'])
for o in obs:
    p=np.float32(o['all_points']); d=np.linalg.norm(p[:,None]-an[None],axis=2); j=d.argmin(1); v=p-an[j]
    med=np.median(np.linalg.norm(v,axis=1))
    H,m=cv2.findHomography(p,an[j],cv2.RANSAC,12.0)
    res=np.linalg.norm(cv2.perspectiveTransform(p[None],H)[0]-an[j],axis=1)
    if med>8 or o['frame'] in (94,268,277,289): print(o['frame'],'raw',o['raw'],'median offset',round(float(med),1),'vec',np.round(np.median(v,0)),'after homography: median',round(float(np.median(res)),1),'n>32:',int((res>32).sum()))
print('--- direct check')
by={o['frame']:o for o in obs}
for f,g in ((277,94),(277,343),(274,94)):
    a_,b_=by[f],by[g]
    pr=one_to_one(a_['points'],b_['all_points'],a_['radius']*.65)
    d=[np.linalg.norm(np.subtract(a_['points'][i],b_['all_points'][j])) for i,j in pr]
    print(f,g,'matched',len(pr),'of',len(b_['all_points']),'median d',round(float(np.median(d)),1),'max',round(float(max(d)),1))
