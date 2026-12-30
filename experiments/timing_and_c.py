import sys,time,cv2,numpy as np
sys.path[:0]=['.','experiments']
from harness import load_models,VIDEOS,ROOT
import variant_registered as R; R.apply()
import auto_box_replay as A, box_replay
from types import SimpleNamespace
box,cap=load_models()
v=R.verify
def timed(o,*a):
    t=time.perf_counter(); r=v(o,*a); print('verify seconds',round(time.perf_counter()-t,2),'obs',len(o),r['status']); return r
A.verify=timed
args=SimpleNamespace(clear_gap=5,track_stride=3,count_stride=3,box_conf=.55,full_conf=.65,box_imgsz=416,cap_imgsz=1280,cap_conf=.6,verbose=False)
A.run(ROOT/VIDEOS['blue_full_A'],box,cap,args,False)
c=cv2.VideoCapture(str(ROOT/VIDEOS['blue_full_C_portrait']));tiles=[];i=0
while True:
    ok,im=c.read()
    if not ok:break
    i+=1
    if (i-1)%3:continue
    f=A.openings(box,im)
    h,w=im.shape[:2]
    if len(f)==1 and (f[0].quad.min(0)>3).all() and f[0].quad[:,0].max()<w-4 and f[0].quad[:,1].max()<h-4:
        x=im.copy();cv2.polylines(x,[f[0].quad.astype(np.int32)],True,(0,255,255),3);tiles.append(x)
cv2.imwrite('experiments/c_quads.jpg',np.hstack(tiles[::max(1,len(tiles)//5)][:5]))
