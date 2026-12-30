"""Offline diagnostic candidate extraction and duplicate/occlusion experiment."""
from dataclasses import dataclass
import math,cv2,numpy as np

@dataclass
class Evidence:
    x:float
    y:float
    r:float
    confidence:float
    supported:bool
    blue_supported:bool
    rect:tuple
    mask:object
    metrics:dict

def extract(model,frame,quad,imgsz=1280,conf=.6):
    result=model.predict(frame,imgsz=imgsz,conf=conf,device='cpu',verbose=False)[0]
    if result.masks is None or result.boxes is None:return []
    lab=cv2.cvtColor(frame,cv2.COLOR_BGR2LAB);hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    a,b=lab[:,:,1].astype(np.int16),lab[:,:,2].astype(np.int16)
    neutral=(lab[:,:,0]>=100)&(abs(a-128)<=18)&(abs(b-128)<=22)
    blue=(hsv[:,:,0]>=90)&(hsv[:,:,0]<=145)&(hsv[:,:,1]>=45)
    h,w=frame.shape[:2]; cs=[]
    for poly,cls,score in zip(result.masks.xy,result.boxes.cls.tolist(),result.boxes.conf.tolist()):
        if result.names[int(cls)]!='capacitor_body' or score<conf or len(poly)<3:continue
        pts=np.rint(poly).astype(np.int32);x,y,bw,bh=cv2.boundingRect(pts)
        x0,y0,x1,y1=max(x,0),max(y,0),min(x+bw,w),min(y+bh,h)
        if x1<=x0 or y1<=y0:continue
        mask=np.zeros((y1-y0,x1-x0),np.uint8);cv2.fillPoly(mask,[pts-np.array([x0,y0],np.int32)],1)
        mm=cv2.moments(mask,True);area=mm['m00']
        if area<=0:continue
        cx=mm['m10']/area+x0;cy=mm['m01']/area+y0;r=math.sqrt(area/math.pi)
        if cv2.pointPolygonTest(quad,(cx,cy),False)<0:continue
        inside=mask.astype(bool);white=neutral[y0:y1,x0:x1]&inside
        visible=inside&~blue[y0:y1,x0:x1]
        wr=white.sum()/area;vw=(white&visible).sum()/max(1,visible.sum())
        fill=area/((x1-x0)*(y1-y0));aspect=min(x1-x0,y1-y0)/max(x1-x0,y1-y0)
        geometry=x0>1 and y0>1 and x1<w-1 and y1<h-1 and r>=3
        supported=geometry and wr>=.25 and vw>=.60 and fill>=.60 and aspect>=.55
        cs.append(Evidence(cx,cy,r,float(score),bool(supported),bool(supported),(x0,y0,x1,y1),mask,{}))
    return cs

def overlap_min(a,b):
    ax,ay,ar,ab=a.rect;bx,by,br,bb=b.rect
    x,y,r,z=max(ax,bx),max(ay,by),min(ar,br),min(ab,bb)
    if r<=x or z<=y:return 0.
    am=a.mask[y-ay:z-ay,x-ax:r-ax];bm=b.mask[y-by:z-by,x-bx:r-bx]
    return float(np.count_nonzero(am&bm))/max(1,min(np.count_nonzero(a.mask),np.count_nonzero(b.mask)))

def dedup(cs,strict=False):
    kept=[];removed=[]
    for c in sorted(cs,key=lambda c:-c.confidence):
        dup=None
        for k in kept:
            dist=math.hypot(c.x-k.x,c.y-k.y)
            if dist<.6*min(c.r,k.r):
                dup=k;break
            # Only merge strongly overlapping actual segmentation pixels.
            if strict and dist<1.10*min(c.r,k.r) and overlap_min(c,k)>=.50:
                dup=k;break
        if dup is None:kept.append(c)
        else:removed.append((c,dup))
    return kept,removed
