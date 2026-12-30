import cv2,numpy as np
c=cv2.VideoCapture('uploads/07525fe030e14800af23c94ba22f5173.mp4');c.set(1,186);im=c.read()[1]
hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV);lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB)
H,S=hsv[...,0],hsv[...,1]
blue=(H>=90)&(H<=145)&(S>=45)
ys,xs=np.where(blue)
h=np.histogram(S[blue],bins=range(40,261,10))
for n,e in zip(*h):print(e,n)
L=lab[...,0];B=lab[...,2].astype(int)-128
for lo,hi in ((45,80),(80,110),(110,150),(150,256)):
    m=blue&(S>=lo)&(S<hi);print(f'S {lo}-{hi}: n={m.sum()} L med={np.median(L[m]):.0f} b med={np.median(B[m]):.0f}')
