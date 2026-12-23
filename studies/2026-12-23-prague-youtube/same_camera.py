"""Is the camera in the same place in all clips? Car interior against the first clip."""
import cv2,numpy as np
R=cv2.createCLAHE(3,(8,8)).apply(cv2.imread('w/med_chicane.png',0)); m=np.zeros((480,960),np.uint8)
cv2.fillPoly(m,[np.array([[0,30],[170,130],[300,215],[690,215],[930,40],[959,60],[959,200],[720,240],[600,290],[540,330],[380,330],[390,225],[330,225],[60,230],[0,200]],np.int32)],255); m[225:340,395:565]=0   # pillars, dash edge, mirrors; not the screen
c=cv2.createCLAHE(3,(8,8)); 
for n in ('castle','firetrucks','archway'):
    I=c.apply(cv2.imread(f'w/med_{n}.png',0)); P=cv2.goodFeaturesToTrack(R,500,.01,5,mask=m); q,s,_=cv2.calcOpticalFlowPyrLK(R,I,P,None,winSize=(31,31),maxLevel=3); b,s2,_=cv2.calcOpticalFlowPyrLK(I,R,q,None,winSize=(31,31),maxLevel=3); g=(s[:,0]&s2[:,0]).astype(bool)&(np.linalg.norm(b-P,axis=2)[:,0]<.3); A,inl=cv2.estimateAffinePartial2D(P[g],q[g],ransacReprojThreshold=.7)
    d=(q[g]-P[g])[:,0][inl[:,0]>0]; print(n,'inliers',int(inl.sum()),'of',int(g.sum()),'shift at centre',np.round(A@[480,200,1]-[480,200],2),'scale %.4f rot %.2f deg'%(np.hypot(A[0,0],A[1,0]),np.degrees(np.arctan2(A[1,0],A[0,0]))),'median shift',np.round(np.median(d,axis=0),2))
