"""Video-only tracks: KLT correspondences at 10 Hz, half-res. No sensor input used here."""
import cv2,sys,csv,numpy as np,pickle
vid,idx,t0,t1,out=sys.argv[1],sys.argv[2],float(sys.argv[3]),float(sys.argv[4]),sys.argv[5]
rows=[r for r in csv.DictReader(open(idx)) if t0<=float(r['t_session_s'])<t1]
f0,f1=int(rows[0]['frame']),int(rows[-1]['frame']); pts={int(r['frame']):float(r['pts_s']) for r in rows}
c=cv2.VideoCapture(vid); c.set(cv2.CAP_PROP_POS_MSEC,max(0,(pts[f0]-1)*1000))
c.set(cv2.CAP_PROP_POS_FRAMES,f0)
W,H=960,540; cv2.setNumThreads(1)
mask=np.zeros((H,W),np.uint8); mask[int(.05*H):int(.80*H)]=255
prev=None;res=[];k=f0
while k<=f1:
    ok=c.grab()
    if not ok:break
    if k==f0: print('first pts',c.get(cv2.CAP_PROP_POS_MSEC)/1e3,'expected',pts[f0],flush=True)
    if (k-f0)%3==0:
        _,im=c.retrieve(); g=cv2.cvtColor(cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
        if k==f0: cv2.imwrite(out+'.jpg',g)
        if prev is not None:
            P=[]
            for y in range(0,H,90):          # even spatial coverage
                for x in range(0,W,160):
                    q=cv2.goodFeaturesToTrack(prev[1][y:y+90,x:x+160],14,.01,6,mask=mask[y:y+90,x:x+160])
                    if q is not None:P.append(q[:,0]+[x,y])
            p=np.concatenate(P).astype(np.float32)[:,None]
            q,s,_=cv2.calcOpticalFlowPyrLK(prev[1],g,p,None,winSize=(21,21),maxLevel=4)
            b,s2,_=cv2.calcOpticalFlowPyrLK(g,prev[1],q,None,winSize=(21,21),maxLevel=4)
            good=(s[:,0]&s2[:,0]).astype(bool)&(np.linalg.norm(b-p,axis=2)[:,0]<.5)
            res.append((prev[0],k,p[good,0],q[good,0]))
        prev=(k,g)
    k+=1
pickle.dump(res,open(out,'wb')); print(out,len(res),'pairs',np.median([len(r[2]) for r in res]),'tracks')
