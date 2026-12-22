"""Road points picked close to the car (frame F'), followed BACKWARDS frame by frame to where they were far away (frame F).
Each gives the true far pixel; compare with where calibration + path put it. Turning stretches only, no lane lines."""
import sys,json,glob,cv2,pickle,numpy as np; S='WORK/'; sys.path[:0]=[S+'tools','REPO']
from fastprobe import probe; from trajlib.frames import FrameSource; from multiprocessing import Pool
name,new=sys.argv[1:3]; c=json.load(open(S+f'tools/render_{name}.json')); hor=c['horizon']; cv2.setNumThreads(1)
R={}
for l in open(glob.glob(S+new)[0]):
    r=json.loads(l); R[r['frame']]=(r['t_session_s'],r['speed_ms'],r['t'],r['x'],r['y'],r['yaw'],r['complete'])
fr=np.array(sorted(R)); w=np.array([np.degrees((R[f][5][31]-R[f][5][29])/.2) if len(R[f][5])>31 else 0 for f in fr]); v=np.array([R[f][1] for f in fr])
ends=[]
for i in range(60,len(fr)):
    if abs(np.median(w[i-25:i+1]))>7 and 3<v[i]<12 and (not ends or fr[i]-ends[-1]>=20): ends.append(int(fr[i]))
ends=ends[:: max(1,len(ends)//160)]; print(name,'turning end frames',len(ends),flush=True)
def work(part):
    src=FrameSource(probe(c['video'])); out=[]
    for f2 in part:
        need=int(np.clip(9.0/max(R[f2][1],1)*30,20,75)); fs=list(range(f2-need,f2+1)); src.seek(fs[0]); im=[cv2.cvtColor(src.read(),cv2.COLOR_BGR2GRAY) for _ in fs][::-1]     # im[0]=near frame
        mask=np.zeros_like(im[0]); cv2.fillPoly(mask,[np.array([[560,int(hor)+110],[1360,int(hor)+110],[1750,765],[170,765]])],255)
        e=cv2.createCLAHE(3.,(8,8)); im=[e.apply(x) for x in im]
        p0=cv2.goodFeaturesToTrack(im[0],60,.02,12,mask=mask)
        if p0 is None: continue
        p=p0.copy(); ok=np.ones(len(p),bool); hist={0:(p[:,0].copy(),ok.copy())}
        for k in range(1,len(im)):
            q,s,_=cv2.calcOpticalFlowPyrLK(im[k-1],im[k],p,None,winSize=(25,25),maxLevel=3); b,s2,_=cv2.calcOpticalFlowPyrLK(im[k],im[k-1],q,None,winSize=(25,25),maxLevel=3)
            ok&=(s[:,0]>0)&(s2[:,0]>0)&(np.linalg.norm(b-p,axis=2)[:,0]<.4); p=q; hist[k]=(p[:,0].copy(),ok.copy())
        for k in (need//2,(3*need)//4,need):                  # whole chain back to front: does it return to its start?
            q,o=hist[k]; z=q[:,None].copy()
            for j in range(k,0,-1): z,_,_=cv2.calcOpticalFlowPyrLK(im[j],im[j-1],z,None,winSize=(25,25),maxLevel=3)
            g=o&(np.linalg.norm(z[:,0]-p0[:,0],axis=1)<1.0)
            for a,bb in zip(p0[g,0],q[g]): out.append((f2,f2-k,*a,*bb))
    return out
if __name__=='__main__':
    with Pool(4) as P: O=sum(P.map(work,[ends[i::4] for i in range(4)]),[])
    np.save(S+f'yt/chain_{name}.npy',np.array(O)); print('chains',len(O),'from',len({o[0] for o in O}),'end frames')
