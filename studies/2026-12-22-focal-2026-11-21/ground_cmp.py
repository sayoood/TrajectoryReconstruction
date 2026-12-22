"""Focal length from road-surface motion, given the ego motion. Oberer Brand, daylight, tracks tr_*.pkl (half-res).
Ground point in frame 1 -> vehicle motion -> frame 2; robust fit of f, h, horizon row, yaw."""
import sys,pickle,glob,csv,numpy as np
from scipy.optimize import least_squares
S='WORK/'
npz=sys.argv[1]; lever=float(sys.argv[2])     # extra shift applied to the path (reproduces the old export)
d=np.load(S+npz); T,X=d['t'],d['x']; psi=np.unwrap(X[:,3])
I=lambda c,t:np.interp(t,T,c)
t_of={int(r['frame']):float(r['t_session_s']) for r in csv.DictReader(open(S+'up2/Oberer_Brand-2026-11-21_15-00-49/frame_index.csv'))}
LC=1.996
def motion(t1,t2):
    p1,p2=I(psi,t1),I(psi,t2); e1,n1=I(X[:,0],t1)-lever*np.cos(p1),I(X[:,1],t1)-lever*np.sin(p1); e2,n2=I(X[:,0],t2)-lever*np.cos(p2),I(X[:,1],t2)-lever*np.sin(p2)
    c,s=np.cos(p1),np.sin(p1); return c*(e2-e1)+s*(n2-n1),-s*(e2-e1)+c*(n2-n1),p2-p1
D=[]
for s in 'abcd':
    R=pickle.load(open(S+f'yt/tr_{s}.pkl','rb'))
    for k,(f0,f1,a,b) in enumerate(R):
        if f0 not in t_of or f1 not in t_of: continue
        dx,dy,dp=motion(t_of[f0],t_of[f1]); v=np.hypot(dx,dy)/(t_of[f1]-t_of[f0])
        if v<2 or v>16: continue
        a2,b2=a*2.,b*2.; m=(a2[:,1]>500)&(a2[:,1]<770)&(b2[:,1]<784)&(np.abs(a2[:,0]-960)<900)
        if m.sum()<5: continue
        D.append((s,k,np.degrees(dp)/(t_of[f1]-t_of[f0]),v,a2[m],b2[m],dx,dy,dp))
turn=[x for x in D if abs(x[2])>4]; print('pairs',len(D),'turning >4 deg/s',len(turn),'points',sum(len(x[4]) for x in turn))
A=np.concatenate([x[4] for x in turn]); B=np.concatenate([x[5] for x in turn]); M=np.concatenate([np.tile([x[6],x[7],x[8]],(len(x[4]),1)) for x in turn]); G=np.concatenate([np.full(len(x[4]),'abcd'.index(x[0])*100+x[1]//300) for x in turn]); 
def pred(p,A,M):
    f,h,vh,yaw=p; c,s=np.cos(yaw),np.sin(yaw)
    Xc=f*h/np.maximum(A[:,1]-vh,5.); Yc=-(A[:,0]-960)/f*Xc                 # camera-frame ground (flat, small pitch)
    x=c*Xc-s*Yc+LC; y=s*Xc+c*Yc
    x,y=x-M[:,0],y-M[:,1]; cp,sp=np.cos(M[:,2]),np.sin(M[:,2]); x,y=cp*x+sp*y-LC,-sp*x+cp*y
    X2=c*x+s*y; Y2=-s*x+c*y; X2=np.maximum(X2,.5)
    return np.c_[960-f*Y2/X2,vh+f*h/X2]
def fit(ix,fix_h=None,loss_px=1.0):
    a,b,m=A[ix],B[ix],M[ix]
    def res(q):
        p=(q[0]*1000,fix_h if fix_h else q[1],q[2]*100,q[3]/10); r=(pred(p,a,m)-b); return r.ravel()
    best=None
    for f0 in (1.2,1.45):
        r=least_squares(res,[f0,1.25,4.38,-.15],loss='cauchy',f_scale=loss_px,max_nfev=60,bounds=([.8,.8,3.9,-.6],[2.2,1.9,4.9,.4]))
        if best is None or r.cost<best.cost: best=r
    q=best.x; rr=np.linalg.norm(res(q).reshape(-1,2),axis=1); return q[0]*1000,(fix_h or q[1]),q[2]*100,np.degrees(q[3]/10),np.mean(rr<2),np.median(rr[rr<2])

from scipy.optimize import minimize_scalar
offc=-21.94                                   # lane vanishing point column - 960, measured in pixels
def P(f,h,vh=438.0): return (f,h,vh,np.arctan(offc/f))
def score(p,ix):
    r=pred(p,A[ix],M[ix])-B[ix]; n=np.linalg.norm(r,axis=1); return np.sum(np.log1p((r/1.0)**2))/len(ix),np.mean(n<1.5),np.mean(n<3)
al=np.arange(len(A)); right=np.where(M[:,2]<0)[0]; left=np.where(M[:,2]>0)[0]
for nm,p in (('f 1430 h 1.25',P(1430,1.25)),('f 1280 h 1.25',P(1280,1.25)),('f 1280 h 1.32',P(1280,1.32)),('f 1314 h 1.25',P(1314,1.25))):
    c,a,b=score(p,al); print(f'{nm}: robust cost {c:.4f}  within 1.5 px {100*a:.1f}%  3 px {100*b:.1f}%')
for f in (1280,1430):
    hh=[minimize_scalar(lambda h:score(P(f,h),ix)[0],bounds=(.9,1.8),method='bounded').x for ix in [al]+[np.where(G//100==s)[0] for s in range(4)]]
    print('f',f,'best height all %.3f, sections'%hh[0],np.round(hh[1:],3))
u=np.unique(G); idx=[np.where(G==g)[0] for g in u]; rng=np.random.default_rng(0)
bs=[minimize_scalar(lambda h:score(P(1280,h),k)[0],bounds=(.9,1.8),method='bounded').x for k in (np.concatenate([idx[i] for i in rng.integers(len(u),size=len(u))]) for _ in range(30))]; print('height at f 1280: %.3f-%.3f (5-95%%)'%tuple(np.percentile(bs,[5,95])))
fg=np.arange(1150,1560,30); best=fg[np.argmin([min(score(P(f,h),al)[0] for h in (1.2,1.25,1.3,1.35)) for f in fg])]; print('grid optimum f with yaw/horizon from the lane lines:',best)

