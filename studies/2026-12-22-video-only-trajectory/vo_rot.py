"""Per-pair camera rotation from video tracks (Sampson error, robust), for a given focal."""
import cv2,sys,pickle,numpy as np
from scipy.optimize import least_squares
from multiprocessing import Pool
cv2.setNumThreads(1); cx,cy=480.,270.
def E_(p):
    R,_=cv2.Rodrigues(p[:3]); t=np.array([p[3],p[4],1.]); t/=np.linalg.norm(t)
    return np.array([[0,-t[2],t[1]],[t[2],0,-t[0]],[-t[1],t[0],0]])@R
def samp(p,a,b):
    E=E_(p); Ea=a@E.T; Eb=b@E; return (b*Ea).sum(1)/np.sqrt(Ea[:,0]**2+Ea[:,1]**2+Eb[:,0]**2+Eb[:,1]**2+1e-18)
def one(x):
    a,b,f=x; m=(a[:,1]<392); a,b=a[m],b[m]; a=np.c_[(a-[cx,cy])/f,np.ones(len(a))]; b=np.c_[(b-[cx,cy])/f,np.ones(len(b))]
    best=None
    r0=np.array([-np.median((b-a)[a[:,1]<0.0,1]) if (a[:,1]<0).sum()>5 else 0.,np.median((b-a)[:,0]),0.])
    for s in (np.r_[r0,0,0],np.zeros(5)):
        q=least_squares(samp,s,args=(a,b),loss='cauchy',f_scale=.3/f,x_scale=[.01,.01,.01,.1,.1],max_nfev=40)
        if best is None or q.cost<best.cost:best=q
    r=np.abs(samp(best.x,a,b))*f
    return np.r_[best.x,np.median(np.linalg.norm(b-a,axis=1))*f,np.mean(r<.5),best.cost*f*f/len(a)]
if __name__=='__main__':
    f=float(sys.argv[1]); out=sys.argv[2]; step=int(sys.argv[3]) if len(sys.argv)>3 else 1
    T=[(s,)+r for s in 'abcd' for r in pickle.load(open(f'tr_{s}.pkl','rb'))][::step]
    with Pool(4) as P: R=np.array(P.map(one,[(r[3],r[4],f) for r in T],chunksize=40))
    np.savez(out,seg=[r[0] for r in T],f0=[r[1] for r in T],f1=[r[2] for r in T],r=R); print(f,len(R),R[:,6].mean())
