"""Camera rotation and direction of travel for one image pair (Sampson error, robust). k1: radial term."""
import cv2,numpy as np
from scipy.optimize import least_squares
cv2.setNumThreads(1); cx,cy=480.,240.
def E_(p):
    R,_=cv2.Rodrigues(p[:3]); t=np.array([p[3],p[4],1.]); t/=np.linalg.norm(t)
    return np.array([[0,-t[2],t[1]],[t[2],0,-t[0]],[-t[1],t[0],0]])@R
def samp(p,a,b):
    E=E_(p); Ea=a@E.T; Eb=b@E; return (b*Ea).sum(1)/np.sqrt(Ea[:,0]**2+Ea[:,1]**2+Eb[:,0]**2+Eb[:,1]**2+1e-18)
def nrm(p,f,k):
    q=(p-[cx,cy])/400.; r2=(q**2).sum(1,keepdims=True); return np.c_[q*(1+k*r2)*400./f,np.ones(len(p))]
def one(x):
    a,b,f,k=x; a=nrm(a,f,k); b=nrm(b,f,k); best=None
    far=a[:,1]*f<-60
    r0=np.array([0,np.median((b-a)[:,0]),0.])
    for s in (np.r_[r0,0,-.1],np.r_[r0*.3,0,0],np.zeros(5)):
        q=least_squares(samp,s,args=(a,b),loss='cauchy',f_scale=.3/f,x_scale=[.01,.01,.01,.1,.1],max_nfev=40)
        if best is None or q.cost<best.cost:best=q
    r=np.abs(samp(best.x,a,b))*f
    return np.r_[best.x,np.median(np.linalg.norm(b-a,axis=1))*f,np.mean(r<.5),best.cost*f*f/len(a)]
