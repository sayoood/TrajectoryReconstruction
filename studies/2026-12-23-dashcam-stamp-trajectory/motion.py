"""Rotation and forward distance (in camera heights) for every 0.1 s, from the picture alone. usage: motion.py CLIP [f]"""
import sys,pickle,cv2,numpy as np; from multiprocessing import Pool; from scipy.optimize import least_squares; from cfg import C
cv2.setNumThreads(1); n=sys.argv[1]; c=C[n]; f=float(sys.argv[2]) if len(sys.argv)>2 else c['f']; k1=c.get('k1',0.); cc=np.array([480.,270.])
def nrm(p): q=(p-cc)/f; return np.c_[q*(1+k1*(q**2).sum(1,keepdims=True)),np.ones(len(p))]
def samp(p,a,b):
    R,_=cv2.Rodrigues(p[:3]); t=np.array([p[3],p[4],1.]); t/=np.linalg.norm(t); E=np.array([[0,-t[2],t[1]],[t[2],0,-t[0]],[-t[1],t[0],0]])@R; Ea=a@E.T;Eb=b@E; return (b*Ea).sum(1)/np.sqrt(Ea[:,0]**2+Ea[:,1]**2+Eb[:,0]**2+Eb[:,1]**2+1e-18)
def free(x):
    p,q=x
    if len(p)<25: return np.full(8,np.nan)
    a,b=nrm(p),nrm(q); best=None; r0=np.r_[0,np.median((b-a)[:,0]),0,0,0]
    for s in (r0,np.zeros(5)):
        o=least_squares(samp,s,args=(a,b),loss='cauchy',f_scale=.3/f,x_scale=[.01,.01,.01,.1,.1],max_nfev=30)
        if best is None or o.cost<best.cost: best=o
    r=abs(samp(best.x,a,b))*f; return np.r_[best.x,np.median(np.linalg.norm(b-a,axis=1))*f,np.mean(r<.5),best.cost*f*f/len(a)]
def fixed(x):                                                              # direction of travel held: straight ahead at the rear axle, camera L m in front of it
    p,q,F,V,dt=x
    if len(p)<15: return np.full(5,np.nan)
    A,B=nrm(p),nrm(q); fw=np.array([F[0],F[1],1.]); fw/=np.linalg.norm(fw); ax=np.cross([0,0,1.],fw); s=np.linalg.norm(ax); Rv,_=cv2.Rodrigues(ax/s*np.arcsin(s)); L=c['L']; T=max(dt*V,.03)
    def fun(r):
        psi=r[1]; u=np.array([T*np.cos(psi/2)+L*(np.cos(psi)-1),T*np.sin(psi/2)+L*np.sin(psi)]); R,_=cv2.Rodrigues(r); t=-R@(Rv@np.array([-u[1],0,u[0]])); t/=np.linalg.norm(t)+1e-9
        E=np.array([[0,-t[2],t[1]],[t[2],0,-t[0]],[-t[1],t[0],0]])@R; Ea=A@E.T;Eb=B@E; return (B*Ea).sum(1)/np.sqrt(Ea[:,0]**2+Ea[:,1]**2+Eb[:,0]**2+Eb[:,1]**2+1e-18)
    m=np.median((B-A)[:,0]); best=None
    for s0 in (m,m*.4,0.):
        o=least_squares(fun,np.array([0,s0,0.]),loss='cauchy',f_scale=.5/f,x_scale=.01,max_nfev=25)
        if best is None or o.cost<best.cost: best=o
    return np.r_[best.x,np.mean(abs(fun(best.x))*f<.7),best.cost*f*f/len(A)]
if __name__=='__main__':
    P=pickle.load(open(f'w/prep_{n}.pkl','rb')); T=P['T']; K,fps=P['K'],P['fps']; dt=K/fps
    from scipy.ndimage import median_filter as mf
    with Pool(4) as p:
        r=np.array(p.map(free,[(t[2],t[3]) for t in T],chunksize=20)); ok=(r[:,6]>.6)&(abs(r[:,3])<.3)&(r[:,5]>1.)&(abs(r[:,1])<.004); F=np.median(r[ok,3:5],0)
        from fuse import events
        te,ve,xe,ye,_=events(n); t0=np.array([t[0] for t in T]); tm=(t0+K/2)/fps; o=np.isfinite(ve)
        if o.sum()<20: o=np.isfinite(xe); ve=np.full(len(te),np.nan); q=np.where(o)[0]; ve[q[1:-1]]=np.hypot(xe[q[2:]]-xe[q[:-2]],ye[q[2:]]-ye[q[:-2]])/(te[q[2:]]-te[q[:-2]]); o=np.isfinite(ve)
        V=np.interp(tm+.5,te[o],ve[o]); r2=np.array(p.map(fixed,[(t[2],t[3],F,v,dt) for t,v in zip(T,V)],chunksize=20))
        rf=r.copy(); r=r.copy(); r[:,:3]=r2[:,:3]; r[:,6]=r2[:,3]
    np.savez(f'w/mot_{n}.npz',k=t0+K/2,r=r,rfree=rf,F=F,dt=dt,f=f); print(n,'f %.0f'%f,'pairs',len(T),'direction of travel',np.round(F,4),'(px %.1f %.1f)'%tuple(cc+f*F),'good pairs %.2f'%np.mean(r[:,6]>.6))
