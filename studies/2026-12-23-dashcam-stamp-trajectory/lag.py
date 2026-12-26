"""How late is the stamp? Slide the stamped speed over the road-matching curves; the best height and delay win. usage: lag.py CLIP v|p"""
import sys,numpy as np; from fuse import events; from scipy.ndimage import gaussian_filter1d as gf
GR=np.arange(0,34,.1)
def series(n,use):
    te,ve,xe,ye,_=events(n)
    if 'v' in use and np.isfinite(ve).sum()>20: o=np.isfinite(ve); return te[o],ve[o]
    q=np.where(np.isfinite(xe))[0]; i,j=q[:-1],q[1:]; d=te[j]-te[i]; o=(d<3.5)&(d>.3); return ((te[i]+te[j])/2)[o],np.hypot(xe[j]-xe[i],ye[j]-ye[i])[o]/d[o]
def lag(n,use='v',h0=(.8,3.2),boot=60):
    te,ve=series(n,use); D=np.load(f'w/spd_{n}.npz'); Z=D['Z'].astype(float); import pickle; t=D['k']/pickle.load(open(f'w/prep_{n}.pkl','rb'))['fps']; Z=Z-np.median(Z,0); Z[:,:15]=0; N=len(t); L=np.arange(-1,3.01,.1); Hs=np.exp(np.arange(np.log(h0[0]),np.log(h0[1]),.01)); S=np.zeros((len(L),len(Hs),N),np.float32)
    for a,l in enumerate(L):
        v=np.interp(t+l,te,ve); 
        if 'v' not in use: v=gf(v,8)
        for b,h in enumerate(Hs): s=v/h; j=np.clip((s/.1).astype(int),0,len(GR)-2); f=s/.1-j; S[a,b]=np.where((s>1.6)&(s<33),Z[np.arange(N),j]*(1-f)+Z[np.arange(N),j+1]*f,0)
    def best(w): M=S@w; a,b=np.unravel_index(M.argmax(),M.shape); return L[a],Hs[b],M.max()/w.sum()
    r=best(np.ones(N,np.float32)); rng=np.random.default_rng(0); B=N//50; bs=[]
    for _ in range(boot): c=np.bincount(rng.integers(0,B+1,B+1),minlength=B+1).astype(np.float32); bs.append(best(np.repeat(c,50)[:N])[:2])
    bs=np.array(bs); return r,np.percentile(bs,[5,95],axis=0)
if __name__=='__main__':
    for u in sys.argv[2:]:
        r,b=lag(sys.argv[1],u); print(sys.argv[1],u,'stamp delay %.1f s [%.1f, %.1f]  camera height %.3f [%.3f, %.3f]  match %.3f'%(r[0],*b[:,0],r[1],*b[:,1],r[2]))
