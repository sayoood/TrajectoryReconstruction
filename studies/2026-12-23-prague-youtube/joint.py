"""Shared: load a clip, and rotation with the direction of travel held fixed. Run directly: direction of travel on straight road."""
import pickle,numpy as np,cv2,sys
from epipolar import nrm,one as free
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d as gf
from multiprocessing import Pool
cv2.setNumThreads(1); L=1.1; NM=('chicane','castle','archway','firetrucks')
def hidden(G):
    """Frames where the G dot is behind the digits (strong acceleration) and the reading jumps."""
    bad=np.zeros(len(G),bool); j=np.where(np.abs(np.diff(G[:,1:3],axis=0)).max(1)>.03)[0]
    for g in (np.split(j,np.where(np.diff(j)>60)[0]+1) if len(j) else []): bad[max(g.min()-5,0):g.max()+7]=True
    return bad
def load(n):
    T3,T12=pickle.load(open(f'w/tr_{n}.pkl','rb')); G=np.load(f'w/ga_{n}.npy'); b=hidden(G); fr=np.arange(len(G)); G[:,1:3]=np.c_[np.interp(fr,fr[~b],G[~b,1]),np.interp(fr,fr[~b],G[~b,2])]; return T3,T12,gf(np.maximum(G[:,0],0)/3.6,5),gf(G[:,1],3)*9.81,gf(G[:,2],3)*9.81
def fixed(a):
    p,q,f,k1,V,dt,ex,ey=a; A=nrm(p,f,k1);B=nrm(q,f,k1); e=nrm(np.array([[ex,ey]]),f,k1)[0]; fwd=np.array([e[0],e[1],1.]); fwd/=np.linalg.norm(fwd); ax=np.cross([0,0,1.],fwd); s=np.linalg.norm(ax); Rv,_=cv2.Rodrigues(ax/s*np.arcsin(s))
    def fun(r):
        T=dt*V; psi=r[1]; C=np.array([T*np.cos(psi/2)+L*(np.cos(psi)-1),T*np.sin(psi/2)+L*np.sin(psi)]); R,_=cv2.Rodrigues(r); t=-R@(Rv@np.array([-C[1],0,C[0]])); t/=np.linalg.norm(t)+1e-9
        E=np.array([[0,-t[2],t[1]],[t[2],0,-t[0]],[-t[1],t[0],0]])@R; Ea=A@E.T;Eb=B@E; return (B*Ea).sum(1)/np.sqrt(Ea[:,0]**2+Ea[:,1]**2+Eb[:,0]**2+Eb[:,1]**2+1e-18)
    r0=np.array([0,np.median((B-A)[:,0]),0.]); best=None
    for s0 in (r0,r0*.4,np.zeros(3)):
        o=least_squares(fun,s0,loss='cauchy',f_scale=.5/f,x_scale=.01,max_nfev=30)
        if best is None or o.cost<best.cost: best=o
    return np.r_[best.cost*f*f/len(A),best.x]
if __name__=='__main__':
    D={n:load(n) for n in NM}
    with Pool(4) as P:
        for n in ('castle','firetrucks'):
            T3,_,v,gx,_=D[n]; q=[t for t in T3 if len(t[2])>80 and v[t[0]]>7 and abs(gx[t[0]]/v[t[0]])<.012][::3]; R=np.array(P.map(free,[(t[2],t[3],350.,0.) for t in q],chunksize=6)); ok=(R[:,6]>.6)&(abs(R[:,3])<.3); c,r=480+350*R[ok,3],240+350*R[ok,4]; b=np.array([t[0]//90 for t in q])[ok]; M=np.array([[np.median(c[b==u]),np.median(r[b==u])] for u in np.unique(b)])
            print(n,'straight pairs',ok.sum(),'epipole col %.1f row %.1f'%(np.median(c),np.median(r)),'block sd',np.round(M.std(0),1),'n blocks',len(M),flush=True)
