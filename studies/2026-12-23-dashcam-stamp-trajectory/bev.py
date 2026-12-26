"""Road speed from bird's-eye strips: gradients ALONG the road only, so edges parallel to the road do not vote."""
import numpy as np,cv2,sys,pickle; from multiprocessing import Pool; from cfg import C
cv2.setNumThreads(1); cc=np.array([480.,270.])
def setup(n,f,F,hor=0.):
    c=C[n]; Y0,Y1,X0,X1=c['road']; fw=np.array([F[0],F[1]+hor/f,1.]); fw/=np.linalg.norm(fw); d=np.array([0,1.,0]); d-=d@fw*fw; d/=np.linalg.norm(d); r=np.cross(d,fw)
    hz=cc[1]+f*fw[1]/fw[2]; zf,zn=f/(Y0+4-hz),f/(Y1-4-hz); dz=.02; z=np.arange(zn,zf,dz); x=np.arange(-1.3,1.3,.03); Z,X=np.meshgrid(z,x,indexing='ij'); return dict(Y0=Y0,X0=X0,H=Y1-Y0,W=X1-X0,P=(Z[...,None]*fw+X[...,None]*r+d),dz=dz,fw=fw,f=f,z=z)
def strip(g,S,R=None):
    P=S['P']@(R.T if R is not None else np.eye(3)); u=(P[...,0]/P[...,2]*S['f']+cc[0]-S['X0']).astype(np.float32); v=(P[...,1]/P[...,2]*S['f']+cc[1]-S['Y0']).astype(np.float32); b=cv2.remap(g.astype(np.float32),u,v,1,borderValue=np.nan); return b
def feat(b):
    ok=np.isfinite(b); b=np.where(ok,b,0); w=cv2.GaussianBlur(ok.astype(np.float32),(1,25),0,sigmaY=5)+1e-3; lo=cv2.GaussianBlur(b,(1,25),0,sigmaY=5)/w; h=np.where(ok,b-lo,0); h=cv2.GaussianBlur(h,(3,3),.8); s=np.sqrt((h*h).sum()/max(ok.sum(),1))+1e-6; return np.clip(h/s,-3,3)*ok,ok
def curve(a):
    i,j,rv,n,S,smax=a; G=np.load(f'w/road_{n}.npy',mmap_mode='r'); R,_=cv2.Rodrigues(np.asarray(rv,float)); A,oa=feat(strip(G[i],S)); B,ob=feat(strip(G[j],S,R)); N=len(S['z']); K=int(smax/S['dz']); out=np.zeros(K+1)
    for k in range(K+1):                                                     # point at depth z moves to z-s
        p,q,o=A[k:],B[:N-k],oa[k:]&ob[:N-k]; m=o.sum(); out[k]=(p*q*o).sum()/np.sqrt((p*p*o).sum()*(q*q*o).sum()+1e-9) if m>.15*o.size and m>400 else np.nan
    return out
