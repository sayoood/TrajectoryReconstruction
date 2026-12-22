"""Two focal estimates per drive: (E) epipolar minimum, video only; (Y) f at which the video's yaw rate equals the sensors'."""
import sys,pickle,csv,numpy as np
S='WORK/'; sys.path.insert(0,S+'tools')
from vo_rot_n import *
name,tdir,segs,npz,idx=sys.argv[1:6]
t_of={int(r['frame']):float(r['t_session_s']) for r in csv.DictReader(open(S+idx))}
d=np.load(S+npz); psi=np.unwrap(d['x'][:,3]); P=lambda t:np.interp(t,d['t'],psi)
T=[(s,)+tuple(r) for s in segs for r in pickle.load(open(S+f'{tdir}/tr_{s}.pkl','rb')) if r[0] in t_of and r[1] in t_of]
w=np.array([np.degrees(P(t_of[r[2]])-P(t_of[r[1]]))/(t_of[r[2]]-t_of[r[1]]) for r in T]); rng=np.random.default_rng(0)
q=np.where(abs(w)>7)[0]; q=q[np.array([ (T[i][3][:,1]<372).sum()>40 for i in q])]
if len(q)>500: q=q[np.linspace(0,len(q)-1,500).astype(int)]
F=[340,370,400,430,465]; C=[];Y=[];K=[]
with Pool(4) as Po:
    for f in F:
        R=np.array(Po.map(one,[(T[i][3],T[i][4],f) for i in q],chunksize=8)); C.append(R[:,7]); K.append(R[:,6])
        Y.append(np.degrees(R[:,1])/np.array([t_of[T[i][2]]-t_of[T[i][1]] for i in q])/w[q])
C,Y,K=map(np.array,(C,Y,K)); good=K[2]>.6; C,Y,q=C[:,good],Y[:,good],q[good]
def fe(c): i=min(max(c.argmin(),1),len(F)-2); p=np.polyfit(F[i-1:i+2],c[i-1:i+2],2); return -p[1]/p[0] if p[0]>0 else np.nan      # full-res
def fy(y): m=np.median(y,axis=1); return 2*np.interp(-1,-m,F)
bl=np.array([f'{T[i][0]}{T[i][1]//300}' for i in q]); u=np.unique(bl); ix=[np.where(bl==b)[0] for b in u]
B=[(fe(C[:,k].mean(1)),fy(Y[:,k])) for k in (np.concatenate([ix[j] for j in rng.integers(len(u),size=len(u))]) for _ in range(300))]; B=np.array(B)
print(f'{name:9s} pairs {len(q)} blocks {len(u)} | epipolar f {fe(C.mean(1)):.0f} [{np.nanpercentile(B[:,0],5):.0f}, {np.nanpercentile(B[:,0],95):.0f}] | yaw-rate f {fy(Y):.0f} [{np.percentile(B[:,1],5):.0f}, {np.percentile(B[:,1],95):.0f}]')
