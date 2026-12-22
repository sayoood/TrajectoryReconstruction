"""Focal with the direction of travel FIXED (epipole from straight driving + lever arm in turns): only the camera rotation is free per pair. k1 = radial term r_u=r_d(1+k1 (r/700px)^2)."""
import cv2,sys,pickle,csv,numpy as np; from scipy.optimize import least_squares; from multiprocessing import Pool
cv2.setNumThreads(1); S='WORK/'
t_of={int(r['frame']):float(r['t_session_s']) for r in csv.DictReader(open(S+'yt/idx_1000N.csv'))}; d=np.load(S+'yt/tr_1000N.npz'); T_,X_=d['t'],d['x']; psi=np.unwrap(X_[:,3]); I=lambda t,c:np.interp(t,T_,c)
def nrm(p,f,k):
    q=(2*p-[960,540])/700.; r2=(q**2).sum(1,keepdims=True); return np.c_[q*(1+k*r2)*700/f,np.ones(len(p))]
def one(x):
    a,b,f,k,w,v,dt,slip=x; A,B=nrm(a,f,k),nrm(b,f,k); e=nrm(np.array([[836.6/2,540.6/2]]),f,k)[0]
    beta=np.arctan2(1.75*w,v)-slip*w*v      # velocity direction at the camera relative to the car axis, left +
    u=np.array([e[0]-beta*(1+e[0]**2),e[1],1.]); u/=np.linalg.norm(u)
    def fun(r):
        R,_=cv2.Rodrigues(r); c=u+np.array([-1,0,e[0]])*0; t=-R@c; E=np.array([[0,-t[2],t[1]],[t[2],0,-t[0]],[-t[1],t[0],0]])@R; Ea=A@E.T;Eb=B@E
        return (B*Ea).sum(1)/np.sqrt(Ea[:,0]**2+Ea[:,1]**2+Eb[:,0]**2+Eb[:,1]**2+1e-18)
    o=least_squares(fun,[0,w*dt,0],loss='cauchy',f_scale=.6/f,x_scale=.01,max_nfev=30); return np.r_[o.cost*f*f/len(A),o.x]
def load(segs,th,n):
    Q=[]
    for s in segs:
        for f0,f1,a,b in pickle.load(open(S+f'yt/n1000/tr_{s}.pkl','rb')):
            if f0 not in t_of or f1 not in t_of: continue
            t0,t1=t_of[f0],t_of[f1]; w=(I(t1,psi)-I(t0,psi))/(t1-t0); m=(a[:,1]<372)&(b[:,1]<372)
            if abs(np.degrees(w))>th and m.sum()>50: Q.append((s,f0,a[m],b[m],w,float(I(t0,X_[:,2])),t1-t0))
    return [Q[i] for i in np.linspace(0,len(Q)-1,min(n,len(Q))).astype(int)]
if __name__=='__main__':
    G=[('pilot 150-210',load('pq',2.5,160)),('turns',load('abcd',7,160))]
    with Pool(4) as Po:
        for nm,Q in G:
            w=np.array([q[4]*q[6] for q in Q]); print(nm,'pairs',len(Q),'speed %.0f km/h'%(3.6*np.median([q[5] for q in Q])))
            for slip in (0.,.003):
              for k in (-.05,0.,.05):
                C=[];Y=[];F=(640,700,760,820,880)
                for f in F:
                    R=np.array(Po.map(one,[(q[2],q[3],f,k,q[4],q[5],q[6],slip) for q in Q],chunksize=8)); C.append(R[:,0].mean()); Y.append((R[:,2]*w).sum()/(w*w).sum())
                p=np.polyfit(F,C,2); print('  slip %.3f k1 %+.2f cost'%(slip,k),np.round(C,4),'epipolar f %.0f'%(-p[1]/2/p[0] if p[0]>0 else np.nan),'| yaw gain',np.round(Y,3),'yaw f %.0f'%np.interp(-1,-np.array(Y),F),flush=True)
