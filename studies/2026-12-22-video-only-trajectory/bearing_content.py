"""What does the GNSS bearing contain? residual(bearing - gyro heading) = a*(wL/v) - tau*w. a=1: full swing, a=0: none."""
import sys,numpy as np; sys.path.insert(0,'REPO')
from trajlib.io_sensorlogger import load_session
from trajlib.geo import bearing_to_math_angle,wrap_pi,LocalENU
S='WORK/'; rng=np.random.default_rng(0)
for n in ('1937','West','Ober'):
    g=load_session(S+'sens/'+n,['gps'])['gps']
    t=g.seconds_elapsed.to_numpy(float); vg=g.speed.to_numpy(float); b=bearing_to_math_angle(g.bearing.to_numpy(float))
    for which in ('nobrg',):
        d=np.load(f'ab_{which}_{n}.npz'); T,x=d['t'],d['x']; psi=np.unwrap(x[:,3]); w=np.gradient(psi,T)
        m=(t>T[0]+3)&(t<T[-1]-3)&(vg>=2.5)&np.isfinite(b); I=lambda a,dt=0:np.interp(t[m]+dt,T,a)
        r=wrap_pi(b[m]-I(psi)); v=np.maximum(I(x[:,2]),2.); W=I(w)
        q=(abs(W)>.05)&(abs(r)<.6); A=np.c_[1.996*W/v,-W][q]; s=np.linalg.lstsq(A,r[q],rcond=None)[0]
        k=np.where(q)[0]; bl=(t[m][q]//30).astype(int); u=np.unique(bl); bs=[]
        for _ in range(300):
            i=np.concatenate([np.where(bl==z)[0] for z in rng.choice(u,len(u))]); bs.append(np.linalg.lstsq(A[i],r[q][i],rcond=None)[0])
        lo,hi=np.percentile(bs,[2.5,97.5],axis=0)
        print(f'{n:5s}{which} turns n={q.sum()} swing share a={s[0]:.2f} [{lo[0]:.2f},{hi[0]:.2f}]  lag tau={s[1]*1000:.0f} ms [{lo[1]*1000:.0f},{hi[1]*1000:.0f}] | |r|>34deg: {(abs(r)>.6).sum()}')
    print('   largest new-model misses (t, v_gnss, v_filter, w, resid deg):',[(round(float(t[m][i]),1),round(float(vg[m][i]),1),round(float(I(x[:,2])[i]),1),round(float(W[i]),2),round(float(np.degrees(r[i])),0)) for i in np.argsort(-abs(r))[:4]])
