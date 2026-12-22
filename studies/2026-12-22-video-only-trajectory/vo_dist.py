"""f and k1 (undistort r_u = r_d(1+k1 r_d^2)) from video only, then yaw ratio against sensors."""
import sys,pickle,numpy as np; sys.path.insert(0,'.')
import vo_rot as V; from multiprocessing import Pool
def und(p,f,k):
    q=(p-[480,270])/715.; r2=(q**2).sum(1,keepdims=True); return q*(1+k*r2)*715.+[480,270]
def job(x):
    a,b,f,k,xm=x; m=(a[:,1]<392)&(abs(a[:,0]-480)<xm*715); a,b=a[m],b[m]
    if len(a)<40: return np.full(8,np.nan)
    return V.one((und(a,f,k),und(b,f,k),f))
if __name__=='__main__':
    d=np.load('rot_715.npz'); T=[r for s in 'abcd' for r in pickle.load(open(f'tr_{s}.pkl','rb'))]; G=np.load('gt.npy')
    w=np.degrees(d['r'][:,1])/.1; q=np.where((abs(w)>7)&(d['r'][:,6]>.6))[0][::2]
    gt=np.degrees(np.interp((d['f0'][q]+d['f1'][q])/2,G[:,0],G[:,3]))
    with Pool(4) as P:
        for xm in (1.,.3):
            for k in ((-.1,-.05,0,.05,.1) if xm==1 else (0,)):
                L=[]
                for f in (600,640,680,715,760):
                    R=np.array(P.map(job,[(T[i][2],T[i][3],f,k,xm) for i in q],chunksize=8)); o=np.isfinite(R[:,0])
                    L.append('%d: %.5f/%.3f'%(2*f,R[o,7].mean(),np.median(np.degrees(R[o,1])/.1/gt[o])))
                print('xmax %.1f k1 %+.2f n=%d'%(xm,k,o.sum()),'  '.join(L),flush=True)
