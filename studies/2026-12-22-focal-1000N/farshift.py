"""Far-field image shift per yaw angle, by image column: local focal. Points near the horizon row only (translation parallax removed by using far rows and the pair's median)."""
import pickle,csv,numpy as np; S='WORK/'
t_of={int(r['frame']):float(r['t_session_s']) for r in csv.DictReader(open(S+'yt/idx_1000N.csv'))}; d=np.load(S+'yt/tr_1000N.npz'); psi=np.unwrap(d['x'][:,3]); P=lambda t:np.interp(t,d['t'],psi)
for nm,segs,th in (('pilot window','pq',2.5),('turn sections','abcd',7.)):
    X=[];Y=[];W=[];Z=[]
    for s in segs:
        for f0,f1,a,b in pickle.load(open(S+f'yt/n1000/tr_{s}.pkl','rb')):
            if f0 not in t_of or f1 not in t_of: continue
            w=P(t_of[f1])-P(t_of[f0]); v=np.interp(t_of[f0],d['t'],d['x'][:,2])
            if abs(np.degrees(w))/.1<th: continue
            m=(a[:,1]>225)&(a[:,1]<285); X.append(2*a[m,0]-960);Y.append(2*(b[m,0]-a[m,0]));W.append(np.full(m.sum(),w)); Z.append(np.full(m.sum(),f0//300))
    X,Y,W,Z=map(np.concatenate,(X,Y,W,Z)); print(nm,'points',len(X))
    for lo,hi in ((-900,-500),(-500,-250),(-250,-60),(-60,150),(150,400),(400,700),(700,950)):
        q=(X>=lo)&(X<hi)
        if q.sum()<80: continue
        r=Y[q]/W[q]; xm=np.median(X[q]); g=np.median(r)         # pinhole: dx/dpsi = f + x^2/f
        f=(g+np.sqrt(max(g*g-4*xm*xm,0)))/2; print('   col %+5d n %5d  shift/angle %.0f px/rad -> pinhole f %.0f'%(xm,q.sum(),g,f))
