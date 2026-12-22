import sys,pickle,csv,numpy as np; S='WORK/'; sys.path.insert(0,S+'tools')
from vo_rot_n import *
t_of={int(r['frame']):float(r['t_session_s']) for r in csv.DictReader(open(S+'yt/idx_1000N.csv'))}; d=np.load(S+'yt/tr_1000N.npz'); psi=np.unwrap(d['x'][:,3]); P=lambda t:np.interp(t,d['t'],psi)
T=[(s,)+tuple(r) for s in 'eghi' for r in pickle.load(open(S+f'yt/n1000/tr_{s}.pkl','rb'))]; w=np.array([np.degrees(P(t_of[r[2]])-P(t_of[r[1]]))/.1 for r in T]); q=[i for i in range(len(T)) if abs(w[i])<1.0][::3]
with Pool(4) as Po:
    for f in (350,392,400):
        R=np.array(Po.map(one,[(T[i][3],T[i][4],f) for i in q],chunksize=8)); g=(R[:,6]>.6)&(abs(R[:,3])<.4)&(abs(R[:,4])<.2); col=960+2*f*R[:,3]; row=540+2*f*R[:,4]; sg=np.array([T[i][0] for i in q])
        yaw=-np.degrees(np.arctan(R[:,3])); b=np.array([f'{T[i][0]}{T[i][1]//150}' for i in q]); u=np.unique(b[g]); m=np.array([[np.median(row[g&(b==z)]),np.median(yaw[g&(b==z)])] for z in u]); se=m.std(0)/len(u)**.5
        print('f',2*f,'n',g.sum(),'FOE row %.1f +- %.1f  col %.1f  yaw %.2f +- %.2f'%(np.median(m[:,0]),se[0]*1.25,np.median(col[g]),np.median(m[:,1]),se[1]*1.25),{s:(round(float(np.median(row[g&(sg==s)])),1),round(float(np.median(yaw[g&(sg==s)])),2)) for s in 'eghi'})
