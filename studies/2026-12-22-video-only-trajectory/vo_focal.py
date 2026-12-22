import sys,pickle,numpy as np; sys.path.insert(0,'.')
from vo_rot import *
d=np.load('rot_715.npz'); T=[r for s in 'abcd' for r in pickle.load(open(f'tr_{s}.pkl','rb'))]
G=np.load('gt.npy')
w=np.degrees(d['r'][:,1])/.1; q=np.where((abs(w)>7)&(d['r'][:,6]>.6))[0]      # selection from video only
print('turning pairs',len(q),{s:int((d['seg'][q]==s).sum()) for s in 'abcd'})
gt=np.degrees(np.interp((d['f0'][q]+d['f1'][q])/2,G[:,0],G[:,3]))
# far-field shift (rows near horizon) vs gyro-derived yaw: independent focal check
F=[500,560,600,640,680,715,760,820,900]; C=[];Rt=[]
with Pool(4) as P:
    for f in F:
        R=np.array(P.map(one,[(T[i][2],T[i][3],f) for i in q],chunksize=8)); C.append(R[:,7]); Rt.append(np.median(np.degrees(R[:,1])/.1/gt))
C=np.array(C)
for f,c,r in zip(F,C,Rt): print(f,'full-res f',2*f,'mean cost %.5f'%c.mean(),'median yaw ratio to sensors %.3f'%r)
def fit(c): 
    i=min(max(c.argmin(),1),len(F)-2); p=np.polyfit(F[i-1:i+2],c[i-1:i+2],2); return -p[1]/2/p[0]
rng=np.random.default_rng(0); sg=(d['f0'][q]//150); us=np.unique(sg)
bs=[fit(C[:,np.concatenate([np.where(sg==u)[0] for u in rng.choice(us,len(us))])].mean(1)) for _ in range(300)]
print('self-calibrated f (full-res px): %.0f  block-bootstrap 90%% %.0f-%.0f, blocks %d'%(2*fit(C.mean(1)),2*np.percentile(bs,5),2*np.percentile(bs,95),len(us)))
