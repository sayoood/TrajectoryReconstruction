import sys,time,json,os; which,name,zipp,L,W,tlo,sc=sys.argv[1:8]
S='WORK/'
sys.path.insert(0,'REPO' if which=='new' else S+'oldcode')
import numpy as np, trajlib.trajectory as T
from trajlib.io_sensorlogger import load_session
from trajlib.vehicle_frame import estimate_vehicle_frame
from trajlib.validate import holdout_validation
from trajlib.geo import bearing_to_math_angle, wrap_pi
t0=time.time(); s=load_session(zipp,sc) if zipp.endswith('.zip') else load_session(zipp)
vf=estimate_vehicle_frame(s); L,W=float(L),float(W); tlo=None if tlo=='-' else float(tlo)
cfg=dict(lever_long=L,lever_lat=W) if which=='new' else {}
_e=T.estimate_trajectory
import trajlib.validate as V
V.estimate_trajectory=lambda *a,**k:_e(*a,**{**k,'t_lo':tlo})
tr=_e(s,vf,cfg=cfg,t_lo=tlo)
h=holdout_validation(s,vf,k=5,cfg=cfg,enu=tr.enu)
np.savez(f'{S}yt/ab_{which}_{name}.npz',t=tr.t,x=tr.x)
print(which,name,'tier',tr.meta['accel_tier'],'%.0fs'%(time.time()-t0)); [print('   ',k,v) for k,v in h.items()]
