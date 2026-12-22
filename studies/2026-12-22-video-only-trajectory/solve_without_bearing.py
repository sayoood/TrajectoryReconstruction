import sys,numpy as np; n,W,tlo=sys.argv[1],float(sys.argv[2]),(None if sys.argv[3]=='-' else float(sys.argv[3]))
sys.path.insert(0,'REPO')
from trajlib.io_sensorlogger import load_session
from trajlib.vehicle_frame import estimate_vehicle_frame
from trajlib.trajectory import estimate_trajectory
S='WORK/'
s=load_session(S+'sens/'+n); vf=estimate_vehicle_frame(s)
tr=estimate_trajectory(s,vf,t_lo=tlo,cfg=dict(lever_long=1.996,lever_lat=W,bearing_min_speed=1e9))
np.savez(f'{S}yt/ab_nobrg_{n}.npz',t=tr.t,x=tr.x)
