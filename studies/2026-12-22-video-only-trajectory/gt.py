import json,csv,numpy as np
S='WORK/'
R=[]
for l in open(S+'traj4/OberBrand/Oberer_Brand-2026-11-21_15-00-49-android/trajectory.jsonl'):
    k=int(l[10:l.index(',')])
    if k%3 and False: continue
    d=json.loads(l)
    if not d['complete'] : continue
    t=np.array(d['t']); i=len(t)-51
    if abs(t[i])>1e-6 or len(t)<81: continue
    R.append([d['frame'],d['t_session_s'],d['speed_ms'],(d['yaw'][i+1]-d['yaw'][i-1])/.2]+d['x'][i:]+d['y'][i:]+d['yaw'][i:])
np.save(S+'yt/gt.npy',np.array(R)); print(np.array(R).shape)
