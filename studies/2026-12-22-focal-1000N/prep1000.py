import sys,json,csv,numpy as np; sys.path[:0]=['REPO','tools']
from trajlib.io_sensorlogger import load_session
from trajlib.vehicle_frame import estimate_vehicle_frame
from trajlib.trajectory import estimate_trajectory
from fastprobe import probe
import glob,cv2; from trajlib.frames import FrameSource
vid=glob.glob('v1080/1000N/Camera/*.mp4')[0]; v=probe(vid); t=0.470022968719656+np.asarray(v.pts)
with open('yt/idx_1000N.csv','w',newline='') as f:
    c=csv.writer(f); c.writerow(['frame','pts_s','t_session_s']); [c.writerow([i,repr(float(p)),repr(float(q))]) for i,(p,q) in enumerate(zip(v.pts,t))]
s=load_session('sens/1000N'); tr=estimate_trajectory(s,estimate_vehicle_frame(s),cfg=dict(lever_long=1.75,lever_lat=0.)); np.savez('yt/tr_1000N.npz',t=tr.t,x=tr.x)
psi=np.unwrap(tr.x[:,3]); w=np.degrees(np.gradient(psi,tr.t)); print('t',tr.t[0],tr.t[-1],'v max',tr.x[:,2].max()*3.6)
for a in range(0,int(tr.t[-1]),30):
    m=(tr.t>=a)&(tr.t<a+30); print(a,'v %.0f'%(3.6*np.median(tr.x[m,2])),'turn s(>7deg/s) %.1f'%(np.sum((abs(w[m])>7)&(tr.x[m,2]>2))*np.median(np.diff(tr.t))),end=' | ')
src=FrameSource(v); I=[cv2.resize(src.get(int(k)),(640,360),interpolation=cv2.INTER_AREA) for k in np.linspace(300,19800,9)]; cv2.imwrite('chk/n1000.jpg',np.vstack([np.hstack(I[i:i+3]) for i in (0,3,6)]))
