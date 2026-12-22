"""Render one chunk of a drive with the pipeline's own renderer, trajectory solved once, calibration given."""
import sys,json,os,time,numpy as np; sys.path.insert(0,'REPO')
from types import SimpleNamespace as NS
import pipeline as PL
from trajlib import timesync as TS
from trajlib.camera import CameraModel
from trajlib.io_sensorlogger import load_session
from trajlib.vehicle_frame import estimate_vehicle_frame
from trajlib.trajectory import estimate_trajectory
from trajlib.steering import estimate_steering,AUDI_A6_ETRON
import inspect,cv2; from trajlib import viz; cv2.setNumThreads(1)
_src=inspect.getsource(viz.draw_trajectory_on_image); _a='''        out[:] = np.clip(overlay.astype(np.float32) * m3
                         + out.astype(np.float32) * (1.0 - m3), 0, 255).astype(np.uint8)
'''; assert _src.count(_a)==1       # blend only the rows the overlay touches: same pixels, less work
exec(_src.replace(_a,'''        _r = np.flatnonzero(amask.any(axis=1))
        if len(_r):
            _q = slice(_r[0], _r[-1] + 1); m3 = m3[_q]
            out[_q] = np.clip(overlay[_q].astype(np.float32) * m3
                              + out[_q].astype(np.float32) * (1.0 - m3), 0, 255).astype(np.uint8)
'''),viz.__dict__) if os.environ.get('SLOW')!='1' else None
c=json.load(open(sys.argv[1])); win=[float(x) for x in sys.argv[3].split('-')] if len(sys.argv)>3 else None
import dataclasses; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from fastprobe import probe
v=probe(c['video'])
if len(sys.argv)>2 and sys.argv[2]=='probe': print('probed',len(v.pts)); sys.exit()
s=load_session(c['sensors']); L,W=1.996,c['lat']
tr=estimate_trajectory(s,estimate_vehicle_frame(s),t_lo=c.get('t_start'),cfg=dict(lever_long=L,lever_lat=c['lat_solve']))
st=estimate_steering(tr,AUDI_A6_ETRON); ft=c['t_video_start']+np.asarray(v.pts)
f=c['f']; cam=CameraModel(fx=f,fy=f,cx=960.,cy=540.,width=1920,height=1080,yaw=np.radians(c['yaw']),pitch=np.arctan((c['horizon']-540.)/f),roll=0.,height_m=1.25,lateral_m=W,longitudinal_m=L)
assert abs(cam.horizon_v()-c['horizon'])<.6,cam.horizon_v()
a=NS(t_past=3.,t_future=5.,dt_out=.1,standstill_speed=.15,t_future_standstill=1.,vehicle_width=1.923,fade_start_m=30.,fade_end_m=55.,near_clip_m=6.,panel_height=720,crf=c.get('crf',25),video_stride=1,attitude_track=None)
part,n=map(int,sys.argv[2].split('/')); u=np.nonzero((ft>=tr.t[0]+3)&(ft<=tr.t[-1]-5))[0]
if win: u=u[(ft[u]>=win[0])&(ft[u]<=win[1])]
e=np.linspace(0,len(u),n+1).astype(int); idx=u[e[part]:e[part+1]]
m=(tr.t>=ft[idx[0]]-6)&(tr.t<=ft[idx[-1]]+8); tr=dataclasses.replace(tr,t=tr.t[m],x=tr.x[m],P=tr.P[m],x_filt=None)   # same path, shorter lookup
os.makedirs(c['out'],exist_ok=True)
t0=time.time(); PL._render_video(v,idx,ft,tr,st,cam,a,f"{c['out']}/chunk{part:02d}.mp4",lambda *m:print(*m,flush=True)); print('CHUNK_DONE',part,len(idx),round(time.time()-t0))
