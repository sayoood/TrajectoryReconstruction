"""Run folder (calibration with the new focal, trajectory, frames) for tools/verify_overlay.py."""
import sys,json,glob,os,cv2,math; S='WORK/'; sys.path[:0]=[S+'tools','REPO']
from fastprobe import probe; from trajlib.frames import FrameSource
name,run,step,lo,hi=sys.argv[1],sys.argv[2],int(sys.argv[3]),float(sys.argv[4]),float(sys.argv[5]); c=json.load(open(S+f'tools/render_{name}.json')); d=S+f'lane/{name}'; os.makedirs(d+'/frames',exist_ok=True)
k=json.load(open(glob.glob(S+run+'/calibration.json')[0])); f=c['f']; k['K'].update(fx=f,fy=f); k['extrinsics'].update(yaw_deg=c['yaw'],pitch_deg=math.degrees(math.atan((c['horizon']-540)/f)),lateral_offset_m=c['lat']); k['horizon_row_px']=c['horizon']; json.dump(k,open(d+'/calibration.json','w'))
src=FrameSource(probe(c['video'])); n=0
with open(d+f'/traj_{lo:.0f}','w') as g:
    for i,l in enumerate(open(glob.glob(S+run+'/trajectory.jsonl')[0])):
        if i%step: continue
        r=json.loads(l)
        if not lo<=r['t_session_s']<hi: continue
        g.write(l); cv2.imwrite(d+f"/frames/{r['frame']:06d}.jpg",src.get(r['frame']),[1,88]); n+=1
print(name,n)
