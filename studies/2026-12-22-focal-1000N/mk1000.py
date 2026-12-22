import json,csv,glob,numpy as np
S='WORK/'
d=np.load(S+'yt/tr_1000N.npz'); T,X=d['t'],d['x']; psi=np.unwrap(X[:,3]); r=np.round(np.arange(-30,51)*.1,1); I=lambda t,c:np.interp(t,T,c)
with open(S+'yt/traj_1000N.jsonl','w') as f:
    for q in csv.DictReader(open(S+'yt/idx_1000N.csv')):
        t=float(q['t_session_s'])
        if t<T[0]+3 or t>T[-1]-5: continue
        p=I(t,psi); dx,dy=I(t+r,X[:,0])-I(t,X[:,0]),I(t+r,X[:,1])-I(t,X[:,1]); c,s=np.cos(p),np.sin(p)
        f.write('{"frame": %d, '%int(q['frame'])+json.dumps(dict(t_session_s=t,speed_ms=float(I(t,X[:,2])),t=r.tolist(),x=np.round(c*dx+s*dy,4).tolist(),y=np.round(-s*dx+c*dy,4).tolist(),yaw=np.round(I(t+r,psi)-p,5).tolist(),complete=True))[1:]+'\n')
json.dump(dict(sensors=S+'sens/1000N',video=glob.glob(S+'v1080/1000N/Camera/*.mp4')[0],t_video_start=0.470022968719656,yaw=-9.6,horizon=544.0,lat=0.0,lat_solve=0.0,f=780.0,L=1.75,h=1.3,near=4.0,out=S+'render/1000N',crf=22),open(S+'tools/render_1000N.json','w'),indent=1)
