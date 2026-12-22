import subprocess,dataclasses,numpy as np,os,pickle,sys; sys.path.insert(0,'REPO')
from trajlib import timesync as TS
def probe(path):
    q=path+'.info.pkl'
    if not os.path.exists(q):
        o=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries','packet=pts_time','-of','csv=p=0',path],capture_output=True,text=True,check=True).stdout
        p=np.sort(np.array([float(x.strip(',')) for x in o.split()])); v=dataclasses.replace(TS.probe_video(path,read_pts=False),pts=p)
        pickle.dump(v,open(q+f'.{os.getpid()}','wb')); os.replace(q+f'.{os.getpid()}',q)
    return pickle.load(open(q,'rb'))
