"""Own drive -> clip that looks like a dashcam upload: 1080p, ~3 Mbit/s, stamp (clock, position 5 decimals, whole mph) changing once a second, shown DELAY s late."""
import cv2,sys,csv,subprocess,numpy as np,datetime as dt
seg,f0,f1=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); S='WORK/'; DELAY=.6
import glob; V=glob.glob(S+'traj/OberBrand/_scratch/Ober*/Camera/*.mp4')[0]; FI=glob.glob(S+'up2/Oberer*/frame_index.csv')[0]
tu={int(r['frame']):float(r['t_utc']) for r in csv.DictReader(open(FI))}; L=list(csv.DictReader(open(S+'sens/Ober/Location.csv')))
tl=np.array([int(r['time'])/1e9 for r in L]); sp=np.array([float(r['speed']) for r in L]); la=[float(r['latitude']) for r in L]; lo=[float(r['longitude']) for r in L]
c=cv2.VideoCapture(V); c.set(cv2.CAP_PROP_POS_FRAMES,f0); assert int(c.get(cv2.CAP_PROP_POS_FRAMES))==f0
o=subprocess.Popen(f'ffmpeg -v error -y -f rawvideo -pix_fmt bgr24 -s 1920x1080 -r 30 -i - -c:v libx264 -preset veryfast -b:v 3M -maxrate 4.5M -bufsize 6M -pix_fmt yuv420p src/own_{seg}.mp4'.split(),stdin=subprocess.PIPE)
for k in range(f0,f1+1):
    ok,im=c.read()
    if not ok: break
    t=tu[k] if k in tu else tu[min(tu,key=lambda q:abs(q-k))]; i=max(np.searchsorted(tl,t-DELAY)-1,0)
    x='%s  N:%.5f E:%.5f  %03dMPH'%(dt.datetime.utcfromtimestamp(tl[i]).strftime('%d-%m-%Y %H:%M:%S'),la[i],lo[i],round(max(sp[i],0)*2.23694)); cv2.putText(im,x,(420,1055),cv2.FONT_HERSHEY_SIMPLEX,1.,(255,255,255),2,cv2.LINE_AA); o.stdin.write(im.tobytes())
o.stdin.close(); o.wait(); print(seg,'done')
