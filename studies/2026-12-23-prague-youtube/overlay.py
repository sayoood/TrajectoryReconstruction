"""Overlay video: overlay.py still|video CLIP"""
import cv2,numpy as np,subprocess,sys
from solve import OUT
NAME=sys.argv[2]; CAP=cv2.VideoCapture(f'src/{NAME}.mp4'); D=np.load(f'w/traj_{NAME}.npz'); x,y,p,v,w,wg=[D[k] for k in 'x y yaw v w wg'.split()]; N=len(x); L=1.1; f=355.; h=1.48; row=-.2045; col=-1.2/355; Z=2
W,H,SH=1920,960,300; FN=cv2.FONT_HERSHEY_SIMPLEX; AA=cv2.LINE_AA
m=np.zeros((480,960),np.uint8); cv2.fillPoly(m,[np.array([[40,18],[410,14],[410,140],[560,140],[560,14],[930,22],[840,95],[697,214],[640,218],[320,218],[276,212],[190,130]],np.int32)],255); m=cv2.GaussianBlur(cv2.resize(m,(W,H)),(0,0),2).astype(np.float32)[...,None]/255
def proj(xf,yl):
    q=-np.arctan(row);a=-np.arctan(col); xc=xf*np.cos(a)-yl*np.sin(a); yc=xf*np.sin(a)+yl*np.cos(a); z=xc*np.cos(q)+h*np.sin(q); yy=h*np.cos(q)-xc*np.sin(q)
    return np.c_[(480-f*yc/z)*Z,(240+f*yy/z)*Z]
def bg():                                                         # static strip: plan view + yaw rate
    s=np.full((SH,W,3),24,np.uint8); return s
ang=-np.arctan2(y[-1],x[-1]); xr=x*np.cos(ang)-y*np.sin(ang); yr=x*np.sin(ang)+y*np.cos(ang)
sc=min(620/(np.ptp(xr)+8),230/(np.ptp(yr)+8)); ox,oy=40,SH-35
PV=lambda a,b:np.c_[ox+(a*np.cos(ang)-b*np.sin(ang)-xr.min()+2)*sc,oy-60-(a*np.sin(ang)+b*np.cos(ang)-yr.min()+2)*sc]
gx0,gx1,gy0,gy1=760,1480,40,250; T=lambda k:gx0+(gx1-gx0)*k/(N-1); lim=max(8.,1.15*np.degrees(np.nanmax(np.abs(np.r_[w,wg])))); YR=lambda r:(gy0+gy1)/2-np.degrees(r)/lim*(gy1-gy0)/2
B=bg(); cv2.polylines(B,[np.int32(PV(x,y)*8)],False,(110,110,110),2,AA,3)
cv2.putText(B,'Draufsicht (Hinterachse)',(40,28),FN,.6,(200,200,200),1,AA); b0=np.array([40,SH-14]); cv2.line(B,b0,(int(40+10*sc),SH-14),(200,200,200),2); cv2.putText(B,'10 m',(int(48+10*sc),SH-9),FN,.5,(200,200,200),1,AA)
cv2.putText(B,'Drehrate [Grad/s]',(gx0,28),FN,.6,(200,200,200),1,AA); cv2.putText(B,'aus dem Bild',(gx0+230,28),FN,.6,(80,220,80),1,AA); cv2.putText(B,'aus der G-Anzeige',(gx0+400,28),FN,.6,(60,170,255),1,AA)
for d in ((-20,-10,0,10,20) if lim>21 else (-10,0,10) if lim>10.5 else (-5,0,5)): q=int(YR(np.radians(d))); cv2.line(B,(gx0,q),(gx1,q),(70,70,70),1); cv2.putText(B,'%+d'%d if d else '0',(gx0-42,q+5),FN,.5,(170,170,170),1,AA)
for z,c in ((wg,(60,170,255)),(w,(80,220,80))):
    ii=np.where(np.isfinite(z))[0]
    for seg in np.split(ii,np.where(np.diff(ii)>1)[0]+1):
        if len(seg)>1: cv2.polylines(B,[np.int32(np.c_[T(seg),YR(z[seg])]*8)],False,c,2,AA,3)
def frame(k,src=None):
    if src is None: CAP.set(1,k); src=CAP.read()[1]
    im=cv2.resize(src,(W,H),interpolation=cv2.INTER_CUBIC); o=im.copy(); e=min(N,k+151); s=slice(k,e)
    c,sn=np.cos(p[k]),np.sin(p[k]); dx,dy=x[s]-x[k],y[s]-y[k]; a=c*dx+sn*dy-L; b=-sn*dx+c*dy; ps=p[s]-p[k]; ok=a>5.
    if ok.sum()>2:
        l=proj(a-.95*np.sin(ps),b+.95*np.cos(ps))[ok]; r=proj(a+.95*np.sin(ps),b-.95*np.cos(ps))[ok]; cc=proj(a,b)[ok]
        lay=o.copy(); cv2.fillPoly(lay,[np.int32(np.r_[l,r[::-1]]*8)],(90,210,60),AA,3); o=cv2.addWeighted(lay,.38,o,.62,0)
        for q in (l,r): cv2.polylines(o,[np.int32(q*8)],False,(120,255,90),3,AA,3)
        idx=np.where(ok)[0]; ly=1e9
        for sec in range(1,6):
            j=np.where(idx==sec*30)[0]
            if len(j): j=j[0]; cv2.line(o,tuple(map(int,l[j])),tuple(map(int,r[j])),(0,230,255),2,AA)
            if len(j if hasattr(j,'__len__') else [1]) and (ly-(r[j][1] if not hasattr(j,'__len__') else 1e9))>17: ly=r[j][1]; cv2.putText(o,f'{sec}s',(int(max(l[j][0],r[j][0]))+8,int(ly)+5),FN,.55,(0,230,255),2,AA)
    im=(o*m+im*(1-m)).astype(np.uint8); s=B.copy()
    cv2.polylines(s,[np.int32(PV(x[:k+1],y[:k+1])*8)],False,(80,220,80),4,AA,3); q=PV(x[k:k+1],y[k:k+1])[0]; d=np.array([np.cos(p[k]+ang),-np.sin(p[k]+ang)]); n_=np.array([-d[1],d[0]]); cv2.fillPoly(s,[np.int32([q+d*14,q-d*8+n_*8,q-d*8-n_*8])],(255,255,255),AA)
    cv2.line(s,(int(T(k)),gy0),(int(T(k)),gy1),(255,255,255),1)
    for i,(a,b) in enumerate((('Tempo (Tacho)','%.1f km/h'%(v[k]*3.6)),('Drehung gesamt','%+.1f Grad'%np.degrees(p[k])),('Strecke','%.0f m'%np.hypot(np.diff(x[:k+1]),np.diff(y[:k+1])).sum()))):
        cv2.putText(s,a,(1540,60+i*75),FN,.55,(170,170,170),1,AA); cv2.putText(s,b,(1540,90+i*75),FN,.9,(255,255,255),2,AA)
    return np.vstack([im,s])
if __name__=='__main__':
    if sys.argv[1]=='still':
        cv2.imwrite(f'f/still_{NAME}.jpg',np.vstack([np.hstack([cv2.resize(frame(int(k*N)),None,fx=.6,fy=.6,interpolation=cv2.INTER_AREA) for k in q]) for q in ((.12,.3),(.5,.72))]))
    else:
        P=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H+SH}','-r','30','-i','-','-c:v','libx264','-preset','veryfast','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart','-threads','2',f'out2/{OUT[NAME]}_overlay.mp4'],stdin=subprocess.PIPE)
        for k in range(N): P.stdin.write(frame(k,CAP.read()[1]).tobytes())
        P.stdin.close(); P.wait()
