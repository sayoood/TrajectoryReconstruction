"""One pass over a clip: tracks (0.1 s and 0.4 s), gauge readings, cut check, median interior."""
import cv2,sys,pickle,numpy as np
name=sys.argv[1]; cv2.setNumThreads(1); H,W=480,960
m=np.zeros((H,W),np.uint8); cv2.fillPoly(m,[np.array([[40,18],[120,14],[410,14],[410,140],[560,140],[560,14],[880,18],[930,22],[840,95],[700,205],[640,210],[320,210],[285,208],[190,130]],np.int32)],255)
C=np.array([806.3,380.8]); G0=np.array([661.3,403.])+[-0.3344,-0.4839]; SG=0.010769
th=np.radians(np.arange(118,335,.1)); r=np.arange(22,60,.5); mx=(C[0]+np.outer(r,np.cos(th))).astype(np.float32); my=(C[1]+np.outer(r,np.sin(th))).astype(np.float32); yy,xx=np.mgrid[360:446,618:706]
def gauge(g):
    g=g.astype(np.float32); p=np.percentile(cv2.remap(g,mx,my,cv2.INTER_LINEAR),30,axis=0); p=np.convolve(p,np.ones(9)/9,'same'); i=int(p.argmax()); j=slice(max(i-25,0),i+26); w=np.clip(p[j]-.5*p[i],0,None); a=np.degrees((th[j]*w).sum()/w.sum())
    b=cv2.GaussianBlur(g,(0,0),1.8)[360:446,618:706].copy(); b[yy>418]=0; b[np.hypot(xx-G0[0],yy-G0[1])>40]=0; q=np.unravel_index(b.argmax(),b.shape); ys=slice(max(q[0]-5,0),q[0]+6); xs=slice(max(q[1]-5,0),q[1]+6); w=np.clip(b[ys,xs]-.5*b[q],0,None)
    return (a-130)/2,((xx[ys,xs]*w).sum()/w.sum()-G0[0])*SG,((yy[ys,xs]*w).sum()/w.sum()-G0[1])*SG,p[i]
def feats(a,n):
    P=[]
    for y in range(0,216,54):
        for x in range(0,W,96):
            q=cv2.goodFeaturesToTrack(a[y:y+54,x:x+96],n,.01,5,mask=m[y:y+54,x:x+96])
            if q is not None:P.append(q[:,0]+[x,y])
    return np.concatenate(P).astype(np.float32)[:,None] if P else np.zeros((0,1,2),np.float32)
def flow(a,b,p):
    q,s,_=cv2.calcOpticalFlowPyrLK(a,b,p,None,winSize=(17,17),maxLevel=4); c,s2,_=cv2.calcOpticalFlowPyrLK(b,a,q,None,winSize=(17,17),maxLevel=4); qi=np.clip(np.nan_to_num(q[:,0]).round().astype(int),0,[W-1,H-1])
    return q,(s[:,0]&s2[:,0]).astype(bool)&(np.linalg.norm(c-p,axis=2)[:,0]<.4)&(m[qi[:,1],qi[:,0]]>0)&(np.linalg.norm(q-p,axis=2)[:,0]<120)
c=cv2.VideoCapture(f'src/{name}.mp4'); g=[]; GA=[]; med=[]; dif=[]
while True:
    ok,im=c.read()
    if not ok: break
    x=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY); GA.append(gauge(x)); 
    if g: dif.append(float(np.abs(x[14:200:4,60:900:4].astype(int)-g[-1][14:200:4,60:900:4]).mean()))
    if len(g)%max(1,10)==0: med.append(x)
    g.append(x)
N=len(g); dif=np.array(dif); T3=[];T12=[]
for k in range(0,N-3,3):
    p=feats(g[k],16)
    if len(p): q,o=flow(g[k],g[k+3],p); T3.append((k,k+3,p[o,0].astype(float),q[o,0].astype(float)))
    else: T3.append((k,k+3,np.zeros((0,2)),np.zeros((0,2))))
for k in range(0,N-12,6):
    p0=feats(g[k],12)
    if not len(p0): continue
    p=p0; ok=np.ones(len(p),bool)
    for j in range(k,k+12,3): p,o=flow(g[j],g[j+3],p); ok&=o
    T12.append((k,p0[ok,0].astype(float),p[ok,0].astype(float)))
GA=np.array(GA); pickle.dump((T3,T12),open(f'w/tr_{name}.pkl','wb')); np.save(f'w/ga_{name}.npy',GA); cv2.imwrite(f'w/med_{name}.png',np.median(med[:60],axis=0).astype(np.uint8))
print(name,N,'cuts?',[(int(i),round(float(dif[i]),1)) for i in np.argsort(-dif)[:4]],'median diff %.1f'%np.median(dif),'tracks',int(np.median([len(t[2]) for t in T3])),'v',np.round(GA[::90,0],1),'needle min contrast %.0f'%GA[:,3].min(),'max jump v %.2f'%abs(np.diff(GA[:,0])).max(),'max g jump %.3f'%abs(np.diff(GA[:,1:3],axis=0)).max())
