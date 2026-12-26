"""One pass: tracks every 0.1 s, road strip of every frame, stamp crops every 0.2 s, brightness-jump check. usage: prep.py CLIP"""
import cv2,sys,pickle,numpy as np; from cfg import C,crop
n=sys.argv[1]; c=C[n]; cv2.setNumThreads(1); W,H=960,540; m=np.zeros((H,W),np.uint8); cv2.fillPoly(m,[np.array(c['scene'],np.int32)],255); y0,y1,x0,x1=c['road']
def feats(a):
    P=[]
    for y in range(0,H,54):
        for x in range(0,W,96):
            if m[y:y+54,x:x+96].any():
                q=cv2.goodFeaturesToTrack(a[y:y+54,x:x+96],8,.01,5,mask=m[y:y+54,x:x+96])
                if q is not None: P.append(q[:,0]+[x,y])
    return np.concatenate(P).astype(np.float32)[:,None] if P else np.zeros((0,1,2),np.float32)
def flow(a,b,p):
    q,s,_=cv2.calcOpticalFlowPyrLK(a,b,p,None,winSize=(17,17),maxLevel=4); r,s2,_=cv2.calcOpticalFlowPyrLK(b,a,q,None,winSize=(17,17),maxLevel=4); i=np.clip(np.nan_to_num(q[:,0]).round().astype(int),0,[W-1,H-1])
    return q,(s[:,0]&s2[:,0]).astype(bool)&(np.linalg.norm(r-p,axis=2)[:,0]<.4)&(m[i[:,1],i[:,0]]>0)&(np.linalg.norm(q-p,axis=2)[:,0]<160)
v=cv2.VideoCapture(f'src/{n}.mp4'); fps=v.get(5); K=max(round(fps/10),1); T=[]; road=[]; st=[]; pts=[]; prev=None; dif=[]; g0=None; k=0
while True:
    ok,im=v.read()
    if not ok: break
    pts.append(v.get(0)/1000); g=cv2.cvtColor(cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY); road.append(g[y0:y1,x0:x1].copy())
    if prev is not None: dif.append(np.abs(g[20:380:8,40:920:8].astype(int)-prev[20:380:8,40:920:8]).mean())
    prev=g
    if k%K==0:
        if g0 is not None:
            p=feats(g0)
            if len(p): q,o=flow(g0,g,p); T.append((k-K,k,p[o,0].astype(float),q[o,0].astype(float)))
            else: T.append((k-K,k,np.zeros((0,2)),np.zeros((0,2))))
        g0=g
    if k%(2*K)==0: st.append((k,cv2.imencode('.png',crop(im,c['stamp']))[1].tobytes()))
    k+=1
pickle.dump(dict(T=T,st=st,fps=fps,K=K,n=k,pts=pts,dif=np.array(dif)),open(f'w/prep_{n}.pkl','wb')); np.save(f'w/road_{n}.npy',np.array(road)); print(n,k,'frames %.2f fps'%fps,'tracks',int(np.median([len(t[2]) for t in T])),'median jump %.1f, largest'%np.median(dif),[(int(i),round(float(dif[i]),1)) for i in np.argsort(dif)[::-1][:4]])
