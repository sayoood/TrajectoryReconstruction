import sys,json,glob,numpy as np; from scipy.optimize import least_squares
S='WORK/'; name,old,new,yo=sys.argv[1:5]; c=json.load(open(S+f'tools/render_{name}.json')); H=c['horizon']; LAT=c['lat']; LC=1.996
O=np.load(S+f'yt/chain_{name}.npy'); mv=np.linalg.norm(O[:,2:4]-O[:,4:6],axis=1); O=O[(mv>25)&(O[:,5]>H+18)]
need=set(O[:,1].astype(int)); 
def load(p):
    D={}
    for l in open(glob.glob(S+p)[0]):
        f=int(l[10:l.index(',')])
        if f in need: r=json.loads(l); D[f]=(np.array(r['t']),np.array(r['x']),np.array(r['y']),np.array(r['yaw']),r['t_session_s'])
    return D
T={int(json.loads(l)['frame']):json.loads(l)['t_session_s'] for l in open(glob.glob(S+new)[0]) if int(l[10:l.index(',')]) in set(O[:,0].astype(int))|need}
def rel(D): return np.array([[np.interp(T[int(o[0])]-T[int(o[1])],D[int(o[1])][0],D[int(o[1])][q]) for q in(1,2,3)] for o in O])
MN=rel(load(new)); MO=rel(load(old)) if old!='-' else None
def pred(p,M,O):
    f,h,vh,y=p; cy,sy=np.cos(y),np.sin(y); X=f*h/np.maximum(O[:,3]-vh,4); Y=-(O[:,2]-960)/f*X; x=cy*X-sy*Y+LC; yy=sy*X+cy*Y+LAT          # near pixel -> ground, F' axes
    a=M[:,0]+np.cos(M[:,2])*x-np.sin(M[:,2])*yy-LC; b=M[:,1]+np.sin(M[:,2])*x+np.cos(M[:,2])*yy-LAT; X2=np.maximum(cy*a+sy*b,1); Y2=-sy*a+cy*b
    return np.c_[960-f*Y2/X2,vh+f*h/X2],X2
def ground_err(p,M):                      # metres, in the camera axes of the far frame: along, sideways
    f,h,vh,y=p; q,X2=pred(p,M,O); Y2=-(q[:,0]-960)/f*X2; X1=f*h/np.maximum(O[:,5]-vh,4); Y1=-(O[:,4]-960)/f*X1; return X1-X2,Y1-Y2,X2
blk=O[:,0].astype(int)//300; u=np.unique(blk); ix=[np.where(blk==b)[0] for b in u]; rng=np.random.default_rng(0); sg=np.sign(MN[:,2])
print(name,'chains',len(O),'turn blocks',len(u),'range far: median %.1f m'%np.median(ground_err((1290.,1.25,H,np.radians(c['yaw'])),MN)[2]),'heading change median %.0f deg'%np.median(abs(np.degrees(MN[:,2]))))
ya=lambda f,y0,f0:np.arctan(f0*np.tan(np.radians(y0))/f)
C=[('new path 1290 h1.25',(1290.,1.25,H,np.radians(c['yaw'])),MN),('new path 1430 h1.25',(1430.,1.25,H,ya(1430,c['yaw'],1290)),MN),('new path 1290 h1.32',(1290.,1.32,H,np.radians(c['yaw'])),MN)]
if MO is not None: C.insert(0,('AS DELIVERED (old, 1430)',(1430.,1.25,H,np.radians(float(yo))),MO))
for k,p,M in C:
    e=ground_err(p,M); s=e[1]; m=lambda i:np.median(np.abs(s[i])); bs=[m(np.concatenate([ix[j] for j in rng.integers(len(u),size=len(u))])) for _ in range(300)]; r=np.linalg.norm(pred(p,M,O)[0]-O[:,4:6],axis=1)
    print(f'{k:25s} sideways |err| median {m(slice(None)):.2f} m [{np.percentile(bs,5):.2f}, {np.percentile(bs,95):.2f}], bias to the inside {np.median(sg*s):+.2f} | along {np.median(e[0]):+.2f}, |along| {np.median(abs(e[0])):.2f} m | pixel median {np.median(r):.0f}')
def fit(i,fixh=None):
    f=lambda q:((pred((q[0]*1000,fixh or q[1],q[2]*100,q[3]/10),MN[i],O[i])[0]-O[i][:,4:6])).ravel()
    q=least_squares(f,[1.3,1.25,H/100,np.radians(c['yaw'])*10],loss='soft_l1',f_scale=4,bounds=([.8,.8,H/100-.5,-.7],[2.2,1.9,H/100+.5,.5])).x; return q[0]*1000,fixh or q[1],q[2]*100,np.degrees(q[3]/10)
a=np.arange(len(O)); B=np.array([fit(np.concatenate([ix[j] for j in rng.integers(len(u),size=len(u))])) for _ in range(40)])
print('free fit   f %.0f [%.0f, %.0f]  h %.3f [%.3f, %.3f]  horizon %.1f  yaw %.2f'%(fit(a)[0],*np.percentile(B[:,0],[5,95]),fit(a)[1],*np.percentile(B[:,1],[5,95]),*fit(a)[2:])); print('h = 1.25   f %.0f  horizon %.1f yaw %.2f'%(fit(a,1.25)[0],*fit(a,1.25)[2:]))
