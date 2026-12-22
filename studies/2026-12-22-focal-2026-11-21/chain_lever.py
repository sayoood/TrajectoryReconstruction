"""Free parameters: focal, height, horizon, yaw, s = shift of the path's reference point along the car (0 = rear axle as
in the corrected export, -2 = old export), kappa = body roll per lateral acceleration. Fitted to the followed road points."""
import sys; src=open('./chain_eval.py').read(); i=src.index("def pred(p,M,O):"); exec(src[:i])
st=np.load(S+sys.argv[5]); tq=st['t']; psi=np.unwrap(st['x'][:,3]); w=np.gradient(psi,tq); al=np.convolve(w*st['x'][:,2],np.ones(30)/30,'same')
t2=np.array([T[int(o[0])] for o in O]); t1=np.array([T[int(o[1])] for o in O]); a2,a1=np.interp(t2,tq,al),np.interp(t1,tq,al)     # lateral acceleration, + left
off=0.
def unroll(u,v,phi,vh): x,y=u-960,v-540; c_,s_=np.cos(phi),np.sin(phi); return 960+c_*x-s_*y,540+s_*x+c_*y
def model(p,i):
    f,h,vh,y,s,k,tl=p; O_=O[i]; cy,sy=np.cos(y),np.sin(y)
    u,v=unroll(O_[:,2],O_[:,3],k*a2[i],vh); X=f*h/np.maximum(v-vh,4); Y=-(u-960)/f*X; x=cy*X-sy*Y+LC; yy=sy*X+cy*Y+LAT
    m=MN[i]; cp,sp=np.cos(m[:,2]),np.sin(m[:,2]); mx,my=m[:,0]+s*(cp-1),m[:,1]+s*sp
    a=mx+cp*x-sp*yy-LC; b=my+sp*x+cp*yy-LAT; X2=np.maximum(cy*a+sy*b,1); Y2=-sy*a+cy*b; uu,vv=960-f*Y2/X2,vh+f*h/X2; return unroll(uu,vv,-k*a1[i],vh)+(X2,)
def fit(i,free,p0=(1290.,1.25,H,np.radians(c['yaw']),0.,0.,0.)):
    sc=np.array([1000,1,100,.1,1,.01,1]); p0=np.array(p0)/sc; F=[k for k,z in enumerate(free) if z]
    def r(q): p=p0.copy(); p[F]=q; uu,vv,_=model(p*sc,i); return np.r_[(uu-O[i][:,4]),(vv-O[i][:,5])*.5]
    q=least_squares(r,p0[F],loss='soft_l1',f_scale=4); p=p0.copy(); p[F]=q.x; return p*sc,q.cost/len(i)
blk=O[:,0].astype(int)//300; u=np.unique(blk); ix=[np.where(blk==b)[0] for b in u]; rng=np.random.default_rng(0)
a=np.arange(len(O)); nm=['f','h','horizon','yaw','lever s','roll/acc']
def show(t,free):
    p,co=fit(a,free); B=np.array([fit(np.concatenate([ix[j] for j in rng.integers(len(u),size=len(u))]),free,p)[0] for _ in range(40)]); lo,hi=np.percentile(B,[5,95],axis=0); g=[1,1,1,57.2958,1,57.2958]
    print(f'{t}: cost {co:.2f} | '+'  '.join(f'{nm[k]} {p[k]*g[k]:.2f} [{lo[k]*g[k]:.2f}, {hi[k]*g[k]:.2f}]' for k in range(6) if free[k])); return p
print(name,'chains',len(O),'turns',len(u),'| roll/acc in deg per m/s2 (a car leans outward; typical size 0.3-0.7)')
P1=show('no roll   ',(1,1,1,1,1,0,0)); P2=show('with roll ',(1,1,1,1,1,1,0)); show('roll, f fixed 1290, h 1.25',(0,0,1,1,1,1,0))
big=abs(np.degrees(MN[:,2]))>12
for t,p in(('new path, f 1290, no roll',(1290.,1.25,H,np.radians(c['yaw']),0.,0.,0.)),('new path, f 1290, roll',(1290.,1.25,H,np.radians(c['yaw']),0.,P2[5],0.)),('old path, f 1430, no roll',(1430.,1.25,H,np.arctan(1290*np.tan(np.radians(c['yaw']))/1430),-1.996,0.,0.)),('old path, f 1430, roll',(1430.,1.25,H,np.arctan(1290*np.tan(np.radians(c['yaw']))/1430),-1.996,P2[5],0.))):
    uu,vv,X2=model(p,a); e=-(np.arctan((O[:,4]-960)/p[0])-np.arctan((uu-960)/p[0]))*X2/np.cos(np.arctan((uu-960)/p[0])); sg=np.sign(MN[:,2])       # direction error only, in metres at that distance
    print(f'  {t:26s} direction error: all median |.| {np.median(abs(e)):.2f} m bias inside {np.median(sg*e):+.2f} | turns >12 deg {np.median(abs(e[big])):.2f}, {np.median((sg*e)[big]):+.2f}')
