"""Rear-axle path from picture motion + stamp. usage: fuse.py CLIP [vp|v|p]  (which stamp values are used)"""
import sys,pickle,numpy as np; from scipy.optimize import least_squares; from scipy.ndimage import gaussian_filter1d as gf,median_filter as mf; from cfg import C
def events(n):
    P=pickle.load(open(f'w/prep_{n}.pkl','rb')); R=pickle.load(open(f'w/read_{n}.pkl','rb')); fps=P['fps']; st=2*P['K']/fps; t=np.array([r['k'] for r in R])/fps; s=np.array([r['s'] for r in R]); v=np.array([r['v'] for r in R]); la=np.array([r['lat'] for r in R]); lo=np.array([r['lon'] for r in R])
    rate=None; good=s>=0
    if good.sum()>30:
        a=np.polyfit(t[good],s[good],1); e=s-np.polyval(a,t); g2=good&(abs(e)<3); a=np.polyfit(t[g2],s[g2],1); rate=a[0]; good=g2&(abs(s-np.polyval(a,t))<1.6); i=np.where(good)[0]; j=[i[0]]+[b for a_,b in zip(i[:-1],i[1:]) if s[b]!=s[a_]]; E=[]
        for u,w in zip(j,j[1:]+[len(t)]):
            q=[x for x in range(u,w) if s[x]==s[u]]; vv=v[q]; vv=vv[np.isfinite(vv)]; b=[(la[x],lo[x]) for x in q if np.isfinite(la[x])]; b=max(set(b),key=b.count) if b else (np.nan,np.nan); vv=max(set(vv),key=list(vv).count) if len(vv) else np.nan; E.append((t[u]-st/2,vv,*b))
    else: E=[(t[u]-.5,v[u],la[u],lo[u]) for u in range(0,len(t),max(round(1/st),1))]
    E=np.array(E); la0,lo0=np.nanmedian(E[:,2]),np.nanmedian(E[:,3]); y=(E[:,2]-la0)*111320.; x=(E[:,3]-lo0)*111320.*np.cos(np.radians(la0 if np.isfinite(la0) else 0)); 
    def clean(z,w,lim):
        o=np.isfinite(z); u=np.where(o)[0]
        if len(u)>5: q=mf(z[u],w); z=z.copy(); z[u[abs(z[u]-q)>lim]]=np.nan
        return z
    x,y=clean(x,5,90.),clean(y,5,90.); b=~(np.isfinite(x)&np.isfinite(y)); x[b]=y[b]=np.nan; return E[:,0],clean(E[:,1],5,5.),x,y,rate
def delay(n,use):
    """stamp delay: usual GPS delay 0.6 +- 0.3 s combined with the delay found from the road surface"""
    import os; from lag import lag; p=f'w/lag_{n}_{use}.npy'
    if os.path.exists(p): return float(np.load(p)[0])
    (l,h,m),b=lag(n,'v' if 'v' in use else 'p'); s=max((b[1,0]-b[0,0])/3.3,.1); w=np.array([1/.3**2,1/s**2]); L=(w@np.array([.6,l]))/w.sum(); np.save(p,[L,l,s,h]); print('   delay used %.2f s (picture %.1f +- %.2f), height %.3f'%(L,l,s,h)); return float(L)
import os; GK=float(os.environ.get('GK','.03')); SI=float(os.environ.get('SI','4')); SP=float(os.environ.get('SP','10')); SW=float(os.environ.get('SW','.015')); SQ=float(os.environ.get('SQ','.4'))
def fuse(n,use='vp',imgspeed=True,k_fix=None,ret=False):
    M=np.load(f'w/mot_{n}.npz'); c=C[n]; fps=pickle.load(open(f'w/prep_{n}.pkl','rb'))['fps']; dt=float(M['dt']); t=M['k']/fps; N=len(t); r=M['r']; te,ve,xe,ye,rate=events(n)
    w=np.where((r[:,6]>.45)&(abs(r[:,1])<.09),r[:,1]/dt,np.nan); w=np.interp(t,t[np.isfinite(w)],w[np.isfinite(w)]); Q=np.load(f'w/spd_{n}.npz'); s=Q['s'].copy(); g=Q['c']>.08; still=(np.nan_to_num(r[:,5],nan=0)<.12); s[still]=0; g|=still
    w=np.where(still,0,w); wm=mf(w,5); w=np.where(abs(w-wm)>.12,wm,w); w=gf(w,1.5); L=c['L']
    tv,vv_,sv=te,ve,.3
    if 'v' not in use: from lag import series; tv,vv_=series(n,'p'); sv=SQ                 # no speed on screen: distance between consecutive positions
    pv=np.isfinite(vv_); pp=np.isfinite(xe)&('p' in use); kn=np.arange(0,N+4,4); NB=len(kn); BB=np.zeros((N,NB)); a_=np.arange(N)/4; j_=a_.astype(int); BB[np.arange(N),j_]=1-(a_-j_); BB[np.arange(N),np.minimum(j_+1,NB-1)]+=a_-j_; D2=(np.eye(NB)-2*np.eye(NB,k=1)+np.eye(NB,k=2))[:NB-2]/(4*dt)/1.2
    LG=delay(n,use); dph=np.zeros(N); wadd=0.
    def lin(q,full=False):
        psi0,k,lv,lp=q; ph=psi0+k*(np.cumsum(w)*dt-.5*w*dt)+dph; A=[np.c_[D2,np.zeros((NB-2,3))]]; b=[np.zeros(NB-2)]; tag=[0]*(NB-2); up=lambda Z:np.c_[Z[:,:N]@BB,Z[:,N:]]
        if imgspeed:
            i=np.where(g)[0]; Z=np.zeros((len(i),N+3)); Z[np.arange(len(i)),i]=1; Z[:,N]=-s[i]; sg=SI*np.where(still[i],.1,1.)*np.sqrt(1+0*i); A.append(up(Z)/sg[:,None]); b.append(np.zeros(len(i))); tag+=[1]*len(i)
        def at(tt):
            u=np.clip((tt-t[0])/dt,0,N-1.001); j=u.astype(int); return j,u-j
        if pv.any(): j,a=at(tv[pv]-lv); Z=np.zeros((pv.sum(),N+3)); q_=np.arange(len(j)); Z[q_,j]=1-a; Z[q_,j+1]+=a; A.append(up(Z)/sv); b.append(vv_[pv]/sv); tag+=[2]*len(j)
        if pp.any():
            j,a=at(te[pp]-lp); CC=np.tril(np.ones((N,N)),-1)[j]; CC[np.arange(len(j)),j]=a; Cx,Cy=CC*np.cos(ph)*dt,CC*np.sin(ph)*dt; pj=ph[j]+a*k*w[j]*dt; o=np.ones(len(j)); z=0*o; sp=SP
            A+= [np.c_[Cx@BB,z,o,z]/sp,np.c_[Cy@BB,z,z,o]/sp]; b+=[(xe[pp]-L*np.cos(pj))/sp,(ye[pp]-L*np.sin(pj))/sp]; tag+=[3]*(2*len(j))
        A=np.vstack(A); b=np.concatenate(b); tag=np.array(tag); W=np.ones(len(b)); reg=np.zeros((3,NB+3)); reg[[0,1,2],[NB,NB+1,NB+2]]=1e-6
        if not pp.any(): A,b=np.vstack([A,reg]),np.r_[b,0,0,0]; tag=np.r_[tag,4,4,4]; W=np.r_[W,1,1,1]
        for _ in range(4): AW=A*W[:,None]; x=np.linalg.solve(AW.T@A+1e-9*np.eye(NB+3),AW.T@b); e=A@x-b; W=np.where(tag==0,1,1/(1+(e/2.5)**2))
        return (x,ph,e,tag,W) if full else e*np.sqrt(W)
    best=None
    P0=[0.]
    if pp.any():                                                             # start heading: rough path from the picture against the positions
        vv=np.interp(t,tv[pv],vv_[pv]); ph=np.cumsum(w)*dt; X=np.cumsum(vv*np.exp(1j*ph))*dt; Q=np.interp(te[pp],t,X.real)+1j*np.interp(te[pp],t,X.imag); Z=xe[pp]+1j*ye[pp]; P0=[np.angle(((Z-Z.mean())*np.conj(Q-Q.mean())).sum())]
    fr=[True,k_fix is None,True,True]; act=[pp.any(),pp.any() and k_fix is None,pv.any() and (imgspeed or pp.any()),pp.any()]; x0=np.array([P0[0],k_fix or 1.,LG,LG]); ix=np.where(act)[0]; sc=np.array([.05,.05,.3,.3])
    def fun(z): q=x0.copy(); q[ix]=z; q[2:]=np.clip(q[2:],-1,4); return np.r_[lin(q),(q[1]-1)/GK,(q[2]-LG)/.1,(q[3]-LG)/.15]
    from multiprocessing.dummy import Pool as TP
    if len(ix):
        o=least_squares(fun,x0[ix],x_scale=sc[ix],diff_step=[2e-2/max(abs(v),1) if False else 1e-2 for v in x0[ix]],max_nfev=10); q=x0.copy(); q[ix]=o.x; J=np.linalg.pinv(o.jac.T@o.jac); se=np.zeros(4); se[ix]=np.sqrt(np.diag(J))
    else: q=x0; se=np.zeros(4)
    if pp.any() and SW>0:                                                        # slow heading corrections (3 s knots, SW rad/s) so that the path follows the stamped positions
        kw=np.arange(0,N+30,30); a_=np.arange(N)/30; j_=a_.astype(int); Bw=np.zeros((N,len(kw))); Bw[np.arange(N),j_]=1-(a_-j_); Bw[np.arange(N),np.minimum(j_+1,len(kw)-1)]+=a_-j_; IB=np.cumsum(Bw,0)*dt; dw=np.zeros(len(kw)); ps=0.
        for _ in range(6):
            x,ph,e,tag,W=lin(q,True); v=BB@x[:NB]; m=np.where(tag==3)[0]; K2=len(m)//2; ep=e[m]*SP; Wp=W[m]; j=np.clip(((te[pp]-q[3]-t[0])/dt),0,N-1).astype(int)
            Jx=np.cumsum((-v*np.sin(ph))[:,None]*IB*dt,0)[j]; Jy=np.cumsum((v*np.cos(ph))[:,None]*IB*dt,0)[j]; h1=np.cumsum(-v*np.sin(ph)*dt)[j][:,None]; h2=np.cumsum(v*np.cos(ph)*dt)[j][:,None]; o1,z1=np.ones((K2,1)),np.zeros((K2,1))
            J=np.vstack([np.c_[Jx,h1,o1,z1],np.c_[Jy,h2,z1,o1]]); P=np.diag(np.r_[np.full(len(kw),1/SW**2),1e-6,1e-9,1e-9]); d=np.linalg.solve(J.T@(J*Wp[:,None])/SP**2+P,-J.T@(Wp*ep)/SP**2-P@np.r_[dw,0,0,0]); dw=dw+d[:len(kw)]; ps+=d[len(kw)]; dph=IB@dw+ps
        wadd=Bw@dw/q[1]
    x,ph,e,tag,W=lin(q,True); x=np.r_[BB@x[:NB],x[NB:]]; v=np.maximum(x[:N],0); v[still]=0; X=np.r_[0,np.cumsum((v*np.cos(ph))[:-1]*dt)]; Y=np.r_[0,np.cumsum((v*np.sin(ph))[:-1]*dt)]
    res=dict(t=t,x=X,y=Y,yaw=ph,v=v,w=q[1]*(w+wadd),h=x[N],q=q,se=se,rate=rate,te=te,ve=ve,xe=xe-x[N+1],ye=ye-x[N+2],pos_rms=np.sqrt(np.mean((e[tag==3]*SP)**2)*2) if (tag==3).any() else np.nan,v_rms=np.sqrt(np.mean((e[tag==2]*sv)**2)) if (tag==2).any() else np.nan)
    return res
if __name__=='__main__':
    n=sys.argv[1]
    for use in sys.argv[2:] or ['vp']:
        z=fuse(n,use); np.savez(f'w/fuse_{n}_{use}.npz',**{k:v for k,v in z.items() if v is not None}); print(n,use,'clock/video rate',z['rate'] and round(z['rate'],4),'height %.3f'%z['h'],'yaw gain %.3f+-%.3f lag speed %.2f pos %.2f s'%(z['q'][1],z['se'][1],*z['q'][2:]),'pos rms %.1f m, speed rms %.2f m/s'%(z['pos_rms'],z['v_rms']),'length %.0f m'%(z['v'].sum()*np.diff(z['t'])[0]),flush=True)
