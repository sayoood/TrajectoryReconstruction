import numpy as np,sys
from scipy.ndimage import gaussian_filter1d as gf
G=np.load('gt.npy'); gi={int(f):i for i,f in enumerate(G[:,0])}
d=np.load(sys.argv[1]); k=float(sys.argv[2]) if len(sys.argv)>2 else 1.
seg,f0,f1,r=d['seg'],d['f0'],d['f1'],d['r']
allE=[]
for s in 'abcd':
    m=seg==s; mid=((f0[m]+f1[m])/2); dt=3*0.03333
    fr=f1[m]; ok=np.array([int(x) in gi for x in fr]); 
    g=np.array([G[gi[int(x)]] if int(x) in gi else np.full(157,np.nan) for x in fr])
    tm=g[:,1]
    v=g[:,2].copy(); v[~np.isfinite(v)]=0; w_gt=g[:,3]
    w=r[m][:,1]/dt*k                      # yaw rate, left +
    w_mid=w.copy(); w=np.interp(np.arange(len(w)),np.arange(len(w))-.5,w)
    LAG=int(float(sys.argv[3])*10) if len(sys.argv)>3 else 0; vd=np.round(v*3.6)/3.6; vd=np.r_[np.full(LAG,vd[0]),vd[:len(vd)-LAG]]                 # what an on-screen whole-km/h gauge shows
    w=np.where(vd<.5,0,w); ws=gf(w,2.0)
    e=ws-w_gt; o=np.isfinite(e)
    print(s,'n',o.sum(),'v km/h med %.0f'%np.nanmedian(v*3.6),'yawrate RMSE %.2f deg/s'%np.degrees(np.sqrt(np.nanmean(e**2))),'bias %.3f'%np.degrees(np.nanmean(e)),'gain %.3f'%np.polyfit(w_gt[o],ws[o],1)[0],'R2 %.4f'%(1-np.nansum(e**2)/np.nansum((w_gt-np.nanmean(w_gt))**2)), 'heading drift end %.1f deg of |turn| %.0f'%(np.degrees(np.nansum(e)*dt),np.degrees(np.nansum(abs(w_gt))*dt)))
    vs=gf(vd,2.0)
    N=len(ws)
    for i in range(N-51):
        if not o[i:i+51].all(): continue
        def roll(V,Wr):
            psi=np.r_[0,np.cumsum((Wr[i:i+50]+Wr[i+1:i+51])/2*.1)]; pm=(psi[1:]+psi[:-1])/2; vm=(V[i:i+50]+V[i+1:i+51])/2
            return np.r_[0,np.cumsum(vm*np.cos(pm)*.1)],np.r_[0,np.cumsum(vm*np.sin(pm)*.1)],psi
        x,y,p=roll(vs,ws); X,Y,Pz=g[i,4:55],g[i,55:106],g[i,106:157]
        x0,y0,_=roll(np.full(N,vs[i]),np.zeros(N))
        D=np.hypot(x-X,y-Y); D0=np.hypot(x0-X,y0-Y)
        ex=(x-X)*np.cos(Pz)+(y-Y)*np.sin(Pz); ey=-(x-X)*np.sin(Pz)+(y-Y)*np.cos(Pz)
        allE.append([D[1:21].mean(),D[1:].mean(),D[-1],abs(ex[-1]),abs(ey[-1]),abs(np.degrees(p[-1]-Pz[-1])),D0[1:21].mean(),D0[1:].mean(),abs(np.degrees(Pz[-1])),X[-1]])
A=np.array(allE); n='ADE0-2 ADE0-5 FDE5 along5 cross5 head5'.split()
turn=A[:,8]>20
for nm,m in (('all',slice(None)),('turning>20deg/5s',turn)):
    print(nm,len(A[m]),'|',' '.join(f'{a} {A[m][:,j].mean():.2f}(p95 {np.percentile(A[m][:,j],95):.2f})' for j,a in enumerate(n)),'| const-v straight ADE2 %.2f ADE5 %.2f'%(A[m][:,6].mean(),A[m][:,7].mean()),'| path5s %.0f m'%A[m][:,9].mean())
