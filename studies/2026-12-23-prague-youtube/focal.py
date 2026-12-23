"""One focal length from the turns of all clips: from the image alone, and against the G gauge."""
from joint import *
if __name__=='__main__':
    D={n:load(n) for n in NM}; J=[]
    for n in NM:
        _,T12,v,gx,gy=D[n]
        for k,p,q in T12:
            i=slice(max(k-3,0),k+9); V=v[min(k+10,len(v)-1)]; w=(gx/np.maximum(v,.5))[i].mean()
            if V>2 and abs(w)>.07 and len(p)>60 and abs(gy[i]).max()<1.5: J.append((n,k,p,q,V,w))
    print({n:sum(j[0]==n for j in J) for n in NM}); 
    if len(J)>130: J=[J[i] for i in np.linspace(0,len(J)-1,130).astype(int)]
    Fs=np.array([300,325,350,375,400]); w=np.array([j[5] for j in J])*.4; nm=np.array([j[0] for j in J]); bl=np.array([f'{j[0]}{j[1]//45}' for j in J]); u=np.unique(bl); ix=[np.where(bl==b)[0] for b in u]; rng=np.random.default_rng(0)
    with Pool(4) as P:
        for k1 in (0.,-.04,.04):
            C=np.array([P.map(fixed,[(j[2],j[3],float(f),k1,j[4],.4,479.,167.4) for j in J],chunksize=4) for f in Fs]); c,Y=C[:,:,0],C[:,:,2]
            def fe(i): y=c[:,i].mean(1); m=min(max(y.argmin(),1),len(Fs)-2); p=np.polyfit(Fs[m-1:m+2],y[m-1:m+2],2); return -p[1]/2/p[0] if p[0]>0 else np.nan
            def fy(i): g=(Y[:,i]*w[i]).sum(1)/(w[i]**2).sum(); return np.interp(-1,-g,Fs)
            a=np.arange(len(J)); B=np.array([(fe(z),fy(z)) for z in (np.concatenate([ix[t] for t in rng.integers(len(u),size=len(u))]) for _ in range(200))])
            print('k1 %+.2f cost'%k1,np.round(c.mean(1),4),'epipolar f %.0f [%.0f, %.0f]'%(fe(a),*np.nanpercentile(B[:,0],[5,95])),'| yaw=G/v f %.0f [%.0f, %.0f]'%(fy(a),*np.percentile(B[:,1],[5,95])),{n:(int((nm==n).sum()),round(float(fe(np.where(nm==n)[0]))) if (nm==n).any() and np.isfinite(fe(np.where(nm==n)[0])) else None,round(float(fy(np.where(nm==n)[0])))) for n in NM if (nm==n).any()},flush=True)
