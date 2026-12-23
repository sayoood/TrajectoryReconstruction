"""Yaw rate per clip (writes w/w355_*.npy); checks the G gauge against braking and turning."""
from joint import *
def job(a): return fixed(a)
if __name__=='__main__':
    D={n:load(n) for n in NM}; J=[(n,k0,p,q) for n in NM for k0,k1_,p,q in D[n][0] if len(p)>40 and D[n][2][k0]>.8]
    print(len(J)); W={}
    with Pool(4) as P:
        R=np.array(P.map(job,[(p,q,355.,-.02,D[n][2][min(k+5,len(D[n][2])-1)],.1,479.,167.4) for n,k,p,q in J],chunksize=20))
    for n in NM:
        s=np.array([j[0]==n for j in J]); km=np.array([j[1]+1.5 for j in J])[s]; N=len(D[n][2]); w=np.interp(np.arange(N),km,gf(R[s,2]/.1,2.)); w[D[n][2]<.8]*=0; np.save(f'w/w355_{n}.npy',w)
        v,gx,gy=D[n][2:]; t=np.arange(N)/30; V=np.interp(np.arange(N)+4,np.arange(N),v); dv=np.gradient(gf(v,3),t); m=(v>1.5); m[:8]=m[-8:]=False
        b=max((np.corrcoef(np.roll(dv,-l)[m],gy[m])[0,1],l) for l in range(0,16)); A=np.c_[np.roll(dv,-b[1])[m],np.ones(m.sum())]; so=np.linalg.lstsq(A,gy[m],rcond=None)[0]
        lat=[]
        for l in range(-2,9):
            X=(w*V)[m]; Yy=np.interp(np.arange(N)-l,np.arange(N),gx)[m]; A2=np.c_[X,np.ones(len(X))]; z=np.linalg.lstsq(A2,Yy,rcond=None); rr=Yy-A2@z[0]; lat.append((rr.std(),l,z[0][0],z[0][1],np.corrcoef(X,Yy)[0,1]))
        b2=min(lat); g0=((w*V)[m]*np.interp(np.arange(N)-b2[1],np.arange(N),gx)[m]).sum()/((w*V)[m]**2).sum()
        print(f'{n:10s} long: corr {b[0]:.2f} lag {b[1]} gain {so[0]:.2f} offset {so[1]:+.2f} | lat: lag {b2[1]} gain {b2[2]:.3f} crossfall {b2[3]:+.2f} m/s2 ({np.degrees(b2[3]/9.81):+.1f} deg) resid {b2[0]:.2f} corr {b2[4]:.3f} (gain without offset {g0:.3f}) lat acc range {X.min():.1f}..{X.max():.1f}, turn total {np.degrees(np.trapezoid(w,t)):+.0f} deg')
