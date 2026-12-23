"""Camera height and horizon from road texture: ground view of frame k against k+n, moved by the measured motion."""
import cv2,sys,numpy as np; from multiprocessing import Pool; from scipy.ndimage import gaussian_filter1d as gf
cv2.setNumThreads(1); L=1.1; f=355.; COL=-1.2/355
X,Y=np.meshgrid(np.arange(9,32,.15),np.arange(-3.2,3.2,.07))
def img(xf,yl,h,row):
    p=-np.arctan(row); a=-np.arctan(COL); xc=xf*np.cos(a)-yl*np.sin(a); yc=xf*np.sin(a)+yl*np.cos(a); z=xc*np.cos(p)+h*np.sin(p); yy=h*np.cos(p)-xc*np.sin(p); return (480-f*yc/z).astype(np.float32),(240+f*yy/z).astype(np.float32)
def setup(n,ks):
    global g,x,y,psi,V,KS; G=np.load(f'w/ga_{n}.npy'); v=gf(np.where(G[:,0]<.8,0,G[:,0])/3.6,3); N=len(v); V=np.interp(np.arange(N)+5,np.arange(N),v); w=np.load(f'w/w355_{n}.npy'); psi=np.r_[0,np.cumsum((w[1:]+w[:-1])/60)]; pm=(psi[1:]+psi[:-1])/2; vm=(V[1:]+V[:-1])/60; x=np.r_[0,np.cumsum(vm*np.cos(pm))]+L*np.cos(psi); y=np.r_[0,np.cumsum(vm*np.sin(pm))]+L*np.sin(psi)
    KS=[(k,int(np.clip(round(5./max(V[k],1)*30),6,24))) for k in ks if V[k]>3]; need={a for k,n_ in KS for a in (k,k+n_)}; g={}; c=cv2.VideoCapture(f'src/{n}.mp4'); i=0
    while True:
        if i in need: g[i]=cv2.cvtColor(c.read()[1],cv2.COLOR_BGR2GRAY).astype(np.float32)
        elif not c.grab(): break
        i+=1
        if i>max(need): break
def ev(a):
    h,row=a; r=[]
    for k,n in KS:
        j=k+n; c,s=np.cos(psi[k]),np.sin(psi[k]); Xw=x[k]+c*X-s*Y; Yw=y[k]+s*X+c*Y; c,s=np.cos(psi[j]),np.sin(psi[j]); xj=c*(Xw-x[j])+s*(Yw-y[j]); yj=-s*(Xw-x[j])+c*(Yw-y[j]); u0,v0=img(X,Y,h,row); u1,v1=img(xj,yj,h,row); ok=(v0<207)&(v1<207)&(xj>5)
        if ok.sum()<400: r.append(np.nan); continue
        A,B=(cv2.remap(g[q],uu,vv,cv2.INTER_LINEAR) for q,uu,vv in ((k,u0,v0),(j,u1,v1))); A,B=(q-cv2.GaussianBlur(q,(0,0),9) for q in (A,B)); A,B=A[ok],B[ok]; A,B=(np.clip(q-q.mean(),-25,25) for q in (A,B)); r.append((A*B).sum()/np.sqrt((A*A).sum()*(B*B).sum()+1e-9))
    return r
if __name__=='__main__':
    n=sys.argv[1]; setup(n,range(int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))); J=[(h,r) for h in np.arange(1.0,1.75,.1) for r in np.arange(-.225,-.183,.0035)]
    with Pool(4) as P: Q=np.array(P.map(ev,J,chunksize=4))
    M=np.nanmean(Q,1); J=np.array(J); o=np.argsort(-M)[:4]; print(n,'pairs',len(KS),'best',[(round(J[i,0],2),round(J[i,1],4),round(float(M[i]),3)) for i in o])
    rng=np.random.default_rng(0); b=[J[np.nanmean(Q[:,rng.integers(0,Q.shape[1],Q.shape[1])],1).argmax()] for _ in range(200)]; print('   bootstrap h %.2f-%.2f row %.4f..%.4f'%(*np.percentile([z[0] for z in b],[5,95]),*np.percentile([z[1] for z in b],[5,95])))
    for h in (1.2,1.3,1.4,1.5): 
        m=abs(J[:,0]-h)<.01; i=np.where(m)[0][M[m].argmax()]; print('   h %.1f row %.4f ncc %.3f'%(h,J[i,1],M[i]),'dist at rows 200/190/180: %.1f %.1f %.1f m'%tuple(h/((z-240)/f-J[i,1]) for z in (200,190,180)))
