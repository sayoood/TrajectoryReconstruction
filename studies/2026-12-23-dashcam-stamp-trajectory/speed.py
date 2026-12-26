"""Speed / camera height every 0.1 s from the road surface alone (no stamp). usage: speed.py CLIP [horizon shift px]"""
import sys,numpy as np; from bev import *
GR=np.arange(0,34,.1)
def job(a):
    k,rv,n,S,K=a; G=np.load(f'w/road_{n}.npy',mmap_mode='r'); lo,hi=max(k-15,0),min(k+18,len(G)); bg=G[lo:hi:2].astype(np.float32).mean(0); R=lambda m:cv2.Rodrigues(np.asarray(rv,float)*m/K)[0]; tot=np.zeros(len(GR)); cnt=np.zeros(len(GR)); g=lambda i:G[i].astype(np.float32)-bg; A={}
    for i,m in ((k,1),(k+1,1),(k+2,1),(k,3),(k,2),(k+1,2)):
        if i+m>=len(G): continue
        if i not in A: A[i]=feat(strip(g(i),S))
        a_,oa=A[i]; b,ob=feat(strip(g(i+m),S,R(m))); N=len(S['z']); q=[]
        for u in range(int(1.15*(1 if m>1 else .98)/S['dz'])+1):
            p,w,o=a_[u:],b[:N-u],oa[u:]&ob[:N-u]; c=o.sum(); q.append((p*w*o).sum()/np.sqrt((p*p*o).sum()*(w*w*o).sum()+1e-9) if c>.15*o.size and c>400 else np.nan)
        q=np.array(q); s=np.arange(len(q))*S['dz']*30/m; ok=np.isfinite(q); z=np.interp(GR,s[ok],q[ok],right=np.nan) if ok.sum()>5 else np.full(len(GR),np.nan); w=np.isfinite(z); wt=np.sqrt(m); tot[w]+=wt*z[w]; cnt[w]+=wt
    return np.where(cnt>0,tot/np.maximum(cnt,.1),-.05)
def viterbi(Z,step=4,lam=.02):
    N,M=Z.shape; C=Z[0].copy(); B=np.zeros((N,M),np.int16)
    for i in range(1,N):
        best=np.full(M,-1e9); arg=np.zeros(M,int)
        for d in range(-step,step+1):
            c=np.full(M,-1e9); 
            if d>=0: c[d:]=C[:M-d]-lam*abs(d)
            else: c[:d]=C[-d:]-lam*abs(d)
            u=c>best; best[u]=c[u]; arg[u]=d
        C=best+Z[i]; B[i]=arg
    p=[int(C.argmax())]
    for i in range(N-1,0,-1): p.append(p[-1]-B[i][p[-1]])
    return np.array(p[::-1])
if __name__=='__main__':
    n=sys.argv[1]; hor=float(sys.argv[2]) if len(sys.argv)>2 else 0.; M=np.load(f'w/mot_{n}.npz'); f=float(M['f']); S=setup(n,f,M['F'],hor); K=round(float(M['dt'])*30); k0=(M['k']-K/2).astype(int); r=np.nan_to_num(M['r'][:,:3]); r[abs(r[:,1])>.1]=0
    with Pool(int(sys.argv[3]) if len(sys.argv)>3 else 4) as p: Z=np.array(p.map(job,[(k,x,n,S,K) for k,x in zip(k0,r)],chunksize=20))
    still=np.nan_to_num(M['r'][:,5],nan=0)<.12; Z[:,:15]=-.05; Z[still]=0; Z[still,0]=1; j=viterbi(Z,4,.05); s=GR[j]; c=Z[np.arange(len(j)),j]; q=np.clip(j,1,len(GR)-2); a,b,d=Z[np.arange(len(j)),q-1],Z[np.arange(len(j)),q],Z[np.arange(len(j)),q+1]; s=s+np.where((j>0)&(a-2*b+d<-1e-6),np.clip(.5*(a-d)/(a-2*b+d+1e-12),-1,1)*.1,0)
    np.savez(f'w/spd_{n}.npz',s=s,c=c,k=M['k'],Z=Z.astype(np.float16)); print(n,'match along the found speed: median %.2f, below 0.1 in %.0f %%'%(np.median(c),100*np.mean(c<.1)))
    if n.startswith('own'):
        G=np.load('WORK/yt/gt.npy')[:,:4]; v=np.interp(M['k']+{'a':15234,'b':22437,'c':35042,'d':40445}[n[-1]],G[:,0],G[:,2]); m=v>2.5; h=np.median(v[m]/np.maximum(s[m],.1)); e=(s*h-v)[m]; print('  against true speed: h %.3f, rms %.2f m/s, median abs %.2f, >1.5 m/s off in %.1f %%'%(h,np.sqrt((e**2).mean()),np.median(abs(e)),100*np.mean(abs(e)>1.5)))
