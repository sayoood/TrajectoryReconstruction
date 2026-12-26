"""Focal length (px at 960 wide) from the video alone: the value with the smallest leftover error in turning pairs. usage: focal.py CLIP"""
import sys,os,pickle,subprocess,numpy as np; n=sys.argv[1]; sys.argv=['motion',n]; import motion as mo; from multiprocessing import Pool
Fs=np.array([330,380,430,480,530,590,650,720,800,900.])
def job(x): mo.f=x[2]; return mo.free(x[:2])[[7,1]]
if __name__=='__main__':
    P=pickle.load(open(f'w/prep_{n}.pkl','rb')); T=[t for t in P['T'] if len(t[2])>80]; px=np.array([abs(np.median((t[3]-t[2])[:,0])) for t in T]); i=np.argsort(-px)[:min(len(T)//6,220)]; i.sort(); k=np.array([T[a][0] for a in i])
    with Pool(4) as p: R=np.array(p.map(job,[(T[a][2],T[a][3],f) for f in Fs for a in i],chunksize=20)).reshape(len(Fs),len(i),2)
    c=R[:,:,0]; c=np.minimum(c,np.nanpercentile(c,97)); 
    def fit(j): y=np.nanmean(c[:,j],1); a=min(max(int(y.argmin()),1),len(Fs)-2); q=np.polyfit(np.log(Fs[a-1:a+2]),y[a-1:a+2],2); return float(np.exp(np.clip(-q[1]/2/q[0],np.log(300),np.log(1000))))
    b=k//int(P['fps']*3); u=np.unique(b); rng=np.random.default_rng(0); bs=[fit(np.concatenate([np.where(b==z)[0] for z in rng.choice(u,len(u))])) for _ in range(300)]
    print(n,'focal %.0f px [%.0f, %.0f] from %d turning pairs in %d passages (field of view %.0f deg)'%(fit(np.arange(len(i))),*np.percentile(bs,[5,95]),len(i),len(u),2*np.degrees(np.arctan(480/fit(np.arange(len(i)))))),'cost',np.round(np.nanmean(c,1),4))
