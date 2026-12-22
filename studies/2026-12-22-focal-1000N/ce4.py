import re,sys; s=open('tools/chain_eval_n.py').read(); i=s.index("C=[(f'f{f"); j=s.index("for k,p,M in C:")
s=s[:i]+"C=[(n,(785.,h,v,Y(y)),MN) for n,h,v,y in (('new 785/1.163/544.5/-8.85',1.163,544.5,-8.85),)]+[('old 700/1.30/544/-9.6',(700.,1.3,544.,Y(-9.6)),MN)]\n"+s[j:s.index("a=np.arange(len(O)); B=")]
s+="""
for k,p,M in C:
    d=np.degrees(np.arctan((pred(p,M,O)[0][:,0]-960)/p[0])-np.arctan((O[:,4]-960)/p[0])); B=[]
    for _ in range(300):
        j=np.concatenate([ix[a] for a in rng.integers(len(u),size=len(u))]); B.append((np.median(abs(d[j])),np.median(sg[j]*d[j])))
    print('   direction',k,'|err| %.2f deg [%.2f, %.2f], inward %+.2f [%+.2f, %+.2f]'%(np.median(abs(d)),*np.percentile([b[0] for b in B],[5,95]),np.median(sg*d),*np.percentile([b[1] for b in B],[5,95])))
"""
exec(s)
