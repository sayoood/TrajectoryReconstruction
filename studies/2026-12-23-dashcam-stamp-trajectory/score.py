"""own_* clips against the sensor trajectory: 5 s windows. usage: score.py CLIP use..."""
import sys,numpy as np
n=sys.argv[1]; G=np.load('WORK/yt/gt.npy'); F0={'a':15234,'b':22437,'c':35042,'d':40445}[n[-1]]
for use in sys.argv[2:]:
    z=np.load(f'w/fuse_{n}_{use}.npz'); E=[]
    for g in G:
        k=(g[0]-F0)/30
        if k<z['t'][0] or k+5>z['t'][-1] or (g[0]-F0)%6: continue
        tt=k+np.arange(51)*.1; x,y,p=[np.interp(tt,z['t'],z[a]) for a in ('x','y','yaw')]; c,s=np.cos(p[0]),np.sin(p[0]); x,y=x-x[0],y-y[0]; X=c*x+s*y; Y=-s*x+c*y; d=np.hypot(X-g[4:55],Y-g[55:106]); E.append((d[1:].mean(),d[-1],abs(X[-1]-g[54]),abs(Y[-1]-g[105]),abs(np.degrees(p[-1]-p[0]-g[156]))
          ,abs(np.degrees(g[156])),abs(np.interp(k,z['t'],z['v'])-g[2])))
    E=np.array(E); m=E[:,5]>20
    print(n,use,'windows',len(E),'mean over 5 s %.2f m, at 5 s %.2f (p95 %.2f) m, along %.2f across %.2f, heading %.2f deg | turning n=%d: %.2f / %.2f m | speed err %.2f m/s'%(*E[:,:2].mean(0),np.percentile(E[:,1],95),*E[:,2:5].mean(0),m.sum(),*(E[m][:,:2].mean(0) if m.any() else (0,0)),E[:,6].mean()))
