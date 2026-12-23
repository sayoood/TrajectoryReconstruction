"""Rear-axle path of each Prague clip from image rotation + speed gauge. Cross-check: rotation from the G gauge."""
import numpy as np,csv; from joint import hidden; from scipy.ndimage import gaussian_filter1d as gf
OUT={'chicane':'prag_336-350s','castle':'prag_burg_1498-1553s','archway':'prag_torbogen_1226-1261s','firetrucks':'prag_feuerwehr_1598-1635s'}
def path(w,V):
    p=np.r_[0,np.cumsum((w[1:]+w[:-1])/60)]; pm=(p[1:]+p[:-1])/2; vm=(V[1:]+V[:-1])/60; return np.r_[0,np.cumsum(vm*np.cos(pm))],np.r_[0,np.cumsum(vm*np.sin(pm))],p
def loc(x,y,p,i): c,s=np.cos(p[i]),np.sin(p[i]); dx,dy=x[i:i+151]-x[i],y[i:i+151]-y[i]; return c*dx+s*dy,-s*dx+c*dy
if __name__=='__main__':
  for n,o in OUT.items():
      G=np.load(f'w/ga_{n}.npy'); N=len(G); fr=np.arange(N); t=fr/30; v0=np.where(G[:,0]<.8,0,G[:,0])/3.6; V=np.interp(fr+5,fr,gf(v0,4)); w=np.load(f'w/w355_{n}.npy'); w=np.where(V<.3,0,w)
      bad=hidden(G)          # dot hidden behind the digits
      gx=np.interp(fr,fr[~bad],G[~bad,1]); wg=np.interp(fr-1.5,fr,gf(gx,3)*9.81/np.maximum(gf(v0,4),.5)); ok=(V>1.5)&~bad; wg=np.where(ok,wg,np.nan)
      x,y,p=path(w,V); X,Yy,P=path(np.where(ok,wg,w),V); np.savez(f'w/traj_{n}.npz',x=x,y=y,yaw=p,v=V,w=w,wg=wg)
      with open(f'out2/{o}_trajectory.csv','w',newline='') as f:
          c=csv.writer(f); c.writerow('frame,t_s,x_m,y_m,yaw_rad,speed_ms,yaw_rate_rads,speed_gauge_kmh,g_lat,g_long,g_valid'.split(','))
          for i in range(N): c.writerow([i,'%.4f'%t[i],'%.3f'%x[i],'%.3f'%y[i],'%.5f'%p[i],'%.3f'%V[i],'%.5f'%w[i],'%.1f'%max(G[i,0],0),'%.3f'%G[i,1] if not bad[i] else '','%.3f'%G[i,2] if not bad[i] else '',int(not bad[i])])
      E=[]
      for i in range(0,N-150,5):
          a,b=loc(x,y,p,i),loc(X,Yy,P,i); d=np.hypot(a[0]-b[0],a[1]-b[1]); E.append([d[1:].mean(),d[-1],np.hypot(a[0][-1],a[1][-1])])
      E=np.array(E); L=np.hypot(np.diff(x),np.diff(y)).sum(); q=[np.hypot(*(np.array(path(w*k,V)[:2])[:,-1]-[x[-1],y[-1]])) for k in (.95,1.05)]
      print('%-10s %.0f s %.0f m, turn left %.0f right %.0f net %+.0f deg | rate rms diff %.2f deg/s, turn G/image %.3f | 5 s windows mean %.2f end %.2f max %.2f m | whole clip end gap %.1f m, heading gap %.1f deg | +-5%% focal: end %.1f m | hidden dot %d frames'%(n,N/30,L,np.degrees(w[w>0].sum()/30),np.degrees(-w[w<0].sum()/30),np.degrees(p[-1]),np.degrees(np.sqrt(np.nanmean((w-wg)**2))),np.nansum(abs(wg)*(abs(w)>.05))/np.nansum(np.where(ok,abs(w),0)*(abs(w)>.05)),E[:,0].mean(),E[:,1].mean(),E[:,1].max(),np.hypot(x[-1]-X[-1],y[-1]-Yy[-1]),np.degrees(p[-1]-P[-1]),max(q),bad.sum()))
