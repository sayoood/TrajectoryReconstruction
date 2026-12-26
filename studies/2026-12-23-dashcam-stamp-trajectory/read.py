"""Stamp text every 0.2 s -> speed, position, clock. usage: read.py CLIP"""
import sys,re,pickle,cv2,numpy as np; from multiprocessing import Pool
n=sys.argv[1]; O=None
SP=re.compile(r'(?<![\d.])(\d{1,3})\s*(mph|kph|km/?h)',re.I); CL=re.compile(r'(\d{1,2})[:.](\d{2})[:.](\d{2})')
D5=re.compile(r'([NS])\s*[:;.]?\s*(-?\d{1,2})\s*\.\s*(\d{3,6})\D{0,3}([EW])\s*[:;.]?\s*(-?\d{1,3})\s*\.\s*(\d{3,6})',re.I)
DM=re.compile(r"([NS])\s*(\d{1,2})\D{1,2}(\d{1,2})\.(\d{3})\D{0,4}([EW])\s*(\d{1,3})\D{1,2}(\d{1,2})\.(\d{3})",re.I)
def parse(x):
    x=re.sub(r'(?<![\w.])[OQDo](?=\s*(?:mph|kph|km))','0',x,flags=re.I); r=dict(x=x,v=np.nan,lat=np.nan,lon=np.nan,s=-1); 
    q=SP.search(x[x.rfind('W')+1:] if False else x)
    if q: r['v']=int(q[1][-3:])/(2.23694 if q[2].lower()=='mph' else 3.6)
    q=CL.search(x); 
    if q: r['s']=int(q[1])*3600+int(q[2])*60+int(q[3])
    q=D5.search(x)
    if q: r['lat']=float(q[2]+'.'+q[3])*(1 if q[1].upper()=='N' else -1); r['lon']=float(q[5]+'.'+q[6])*(1 if q[4].upper()=='E' else -1)
    else:
        q=DM.search(x)
        if q: r['lat']=(int(q[2])+float(q[3]+'.'+q[4])/60)*(1 if q[1].upper()=='N' else -1); r['lon']=(int(q[6])+float(q[7]+'.'+q[8])/60)*(1 if q[5].upper()=='E' else -1)
    return r
def f(a):
    global O
    if O is None:
        from rapidocr_onnxruntime import RapidOCR; O=RapidOCR(intra_op_num_threads=1,inter_op_num_threads=1,det_limit_side_len=1280,det_limit_type='max')
    im=cv2.imdecode(np.frombuffer(a[1],np.uint8),1); im=cv2.copyMakeBorder(im,12,12,0,0,cv2.BORDER_REPLICATE); q,_=O(im,use_cls=False); q=sorted(q or [],key=lambda z:(round(np.mean([p[1] for p in z[0]])/22),z[0][0][0])); return dict(parse(' '.join(z[1] for z in q)),k=a[0])
if __name__=='__main__':
    P=pickle.load(open(f'w/prep_{n}.pkl','rb'))
    with Pool(4) as p: R=p.map(f,P['st'],chunksize=8)
    pickle.dump(R,open(f'w/read_{n}.pkl','wb')); N=len(R); print(n,N,'crops; speed %.3f position %.3f clock %.3f'%tuple(np.mean([np.isfinite(r['v']) for r in R])if q==0 else np.mean([np.isfinite(r['lat']) for r in R]) if q==1 else np.mean([r['s']>=0 for r in R]) for q in range(3)),'|',R[5]['x'],'|',R[-5]['x'])
