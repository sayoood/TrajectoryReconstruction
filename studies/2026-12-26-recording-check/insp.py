"""Remote check of every recording zip without a full download: directory, sensor files, GNSS table, video header."""
import sys,io,csv,json,struct,subprocess,zipfile,numpy as np
from concurrent.futures import ThreadPoolExecutor as T
class R(io.RawIOBase):
    B=1<<19
    def __init__(s,i,n): s.u=f'https://drive.usercontent.google.com/download?id={i}&export=download&confirm=t'; s.n=n; s.p=0; s.c={}
    def seekable(s): return True
    def readable(s): return True
    def seek(s,o,w=0): s.p=o if w==0 else s.p+o if w==1 else s.n+o; return s.p
    def tell(s): return s.p
    def block(s,a,b):
        for _ in range(4):
            q=subprocess.run(['curl','-sS','-L','-f','--max-time','40','-r',f'{a}-{b}',s.u],capture_output=True).stdout
            if len(q)==b-a+1: return q
        raise IOError(f'range {a}-{b}: {len(q)} bytes')
    def read(s,k=-1):
        if k is None or k<0: k=s.n-s.p
        k=min(k,s.n-s.p); o=b''
        while k>0:
            i=s.p//s.B
            if i not in s.c: s.c[i]=s.block(i*s.B,min((i+1)*s.B,s.n)-1)
            x=s.c[i][s.p-i*s.B:][:k]; o+=x; s.p+=len(x); k-=len(x)
        return o
def boxes(rd,a,e):
    while a+8<=e:
        n,t=struct.unpack('>I4s',rd(a,8)); h=8
        if n==1: n=struct.unpack('>Q',rd(a+8,8))[0]; h=16
        if n==0: n=e-a
        yield t.decode('latin1'),a+h,a+n,n
        if n<8: return
        a+=n
def video(f,z,m):
    f.seek(m.header_offset); h=f.read(30); d0=m.header_offset+30+sum(struct.unpack('<HH',h[26:30])); e=d0+m.compress_size
    if m.compress_type!=0: return dict(err='compressed video')
    rd=lambda a,k:(f.seek(a),f.read(k))[1]; o=dict(bytes=m.file_size); top=[]
    for t,a,b,n in boxes(rd,d0,e):
        top.append(t)
        if b>e: o['trunc']=f'{t} box ends {b-e} bytes after the file'
        if t=='moov':
            for t1,a1,b1,_ in boxes(rd,a,b):
                if t1!='trak': continue
                for t2,a2,b2,_ in boxes(rd,a1,b1):
                    if t2!='mdia': continue
                    ts=hd=None
                    for t3,a3,b3,_ in boxes(rd,a2,b2):
                        if t3=='mdhd': x=rd(a3,36); ts=struct.unpack('>IQ',x[20:32]) if x[0]==1 else struct.unpack('>II',x[12:20])
                        if t3=='hdlr': hd=rd(a3+8,4)
                        if t3=='minf' and hd==b'vide':
                            for t4,a4,b4,_ in boxes(rd,a3,b3):
                                if t4=='stbl':
                                    for t5,a5,b5,_ in boxes(rd,a4,b4):
                                        if t5=='stsz': o['frames']=struct.unpack('>I',rd(a5+8,4))[0]
                                        if t5=='stsd': x=rd(a5+8,86); o['codec']=x[4:8].decode('latin1'); o['w'],o['h']=struct.unpack('>HH',x[32:36])
                            o['dur']=ts[1]/ts[0]
        if len(top)>12: break
    o['top']=top
    if 'dur' in o and o.get('frames'): o['fps']=round(o['frames']/o['dur'],2)
    if 'moov' not in top: o['err']='no moov index: video cannot be opened'
    return o
def one(l):
    k,i,n,sz=l.split('\t'); sz=int(sz); o=dict(name=n,id=i,size=sz,kind=k)
    try:
        f=R(i,sz); z=zipfile.ZipFile(f); M={m.filename:m for m in z.infolist()}; o['members']={a:m.file_size for a,m in M.items()}
        for a,m in M.items():
            b=a.split('/')[-1]
            if b in ('Location.csv','Metadata.csv','Annotation.csv','LocationGps.csv') and m.file_size: open(f'loc/{n[:-4]}__{b}','wb').write(z.read(a))
            if b.lower().endswith('.mp4'): o.setdefault('video',[]).append(video(f,z,m))
    except Exception as e: o['error']=f'{type(e).__name__}: {e}'
    return o
if __name__=='__main__':
    L=[l for l in open('ids.tsv').read().split('\n') if l.startswith('D')]
    with T(12) as p: r=list(p.map(one,L))
    json.dump(r,open('inv.json','w'),indent=1)
    for o in sorted(r,key=lambda o:o['name'][-30:]): print(o['name'][:-12],round(o['size']/1e9,2),o.get('error',''),[ {k:(round(v,1) if isinstance(v,float) else v) for k,v in w.items() if k!='bytes'} for w in o.get('video',[])],len(o.get('members',{})))
