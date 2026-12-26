"""The camera MP4 is deflated inside the zip. Its index (moov) sits at the end: resume the deflate stream from a stored block near the tail and read it."""
import json,struct,zlib,zipfile,re; from insp import R,boxes; from concurrent.futures import ThreadPoolExecutor as T
def one(o):
    f=R(o['id'],o['size']); z=zipfile.ZipFile(f); m=[x for x in z.infolist() if x.filename.startswith('Camera/') and x.filename.endswith('.mp4')][0]
    f.seek(m.header_offset); h=f.read(30); d0=m.header_offset+30+sum(struct.unpack('<HH',h[26:30])); e=d0+m.compress_size; K=min(24<<20,m.compress_size); f.seek(e-K); b=f.read(K); r=dict(size=m.file_size)
    def stored(p):                                                  # p: offset of LEN
        if p+4>len(b): return None
        a,c=struct.unpack('<HH',b[p:p+4]); return p+4+a if a^c==0xffff and a>0 else None
    best=None
    for q in re.finditer(rb'\x00(..)(..)',b[:3<<20],re.S):
        p=q.start()+1; c=0; x=p; seq=[]
        while True:
            y=stored(x)
            if y is None or y>=len(b): break
            seq.append((x+4,y)); c+=1
            if b[y]&7!=0: x=None; last=y; break
            x=y+1; last=y
            if c>40: break
        if c>=4: best=(p-1,); break
    if not best: r['err']='no resume point'; return o['name'],r
    dz=zlib.decompressobj(-15); t=dz.decompress(b[best[0]:])+dz.flush(); r['eof']=dz.eof; end=len(t); i=-1; res=None
    while True:
        i=t.find(b'moov',i+1)
        if i<0: break
        n=struct.unpack('>I',t[i-4:i])[0]
        if n>1000 and i-4+n<=end+8: res=i-4; break
    r['tail']=len(t); 
    if res is None: r['err']='no moov in the last %d MB'%(len(t)>>20); return o['name'],r
    rd=lambda a,k:t[a:a+k]; n=struct.unpack('>I',t[res:res+4])[0]; r['after_moov']=end-res-n
    for t1,a1,b1,_ in boxes(rd,res+8,res+n):
        if t1!='trak': continue
        ts=hd=None; q={}
        for t2,a2,b2,_ in boxes(rd,a1,b1):
            if t2!='mdia': continue
            for t3,a3,b3,_ in boxes(rd,a2,b2):
                if t3=='mdhd': x=rd(a3,36); ts=struct.unpack('>IQ',x[20:32]) if x[0]==1 else struct.unpack('>II',x[12:20])
                if t3=='hdlr': hd=rd(a3+8,4).decode()
                if t3=='minf':
                    for t4,a4,b4,_ in boxes(rd,a3,b3):
                        if t4=='stbl':
                            for t5,a5,b5,_ in boxes(rd,a4,b4):
                                if t5=='stsz': q['n']=struct.unpack('>I',rd(a5+8,4))[0]
                                if t5=='stsd': x=rd(a5+8,86); q['codec']=x[4:8].decode('latin1'); q['wh']=struct.unpack('>HH',x[32:36])
        if hd=='vide': r.update(q,dur=ts[1]/ts[0],fps=q['n']/(ts[1]/ts[0]))
    return o['name'],r
if __name__=='__main__':
    import sys; I=json.load(open('inv.json')); I=I[:int(sys.argv[1])] if len(sys.argv)>1 else I
    def safe(o):
        try: return one(o)
        except Exception as e: return o['name'],dict(err=repr(e)[:80])
    with T(6) as p: res=dict(p.map(safe,I))
    json.dump(res,open('tail.json','w'),indent=1); [print(k[:-12],{a:(round(v,2) if isinstance(v,float) else v) for a,v in r.items()}) for k,r in res.items()]
