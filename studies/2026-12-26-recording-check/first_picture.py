"""First picture of every recording: head of the MP4 plus its index in a sparse file, decoded by ffmpeg."""
import json,struct,zlib,zipfile,re,subprocess,os; from insp import R; from concurrent.futures import ThreadPoolExecutor as T
def one(o):
    n=o['name'][:-12]; p=f'ff/{n}.jpg'
    if os.path.exists(p): return n,'have'
    f=R(o['id'],o['size']); f.B=1<<22; z=zipfile.ZipFile(f); m=[x for x in z.infolist() if x.filename.startswith('Camera/') and x.filename.endswith('.mp4')][0]
    f.seek(m.header_offset); h=f.read(30); d0=m.header_offset+30+sum(struct.unpack('<HH',h[26:30])); e=d0+m.compress_size; f.seek(d0); head=zlib.decompressobj(-15).decompress(f.read(6<<20)); K=6<<20; f.seek(e-K); b=f.read(K)
    st=lambda p:(lambda a,c:p+4+a if a^c==0xffff and a>0 else None)(*struct.unpack('<HH',b[p:p+4])) if p+4<=len(b) else None
    at=None
    for q in re.finditer(rb'\x00(..)(..)',b[:2<<20],re.S):
        x=q.start()+1; c=0
        while True:
            y=st(x)
            if y is None or y>=len(b): break
            c+=1
            if b[y]&7 or c>12: break
            x=y+1
        if c>=4: at=q.start(); break
    if at is None: return n,'no resume point'
    dz=zlib.decompressobj(-15); t=dz.decompress(b[at:])+dz.flush(); i=-1; r=None
    while (i:=t.find(b'moov',i+1))>=0:
        k=struct.unpack('>I',t[i-4:i])[0]
        if i-4+k==len(t): r=i-4; break
    if r is None: return n,'no moov'
    s=f'ff/{n}.mp4'; g=open(s,'wb'); g.write(head); g.seek(m.file_size-(len(t)-r)); g.write(t[r:]); g.close()
    subprocess.run(['ffmpeg','-v','error','-y','-i',s,'-frames:v','1','-vf','scale=960:-2',p],capture_output=True,timeout=60); os.remove(s); return n,'ok' if os.path.exists(p) else 'decode failed'
def safe(o):
    try: return one(o)
    except Exception as e: return o['name'],repr(e)[:100]
if __name__=='__main__':
    with T(6) as p:
        for r in p.map(safe,json.load(open('inv.json'))): print(*r,flush=True)
