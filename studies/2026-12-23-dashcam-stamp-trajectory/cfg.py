"""Per clip, in the 960 x 540 working image: scene = polygon with moving scenery (no hood, stamp, dash), road = (y0,y1,x0,x1) patch of own lane, stamp = (x0,y0,x1,y1) as fractions."""
OWN=dict(scene=[[0,15],[959,15],[959,385],[0,385]],road=(300,388,250,710),stamp=(.2,.95,.95,1.),f=640.,h=1.3,L=2.,units='mph')
C={**{'own_'+s:dict(OWN) for s in 'abcd'}}

C['brt']=dict(scene=[[0,48],[959,48],[959,290],[880,290],[860,400],[500,400],[100,400],[95,340],[0,330]],road=(300,398,300,660),stamp=[(0,.92,.36,1.),(.70,0,1.,.05)],f=520.,h=2.3,L=3.,units='mph')
C['roadcamz']=dict(scene=[[0,0],[959,0],[959,425],[480,455],[0,425]],road=(320,440,300,660),stamp=(.28,.93,.82,1.),f=520.,h=1.4,L=1.7)
C['dcd']=dict(scene=[[0,0],[959,0],[959,440],[480,455],[0,440]],road=(330,445,300,660),stamp=(.12,.955,.80,1.),f=520.,h=1.35,L=1.7,units='mph')
def crop(im,st):
    """stamp boxes cut out and stacked"""
    import numpy as np,cv2
    h,w=im.shape[:2]; B=[im[int(b*h):int(np.ceil(e*h)),int(a*w):int(d*w)] for a,b,d,e in ([st] if isinstance(st[0],(int,float)) else st)]
    if h<1000: B=[cv2.resize(x,None,fx=1080/h,fy=1080/h,interpolation=cv2.INTER_CUBIC) for x in B]
    W=max(x.shape[1] for x in B); return np.vstack([cv2.copyMakeBorder(x,0,14 if len(B)>1 else 0,0,W-x.shape[1],cv2.BORDER_CONSTANT) for x in B])
