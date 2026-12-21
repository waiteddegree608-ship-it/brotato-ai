"""Read wave-start HUD digits from completed window recordings only."""
import csv, sys, json, statistics
from pathlib import Path
import numpy as np
import cv2
from audit48 import read
from cv_bot.carbon_vision import CarbonVision
cv2.setNumThreads(1)
ROOT = Path('takeover_backup/night51')
def glyphs(f,y):
    crop = np.min(f[y-3:y+26,58:159],axis=-1)
    mask = (crop>160).astype(np.uint8)
    boxes = sorted(tuple(map(int,b)) for b in cv2.connectedComponentsWithStats(mask)[2][1:]
                  if 11<=b[2]<=18 and 21<=b[3]<=25 and abs(b[1]-3)<=2)
    if not boxes or abs(boxes[0][0]-4)>2 or any(not 15<=b[0]-a[0]<=21 for a,b in zip(boxes,boxes[1:])):
        return []
    return [cv2.resize(mask[t:t+h,l:l+w],(16,23),interpolation=cv2.INTER_NEAREST) for l,t,w,h,_ in boxes]
def templates():
    # Verified by eye at #50 wave 5..12, before the first pickup.
    tiles=cv2.imread('bank50.png')
    alphabet={}
    for i,pair in enumerate([(68,46),(141,85),(230,89),(208,100),(206,55),(234,399),(295,584),(415,674)]):
        x=225+(i%2)*450;y=(i//2)*210
        f=tiles[y:y+210,x:x+225]
        for val,pos in zip(pair,(136,181)):
            digits=glyphs(f,pos)
            assert len(digits)==len(str(val)),(val,len(digits))
            for digit,mask in zip(str(val),digits):
                alphabet.setdefault(digit,[]).append(mask)
    assert len(alphabet)==10
    return alphabet
ALPHABET=templates()
def amount(f,y):
    gs = glyphs(f,y)
    if not gs:return None
    value=''
    for g in gs:
        scores=sorted((min(np.count_nonzero(g!=m) for m in ms),c) for c,ms in ALPHABET.items())
        if scores[0][0]>40 or scores[1][0]-scores[0][0]<10:return None
        value+=scores[0][1]
    return int(value)
def data(n):
    js,path=read(n)
    if not js or js[-1]['event']!='end':return []
    rows=[];vis=CarbonVision()
    c=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    for j in js:
        if j.get('action')!='go' or j['wave']>=js[-1]['wave']:continue
        wave=j['wave']+1
        c.set(0,(j['t']+1.25)*1000)
        prev=None;pair=(None,None)
        for k in range(190):
            if not c.grab():break
            if k%3:continue
            ok,f=c.retrieve()
            if not ok:break
            vis.set_last_command(0.,0.)
            if not vis.is_combat_frame(cv2.resize(f,(640,400),interpolation=0)):continue
            g,b=amount(f,136),amount(f,181)
            if g is not None and b is not None and prev==(g,b):
                pair=prev;break
            prev=(g,b)
        rows.append(dict(run=n,wave=wave,gold=pair[0],bag=pair[1]))
    c.release()
    return rows
def summarize(rows):
    print('wave, observations, quartiles for bag')
    for w in range(2,13):
        vals=[r['bag'] for r in rows if r['wave']==w and r['bag'] is not None]
        if vals:print(w,len(vals),np.percentile(vals,[25,50,75]).tolist())
if __name__=='__main__':
    out=ROOT/'opening.json'
    prev=json.loads(out.read_text('utf8')) if out.exists() else {}
    for a in sys.argv[1:]:
        k=a.split('-')
        for n in range(int(k[0]),int(k[-1])+1):
            if n==8:continue
            r=data(n)
            if not r:continue
            prev[str(n)]=r
            print(n,' '.join('%s=%s'%(x['wave'],x['bag']) for x in r),flush=True)
            out.write_text(json.dumps(prev,indent=1),'utf8')
    summarize([x for n,rs in prev.items() if int(n)<=51 for x in rs])

