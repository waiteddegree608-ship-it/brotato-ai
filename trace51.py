"""Condense the final commands and selected shop/video frames for manual review."""
import sys
from pathlib import Path
from audit48 import read
import numpy as np
import cv2
from cv_bot.carbon_vision import CarbonVision
import math
cv2.setNumThreads(1)
def heading(row):
    return '停' if row[3]==row[4]==0 else '→↘↓↙←↖↑↗'[round(math.atan2(row[4],row[3])*4/math.pi)%8]
def trace(n):
    js,v=read(n)
    assert js and js[-1].get('outcome') in ('defeat','victory','win')
    w=js[-1]['wave']
    root=Path('takeover_backup/night51')/f'run{n}'
    root.mkdir(exist_ok=True)
    c=cv2.VideoCapture(str(v),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    vis=CarbonVision()
    def frame(t):
        c.set(0,1000*t)
        vis.set_last_command(0.,0.)
        ok,f=c.read()
        assert ok
        return f
    def tile(fs,count,fn):
        if not fs:return
        while len(fs)%count:fs.append(np.zeros_like(fs[-1]))
        cv2.imwrite(str(root/fn),np.vstack([np.hstack(fs[i:i+count]) for i in range(0,len(fs),count)]))
    events=[e for e in js if e.get('wave')==w]
    hits=[e for e in events if e['event']=='hp_drop']
    routes=[e['t'] for e in events if e['event']=='route_change']
    print(js[-1]['text'],[(e.get('t'),e.get('before'),e.get('after'),[t for t in routes if 0<=e['t']-t<=.4]) for e in hits])
    tr=next((e['trail'] for e in reversed(events) if e.get('trail')),[])
    if tr:
        t=tr[-1][0]
        fs=[];dirs=[];last=-10
        for i,r in enumerate(tr):
            if i>0 and heading(tr[i-1])==heading(r) and r[0]-last<.22 and not r[14]:continue
            last=r[0]
            dirs.append(f"{r[0]:.3f} {round(r[1])},{round(r[2])} {heading(r)} {r[5]} hp {int(r[6])} 刃{r[8]} 迟{r[9]} 追{r[12][:1]} 威胁{r[13]} " + (str(r[14]) if r[14] else '') + (' '+str(r[15]) if len(r)>15 and r[15] else ''))
        (root/'turns.txt').write_text('\n'.join(dirs),'utf8')
        for dt in (4.,3.6,3.2,2.8,2.4,2.1,1.8,1.6,1.4,1.2,1.,.8,.6,.4,.2,0.):
            r=min(tr,key=lambda r:abs(r[0]-(t-dt)))
            a=cv2.resize(frame(r[0]),(352,220))
            cv2.putText(a,str(r[0]),(3,213),0,.45,(255,255,255),1)
            fs.append(a)
        print('trail',tr[0][0],tr[-1][0],'bounds',tr[-1][7])
        tile(fs,4,'final.png')
    fs=[]
    for j in js:
        if j.get('event') not in ('shop','upgrade'):continue
        if not (j['wave']==w-1 or ('肌肉小子' in j['desc']) or ('弹弓' in j['desc'] and j.get('action')=='buy' and j['wave']>=w-3)):continue
        a=cv2.resize(frame(j['t'])[110:550,:970],(420,190),interpolation=3)
        cv2.putText(a,str(j['t']),(4,185),0,.5,(0,255,255),1)
        fs.append(a)
    tile(fs,3,'shop.png')
    c.release()
if __name__=='__main__':trace(int(sys.argv[1]))

