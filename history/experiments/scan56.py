"""Inspect predicted fruit crops and record fixed-frame decisions from completed games."""
from pathlib import Path
import numpy as np, cv2, json, math, pickle, sys
from audit48 import read
from takeover_backup.night56.carbon_vision import CarbonVision
from takeover_backup.night56.carbon_planner import CarbonPlanner
root=Path('takeover_backup/night56')
cv2.setNumThreads(2)
cases=[(55,259.27),(54,752.43),(54,759.60),(52,616.96),(53,509.72),(51,446.65),(50,476.60),(50,698.18),(50,787.15),(50,790.32),(46,768.94),(45,799.14),(45,804.32),(43,817.06),(41,424.60),(39,733.44),(37,533.8),(34,468.29),(33,725.98),(42,740.43)]
def get(n,t):
 js,v=read(n)
 assert js[-1]['event']=='end'
 go=next(j for j in reversed(js) if j.get('action')=='go' and j['t']<t)
 w=go['wave']+1
 pf=next((j for j in js if j['event']=='performance' and j['wave']==w),{})
 lat=pf.get('stage_median_ms',{})
 lag=(lat.get('capture_age',10)+lat.get('vision',25))*.001
 return v,w,go['stats'],lag
def scan():
 tiles=[];meta=[]
 for n,t in cases:
    v,w,stats,lag=get(n,t)
    cap=cv2.VideoCapture(str(v),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    cap.set(0,1000*t);ok,f=cap.read();cap.release()
    if not ok:continue
    vis=CarbonVision();vis.set_last_command(0.,0.)
    d=vis.analyze_640(cv2.resize(f,(640,400),interpolation=0),t)
    for x,y in d['fruits'][:6]:
        X,Y=int(x*2),int(y*2)
        crop=cv2.getRectSubPix(f,(64,64),(X,Y))
        meta.append((len(tiles),n,t,X,Y))
        tiles.append(crop)
 if tiles:
    (root/'targets.json').write_text(json.dumps(meta),'utf8')
    print(len(tiles),len(set(m[1] for m in meta)))
    while len(tiles)%10:tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(root/'fruit.png'),np.vstack([np.hstack(tiles[i:i+10]) for i in range(0,len(tiles),10)]))
def cache(n,t):
 v,w,stats,lag=get(n,t)
 cap=cv2.VideoCapture(str(v),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
 cap.set(0,(t-.75)*1000)
 vis=CarbonVision();p=CarbonPlanner();p.set_combat_context(w,stats,6)
 ds=[]
 for i in range(48):
    ok,f=cap.read()
    if not ok:break
    vis.set_last_command(0.,0.)
    small=cv2.resize(f,(640,400),interpolation=0)
    if not vis.is_combat_frame(small):break
    d=vis.analyze_640(small,t-.75+i/24)
    d['input_lag']=lag
    a=p.compute(d)
    ds.append((d,a,p.pursuers))
 cap.release()
 with (root/f'cache{n}_{int(t)}.bin').open('wb') as fp:pickle.dump((w,stats,ds),fp,protocol=5)
 print(n,t,w,len(ds),sum(bool(d['fruits']) for d,a,_ in ds),flush=True)
if __name__=='__main__':
 if 'cache' in sys.argv:
    for n,t in cases:cache(n,t)
 else:scan()
