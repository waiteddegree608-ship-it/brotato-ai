"""Reprocess independent clips. Set motion prior to zero even on the first frame."""
from audit48 import *
from takeover_backup.night47.carbon_planner import CarbonPlanner
from takeover_backup.night47.carbon_vision import CarbonVision
import cv2,numpy as np,cProfile,pickle,pstats,time
cv2.setNumThreads(2)
CLIPS=[(44,11,901.92),(47,7,428.99),(43,11,914.17),(42,11,855.68),(46,10,772.61),(45,10,808.09),
       (27,11,741.24),(31,11,678.49),(23,11,721.25),(24,11,749.96),(33,11,733.85),
       (1,11,724.38),(10,11,923.69),(2,11,774.42),(44,11,883.69),(43,11,894.52),
       (46,10,754.61),(47,7,419.81),(41,7,440.19),(39,10,746.04),(37,10,750.63),(18,7,370.2),(15,10,660.24),(40,8,538.17)]
def cache(n,end):return ROOT/f'cache{n}_{int(end)}.bin'
def generate(n,w,end):
    path=cache(n,end)
    if path.is_file():return
    js,v=read(n)
    stats=next(j['stats'] for j in js if j.get('wave')==w-1 and j.get('action')=='go')
    prof=cProfile.Profile()
    c=cv2.VideoCapture(str(v));fps=c.get(cv2.CAP_PROP_FPS)
    assert abs(fps-24)<.01,fps
    t=end-4.5;c.set(0,t*1000)
    vis=CarbonVision();p=CarbonPlanner();p.set_combat_context(w,stats,6)
    delay=st.median(x[9] for j in js if j.get('wave')==w for x in j.get('trail',[]) if len(x)>9)
    ds=[];ts=[]
    for i in range(108):
        ok,f=c.read(); assert ok,(v,t,i)
        f=cv2.resize(f,(640,400),interpolation=0)
        vis.set_last_command(0.,0.)
        if n==44:prof.enable()
        start=time.perf_counter();d=vis.analyze_640(f,t+i/24)
        if n==44:prof.disable()
        d["input_lag"]=max(.01,delay*.001-.006)
        mid=time.perf_counter();a=p.compute(d);ts.append((mid-start,time.perf_counter()-mid))
        ds.append((d,a,p.pursuers))
    c.release()
    if n==44:
        with open(ROOT/'profile.txt','w') as o:pstats.Stats(prof,stream=o).strip_dirs().sort_stats('time').print_stats(32)
    with path.with_suffix('.temp').open('wb') as f:pickle.dump((stats,ds),f,protocol=5)
    path.with_suffix('.temp').replace(path)
    print(n,end,round(delay,1),np.round(1000*np.median(ts,axis=0),2),sum(bool(x[2]) for x in ds),flush=True)
if __name__=='__main__':
 for clip in CLIPS:generate(*clip)
