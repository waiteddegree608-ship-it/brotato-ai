"""Counterfactual decisions over identical recordings. Never inject simulated inputs."""
import time,math,sys,json,collections
from pathlib import Path
import numpy as np
import cv2
from audit48 import read
from cv_bot.carbon_vision import CarbonVision
from takeover_backup.night51.carbon_planner import CarbonPlanner as Old
from takeover_backup.night51.trial import CarbonPlanner as New
from takeover_backup.night51 import carbon_collect as cc
import statistics
cv2.setNumThreads(2)
root=Path('takeover_backup/night51')
DIRS=[(float(x),float(y)) for x,y in zip(cc._U,cc._V)]
def dot(u,v):
    return u[0]*v[0]+u[1]*v[1]
def projected(ds,i,a,last,speed):
    d=ds[i]
    x,y=d['player_grid']
    ox=oy=0.
    lag=min(.12,d['input_lag']+.016)
    closest=999.
    room=[];coords=[]
    for j in range(1,12):
        f=ds[i+j]
        cx,cy=f['_pur_view'][1:]
        x+=cx;y+=cy
        t=j/24.
        ox=speed*(min(t,lag)*last[0]+max(t-lag,0)*a[0])
        oy=speed*(min(t,lag)*last[1]+max(t-lag,0)*a[1])
        if t-lag<.03:continue
        coords.append((ox,oy))
        ix,iy=round(x+ox),round(y+oy)
        if not (0<=ix<320 and 0<=iy<200):room.append(-1);continue
        room.append(min(f['enemy_edt'][iy,ix]-6.,f['bullet_edt'][iy,ix]-5.,f['spawn_edt'][iy,ix]-5.,f['aoe_edt'][iy,ix]-5.))
    # Count original visible drops along the projected segment, ignoring anything
    # already within reach. This is a coverage proxy, not measured money or XP.
    x,y=d['player_grid']
    coins=[(u*.5-x,v*.5-y) for u,v in d['coins'] if math.hypot(u*.5-x,v*.5-y)>14]
    misses=[min(math.hypot(u-dx,v-dy) for dx,dy in coords) for u,v in coins]
    return [sum(m<r for m in misses) for r in [9,13]]+[int(min(room[:4])<0),int(min(room)<0), round(float(min(room)),1)]
def runtest(n,w,offset,frames=84,variant=New):
    js,vid=read(n)
    go=next((e for e in js if e.get('action')=='go' and e['wave']==w-1),{})
    if not go and w!=1:return
    stats=go.get('stats',{})
    perf=next((e for e in js if e['event']=='performance' and e['wave']==w),{})
    latency=perf.get('stage_median_ms',{})
    lag=(latency.get('capture_age',10)+latency.get('vision',26))/1000
    speed=72.5*(1+.01*stats.get('速度',5))
    t=go.get('t',0)+offset
    c=cv2.VideoCapture(str(vid),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2]);c.set(0,1000*t)
    v=CarbonVision();p=Old();q=variant()
    for pl in p,q:pl.set_combat_context(w,stats,6)
    ds=[];acts=[];revs=[0,0];incidents=[];timing=[];reasons=collections.Counter()
    for i in range(frames):
        ok,f=c.read()
        if not ok:break
        f=cv2.resize(f,(640,400),interpolation=0)
        v.set_last_command(0.,0.)
        if not v.is_combat_frame(f):continue
        d=v.analyze_640(f,t+i/24.)
        d['input_lag']=lag
        last=(p._last_dir,q._last_dir)
        a=p.compute(d);b=q.compute(d)
        j=len(ds);ds.append(d)
        if j<10:continue
        reasons[a[2]]+=1
        for k,m in enumerate([a,b]):revs[k]+=int(dot(m,last[k])<-.5)
        if a[:2]!=b[:2]:
            acts.append((j,a,b,last,q.collect_decision))
        if q.collect_decision:
            incidents.append(j)
    c.release()
    events=[]
    for i,a,b,last,info in acts:
        if i+11>=len(ds):continue
        pts=[projected(ds,i,m,last[k],speed) for k,m in enumerate([a,b])]
        events.append(dict(t=round(ds[i]['t'],3),points=pts,info=info))
    results=dict(run=n,wave=w,t=t,frames=len(ds),changed=len(acts),triggers=len(incidents),rev=revs,events=events,reasons=reasons)
    print(n,w,t,len(ds),len(incidents),len(acts),revs,summary([results]),flush=True)
    return results
def summary(rows):
    points=[e['points'] for r in rows for e in r['events']]
    if not points:return []
    return np.asarray(points)[:,:,:4].sum(0).T.astype(int).tolist()
def run(batch,cases):
    results=[]
    path=root/('collect_'+batch+'.json')
    for case in cases:
        result=runtest(*case)
        if result:
            results.append(result)
            path.write_text(json.dumps(results,ensure_ascii=False),'utf8')
    print('total',sum(r['frames'] for r in results),sum(r['changed'] for r in results),np.sum([r['rev'] for r in results],axis=0),summary(results))
    print(sum([collections.Counter(r['reasons']) for r in results],collections.Counter()))
if __name__=='__main__':
    batches={
    'dev':[(50,1,11),(46,2,20),(48,3,24),(50,4,27),(46,5,30),(48,6,35),(50,9,45),(51,3,22)],
    'check':[(1,1,14),(27,2,15),(37,3,19),(22,4,21),(43,5,23),(44,6,25),(42,7,26),(1,8,40),(49,9,24),(51,6,22),(51,1,9),(51,2,17)],
    'late':[(51,7,16),(50,10,34),(50,11,48),(50,12,39)]}
    run(sys.argv[1],batches[sys.argv[1]])

